"""Manually gated nested 5-fold runner for the approved ISL-CSLRT split.

Importing this module has no side effects. The default CLI mode only verifies
approval metadata and summarizes the split; training and outer evaluation each
require explicit command-line confirmation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from preprocessing.features.nested_cv_pipeline import (
    InnerFoldPartition,
    NestedCVInputPipeline,
    TrainingOnlyCoordinateNormalizer,
)
from preprocessing.features.sequence_batching import (
    BASELINE_FEATURE_DIMENSION,
    MOTION_FEATURE_DIMENSION,
    PaddedSequenceBatch,
    collate_sequences,
    iter_padded_batches,
)
from preprocessing.features.sequence_loader import (
    SequenceLoadError,
    VideoSequence,
    VideoSequenceLoader,
)
from .model import LSTMConfig, LSTMSequenceClassifier, build_model
from .utilities import build_label_mapping, cross_entropy_loss, save_checkpoint, select_device


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "outputs/dataset_audit/final_split_design/proposed_nested_5fold_manifest.csv"
DEFAULT_APPROVAL = REPO_ROOT / "outputs/dataset_audit/final_split_design/split_approval_record.md"
DEFAULT_AUDIT = REPO_ROOT / "outputs/dataset_audit/final_split_design/final_split_approval_audit.md"
DEFAULT_INVENTORY = REPO_ROOT / "outputs/processed/isl_cslrt/modeling_inventory_v1/modeling_inventory.csv"
DEFAULT_HELD = REPO_ROOT / "outputs/processed/isl_cslrt/modeling_inventory_v1/held_records.csv"
DEFAULT_EXPERIMENT_ROOT = REPO_ROOT / "outputs/experiments/isl_lstm"
EXPECTED_FOLD_SIZES = {1: 97, 2: 95, 3: 100, 4: 94, 5: 97}
EXPECTED_VIDEO_COUNT = 483
EXPECTED_CLASS_COUNT = 98
EXPECTED_SEED = 20261203
APPROVAL_HASH_RE = re.compile(r"\*\*Manifest SHA-256:\*\*\s*`([0-9a-f]{64})`", re.IGNORECASE)
_CLI_TRAIN_AUTHORIZATION = object()


class RunnerConfigurationError(ValueError):
    """Raised when runner configuration or approval metadata is unsafe."""


class FeaturePreflightError(ValueError):
    """Raised when a referenced feature sequence fails read-only integrity checks."""


def _positive_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise RunnerConfigurationError(f"{name} must be a positive integer (booleans and floats are invalid)")


def _finite_number(name: str, value: object, *, minimum: float, inclusive: bool) -> None:
    try:
        is_finite = math.isfinite(float(value)) if not isinstance(value, bool) and isinstance(value, (int, float)) else False
    except (OverflowError, TypeError, ValueError):
        is_finite = False
    if not is_finite:
        raise RunnerConfigurationError(f"{name} must be a finite number")
    outside_range = value < minimum if inclusive else value <= minimum
    if outside_range:
        comparator = "at least" if inclusive else "greater than"
        raise RunnerConfigurationError(f"{name} must be {comparator} {minimum}")


@dataclass(frozen=True)
class ModelCandidate:
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.2
    learning_rate: float = 0.001
    weight_decay: float = 0.0

    def __post_init__(self) -> None:
        _positive_int("hidden_dim", self.hidden_dim)
        _positive_int("num_layers", self.num_layers)
        _finite_number("dropout", self.dropout, minimum=0.0, inclusive=True)
        if self.dropout >= 1.0:
            raise RunnerConfigurationError("dropout must be in [0, 1)")
        _finite_number("learning_rate", self.learning_rate, minimum=0.0, inclusive=False)
        _finite_number("weight_decay", self.weight_decay, minimum=0.0, inclusive=True)


@dataclass(frozen=True)
class RunnerConfig:
    seed: int = EXPECTED_SEED
    epochs: int = 30
    batch_size: int = 32
    statistics_batch_size: int = 64
    device: str = "cpu"
    feature_version: str = "baseline"
    candidates: tuple[ModelCandidate, ...] = (ModelCandidate(),)

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise RunnerConfigurationError("seed must be an integer")
        _positive_int("epochs", self.epochs)
        _positive_int("batch_size", self.batch_size)
        _positive_int("statistics_batch_size", self.statistics_batch_size)
        if self.device not in ("cpu", "cuda", "auto"):
            raise RunnerConfigurationError("device must be 'cpu', 'cuda', or 'auto'")
        if self.feature_version not in ("baseline", "motion"):
            raise RunnerConfigurationError("feature_version must be 'baseline' or 'motion'")
        if not isinstance(self.candidates, tuple) or not self.candidates or any(
            not isinstance(candidate, ModelCandidate) for candidate in self.candidates
        ):
            raise RunnerConfigurationError("at least one model candidate is required")

    @classmethod
    def from_json(cls, path: str | Path) -> "RunnerConfig":
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            candidates = tuple(ModelCandidate(**item) for item in raw.pop("candidates"))
            return cls(candidates=candidates, **raw)
        except (OSError, json.JSONDecodeError, TypeError, KeyError) as exc:
            raise RunnerConfigurationError(f"Invalid runner config {path}: {exc}") from exc

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["candidates"] = [asdict(candidate) for candidate in self.candidates]
        return result


@dataclass(frozen=True)
class ApprovalSummary:
    manifest_sha256: str
    video_count: int
    class_count: int
    fold_sizes: dict[int, int]
    random_seed: int
    video_ids: frozenset[str]
    labels_by_video: Mapping[str, str]


def _read_csv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    except OSError as exc:
        raise RunnerConfigurationError(f"Cannot read {path}: {exc}") from exc


def verify_approval(
    manifest_path: str | Path = DEFAULT_MANIFEST,
    approval_path: str | Path = DEFAULT_APPROVAL,
    audit_path: str | Path = DEFAULT_AUDIT,
    inventory_path: str | Path = DEFAULT_INVENTORY,
    held_path: str | Path = DEFAULT_HELD,
) -> ApprovalSummary:
    """Validate the sidecar approval, exact manifest hash, and approved split metadata."""
    manifest_path = Path(manifest_path).resolve()
    approval_path = Path(approval_path).resolve()
    audit_path = Path(audit_path).resolve()
    if not approval_path.is_file() or not audit_path.is_file() or not manifest_path.is_file():
        raise RunnerConfigurationError("Approval record, audit report, or manifest is missing")
    approval_text = approval_path.read_text(encoding="utf-8")
    audit_text = audit_path.read_text(encoding="utf-8")
    if "Approval status:** `HUMAN_APPROVED`" not in approval_text:
        raise RunnerConfigurationError("Approval record does not explicitly state HUMAN_APPROVED")
    for required_approval_text in (
        "Approval date:** 2026-12-03",
        "video-level",
        "63 tests passed, 0 failed",
        "15 checked",
        "no signer-independent or session-independent",
        "Rare classes may be absent",
    ):
        if required_approval_text.casefold() not in approval_text.casefold():
            raise RunnerConfigurationError(f"Approval record is missing required approval detail: {required_approval_text}")
    if "outputs/dataset_audit/final_split_design/proposed_nested_5fold_manifest.csv" not in approval_text:
        raise RunnerConfigurationError("Approval record does not identify the exact proposed manifest path")
    if "final_split_approval_audit.md" not in approval_text or "READY FOR HUMAN APPROVAL" not in audit_text:
        raise RunnerConfigurationError("Approval record/audit reference is missing or inconsistent")
    saved_hash_match = APPROVAL_HASH_RE.search(approval_text)
    if not saved_hash_match:
        raise RunnerConfigurationError("Approval record does not contain a valid manifest SHA-256")
    actual_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if actual_hash != saved_hash_match.group(1).lower():
        raise RunnerConfigurationError("Manifest SHA-256 does not match the human approval record")

    rows = _read_csv(manifest_path)
    required_columns = {
        "video_id", "sentence_label_exact", "outer_test_fold", "fold_assignment",
        "random_seed", "duplicate_group_id", "feature_sequence_path", "frame_count", "manifest_status",
    }
    if not rows or not required_columns.issubset(rows[0]):
        raise RunnerConfigurationError("Manifest is empty or lacks required split columns")
    ids = [row["video_id"] for row in rows]
    if len(rows) != EXPECTED_VIDEO_COUNT or len(set(ids)) != EXPECTED_VIDEO_COUNT:
        raise RunnerConfigurationError("Approved manifest must contain 483 unique retained video IDs")
    if any(not row["sentence_label_exact"].strip() for row in rows):
        raise RunnerConfigurationError("Manifest contains an empty sentence label")
    labels = {row["sentence_label_exact"] for row in rows}
    if len(labels) != EXPECTED_CLASS_COUNT:
        raise RunnerConfigurationError("Approved manifest must contain 98 sentence classes")
    fold_sizes = Counter(int(row["outer_test_fold"]) for row in rows)
    if dict(fold_sizes) != EXPECTED_FOLD_SIZES:
        raise RunnerConfigurationError("Manifest outer-fold sizes do not match the approved design")
    if {row["random_seed"] for row in rows} != {str(EXPECTED_SEED)}:
        raise RunnerConfigurationError("Manifest random seed does not match the approved design")
    label_fold_counts: dict[str, Counter[int]] = defaultdict(Counter)
    for row in rows:
        fold = int(row["outer_test_fold"])
        expected_assignment = f"test in fold {fold}; train in the other four outer folds"
        if row["fold_assignment"] != expected_assignment:
            raise RunnerConfigurationError(f"Inconsistent fold description for {row['video_id']}")
        if row["manifest_status"] != "PROPOSED_NOT_APPROVED":
            raise RunnerConfigurationError("Manifest status column was changed from its approved artifact value")
        if int(row["frame_count"]) < 1 or not row["feature_sequence_path"]:
            raise RunnerConfigurationError(f"Invalid feature reference metadata for {row['video_id']}")
        label_fold_counts[row["sentence_label_exact"]][fold] += 1
    if any(
        max(counts[fold] for fold in range(1, 6)) - min(counts[fold] for fold in range(1, 6)) > 1
        or any(sum(counts.values()) - counts[fold] < 3 for fold in range(1, 6))
        for counts in label_fold_counts.values()
    ):
        raise RunnerConfigurationError("Manifest class stratification does not match the approved split design")

    inventory_rows = _read_csv(Path(inventory_path).resolve())
    if not inventory_rows or not {
        "video_id", "sentence_label_exact", "frame_count", "duplicate_group_id",
        "feature_sequence_path", "feature_content_sha256",
    }.issubset(inventory_rows[0]):
        raise RunnerConfigurationError("Modeling inventory lacks columns required for reconciliation")
    inventory = {row.get("video_id", ""): row for row in inventory_rows}
    if len(inventory_rows) != EXPECTED_VIDEO_COUNT or len(inventory) != EXPECTED_VIDEO_COUNT or set(inventory) != set(ids):
        raise RunnerConfigurationError("Manifest video IDs do not exactly match the modeling inventory")
    for row in rows:
        source = inventory[row["video_id"]]
        if any(row[key] != source.get(key, "") for key in ("sentence_label_exact", "frame_count", "duplicate_group_id")):
            raise RunnerConfigurationError(f"Manifest/inventory mismatch for {row['video_id']}")
        if Path(row["feature_sequence_path"]).name != f"{row['video_id']}.npz":
            raise RunnerConfigurationError(f"Unexpected feature path for {row['video_id']}")
        manifest_feature = (manifest_path.parent / row["feature_sequence_path"]).resolve()
        inventory_feature = (Path(inventory_path).resolve().parent / source["feature_sequence_path"]).resolve()
        if manifest_feature != inventory_feature:
            raise RunnerConfigurationError(f"Manifest/inventory feature path mismatch for {row['video_id']}")
    held_rows = _read_csv(Path(held_path).resolve())
    if not held_rows or "video_id" not in held_rows[0]:
        raise RunnerConfigurationError("Held-record inventory lacks video_id")
    held_ids = {row.get("video_id", "") for row in held_rows}
    if len(held_rows) != 9 or len(held_ids) != 9 or held_ids.intersection(ids):
        raise RunnerConfigurationError("Held-record reconciliation failed")
    if "483" not in approval_text or "98" not in approval_text:
        raise RunnerConfigurationError("Approval record does not describe the expected inventory")
    return ApprovalSummary(
        manifest_sha256=actual_hash,
        video_count=len(rows),
        class_count=len(labels),
        fold_sizes=dict(fold_sizes),
        random_seed=EXPECTED_SEED,
        video_ids=frozenset(ids),
        labels_by_video={row["video_id"]: row["sentence_label_exact"] for row in rows},
    )


def verify_feature_npz(
    feature_path: str | Path,
    *,
    expected_frame_count: int,
    expected_sha256: str,
) -> dict[str, Any]:
    """Read and validate one NPZ without normalization, batching, or model use."""
    feature_path = Path(feature_path)
    if not feature_path.is_file():
        raise FeaturePreflightError(f"Missing NPZ: {feature_path}")
    try:
        with np.load(feature_path, allow_pickle=False) as archive:
            if "features" not in archive.files:
                raise FeaturePreflightError("NPZ does not contain a 'features' array")
            features = archive["features"]
    except FeaturePreflightError:
        raise
    except Exception as exc:
        raise FeaturePreflightError(f"Cannot safely open NPZ: {type(exc).__name__}: {exc}") from exc
    expected_shape = (expected_frame_count, 185)
    if features.ndim != 2 or features.shape != expected_shape:
        raise FeaturePreflightError(f"Feature shape {features.shape} does not match {expected_shape}")
    if not np.isfinite(features).all():
        raise FeaturePreflightError("Feature array contains non-finite values")
    actual_sha256 = hashlib.sha256(np.ascontiguousarray(features).tobytes()).hexdigest()
    if actual_sha256 != expected_sha256:
        raise FeaturePreflightError(f"Feature SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}")
    return {"frame_count": int(features.shape[0]), "feature_dimension": int(features.shape[1]), "sha256": actual_sha256}


def run_feature_preflight(
    manifest_path: str | Path = DEFAULT_MANIFEST,
    approval_path: str | Path = DEFAULT_APPROVAL,
    audit_path: str | Path = DEFAULT_AUDIT,
    inventory_path: str | Path = DEFAULT_INVENTORY,
    held_path: str | Path = DEFAULT_HELD,
    *,
    feature_version: str = "baseline",
) -> dict[str, Any]:
    """Verify all approved feature references as an integrity check only."""
    verify_approval(manifest_path, approval_path, audit_path, inventory_path, held_path)
    if feature_version not in ("baseline", "motion"):
        raise RunnerConfigurationError("feature_version must be 'baseline' or 'motion'")
    if feature_version == "motion":
        try:
            loader = VideoSequenceLoader(
                Path(manifest_path),
                Path(inventory_path),
                feature_version="motion",
                held_records_path=Path(held_path),
                approval_record_path=Path(approval_path),
            )
            samples = loader.load_all()
        except SequenceLoadError as exc:
            return {
                "mode": "read_only_feature_integrity_preflight",
                "feature_version": "motion",
                "result": "FAIL",
                "integrity_check_only": True,
                "model_evaluation": False,
                "expected_npz_files": EXPECTED_VIDEO_COUNT,
                "checked_npz_files": 0,
                "passed_npz_files": 0,
                "failures": [{"error": str(exc)}],
            }
        return {
            "mode": "read_only_feature_integrity_preflight",
            "feature_version": "motion",
            "result": "PASS" if len(samples) == EXPECTED_VIDEO_COUNT else "FAIL",
            "integrity_check_only": True,
            "model_evaluation": False,
            "expected_npz_files": EXPECTED_VIDEO_COUNT,
            "checked_npz_files": len(samples),
            "passed_npz_files": len(samples),
            "feature_dimension": MOTION_FEATURE_DIMENSION,
            "held_records_loaded": False,
            "failures": [],
        }
    manifest_path = Path(manifest_path).resolve()
    inventory_rows = _read_csv(Path(inventory_path).resolve())
    inventory = {row["video_id"]: row for row in inventory_rows}
    manifest_rows = _read_csv(manifest_path)
    failures: list[dict[str, str]] = []
    checked = 0
    for row in manifest_rows:
        checked += 1
        video_id = row["video_id"]
        source = inventory[video_id]
        path = (manifest_path.parent / row["feature_sequence_path"]).resolve()
        expected_inventory_path = (Path(inventory_path).resolve().parent / source["feature_sequence_path"]).resolve()
        if path != expected_inventory_path:
            failures.append({"video_id": video_id, "error": "Manifest/inventory feature path mismatch"})
            continue
        try:
            verify_feature_npz(
                path,
                expected_frame_count=int(source["frame_count"]),
                expected_sha256=source["feature_content_sha256"],
            )
        except (FeaturePreflightError, KeyError, TypeError, ValueError) as exc:
            failures.append({"video_id": video_id, "error": str(exc)})
    return {
        "mode": "read_only_feature_integrity_preflight",
        "result": "PASS" if not failures and checked == EXPECTED_VIDEO_COUNT else "FAIL",
        "integrity_check_only": True,
        "model_evaluation": False,
        "expected_npz_files": EXPECTED_VIDEO_COUNT,
        "checked_npz_files": checked,
        "passed_npz_files": max(0, checked - len(failures)),
        "failures": failures,
    }


def create_experiment_directory(root: str | Path, *, now: datetime | None = None) -> Path:
    """Create a unique directory without ever overwriting an earlier experiment."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    target = root / f"run_{stamp}_{uuid.uuid4().hex[:10]}"
    target.mkdir(exist_ok=False)
    return target


def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RunnerConfigurationError("CUDA was requested but is not available")
        return torch.device("cuda")
    return select_device(prefer_cuda=True)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def derive_run_seed(base_seed: int, outer_fold: int, inner_fold: int, candidate_index: int) -> int:
    """Stable seed derivation; independent of hash randomization or traversal order."""
    return int(base_seed + outer_fold * 100_000 + inner_fold * 1_000 + candidate_index)


def assert_partition_isolation(
    training_ids: Iterable[str],
    validation_ids: Iterable[str],
    outer_test_ids: Iterable[str],
    *,
    expected_development_ids: Iterable[str] | None = None,
) -> None:
    train_items, validation_items, test_items = tuple(training_ids), tuple(validation_ids), tuple(outer_test_ids)
    train, validation, test = set(train_items), set(validation_items), set(test_items)
    if len(train) != len(train_items) or len(validation) != len(validation_items) or len(test) != len(test_items):
        raise RunnerConfigurationError("Duplicate video IDs within a partition")
    if train & validation or test & (train | validation):
        raise RunnerConfigurationError("Video overlap across training, validation, and outer-test partitions")
    if expected_development_ids is not None and train | validation != set(expected_development_ids):
        raise RunnerConfigurationError("Inner train/validation do not cover the outer development partition")


def _make_inner_partitions(pipeline: NestedCVInputPipeline, development: Sequence[VideoSequence], outer_fold: int):
    assignments = pipeline._make_inner_assignments(development, outer_fold)
    result = []
    development_ids = {sample.video_id for sample in development}
    test_ids = {row["video_id"] for row in pipeline._manifest_rows if int(row["outer_test_fold"]) == outer_fold}
    for inner_fold in range(1, 4):
        validation = tuple(sample for sample in development if assignments[sample.video_id] == inner_fold)
        validation_ids = {sample.video_id for sample in validation}
        training = tuple(sample for sample in development if sample.video_id not in validation_ids)
        training_ids = {sample.video_id for sample in training}
        assert_partition_isolation(
            training_ids, validation_ids, test_ids, expected_development_ids=development_ids
        )
        if not training or not validation:
            raise RunnerConfigurationError(f"Empty inner partition at outer {outer_fold}, inner {inner_fold}")
        result.append(InnerFoldPartition(inner_fold, training, validation))
    return tuple(result)


def _prepare_training_data(training_sequences, validation_sequences, config: RunnerConfig, seed: int):
    statistics_batches = [
        collate_sequences(training_sequences[start:start + config.statistics_batch_size], partition="train")
        for start in range(0, len(training_sequences), config.statistics_batch_size)
    ]
    stats = TrainingOnlyCoordinateNormalizer.fit(
        statistics_batches,
        expected_training_video_ids=[sample.video_id for sample in training_sequences],
    )
    normalized_train = TrainingOnlyCoordinateNormalizer.transform(training_sequences, stats)
    normalized_validation = TrainingOnlyCoordinateNormalizer.transform(validation_sequences, stats)
    train_batches = tuple(iter_padded_batches(
        normalized_train, config.batch_size, partition="train", shuffle=True, seed=seed
    ))
    validation_batches = tuple(iter_padded_batches(
        normalized_validation, config.batch_size, partition="validation", shuffle=False
    ))
    return stats, train_batches, validation_batches


def classification_metrics(y_true: Sequence[int], y_pred: Sequence[int], class_count: int) -> dict[str, Any]:
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and equally sized")
    _positive_int("class_count", class_count)
    confusion = np.zeros((class_count, class_count), dtype=np.int64)
    for truth, prediction in zip(y_true, y_pred):
        if not 0 <= int(truth) < class_count or not 0 <= int(prediction) < class_count:
            raise ValueError("class index is outside configured class range")
        confusion[int(truth), int(prediction)] += 1
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    tp = np.diag(confusion)
    class_metrics: list[dict[str, Any]] = []
    f1_values: list[float] = []
    f1_weights: list[int] = []
    for index in range(class_count):
        true_support = int(support[index])
        predicted_count = int(predicted[index])
        true_positive = int(tp[index])
        if true_support == 0:
            # Recall/F1 are undefined when the class has no true examples.
            # Precision is 0 only when predictions exist (all are false positives).
            class_metrics.append({
                "class_index": index,
                "status": "absent_from_true_labels",
                "support": 0,
                "predicted_count": predicted_count,
                "precision": 0.0 if predicted_count else None,
                "recall": None,
                "f1": None,
            })
            continue
        precision = true_positive / predicted_count if predicted_count else None
        recall = true_positive / true_support
        f1 = (2.0 * precision * recall / (precision + recall)) if precision is not None and (precision + recall) else 0.0
        class_metrics.append({
            "class_index": index,
            "status": "evaluated",
            "support": true_support,
            "predicted_count": predicted_count,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })
        f1_values.append(float(f1))
        f1_weights.append(true_support)
    total = int(support.sum())
    macro_convention = (
        "Unweighted mean over classes with true support > 0; absent true-support classes are excluded. "
        "A class with true support but zero predictions remains included with F1=0."
    )
    return {
        "accuracy": float(tp.sum() / total),
        "macro_f1": float(np.mean(f1_values)),
        "macro_f1_convention": macro_convention,
        "weighted_f1": float(np.average(f1_values, weights=f1_weights)),
        "per_class": class_metrics,
    }


def _batch_tensors(batch: PaddedSequenceBatch, label_to_index: Mapping[str, int], device: torch.device):
    x = torch.as_tensor(batch.features, dtype=torch.float32, device=device)
    lengths = torch.as_tensor(batch.lengths, dtype=torch.long)
    mask = torch.as_tensor(batch.valid_mask, dtype=torch.bool, device=device)
    y = torch.tensor([label_to_index[str(label)] for label in batch.labels], dtype=torch.long, device=device)
    return x, lengths, mask, y


def _make_model(
    candidate: ModelCandidate,
    class_count: int,
    device: torch.device,
    *,
    input_dim: int = BASELINE_FEATURE_DIMENSION,
) -> LSTMSequenceClassifier:
    return build_model(LSTMConfig(
        input_dim=input_dim,
        hidden_dim=candidate.hidden_dim,
        num_layers=candidate.num_layers,
        dropout=candidate.dropout,
        num_classes=class_count,
    )).to(device)


def _fit_epochs(
    model: LSTMSequenceClassifier,
    batches: Iterable[PaddedSequenceBatch],
    label_to_index: Mapping[str, int],
    candidate: ModelCandidate,
    config: RunnerConfig,
    device: torch.device,
) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=candidate.learning_rate, weight_decay=candidate.weight_decay)
    materialized_batches = tuple(batches)
    for _ in range(config.epochs):
        model.train()
        for batch in materialized_batches:
            x, lengths, mask, targets = _batch_tensors(batch, label_to_index, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, lengths, valid_mask=mask)
            loss = cross_entropy_loss(logits, targets)
            loss.backward()
            optimizer.step()


@torch.inference_mode()
def _predict_batches(
    model: LSTMSequenceClassifier,
    batches: Iterable[PaddedSequenceBatch],
    label_to_index: Mapping[str, int],
    device: torch.device,
) -> tuple[list[str], list[int], list[int]]:
    model.eval()
    inverse = {index: label for label, index in label_to_index.items()}
    ids: list[str] = []
    truth: list[int] = []
    predictions: list[int] = []
    for batch in batches:
        x, lengths, mask, targets = _batch_tensors(batch, label_to_index, device)
        outputs = model(x, lengths, valid_mask=mask)
        ids.extend(str(video_id) for video_id in batch.video_ids)
        truth.extend(int(index) for index in targets.cpu().tolist())
        predictions.extend(int(index) for index in outputs.argmax(dim=1).cpu().tolist())
    if any(index not in inverse for index in truth + predictions):
        raise RuntimeError("Prediction produced an unknown class index")
    return ids, truth, predictions


def run_training(
    config: RunnerConfig,
    experiment_dir: Path,
    *,
    manifest_path: Path = DEFAULT_MANIFEST,
    approval_path: Path = DEFAULT_APPROVAL,
    audit_path: Path = DEFAULT_AUDIT,
    inventory_path: Path = DEFAULT_INVENTORY,
    held_path: Path = DEFAULT_HELD,
    evaluate_outer_folds: bool = False,
    _authorization: object | None = None,
) -> dict[str, Any]:
    """Training implementation. Call only through the explicitly gated CLI."""
    if _authorization is not _CLI_TRAIN_AUTHORIZATION:
        raise RunnerConfigurationError("Training can only be started through the explicitly confirmed CLI")
    approval = _verify_training_approval(
        manifest_path=manifest_path,
        approval_path=approval_path,
        audit_path=audit_path,
        inventory_path=inventory_path,
        held_path=held_path,
    )
    device = resolve_device(config.device)
    # Split design remains pinned to its approved seed; config.seed controls only
    # model initialization/shuffling and does not alter fold assignments.
    input_dim = (
        BASELINE_FEATURE_DIMENSION
        if config.feature_version == "baseline"
        else MOTION_FEATURE_DIMENSION
    )
    pipeline = NestedCVInputPipeline(
        manifest_path,
        inventory_path,
        held_path,
        feature_version=config.feature_version,
        approval_record_path=approval_path,
        seed=EXPECTED_SEED,
    )
    manifest_rows = pipeline._manifest_rows
    plans = []
    for outer_fold in range(1, 6):
        outer_test_ids = {row["video_id"] for row in manifest_rows if int(row["outer_test_fold"]) == outer_fold}
        development_ids = set(approval.video_ids) - outer_test_ids
        development = tuple(pipeline.loader.load_video(video_id) for video_id in sorted(development_ids))
        inner_folds = _make_inner_partitions(pipeline, development, outer_fold)
        plans.append((outer_fold, development, outer_test_ids, inner_folds))
    metadata: dict[str, Any] = {
        "approval_status": "HUMAN_APPROVED",
        "approved_manifest_sha256": approval.manifest_sha256,
        "config": config.to_dict(),
        "device": str(device),
        "outer_folds": {},
        "outer_evaluation_requested": evaluate_outer_folds,
        "limitations": [
            "No signer/session-independent evaluation claim; metadata are unavailable.",
            "Rare classes may be absent from individual outer test folds.",
        ],
    }
    out_of_fold: dict[str, dict[str, Any]] = {}
    for outer_fold, development, outer_test_ids, inner_folds in plans:
        # Outer test IDs are known, but their feature sequences are not loaded
        # until after inner selection and final development-set refitting.
        candidate_scores: list[dict[str, Any]] = []
        for candidate_index, candidate in enumerate(config.candidates):
            fold_scores: list[float] = []
            fold_metrics: list[dict[str, Any]] = []
            for inner in inner_folds:
                fold_seed = derive_run_seed(config.seed, outer_fold, inner.inner_fold, candidate_index)
                _seed_everything(fold_seed)
                stats, train_batches, validation_batches = _prepare_training_data(
                    inner.training_sequences, inner.validation_sequences, config, fold_seed
                )
                label_to_index = build_label_mapping(inner.training_sequences)
                model = _make_model(
                    candidate, len(label_to_index), device, input_dim=input_dim
                )
                _fit_epochs(model, train_batches, label_to_index, candidate, config, device)
                _, y_true, y_pred = _predict_batches(model, validation_batches, label_to_index, device)
                fold_result = classification_metrics(y_true, y_pred, len(label_to_index))
                fold_metrics.append(fold_result)
                fold_scores.append(fold_result["macro_f1"])
            candidate_scores.append({
                "candidate": asdict(candidate),
                "mean_inner_macro_f1": float(np.mean(fold_scores)),
                "fold_macro_f1": fold_scores,
                "fold_metrics": fold_metrics,
            })
        # Stable tie break: earlier candidate in config order wins.
        selected_index = max(range(len(candidate_scores)), key=lambda i: (candidate_scores[i]["mean_inner_macro_f1"], -i))
        selected = config.candidates[selected_index]
        metadata["outer_folds"][str(outer_fold)] = {
            "selected_candidate": asdict(selected),
            "inner_selection": candidate_scores,
            "outer_evaluation": None,
        }

        if evaluate_outer_folds:
            final_seed = derive_run_seed(config.seed, outer_fold, 99, 0)
            _seed_everything(final_seed)
            training_sequences = development
            labels = build_label_mapping(training_sequences)
            training_batches_for_stats = [
                collate_sequences(training_sequences[start:start + config.statistics_batch_size], partition="train")
                for start in range(0, len(training_sequences), config.statistics_batch_size)
            ]
            stats = TrainingOnlyCoordinateNormalizer.fit(
                training_batches_for_stats,
                expected_training_video_ids=[sample.video_id for sample in training_sequences],
            )
            normalized_train = TrainingOnlyCoordinateNormalizer.transform(training_sequences, stats)
            train_batches = tuple(iter_padded_batches(
                normalized_train, config.batch_size, partition="train", shuffle=True, seed=final_seed
            ))
            final_model = _make_model(
                selected, len(labels), device, input_dim=input_dim
            )
            _fit_epochs(final_model, train_batches, labels, selected, config, device)

            # Load outer-test arrays only after model selection/refit completes.
            outer_test_sequences = tuple(pipeline.loader.load_video(video_id) for video_id in sorted(outer_test_ids))
            assert_partition_isolation(
                [sample.video_id for sample in training_sequences],
                (),
                [sample.video_id for sample in outer_test_sequences],
                expected_development_ids=approval.video_ids - outer_test_ids,
            )
            normalized_test = TrainingOnlyCoordinateNormalizer.transform(outer_test_sequences, stats)
            test_batches = tuple(iter_padded_batches(normalized_test, config.batch_size, partition="test", shuffle=False))
            test_ids, y_true, y_pred = _predict_batches(final_model, test_batches, labels, device)
            if len(test_ids) != len(set(test_ids)) or any(video_id in out_of_fold for video_id in test_ids):
                raise RuntimeError("Outer test video appeared more than once in out-of-fold predictions")
            metrics = classification_metrics(y_true, y_pred, len(labels))
            out_of_fold.update({video_id: {"label": next(k for k, v in labels.items() if v == truth), "prediction": next(k for k, v in labels.items() if v == pred)} for video_id, truth, pred in zip(test_ids, y_true, y_pred)})
            checkpoint = experiment_dir / f"outer_fold_{outer_fold}_final.pt"
            save_checkpoint(checkpoint, final_model, labels, extra={
                "outer_fold": outer_fold,
                "selected_candidate": asdict(selected),
                "manifest_sha256": approval.manifest_sha256,
                "normalization": {
                    "method": stats.method,
                    "mean": stats.mean.tolist(),
                    "scale": stats.scale.tolist(),
                    "observed_count": stats.observed_count.tolist(),
                    "training_video_ids": list(stats.training_video_ids),
                    "feature_dimension": stats.feature_dimension,
                    "motion_mean": (
                        stats.motion_mean.tolist()
                        if stats.motion_mean is not None
                        else None
                    ),
                    "motion_scale": (
                        stats.motion_scale.tolist()
                        if stats.motion_scale is not None
                        else None
                    ),
                    "motion_observed_count": (
                        stats.motion_observed_count.tolist()
                        if stats.motion_observed_count is not None
                        else None
                    ),
                },
            })
            metadata["outer_folds"][str(outer_fold)]["outer_evaluation"] = metrics

    if evaluate_outer_folds:
        if set(out_of_fold) != set(approval.video_ids) or len(out_of_fold) != EXPECTED_VIDEO_COUNT:
            raise RuntimeError("Out-of-fold predictions do not cover every retained video exactly once")
        pred_path = experiment_dir / "out_of_fold_predictions.csv"
        with pred_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("video_id", "label", "prediction"))
            writer.writeheader()
            for video_id in sorted(out_of_fold):
                writer.writerow({"video_id": video_id, **out_of_fold[video_id]})
        label_map = {label: index for index, label in enumerate(sorted(set(approval.labels_by_video.values())))}
        truth = [label_map[out_of_fold[video_id]["label"]] for video_id in sorted(out_of_fold)]
        predicted = [label_map[out_of_fold[video_id]["prediction"]] for video_id in sorted(out_of_fold)]
        metadata["overall_out_of_fold_metrics"] = classification_metrics(truth, predicted, len(label_map))

    (experiment_dir / "experiment_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def _verify_training_approval(
    *,
    manifest_path: Path,
    approval_path: Path,
    audit_path: Path,
    inventory_path: Path,
    held_path: Path,
) -> ApprovalSummary:
    """Forward the runner's complete approval-file set to the verifier."""
    return verify_approval(
        manifest_path=manifest_path,
        approval_path=approval_path,
        audit_path=audit_path,
        inventory_path=inventory_path,
        held_path=held_path,
    )


def validate_cli_safeguards(args: argparse.Namespace) -> str:
    if args.evaluate_outer_folds and not args.confirm_training:
        raise RunnerConfigurationError("--evaluate-outer-folds also requires --confirm-training")
    if args.preflight_features:
        if args.dry_run or args.confirm_training or args.evaluate_outer_folds:
            raise RunnerConfigurationError("--preflight-features is a separate read-only mode and cannot be combined with other modes")
        return "preflight"
    if args.confirm_training:
        return "train_and_evaluate" if args.evaluate_outer_folds else "train_inner_selection"
    return "inspect"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("runner_config.json"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--approval", type=Path, default=DEFAULT_APPROVAL)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--held-records", type=Path, default=DEFAULT_HELD)
    parser.add_argument("--experiment-root", type=Path, default=DEFAULT_EXPERIMENT_ROOT)
    parser.add_argument(
        "--feature-version",
        choices=("baseline", "motion"),
        default=None,
        help="Select baseline (185-D) or motion (356-D) features; defaults to runner config.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Verify approval and split metadata; do not read features or create outputs")
    parser.add_argument("--preflight-features", action="store_true", help="Read-only integrity check of all approved NPZ features; not model evaluation")
    parser.add_argument("--confirm-training", action="store_true", help="Explicitly authorize model training")
    parser.add_argument("--evaluate-outer-folds", action="store_true", help="Separately authorize outer-fold prediction/evaluation")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        mode = validate_cli_safeguards(args)
        approval = verify_approval(args.manifest, args.approval, args.audit, args.inventory, args.held_records)
        if mode == "preflight":
            selected_feature_version = args.feature_version
            if selected_feature_version is None:
                selected_feature_version = RunnerConfig.from_json(args.config).feature_version
            result = run_feature_preflight(
                args.manifest,
                args.approval,
                args.audit,
                args.inventory,
                args.held_records,
                feature_version=selected_feature_version,
            )
            print(json.dumps(result, indent=2))
            return 0 if result["result"] == "PASS" else 1
        if mode == "inspect" or args.dry_run:
            print(json.dumps({
                "mode": "inspection_only",
                "approval_status": "HUMAN_APPROVED",
                "manifest_sha256": approval.manifest_sha256,
                "videos": approval.video_count,
                "classes": approval.class_count,
                "fold_sizes": approval.fold_sizes,
                "training_started": False,
                "evaluation_started": False,
            }, indent=2))
            return 0
        config = RunnerConfig.from_json(args.config)
        if args.feature_version is not None:
            config = replace(config, feature_version=args.feature_version)
        experiment_dir = create_experiment_directory(args.experiment_root)
        run_training(
            config,
            experiment_dir,
            manifest_path=args.manifest,
            approval_path=args.approval,
            audit_path=args.audit,
            inventory_path=args.inventory,
            held_path=args.held_records,
            evaluate_outer_folds=args.evaluate_outer_folds,
            _authorization=_CLI_TRAIN_AUTHORIZATION,
        )
        print(f"Experiment artifacts written to {experiment_dir}")
        return 0
    except (RunnerConfigurationError, OSError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

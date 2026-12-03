"""Leakage-aware nested-CV planning and training-only feature scaling.

This module prepares partitions and batches only. It does not fit or train a
predictive model, and it never changes the proposed outer manifest.
"""
from __future__ import annotations

import csv
import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .sequence_batching import (
    BASELINE_FEATURE_DIMENSION,
    MOTION_COORDINATE_DIMENSION,
    MOTION_FEATURE_DIMENSION,
    PaddedSequenceBatch,
    collate_sequences,
    iter_padded_batches,
)
from .sequence_loader import VideoSequence, VideoSequenceLoader


REPO = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO / "outputs/dataset_audit/final_split_design/proposed_nested_5fold_manifest.csv"
DEFAULT_INVENTORY = REPO / "outputs/processed/isl_cslrt/modeling_inventory_v1/modeling_inventory.csv"
DEFAULT_HELD = REPO / "outputs/processed/isl_cslrt/modeling_inventory_v1/held_records.csv"
EXPECTED_SEED = 20261203
COORDINATE_WIDTH = 168
COORDINATE_BLOCKS = ((0, 42, 182), (42, 105, 183), (105, 168, 184))


class NestedCVError(ValueError):
    """Raised when nested partitions or preprocessing inputs are unsafe."""


@dataclass(frozen=True)
class InnerFoldPartition:
    inner_fold: int
    training_sequences: tuple[VideoSequence, ...]
    validation_sequences: tuple[VideoSequence, ...]


@dataclass(frozen=True)
class OuterFoldPlan:
    outer_fold: int
    development_sequences: tuple[VideoSequence, ...]
    outer_test_sequences: tuple[VideoSequence, ...]
    inner_folds: tuple[InnerFoldPartition, ...]
    seed: int
    inner_assignment_source: str


@dataclass(frozen=True)
class CoordinateNormalizationStats:
    """Per-coordinate population mean/std learned from observed training frames."""

    mean: np.ndarray  # (168,) float64; order matches feature coordinates 0:168.
    scale: np.ndarray  # (168,) float64; zero/undefined variance uses 1.
    observed_count: np.ndarray  # (168,) int64.
    training_video_ids: tuple[str, ...]
    method: str = "image_relative_per_channel_mean_std"
    feature_dimension: int = BASELINE_FEATURE_DIMENSION
    motion_mean: np.ndarray | None = None  # (168,) float64 for motion mode.
    motion_scale: np.ndarray | None = None
    motion_observed_count: np.ndarray | None = None


class TrainingOnlyCoordinateNormalizer:
    """Fit image-relative coordinate stats only from supplied training batches.

    Pose/hand availability masks at channels 182/183/184 select observed
    modality coordinates. The 14 visibility and 3 modality-mask channels are
    never normalized. ``valid_mask`` excludes right-padding.
    """

    @staticmethod
    def fit(
        training_batches: Iterable[PaddedSequenceBatch],
        *,
        expected_training_video_ids: Sequence[str],
    ) -> CoordinateNormalizationStats:
        expected = tuple(sorted(expected_training_video_ids))
        if not expected or len(expected) != len(set(expected)):
            raise NestedCVError("Expected training video IDs must be non-empty and unique")
        expected_set = set(expected)
        seen: set[str] = set()
        sums = np.zeros(COORDINATE_WIDTH, dtype=np.float64)
        sumsquares = np.zeros(COORDINATE_WIDTH, dtype=np.float64)
        counts = np.zeros(COORDINATE_WIDTH, dtype=np.int64)
        batch_count = 0
        feature_dimension: int | None = None
        motion_sums = np.zeros(MOTION_COORDINATE_DIMENSION, dtype=np.float64)
        motion_sumsquares = np.zeros(MOTION_COORDINATE_DIMENSION, dtype=np.float64)
        motion_counts = np.zeros(MOTION_COORDINATE_DIMENSION, dtype=np.int64)

        for batch in training_batches:
            batch_count += 1
            if not isinstance(batch, PaddedSequenceBatch):
                raise NestedCVError("Normalizer accepts PaddedSequenceBatch objects only")
            if batch.partition != "train":
                raise NestedCVError(
                    f"Normalization statistics require training batches; got {batch.partition!r}"
                )
            features = batch.features
            valid = batch.valid_mask
            if features.ndim != 3 or features.shape[2] not in (
                BASELINE_FEATURE_DIMENSION,
                MOTION_FEATURE_DIMENSION,
            ):
                raise NestedCVError(
                    f"Expected batch features with 185 or 356 channels, got {features.shape}"
                )
            current_dimension = int(features.shape[2])
            if feature_dimension is None:
                feature_dimension = current_dimension
            elif current_dimension != feature_dimension:
                raise NestedCVError("Feature dimensions differ between normalization batches")
            if valid.shape != features.shape[:2] or valid.dtype != np.bool_:
                raise NestedCVError("valid_mask must be boolean with shape (B,T)")
            if len(batch.video_ids) != features.shape[0] or len(batch.lengths) != features.shape[0]:
                raise NestedCVError("Batch IDs/lengths do not match batch size")

            for row, raw_id in enumerate(batch.video_ids.tolist()):
                video_id = str(raw_id)
                if video_id not in expected_set:
                    raise NestedCVError(f"Non-training video supplied to normalizer: {video_id}")
                if video_id in seen:
                    raise NestedCVError(f"Training video appears more than once in fit batches: {video_id}")
                seen.add(video_id)
                length = int(batch.lengths[row])
                expected_valid = np.arange(features.shape[1]) < length
                if length < 1 or not np.array_equal(valid[row], expected_valid):
                    raise NestedCVError(f"Invalid length/valid_mask for training video {video_id}")

            if not np.isfinite(features[valid]).all():
                raise NestedCVError("Non-finite values in a real training frame")
            real_masks = features[:, :, 182:185][valid]
            if real_masks.size and not np.isin(real_masks, (0.0, 1.0)).all():
                raise NestedCVError("Modality presence channels must be binary on valid frames")
            if current_dimension == MOTION_FEATURE_DIMENSION:
                motion_mask = batch.motion_valid_mask
                if (
                    not isinstance(motion_mask, np.ndarray)
                    or motion_mask.shape != (
                        features.shape[0],
                        features.shape[1],
                        MOTION_COORDINATE_DIMENSION,
                    )
                    or motion_mask.dtype != np.bool_
                ):
                    raise NestedCVError("Motion batches require a boolean (B,T,168) motion_valid_mask")
                if motion_mask[~valid].any():
                    raise NestedCVError("Motion validity mask must be false on padded timesteps")
                if not np.isin(features[:, :, 353:356][valid], (0.0, 1.0)).all():
                    raise NestedCVError("Motion validity flags must be binary on valid frames")
                expected_flags = np.stack(
                    (
                        motion_mask[:, :, :42].any(axis=2),
                        motion_mask[:, :, 42:105].any(axis=2),
                        motion_mask[:, :, 105:168].any(axis=2),
                    ),
                    axis=2,
                )
                if not np.array_equal(
                    features[:, :, 353:356][valid],
                    expected_flags[valid].astype(features.dtype, copy=False),
                ):
                    raise NestedCVError("Motion flags disagree with the coordinate validity mask")
                if np.any(features[:, :, 185:353][valid[:, :, None] & ~motion_mask] != 0.0):
                    raise NestedCVError("Invalid motion coordinates must remain zero-filled")
            elif batch.motion_valid_mask is not None:
                raise NestedCVError("Baseline batches cannot carry a motion_valid_mask")

            for start, stop, mask_channel in COORDINATE_BLOCKS:
                modality_available = features[:, :, mask_channel] == 1.0
                observed_frames = valid & modality_available
                values = features[:, :, start:stop][observed_frames].astype(np.float64, copy=False)
                if values.size:
                    sums[start:stop] += values.sum(axis=0)
                    sumsquares[start:stop] += np.square(values).sum(axis=0)
                    counts[start:stop] += values.shape[0]
            if current_dimension == MOTION_FEATURE_DIMENSION:
                assert batch.motion_valid_mask is not None
                observed_motion = batch.motion_valid_mask & valid[:, :, None]
                motion_values = features[:, :, 185:353].astype(np.float64, copy=False)
                motion_sums += np.where(observed_motion, motion_values, 0.0).sum(axis=(0, 1))
                motion_sumsquares += np.where(
                    observed_motion, np.square(motion_values), 0.0
                ).sum(axis=(0, 1))
                motion_counts += observed_motion.sum(axis=(0, 1))

        if batch_count == 0:
            raise NestedCVError("No training batches supplied for normalization")
        if seen != expected_set:
            missing = sorted(expected_set - seen)
            raise NestedCVError(f"Normalizer did not receive all expected training videos: {missing[:8]}")

        mean = np.zeros(COORDINATE_WIDTH, dtype=np.float64)
        scale = np.ones(COORDINATE_WIDTH, dtype=np.float64)
        observed = counts > 0
        mean[observed] = sums[observed] / counts[observed]
        variance = np.zeros(COORDINATE_WIDTH, dtype=np.float64)
        variance[observed] = np.maximum(
            sumsquares[observed] / counts[observed] - np.square(mean[observed]), 0.0
        )
        std = np.sqrt(variance)
        nonzero = observed & (std > 0.0)
        scale[nonzero] = std[nonzero]

        for array in (mean, scale, counts):
            array.setflags(write=False)
        motion_mean = motion_scale = motion_observed_count = None
        if feature_dimension == MOTION_FEATURE_DIMENSION:
            motion_mean = np.zeros(MOTION_COORDINATE_DIMENSION, dtype=np.float64)
            motion_scale = np.ones(MOTION_COORDINATE_DIMENSION, dtype=np.float64)
            motion_observed = motion_counts > 0
            motion_mean[motion_observed] = (
                motion_sums[motion_observed] / motion_counts[motion_observed]
            )
            motion_variance = np.zeros(MOTION_COORDINATE_DIMENSION, dtype=np.float64)
            motion_variance[motion_observed] = np.maximum(
                motion_sumsquares[motion_observed] / motion_counts[motion_observed]
                - np.square(motion_mean[motion_observed]),
                0.0,
            )
            motion_std = np.sqrt(motion_variance)
            motion_nonzero = motion_observed & (motion_std > 0.0)
            motion_scale[motion_nonzero] = motion_std[motion_nonzero]
            motion_observed_count = motion_counts
            for array in (motion_mean, motion_scale, motion_observed_count):
                array.setflags(write=False)
        return CoordinateNormalizationStats(
            mean=mean,
            scale=scale,
            observed_count=counts,
            training_video_ids=expected,
            method=(
                "image_relative_and_valid_motion_per_channel_mean_std"
                if feature_dimension == MOTION_FEATURE_DIMENSION
                else "image_relative_per_channel_mean_std"
            ),
            feature_dimension=feature_dimension or BASELINE_FEATURE_DIMENSION,
            motion_mean=motion_mean,
            motion_scale=motion_scale,
            motion_observed_count=motion_observed_count,
        )

    @staticmethod
    def transform(
        sequences: Iterable[VideoSequence], stats: CoordinateNormalizationStats
    ) -> tuple[VideoSequence, ...]:
        """Return copies with observed coordinate channels standardized.

        Missing modality coordinate blocks are left at their original neutral
        fill; visibility and presence channels are copied unchanged.
        """
        transformed: list[VideoSequence] = []
        seen: set[str] = set()
        for sample in sequences:
            if not isinstance(sample, VideoSequence):
                raise NestedCVError("Normalizer transform accepts VideoSequence objects only")
            if sample.video_id in seen:
                raise NestedCVError(f"Duplicate video during transform: {sample.video_id}")
            seen.add(sample.video_id)
            if (
                sample.features.ndim != 2
                or sample.features.shape[1] != stats.feature_dimension
            ):
                raise NestedCVError(f"Invalid feature shape for {sample.video_id}: {sample.features.shape}")
            if not np.isfinite(sample.features).all():
                raise NestedCVError(f"Non-finite features for {sample.video_id}")
            if not np.isin(sample.features[:, 182:185], (0.0, 1.0)).all():
                raise NestedCVError(f"Modality presence channels must be binary for {sample.video_id}")
            if stats.feature_dimension == MOTION_FEATURE_DIMENSION:
                if (
                    sample.motion_valid_mask is None
                    or sample.motion_valid_mask.shape
                    != (sample.features.shape[0], MOTION_COORDINATE_DIMENSION)
                    or sample.motion_valid_mask.dtype != np.bool_
                ):
                    raise NestedCVError(
                        f"Motion sample {sample.video_id} lacks a boolean (T,168) validity mask"
                    )
                motion_mask = sample.motion_valid_mask
                if stats.motion_mean is None or stats.motion_scale is None:
                    raise NestedCVError("Motion normalization statistics are missing")
                if not np.isin(sample.features[:, 353:356], (0.0, 1.0)).all():
                    raise NestedCVError(
                        f"Motion validity flags must be binary for {sample.video_id}"
                    )
                expected_flags = np.stack(
                    (
                        motion_mask[:, :42].any(axis=1),
                        motion_mask[:, 42:105].any(axis=1),
                        motion_mask[:, 105:168].any(axis=1),
                    ),
                    axis=1,
                )
                if not np.array_equal(
                    sample.features[:, 353:356],
                    expected_flags.astype(sample.features.dtype, copy=False),
                ):
                    raise NestedCVError(
                        f"Motion flags disagree with the coordinate validity mask for {sample.video_id}"
                    )
                if np.any(sample.features[:, 185:353][~motion_mask] != 0.0):
                    raise NestedCVError(
                        f"Invalid motion coordinates must remain zero-filled for {sample.video_id}"
                    )
            elif sample.motion_valid_mask is not None:
                raise NestedCVError("Baseline samples cannot carry a motion_valid_mask")

            result = sample.features.copy()
            for start, stop, mask_channel in COORDINATE_BLOCKS:
                observed_rows = sample.features[:, mask_channel] == 1.0
                if observed_rows.any():
                    values = sample.features[observed_rows, start:stop].astype(np.float64, copy=False)
                    normalized = (values - stats.mean[start:stop]) / stats.scale[start:stop]
                    result[observed_rows, start:stop] = normalized.astype(result.dtype, copy=False)
            if stats.feature_dimension == MOTION_FEATURE_DIMENSION:
                assert sample.motion_valid_mask is not None
                assert stats.motion_mean is not None and stats.motion_scale is not None
                motion_values = result[:, 185:353]
                for channel in range(MOTION_COORDINATE_DIMENSION):
                    observed_rows = sample.motion_valid_mask[:, channel]
                    if observed_rows.any():
                        normalized = (
                            sample.features[observed_rows, 185 + channel].astype(np.float64)
                            - stats.motion_mean[channel]
                        ) / stats.motion_scale[channel]
                        motion_values[observed_rows, channel] = normalized.astype(
                            result.dtype, copy=False
                        )
            result.setflags(write=False)
            transformed.append(
                VideoSequence(
                    sample.video_id,
                    sample.sentence_label_exact,
                    sample.outer_test_fold,
                    result,
                    sample.motion_valid_mask,
                )
            )
        return tuple(transformed)


@dataclass(frozen=True)
class PreparedInnerFold:
    outer_fold: int
    inner_fold: int
    normalization: CoordinateNormalizationStats
    training_batches: tuple[PaddedSequenceBatch, ...]
    validation_batches: tuple[PaddedSequenceBatch, ...]
    outer_test_sequences: tuple[VideoSequence, ...]  # raw and untouched during selection


class NestedCVInputPipeline:
    """Plan nested folds from existing manifest assignments and prepare batches."""

    def __init__(
        self,
        manifest_path: Path = DEFAULT_MANIFEST,
        inventory_path: Path = DEFAULT_INVENTORY,
        held_records_path: Path = DEFAULT_HELD,
        *,
        feature_version: str = "baseline",
        motion_feature_manifest_path: Path | None = None,
        approval_record_path: Path | None = None,
        seed: int = EXPECTED_SEED,
        inner_fold_count: int = 3,
    ):
        if seed != EXPECTED_SEED:
            raise NestedCVError(f"This proposed manifest is pinned to random seed {EXPECTED_SEED}")
        if inner_fold_count != 3:
            raise NestedCVError("The proposed evaluation design requires exactly three inner folds")
        if motion_feature_manifest_path is not None:
            self.loader = VideoSequenceLoader(
                manifest_path,
                inventory_path,
                feature_version=feature_version,
                motion_feature_manifest_path=motion_feature_manifest_path,
                held_records_path=held_records_path,
                approval_record_path=approval_record_path,
            )
        else:
            self.loader = VideoSequenceLoader(
                manifest_path,
                inventory_path,
                feature_version=feature_version,
                held_records_path=held_records_path,
                approval_record_path=approval_record_path,
            )
        self.seed = seed
        self.inner_fold_count = inner_fold_count
        self._manifest_rows = self._read_csv(self.loader.manifest_path)
        self._held_ids = {row["video_id"] for row in self._read_csv(Path(held_records_path).resolve())}
        if self._held_ids & set(self.loader.video_ids):
            raise NestedCVError("Held records are present in the modeling manifest")
        columns = set(self._manifest_rows[0])
        self._inner_field = next(
            (name for name in ("inner_fold", "inner_validation_fold") if name in columns), None
        )
        try:
            self._outer_test_ids_by_fold = {
                fold: {row["video_id"] for row in self._manifest_rows if int(row["outer_test_fold"]) == fold}
                for fold in range(1, 6)
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise NestedCVError("Manifest has missing or invalid outer fold assignments") from exc
        if any(not ids for ids in self._outer_test_ids_by_fold.values()):
            raise NestedCVError("Manifest must assign videos to all five outer test folds")

    @staticmethod
    def _read_csv(path: Path) -> list[dict[str, str]]:
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                return list(csv.DictReader(stream))
        except OSError as exc:
            raise NestedCVError(f"Cannot read required CSV {path}: {exc}") from exc

    def plan_outer_fold(self, outer_fold: int) -> OuterFoldPlan:
        if outer_fold not in range(1, 6):
            raise NestedCVError("outer_fold must be in 1..5")
        development, outer_test = self.loader.load_outer_fold(outer_fold)
        development = tuple(development)
        outer_test = tuple(outer_test)
        dev_ids = {sample.video_id for sample in development}
        test_ids = {sample.video_id for sample in outer_test}
        if dev_ids & test_ids:
            raise NestedCVError(f"Outer train/test video overlap in fold {outer_fold}")
        if dev_ids | test_ids != set(self.loader.video_ids):
            raise NestedCVError(f"Outer fold {outer_fold} does not cover the retained inventory")
        if (dev_ids | test_ids) & self._held_ids:
            raise NestedCVError("A held record entered an outer partition")

        if self._inner_field:
            assignments = self._read_manifest_inner_assignments(outer_fold, dev_ids)
            source = f"manifest:{self._inner_field}"
        else:
            assignments = self._make_inner_assignments(development, outer_fold)
            source = "deterministic_class_stratification"

        inner_folds: list[InnerFoldPartition] = []
        validation_ids_all: list[str] = []
        labels = {sample.sentence_label_exact for sample in development}
        for inner_fold in range(1, self.inner_fold_count + 1):
            validation = tuple(sample for sample in development if assignments[sample.video_id] == inner_fold)
            validation_ids = {sample.video_id for sample in validation}
            training = tuple(sample for sample in development if sample.video_id not in validation_ids)
            training_ids = {sample.video_id for sample in training}
            if not validation or not training:
                raise NestedCVError(f"Empty inner train/validation partition at outer {outer_fold}, inner {inner_fold}")
            if training_ids & validation_ids:
                raise NestedCVError(f"Inner train/validation overlap at outer {outer_fold}, inner {inner_fold}")
            if test_ids & (training_ids | validation_ids):
                raise NestedCVError(f"Outer test video leaked into inner fold {outer_fold}/{inner_fold}")
            if training_ids | validation_ids != dev_ids:
                raise NestedCVError(f"Inner fold {outer_fold}/{inner_fold} does not cover development videos")
            if {sample.sentence_label_exact for sample in validation} != labels:
                raise NestedCVError(f"Inner validation fold {outer_fold}/{inner_fold} lacks one or more classes")
            if {sample.sentence_label_exact for sample in training} != labels:
                raise NestedCVError(f"Inner training fold {outer_fold}/{inner_fold} lacks one or more classes")
            inner_folds.append(InnerFoldPartition(inner_fold, training, validation))
            validation_ids_all.extend(sample.video_id for sample in validation)

        if len(validation_ids_all) != len(dev_ids) or set(validation_ids_all) != dev_ids:
            raise NestedCVError(f"Development videos are not assigned to exactly one inner validation fold")
        return OuterFoldPlan(
            outer_fold=outer_fold,
            development_sequences=development,
            outer_test_sequences=outer_test,
            inner_folds=tuple(inner_folds),
            seed=self.seed,
            inner_assignment_source=source,
        )

    def plan_all_outer_folds(self) -> tuple[OuterFoldPlan, ...]:
        return tuple(self.plan_outer_fold(fold) for fold in range(1, 6))

    def _read_manifest_inner_assignments(self, outer_fold: int, development_ids: set[str]) -> dict[str, int]:
        assert self._inner_field is not None
        rows = {row["video_id"]: row for row in self._manifest_rows}
        assignments: dict[str, int] = {}
        for video_id in development_ids:
            try:
                value = int(rows[video_id][self._inner_field])
            except (KeyError, TypeError, ValueError) as exc:
                raise NestedCVError(f"Invalid manifest inner fold for {video_id}") from exc
            if value not in (1, 2, 3):
                raise NestedCVError(f"Inner fold for {video_id} must be 1, 2, or 3")
            assignments[video_id] = value
        rows_by_label: dict[str, Counter[int]] = defaultdict(Counter)
        for video_id, inner_fold in assignments.items():
            rows_by_label[rows[video_id]["sentence_label_exact"]][inner_fold] += 1
        for label, counts in rows_by_label.items():
            per_fold = [counts[fold] for fold in (1, 2, 3)]
            if not all(per_fold) or max(per_fold) - min(per_fold) > 1:
                raise NestedCVError(f"Manifest inner assignments are not stratified for class {label!r}")
        return assignments

    def _make_inner_assignments(
        self, development: Sequence[VideoSequence], outer_fold: int
    ) -> dict[str, int]:
        by_label: dict[str, list[str]] = defaultdict(list)
        for sample in development:
            by_label[sample.sentence_label_exact].append(sample.video_id)
        assignments: dict[str, int] = {}
        for label in sorted(by_label, key=lambda value: (value.casefold(), value)):
            video_ids = by_label[label]
            if len(video_ids) < self.inner_fold_count:
                raise NestedCVError(
                    f"Class {label!r} has {len(video_ids)} outer-development videos; "
                    "three inner validation folds require at least 3"
                )
            ranked = sorted(
                video_ids,
                key=lambda video_id: hashlib.sha256(
                    f"{self.seed}\0outer={outer_fold}\0{label}\0{video_id}".encode("utf-8")
                ).hexdigest(),
            )
            offset = int(
                hashlib.sha256(f"{self.seed}\0outer={outer_fold}\0{label}".encode("utf-8")).hexdigest()[:8],
                16,
            ) % self.inner_fold_count
            for index, video_id in enumerate(ranked):
                assignments[video_id] = (offset + index) % self.inner_fold_count + 1
        return assignments

    def prepare_inner_fold(
        self,
        outer_plan: OuterFoldPlan,
        inner_fold: int,
        *,
        batch_size: int = 32,
        shuffle_training: bool = False,
        shuffle_seed: int | None = None,
        statistics_batch_size: int = 64,
    ) -> PreparedInnerFold:
        if inner_fold not in range(1, self.inner_fold_count + 1):
            raise NestedCVError("inner_fold must be in 1..3")
        for name, value in (("batch_size", batch_size), ("statistics_batch_size", statistics_batch_size)):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
                raise NestedCVError(f"{name} must be a positive integer")
        if shuffle_training and (isinstance(shuffle_seed, bool) or not isinstance(shuffle_seed, (int, np.integer))):
            raise NestedCVError("Training shuffle requires an explicit integer seed")
        if outer_plan.outer_fold not in range(1, 6):
            raise NestedCVError("Outer plan has an invalid fold number")
        split = next((item for item in outer_plan.inner_folds if item.inner_fold == inner_fold), None)
        if split is None:
            raise NestedCVError(f"Outer plan has no inner fold {inner_fold}")
        train_ids = {sample.video_id for sample in split.training_sequences}
        val_ids = {sample.video_id for sample in split.validation_sequences}
        test_ids = {sample.video_id for sample in outer_plan.outer_test_sequences}
        dev_ids = {sample.video_id for sample in outer_plan.development_sequences}
        expected_test_ids = self._outer_test_ids_by_fold[outer_plan.outer_fold]
        if test_ids != expected_test_ids:
            raise NestedCVError("Outer plan test IDs do not match the proposed manifest")
        if dev_ids != set(self.loader.video_ids) - expected_test_ids:
            raise NestedCVError("Outer development IDs do not match manifest complement")
        if len(train_ids) != len(split.training_sequences) or len(val_ids) != len(split.validation_sequences):
            raise NestedCVError("Duplicate video IDs in inner partition")
        if train_ids & val_ids or test_ids & (train_ids | val_ids) or train_ids | val_ids != dev_ids:
            raise NestedCVError("Unsafe overlap detected before inner preprocessing")

        statistics_batches = [
            collate_sequences(
                split.training_sequences[start : start + statistics_batch_size],
                partition="train",
            )
            for start in range(0, len(split.training_sequences), statistics_batch_size)
        ]
        stats = TrainingOnlyCoordinateNormalizer.fit(
            statistics_batches,
            expected_training_video_ids=tuple(train_ids),
        )
        normalized_train = TrainingOnlyCoordinateNormalizer.transform(split.training_sequences, stats)
        normalized_validation = TrainingOnlyCoordinateNormalizer.transform(split.validation_sequences, stats)

        train_batches = tuple(
            iter_padded_batches(
                normalized_train,
                batch_size,
                partition="train",
                shuffle=shuffle_training,
                seed=shuffle_seed,
            )
        )
        validation_batches = tuple(
            iter_padded_batches(
                normalized_validation,
                batch_size,
                partition="validation",
                shuffle=False,
            )
        )

        # Test sequences are intentionally returned raw and are not fit,
        # transformed, batched, or inspected during inner model selection.
        return PreparedInnerFold(
            outer_fold=outer_plan.outer_fold,
            inner_fold=inner_fold,
            normalization=stats,
            training_batches=train_batches,
            validation_batches=validation_batches,
            outer_test_sequences=outer_plan.outer_test_sequences,
        )

"""Minimal video-level loader for the proposed ISL-CSLRT fold manifest.

This module loads complete variable-length sequences only. It does not split
frames, pad batches, normalize features, augment data, or train models.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_FEATURES_ROOT = REPO_ROOT / "outputs/processed/isl_cslrt/features_v1"
MOTION_FEATURE_MANIFEST = (
    REPO_ROOT / "outputs/processed/isl_cslrt/features_motion_v1/feature_manifest.json"
)
DEFAULT_APPROVAL_RECORD = (
    REPO_ROOT / "outputs/dataset_audit/final_split_design/split_approval_record.md"
)
BASE_FEATURE_DIMENSION = 185
MOTION_FEATURE_DIMENSION = 356
MOTION_COORDINATE_DIMENSION = 168
POSE_VISIBILITY_THRESHOLD = 0.5


class SequenceLoadError(ValueError):
    """Raised when manifest metadata or a referenced sequence is invalid."""


@dataclass(frozen=True)
class VideoSequence:
    video_id: str
    sentence_label_exact: str
    outer_test_fold: int
    features: np.ndarray
    motion_valid_mask: np.ndarray | None = None

    @property
    def frame_count(self) -> int:
        return int(self.features.shape[0])

    @property
    def feature_dimension(self) -> int:
        return int(self.features.shape[1])


def _read_csv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    except OSError as exc:
        raise SequenceLoadError(f"Cannot read CSV {path}: {exc}") from exc


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise SequenceLoadError(f"Cannot hash source file {path}: {exc}") from exc
    return digest.hexdigest()


class VideoSequenceLoader:
    """Load whole sequences while retaining folds from the approved CSV manifest."""

    def __init__(
        self,
        manifest_path: Path,
        inventory_path: Path,
        *,
        feature_version: str = "baseline",
        motion_feature_manifest_path: Path = MOTION_FEATURE_MANIFEST,
        held_records_path: Path | None = None,
        baseline_feature_manifest_path: Path | None = None,
        approval_record_path: Path | None = None,
    ):
        if feature_version not in ("baseline", "motion"):
            raise SequenceLoadError("feature_version must be 'baseline' or 'motion'")
        self.feature_version = feature_version
        self.feature_dimension = (
            BASE_FEATURE_DIMENSION
            if feature_version == "baseline"
            else MOTION_FEATURE_DIMENSION
        )
        self.manifest_path = Path(manifest_path).resolve()
        self.inventory_path = Path(inventory_path).resolve()
        self.approval_record_path = (
            Path(approval_record_path).resolve()
            if approval_record_path is not None
            else DEFAULT_APPROVAL_RECORD
        )
        manifest_rows = _read_csv(self.manifest_path)
        inventory_rows = _read_csv(self.inventory_path)
        if not manifest_rows:
            raise SequenceLoadError(f"Manifest is empty: {self.manifest_path}")
        if not inventory_rows:
            raise SequenceLoadError(f"Modeling inventory is empty: {self.inventory_path}")

        self._manifest = self._index_rows(manifest_rows, "manifest")
        self._inventory = self._index_rows(inventory_rows, "modeling inventory")
        if set(self._manifest) != set(self._inventory):
            missing_manifest = sorted(set(self._inventory) - set(self._manifest))
            extra_manifest = sorted(set(self._manifest) - set(self._inventory))
            raise SequenceLoadError(
                f"Manifest/inventory video mismatch; missing={missing_manifest[:5]}, "
                f"extra={extra_manifest[:5]}"
            )
        if any(row.get("manifest_status") != "PROPOSED_NOT_APPROVED" for row in manifest_rows):
            raise SequenceLoadError("Manifest status must remain PROPOSED_NOT_APPROVED")

        for video_id, row in self._manifest.items():
            inventory = self._inventory[video_id]
            for key in ("sentence_label_exact", "frame_count", "duplicate_group_id"):
                if row.get(key, "") != inventory.get(key, ""):
                    raise SequenceLoadError(
                        f"Manifest/inventory mismatch for {video_id} field {key}: "
                        f"{row.get(key)!r} != {inventory.get(key)!r}"
                    )
            manifest_feature = self.resolve_feature_path(row["feature_sequence_path"])
            inventory_feature = (self.inventory_path.parent / inventory["feature_sequence_path"]).resolve()
            if manifest_feature != inventory_feature:
                raise SequenceLoadError(
                    f"Feature path mismatch for {video_id}: {manifest_feature} != {inventory_feature}"
                )
            try:
                fold = int(row["outer_test_fold"])
                expected_count = int(row["frame_count"])
                seed = int(row["random_seed"])
            except (KeyError, TypeError, ValueError) as exc:
                raise SequenceLoadError(f"Invalid fold/count/seed metadata for {video_id}") from exc
            if fold not in range(1, 6) or expected_count < 1 or seed != 20261203:
                raise SequenceLoadError(f"Invalid fold/count/seed metadata for {video_id}")

        self._motion_entries: dict[str, dict[str, Any]] = {}
        self._motion_metadata: dict[str, list[dict[str, Any]]] = {}
        self._baseline_entries: dict[str, dict[str, Any]] = {}
        if feature_version == "motion":
            self.motion_feature_manifest_path = Path(motion_feature_manifest_path).resolve()
            self._initialize_motion(
                held_records_path=held_records_path,
                baseline_feature_manifest_path=baseline_feature_manifest_path,
                approval_record_path=self.approval_record_path,
            )
        else:
            self.motion_feature_manifest_path = None

    def _initialize_motion(
        self,
        *,
        held_records_path: Path | None,
        baseline_feature_manifest_path: Path | None,
        approval_record_path: Path,
    ) -> None:
        assert self.motion_feature_manifest_path is not None
        try:
            motion_manifest = json.loads(
                self.motion_feature_manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise SequenceLoadError(
                f"Cannot read motion feature manifest {self.motion_feature_manifest_path}: {exc}"
            ) from exc
        config = motion_manifest.get("config")
        if not isinstance(config, dict) or config.get("feature_dimension") != MOTION_FEATURE_DIMENSION:
            raise SequenceLoadError("Motion feature manifest must declare feature_dimension 356")
        if (
            config.get("base_feature_dimension") != BASE_FEATURE_DIMENSION
            or config.get("pose_visibility_threshold") != POSE_VISIBILITY_THRESHOLD
        ):
            raise SequenceLoadError("Motion manifest baseline dimension or pose threshold is inconsistent")
        self._validate_motion_schema(config.get("channel_schema"))

        held_path = Path(held_records_path).resolve() if held_records_path else (
            self.inventory_path.parent / "held_records.csv"
        )
        held_rows = _read_csv(held_path)
        held_by_id = self._index_rows(held_rows, "held records")
        retained_ids = set(self._inventory)
        held_ids = set(held_by_id)
        if retained_ids & held_ids:
            raise SequenceLoadError("Held records overlap the approved retained inventory")
        if set(self._manifest) != retained_ids:
            raise SequenceLoadError("Approved split IDs do not exactly match retained inventory IDs")

        raw_entries = motion_manifest.get("videos")
        if not isinstance(raw_entries, list) or not raw_entries:
            raise SequenceLoadError("Motion feature manifest has no video entries")
        self._motion_entries = self._index_json_entries(raw_entries, "motion feature manifest")
        all_ids = retained_ids | held_ids
        if set(self._motion_entries) != all_ids:
            raise SequenceLoadError(
                "Motion manifest IDs must exactly match retained inventory and held records"
            )
        role_counts = {
            "RETAINED_APPROVED_SPLIT": 0,
            "HELD_EXCLUDED_FROM_MODELING": 0,
        }
        for video_id, entry in self._motion_entries.items():
            expected_role = (
                "RETAINED_APPROVED_SPLIT"
                if video_id in retained_ids
                else "HELD_EXCLUDED_FROM_MODELING"
            )
            if entry.get("modeling_status") != expected_role:
                raise SequenceLoadError(f"Incorrect modeling role for {video_id}")
            role_counts[expected_role] += 1
            source_row = self._inventory[video_id] if video_id in retained_ids else held_by_id[video_id]
            if str(entry.get("sentence_label_exact", "")) != source_row.get("sentence_label_exact", ""):
                raise SequenceLoadError(f"Motion manifest label mismatch for {video_id}")
            try:
                frame_count = int(entry["frame_count"])
                dimension = int(entry["feature_dimension"])
            except (KeyError, TypeError, ValueError) as exc:
                raise SequenceLoadError(f"Invalid motion dimensions for {video_id}") from exc
            if frame_count < 1 or dimension != MOTION_FEATURE_DIMENSION:
                raise SequenceLoadError(f"Invalid motion shape metadata for {video_id}")
            if video_id in retained_ids:
                approved = self._manifest[video_id]
                if (
                    str(frame_count) != approved.get("frame_count")
                    or str(entry["sentence_label_exact"]) != approved.get("sentence_label_exact")
                ):
                    raise SequenceLoadError(f"Motion/approved split metadata mismatch for {video_id}")
            else:
                try:
                    held_frame_count = int(source_row.get("frame_count", ""))
                except (TypeError, ValueError) as exc:
                    raise SequenceLoadError(f"Held record lacks a valid frame count: {video_id}") from exc
                if frame_count != held_frame_count:
                    raise SequenceLoadError(f"Motion/held frame count mismatch for {video_id}")
            for key in ("sequence_file", "feature_content_sha256", "baseline_npz_source_sha256"):
                if not isinstance(entry.get(key), str) or not entry[key]:
                    raise SequenceLoadError(f"Motion manifest lacks {key} for {video_id}")
            if not self._is_sha256(entry["feature_content_sha256"]):
                raise SequenceLoadError(f"Invalid motion content SHA-256 for {video_id}")
            if not self._is_sha256(entry["baseline_npz_source_sha256"]):
                raise SequenceLoadError(f"Invalid baseline source SHA-256 for {video_id}")
            motion_path = (self.motion_feature_manifest_path.parent / entry["sequence_file"]).resolve()
            if self.motion_feature_manifest_path.parent not in motion_path.parents or not motion_path.is_file():
                raise SequenceLoadError(f"Invalid or missing motion sequence for {video_id}: {motion_path}")
        if role_counts != {
            "RETAINED_APPROVED_SPLIT": len(retained_ids),
            "HELD_EXCLUDED_FROM_MODELING": len(held_ids),
        }:
            raise SequenceLoadError("Motion manifest role counts are inconsistent")
        expected_counts = config.get("expected_record_counts")
        if expected_counts != {
            "source": len(all_ids),
            "retained": len(retained_ids),
            "held": len(held_ids),
        }:
            raise SequenceLoadError("Motion manifest record counts are inconsistent")

        baseline_manifest_path = (
            Path(baseline_feature_manifest_path).resolve()
            if baseline_feature_manifest_path
            else BASE_FEATURES_ROOT / "feature_manifest.json"
        )
        sources = config.get("sources")
        if not isinstance(sources, dict):
            raise SequenceLoadError("Motion feature manifest lacks source provenance hashes")
        source_paths = {
            "approved_split_sha256": self.manifest_path,
            "split_approval_record_sha256": approval_record_path,
            "modeling_inventory_sha256": self.inventory_path,
            "held_records_sha256": held_path,
            "base_feature_manifest_sha256": baseline_manifest_path,
        }
        for hash_name, source_path in source_paths.items():
            expected_hash = sources.get(hash_name)
            if not self._is_sha256(expected_hash):
                raise SequenceLoadError(
                    f"Motion feature manifest lacks a valid {hash_name} source hash"
                )
            if not source_path.is_file():
                raise SequenceLoadError(
                    f"Motion source file for {hash_name} is missing: {source_path}"
                )
            actual_hash = _sha256_file(source_path)
            if actual_hash != expected_hash:
                raise SequenceLoadError(
                    f"Motion source hash mismatch for {hash_name}: "
                    f"{actual_hash} != {expected_hash}"
                )
        verified_split_hash = sources.get("approved_split_manifest_sha256_verified")
        if verified_split_hash is not None:
            if (
                not self._is_sha256(verified_split_hash)
                or _sha256_file(self.manifest_path) != verified_split_hash
            ):
                raise SequenceLoadError(
                    "Motion source hash mismatch for approved_split_manifest_sha256_verified"
                )

        self.baseline_feature_manifest_path = baseline_manifest_path
        try:
            baseline_manifest = json.loads(
                baseline_manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise SequenceLoadError(
                f"Cannot read baseline feature manifest {baseline_manifest_path}: {exc}"
            ) from exc
        if baseline_manifest.get("config", {}).get("feature_dimension") != BASE_FEATURE_DIMENSION:
            raise SequenceLoadError("Baseline feature manifest must declare feature_dimension 185")
        self._baseline_entries = self._index_json_entries(
            baseline_manifest.get("videos", []), "baseline feature manifest"
        )
        if set(self._baseline_entries) != all_ids:
            raise SequenceLoadError("Baseline and motion source video IDs differ")

        source_hashes = sources.get("baseline_npz_sha256_by_video") if isinstance(sources, dict) else None
        if not isinstance(source_hashes, dict) or set(source_hashes) != all_ids:
            raise SequenceLoadError("Motion manifest baseline source hashes do not cover all videos")

        for video_id in all_ids:
            entry = self._motion_entries[video_id]
            baseline_entry = self._baseline_entries[video_id]
            expected_hash = source_hashes[video_id]
            if not self._is_sha256(expected_hash) or entry["baseline_npz_source_sha256"] != expected_hash:
                raise SequenceLoadError(f"Baseline source hash metadata mismatch for {video_id}")
            baseline_path = (baseline_manifest_path.parent / baseline_entry["sequence_file"]).resolve()
            if not baseline_path.is_file() or _sha256_file(baseline_path) != expected_hash:
                raise SequenceLoadError(f"Baseline NPZ source hash mismatch for {video_id}")
            source_row = self._inventory[video_id] if video_id in retained_ids else held_by_id[video_id]
            source_sequence = source_row.get("feature_sequence_path")
            if source_sequence:
                inventory_path = (held_path.parent / source_sequence).resolve()
                if inventory_path != baseline_path:
                    raise SequenceLoadError(f"Baseline feature path mismatch for {video_id}")

        self._motion_metadata = self._read_motion_metadata(
            self.motion_feature_manifest_path.parent / "frame_metadata.jsonl",
            all_ids,
        )
        self._validate_motion_metadata(config)

    @staticmethod
    def _is_sha256(value: object) -> bool:
        if not isinstance(value, str) or len(value) != 64:
            return False
        try:
            int(value, 16)
        except ValueError:
            return False
        return True

    @staticmethod
    def _index_json_entries(
        rows: object, source: str
    ) -> dict[str, dict[str, Any]]:
        if not isinstance(rows, list) or not rows:
            raise SequenceLoadError(f"{source} has no entries")
        indexed: dict[str, dict[str, Any]] = {}
        for row in rows:
            if not isinstance(row, dict):
                raise SequenceLoadError(f"Invalid entry in {source}")
            video_id = row.get("video_id")
            if not isinstance(video_id, str) or not video_id or video_id in indexed:
                raise SequenceLoadError(f"Missing or duplicate video_id in {source}")
            indexed[video_id] = row
        return indexed

    @staticmethod
    def _validate_motion_schema(schema: object) -> None:
        expected_groups = (
            ("baseline_features", 0, 184, 185),
            ("pose_displacement", 185, 226, 42),
            ("anatomical_left_hand_displacement", 227, 289, 63),
            ("anatomical_right_hand_displacement", 290, 352, 63),
        )
        expected_flags = (
            ("pose_motion_valid", 353),
            ("left_hand_motion_valid", 354),
            ("right_hand_motion_valid", 355),
        )
        if not isinstance(schema, dict) or schema.get("feature_dimension") != MOTION_FEATURE_DIMENSION:
            raise SequenceLoadError("Invalid motion channel schema")
        groups = schema.get("groups")
        if not isinstance(groups, list) or len(groups) != len(expected_groups):
            raise SequenceLoadError("Motion channel groups are incomplete")
        for row, (name, start, end, count) in zip(groups, expected_groups):
            if (
                not isinstance(row, dict)
                or (row.get("name"), row.get("start_index"), row.get("end_index"), row.get("channel_count"))
                != (name, start, end, count)
                or not row.get("description")
            ):
                raise SequenceLoadError(f"Invalid motion channel group {name}")
        flags = schema.get("validity_flags")
        if not isinstance(flags, list) or len(flags) != len(expected_flags):
            raise SequenceLoadError("Motion validity flag schema is incomplete")
        for row, (name, index) in zip(flags, expected_flags):
            if (
                not isinstance(row, dict)
                or (row.get("name"), row.get("index")) != (name, index)
                or not row.get("meaning")
            ):
                raise SequenceLoadError(f"Invalid motion validity flag {name}")

    @staticmethod
    def _read_motion_metadata(
        path: Path, expected_video_ids: set[str]
    ) -> dict[str, list[dict[str, Any]]]:
        grouped: dict[str, list[dict[str, Any]]] = {video_id: [] for video_id in expected_video_ids}
        try:
            with path.open(encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise SequenceLoadError(
                            f"Invalid motion frame metadata at line {line_number}: {exc}"
                        ) from exc
                    video_id = row.get("video_id") if isinstance(row, dict) else None
                    if video_id not in grouped:
                        raise SequenceLoadError(
                            f"Unknown video ID in motion frame metadata at line {line_number}"
                        )
                    grouped[video_id].append(row)
        except OSError as exc:
            raise SequenceLoadError(f"Cannot read motion frame metadata {path}: {exc}") from exc
        return grouped

    def _validate_motion_metadata(self, config: dict[str, Any]) -> None:
        expected_interval = config.get("expected_interval_seconds")
        tolerance = config.get("interval_tolerance_seconds")
        if (
            not isinstance(expected_interval, (int, float))
            or not math.isfinite(expected_interval)
            or expected_interval <= 0
            or not isinstance(tolerance, (int, float))
            or not math.isfinite(tolerance)
            or tolerance < 0
        ):
            raise SequenceLoadError("Invalid cadence metadata in motion manifest")
        aggregate = {
            "first_frames_excluded_from_interval_counts": 0,
            "temporal_intervals": 0,
            "cadence_invalid_intervals": 0,
            "pose_motion_valid": 0,
            "pose_motion_invalid": 0,
            "left_hand_motion_valid": 0,
            "left_hand_motion_invalid": 0,
            "right_hand_motion_valid": 0,
            "right_hand_motion_invalid": 0,
        }
        for video_id, entry in self._motion_entries.items():
            rows = self._motion_metadata[video_id]
            rows.sort(key=lambda row: int(row.get("frame_sample_index", -1)))
            if len(rows) != int(entry["frame_count"]):
                raise SequenceLoadError(f"Motion frame metadata count mismatch for {video_id}")
            for index, row in enumerate(rows):
                if (
                    row.get("video_id") != video_id
                    or row.get("sentence_label_exact") != entry["sentence_label_exact"]
                    or row.get("modeling_status") != entry["modeling_status"]
                ):
                    raise SequenceLoadError(f"Motion frame metadata identity mismatch for {video_id}")
                try:
                    sample_index = int(row["frame_sample_index"])
                    source_index = int(row["original_decoded_frame_index"])
                    timestamp = float(row["video_relative_timestamp_seconds"])
                    interval_valid = int(row["motion_interval_valid"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise SequenceLoadError(f"Invalid motion frame metadata for {video_id}") from exc
                if source_index < 0 or not math.isfinite(timestamp) or interval_valid not in (0, 1):
                    raise SequenceLoadError(f"Invalid frame index/timestamp for {video_id}")
                if index == 0:
                    if row.get("motion_interval_status") != "first_frame_no_predecessor" or interval_valid:
                        raise SequenceLoadError(f"Invalid first-frame motion metadata for {video_id}")
                else:
                    previous = rows[index - 1]
                    previous_sample = int(previous["frame_sample_index"])
                    previous_source = int(previous["original_decoded_frame_index"])
                    previous_timestamp = float(previous["video_relative_timestamp_seconds"])
                    if sample_index <= previous_sample or source_index <= previous_source or timestamp <= previous_timestamp:
                        raise SequenceLoadError(f"Non-increasing frame metadata for {video_id}")
                    status = row.get("motion_interval_status")
                    if status not in ("valid", "sample_index_gap", "out_of_cadence"):
                        raise SequenceLoadError(f"Invalid motion interval status for {video_id}")
                    cadence_ok = (
                        sample_index == previous_sample + 1
                        and abs((timestamp - previous_timestamp) - expected_interval) <= tolerance
                    )
                    if interval_valid != int(status == "valid") or interval_valid != int(cadence_ok):
                        raise SequenceLoadError(f"Motion interval validity mismatch for {video_id}")
                for name in ("pose_motion_valid", "left_hand_motion_valid", "right_hand_motion_valid"):
                    try:
                        flag = int(row[name])
                    except (KeyError, TypeError, ValueError) as exc:
                        raise SequenceLoadError(f"Missing motion validity flag for {video_id}") from exc
                    if flag not in (0, 1) or (
                        (index == 0 or not interval_valid) and flag
                    ):
                        raise SequenceLoadError(f"Invalid motion validity flag for {video_id}")
            interval_count = max(0, len(rows) - 1)
            cadence_invalid = sum(
                row["motion_interval_status"] in ("sample_index_gap", "out_of_cadence")
                for row in rows
            )
            counts: dict[str, int] = {
                "temporal_intervals": interval_count,
                "cadence_invalid_intervals": cadence_invalid,
            }
            for prefix, flag_name in (
                ("pose", "pose_motion_valid"),
                ("left_hand", "left_hand_motion_valid"),
                ("right_hand", "right_hand_motion_valid"),
            ):
                valid_count = sum(int(row[flag_name]) for row in rows)
                counts[f"{prefix}_motion_valid"] = valid_count
                counts[f"{prefix}_motion_invalid"] = interval_count - valid_count
                aggregate[f"{prefix}_motion_valid"] += valid_count
                aggregate[f"{prefix}_motion_invalid"] += interval_count - valid_count
            if entry.get("motion_interval_counts") != counts:
                raise SequenceLoadError(f"Per-video interval counts mismatch for {video_id}")
            aggregate["first_frames_excluded_from_interval_counts"] += int(bool(rows))
            aggregate["temporal_intervals"] += interval_count
            aggregate["cadence_invalid_intervals"] += cadence_invalid
        if config.get("aggregate_motion_interval_counts") != aggregate:
            raise SequenceLoadError("Aggregate motion interval counts mismatch")

    @staticmethod
    def _index_rows(rows: Iterable[dict[str, str]], source: str) -> dict[str, dict[str, str]]:
        indexed: dict[str, dict[str, str]] = {}
        for row in rows:
            video_id = row.get("video_id", "")
            if not video_id:
                raise SequenceLoadError(f"Missing video_id in {source}")
            if video_id in indexed:
                raise SequenceLoadError(f"Duplicate video_id {video_id} in {source}")
            indexed[video_id] = row
        return indexed

    def resolve_feature_path(self, relative_path: str) -> Path:
        """Resolve a feature reference relative to the manifest's directory."""
        if not relative_path:
            raise SequenceLoadError("Empty feature_sequence_path")
        path = (self.manifest_path.parent / relative_path).resolve()
        if not path.is_file():
            raise SequenceLoadError(f"Missing feature NPZ: {path}")
        return path

    def _resolve_motion_feature_path(self, relative_path: str) -> Path:
        if self.motion_feature_manifest_path is None or not relative_path:
            raise SequenceLoadError("Invalid motion feature path")
        path = (self.motion_feature_manifest_path.parent / relative_path).resolve()
        if self.motion_feature_manifest_path.parent not in path.parents or not path.is_file():
            raise SequenceLoadError(f"Missing or invalid motion feature NPZ: {path}")
        return path

    def _motion_observed_mask(
        self, video_id: str, features: np.ndarray
    ) -> np.ndarray:
        rows = self._motion_metadata[video_id]
        if len(rows) != features.shape[0]:
            raise SequenceLoadError(f"Motion metadata/array frame count mismatch for {video_id}")
        observed = np.zeros((features.shape[0], MOTION_COORDINATE_DIMENSION), dtype=np.bool_)
        base_masks = features[:, 182:185]
        if not np.isin(base_masks, (0.0, 1.0)).all():
            raise SequenceLoadError(f"Baseline modality masks are not binary for {video_id}")
        for frame_index, row in enumerate(rows):
            expected_flags = np.asarray(
                [
                    row["pose_motion_valid"],
                    row["left_hand_motion_valid"],
                    row["right_hand_motion_valid"],
                ],
                dtype=np.float32,
            )
            if not np.array_equal(features[frame_index, 353:356], expected_flags):
                raise SequenceLoadError(f"Motion validity flags disagree with metadata for {video_id}")
            if frame_index == 0:
                if np.any(features[frame_index, 185:356] != 0.0):
                    raise SequenceLoadError(f"First-frame motion is not zero for {video_id}")
                continue

            if int(row["motion_interval_valid"]) != 1:
                if any(
                    int(row[name])
                    for name in (
                        "pose_motion_valid",
                        "left_hand_motion_valid",
                        "right_hand_motion_valid",
                    )
                ):
                    raise SequenceLoadError(f"Invalid interval has valid modality flags for {video_id}")
                if np.any(features[frame_index, 185:353] != 0.0):
                    raise SequenceLoadError(f"Invalid interval has nonzero displacement for {video_id}")
                continue

            previous = features[frame_index - 1]
            current = features[frame_index]
            pose_detected = previous[182] == 1.0 and current[182] == 1.0
            pose_valid_count = 0
            if pose_detected:
                previous_visibility = previous[168:182]
                current_visibility = current[168:182]
                for landmark_index in range(14):
                    landmark_valid = (
                        previous_visibility[landmark_index] >= POSE_VISIBILITY_THRESHOLD
                        and current_visibility[landmark_index] >= POSE_VISIBILITY_THRESHOLD
                    )
                    if landmark_valid:
                        start = landmark_index * 3
                        observed[frame_index, start : start + 3] = True
                        pose_valid_count += 1
            if int(row["pose_motion_valid"]) != int(pose_valid_count > 0):
                raise SequenceLoadError(f"Pose motion validity mismatch for {video_id}")

            for presence_channel, flag_name, mask_start in (
                (183, "left_hand_motion_valid", 42),
                (184, "right_hand_motion_valid", 105),
            ):
                hand_valid = (
                    previous[presence_channel] == 1.0
                    and current[presence_channel] == 1.0
                )
                if hand_valid:
                    observed[frame_index, mask_start : mask_start + 63] = True
                if int(row[flag_name]) != int(hand_valid):
                    raise SequenceLoadError(f"Hand motion validity mismatch for {video_id}")

        invalid_values = features[:, 185:353][~observed]
        if invalid_values.size and np.any(invalid_values != 0.0):
            raise SequenceLoadError(f"Invalid motion coordinates are not zero-filled for {video_id}")
        if not np.array_equal(features[:, 353], observed[:, :42].any(axis=1).astype(np.float32)):
            raise SequenceLoadError(f"Pose validity flags do not match landmark visibility for {video_id}")
        return observed

    @property
    def video_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._manifest))

    def load_video(self, video_id: str) -> VideoSequence:
        if video_id not in self._manifest:
            raise SequenceLoadError(f"Unknown video_id: {video_id}")
        row = self._manifest[video_id]
        if self.feature_version == "baseline":
            path = self.resolve_feature_path(row["feature_sequence_path"])
            expected_t = int(row["frame_count"])
            expected_digest = self._inventory[video_id].get("feature_content_sha256", "")
            motion_valid_mask = None
        else:
            entry = self._motion_entries[video_id]
            path = self._resolve_motion_feature_path(entry["sequence_file"])
            expected_t = int(entry["frame_count"])
            expected_digest = entry["feature_content_sha256"]
            motion_valid_mask = None
        try:
            with np.load(path, allow_pickle=False) as archive:
                if "features" not in archive.files:
                    raise SequenceLoadError(f"NPZ lacks 'features' array: {path}")
                features = archive["features"]
        except SequenceLoadError:
            raise
        except Exception as exc:
            raise SequenceLoadError(f"Cannot safely load NPZ {path}: {type(exc).__name__}: {exc}") from exc

        if features.ndim != 2 or features.shape != (expected_t, self.feature_dimension):
            raise SequenceLoadError(
                f"Invalid feature shape for {video_id}: {features.shape}, "
                f"expected ({expected_t}, {self.feature_dimension})"
            )
        if self.feature_version == "motion" and features.dtype != np.float32:
            raise SequenceLoadError(f"Motion features must be float32 for {video_id}")
        if not np.isfinite(features).all():
            bad = int(features.size - np.isfinite(features).sum())
            raise SequenceLoadError(f"Non-finite feature values for {video_id}: {bad}")
        digest = hashlib.sha256(np.ascontiguousarray(features).tobytes()).hexdigest()
        if expected_digest and digest != expected_digest:
            raise SequenceLoadError(
                f"Feature content hash mismatch for {video_id}: {digest} != {expected_digest}"
            )
        if self.feature_version == "motion":
            baseline_entry = self._baseline_entries[video_id]
            baseline_path = (
                self.baseline_feature_manifest_path.parent
                / baseline_entry["sequence_file"]
            ).resolve()
            if not baseline_path.is_file():
                raise SequenceLoadError(f"Missing baseline sequence for motion comparison: {baseline_path}")
            try:
                with np.load(baseline_path, allow_pickle=False) as archive:
                    baseline_features = archive["features"]
            except Exception as exc:
                raise SequenceLoadError(
                    f"Cannot safely load baseline NPZ {baseline_path}: {type(exc).__name__}: {exc}"
                ) from exc
            if (
                baseline_features.shape != (expected_t, BASE_FEATURE_DIMENSION)
                or baseline_features.dtype != features.dtype
                or not np.array_equal(features[:, :BASE_FEATURE_DIMENSION], baseline_features)
            ):
                raise SequenceLoadError(f"Motion baseline channels differ for {video_id}")
            motion_valid_mask = self._motion_observed_mask(video_id, features)

        # Preserve stored values exactly and prevent accidental in-place edits by callers.
        features.setflags(write=False)
        if motion_valid_mask is not None:
            motion_valid_mask.setflags(write=False)
        return VideoSequence(
            video_id=video_id,
            sentence_label_exact=row["sentence_label_exact"],
            outer_test_fold=int(row["outer_test_fold"]),
            features=features,
            motion_valid_mask=motion_valid_mask,
        )

    def load_all(self) -> list[VideoSequence]:
        return [self.load_video(video_id) for video_id in self.video_ids]

    def load_outer_fold(self, fold: int) -> tuple[list[VideoSequence], list[VideoSequence]]:
        """Return complete-sequence (training, test) collections for one fold."""
        if fold not in range(1, 6):
            raise ValueError("fold must be in 1..5")
        train_ids = [vid for vid in self.video_ids if int(self._manifest[vid]["outer_test_fold"]) != fold]
        test_ids = [vid for vid in self.video_ids if int(self._manifest[vid]["outer_test_fold"]) == fold]
        train = [self.load_video(vid) for vid in train_ids]
        test = [self.load_video(vid) for vid in test_ids]
        if {item.video_id for item in train} & {item.video_id for item in test}:
            raise SequenceLoadError(f"Video leakage in outer fold {fold}")
        return train, test

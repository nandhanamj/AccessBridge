"""Prepare a separate 356-channel ISL-CSLRT displacement feature version.

The existing features_v1 arrays are read-only inputs. This module never
changes them and refuses to write into or over an existing feature directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .prepare_isl_cslrt_features import frame_vector


REPO = Path(__file__).resolve().parents[2]
LANDMARKS = REPO / "outputs/processed/isl_cslrt/landmark_full_v1"
BASE_FEATURES = REPO / "outputs/processed/isl_cslrt/features_v1"
FRAME_MANIFEST = REPO / "outputs/processed/isl_cslrt/frame_manifest.csv"
MODELING_INVENTORY = REPO / "outputs/processed/isl_cslrt/modeling_inventory_v1/modeling_inventory.csv"
HELD_RECORDS = REPO / "outputs/processed/isl_cslrt/modeling_inventory_v1/held_records.csv"
APPROVED_SPLIT = REPO / "outputs/dataset_audit/final_split_design/proposed_nested_5fold_manifest.csv"
SPLIT_APPROVAL_RECORD = REPO / "outputs/dataset_audit/final_split_design/split_approval_record.md"
OUTPUT = REPO / "outputs/processed/isl_cslrt/features_motion_v1"

SOURCE_VIDEO_COUNT = 492
RETAINED_VIDEO_COUNT = 483
HELD_VIDEO_COUNT = 9
BASE_DIMENSION = 185
COORDINATE_DIMENSION = 168
MOTION_DIMENSION = 356
POSE_VISIBILITY_THRESHOLD = 0.5
EXPECTED_INTERVAL_SECONDS = 0.2
INTERVAL_TOLERANCE_SECONDS = 1e-6

CONFIG = {
    "schema_version": 1,
    "feature_dimension": MOTION_DIMENSION,
    "base_feature_dimension": BASE_DIMENSION,
    "channel_schema": {
        "feature_dimension": MOTION_DIMENSION,
        "groups": [
            {
                "name": "baseline_features",
                "start_index": 0,
                "end_index": 184,
                "channel_count": 185,
                "description": "Original baseline features, copied unchanged.",
            },
            {
                "name": "pose_displacement",
                "start_index": 185,
                "end_index": 226,
                "channel_count": 42,
                "description": "Frame-to-frame XYZ displacement for 14 upper-body pose landmarks.",
            },
            {
                "name": "anatomical_left_hand_displacement",
                "start_index": 227,
                "end_index": 289,
                "channel_count": 63,
                "description": "Frame-to-frame XYZ displacement for 21 anatomical left-hand landmarks.",
            },
            {
                "name": "anatomical_right_hand_displacement",
                "start_index": 290,
                "end_index": 352,
                "channel_count": 63,
                "description": "Frame-to-frame XYZ displacement for 21 anatomical right-hand landmarks.",
            },
        ],
        "validity_flags": [
            {
                "name": "pose_motion_valid",
                "index": 353,
                "meaning": "At least one pose landmark has valid displacement at this frame.",
            },
            {
                "name": "left_hand_motion_valid",
                "index": 354,
                "meaning": "Anatomical left-hand displacement is valid at this frame.",
            },
            {
                "name": "right_hand_motion_valid",
                "index": 355,
                "meaning": "Anatomical right-hand displacement is valid at this frame.",
            },
        ],
    },
    "coordinate_system": "original image-relative x,y,z",
    "motion_features": "frame-to-frame displacement; no velocity or acceleration",
    "pose_visibility_threshold": POSE_VISIBILITY_THRESHOLD,
    "pose_visibility_rule": "each landmark must meet threshold at both interval endpoints",
    "expected_interval_seconds": EXPECTED_INTERVAL_SECONDS,
    "interval_tolerance_seconds": INTERVAL_TOLERANCE_SECONDS,
    "invalid_interval_policy": "zero displacement and false modality-validity flags",
    "feature_order": [
        "existing_features_0_184_unchanged",
        "pose_displacement_xyz_14_landmarks",
        "anatomical_left_hand_displacement_xyz_21_landmarks",
        "anatomical_right_hand_displacement_xyz_21_landmarks",
        "pose_motion_valid",
        "left_hand_motion_valid",
        "right_hand_motion_valid",
    ],
}


class MotionFeatureError(ValueError):
    """Raised when source metadata cannot safely produce motion features."""


def _read_csv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    except OSError as exc:
        raise MotionFeatureError(f"Cannot read CSV {path}: {exc}") from exc


def _verify_split_approval(manifest_path: Path, approval_record_path: Path) -> str:
    manifest_hash = _sha256_file(manifest_path)
    try:
        approval_text = approval_record_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise MotionFeatureError(f"Cannot read split approval record {approval_record_path}: {exc}") from exc
    expected_line = f"- **Manifest SHA-256:** `{manifest_hash}`"
    if "- **Approval status:** `HUMAN_APPROVED`" not in approval_text:
        raise MotionFeatureError("Split approval record does not confirm HUMAN_APPROVED")
    if expected_line not in approval_text:
        raise MotionFeatureError("Approved split manifest hash does not match approval record")
    return manifest_hash


def classify_modeling_roles(
    source_video_ids: Sequence[str],
    inventory_rows: Sequence[Mapping[str, Any]],
    held_rows: Sequence[Mapping[str, Any]],
    approved_split_rows: Sequence[Mapping[str, Any]],
    *,
    expected_source_count: int = SOURCE_VIDEO_COUNT,
    expected_retained_count: int = RETAINED_VIDEO_COUNT,
    expected_held_count: int = HELD_VIDEO_COUNT,
) -> dict[str, str]:
    """Validate the source/retained/held partition and assign explicit roles."""
    source_ids = list(source_video_ids)
    if len(source_ids) != len(set(source_ids)):
        raise MotionFeatureError("Source feature manifest contains duplicate video IDs")
    if len(source_ids) != expected_source_count:
        raise MotionFeatureError(
            f"Expected {expected_source_count} source videos, got {len(source_ids)}"
        )

    inventory_by_id: dict[str, Mapping[str, Any]] = {}
    for row in inventory_rows:
        video_id = str(row.get("video_id", ""))
        status = str(row.get("selection_status", ""))
        if not video_id or video_id in inventory_by_id or not status.startswith("retained_"):
            raise MotionFeatureError(f"Invalid or duplicate retained inventory row: {video_id!r}")
        inventory_by_id[video_id] = row

    held_by_id: dict[str, Mapping[str, Any]] = {}
    for row in held_rows:
        video_id = str(row.get("video_id", ""))
        if not video_id or video_id in held_by_id:
            raise MotionFeatureError(f"Invalid or duplicate held-record row: {video_id!r}")
        held_by_id[video_id] = row

    retained_ids = set(inventory_by_id)
    held_ids = set(held_by_id)
    source_set = set(source_ids)
    if len(retained_ids) != expected_retained_count or len(held_ids) != expected_held_count:
        raise MotionFeatureError(
            f"Expected {expected_retained_count} retained and {expected_held_count} held videos; "
            f"got {len(retained_ids)} retained and {len(held_ids)} held"
        )
    if retained_ids & held_ids:
        raise MotionFeatureError("A video is listed as both retained and held")
    if retained_ids | held_ids != source_set:
        raise MotionFeatureError(
            "Source videos must partition exactly into retained inventory and held records"
        )

    split_ids = [str(row.get("video_id", "")) for row in approved_split_rows]
    if not all(split_ids) or len(split_ids) != len(set(split_ids)):
        raise MotionFeatureError("Approved split contains missing or duplicate video IDs")
    if set(split_ids) != retained_ids:
        raise MotionFeatureError(
            "Approved modeling split IDs must exactly match retained inventory IDs"
        )
    if set(split_ids) & held_ids:
        raise MotionFeatureError("Held video IDs appear in the approved modeling split")
    return {
        video_id: (
            "RETAINED_APPROVED_SPLIT"
            if video_id in retained_ids
            else "HELD_EXCLUDED_FROM_MODELING"
        )
        for video_id in source_ids
    }


def validate_modeling_input_ids(
    requested_video_ids: Sequence[str],
    feature_entries: Sequence[Mapping[str, Any]],
    approved_split_video_ids: Sequence[str] | set[str],
    held_video_ids: Sequence[str] | set[str],
) -> tuple[str, ...]:
    """Reject held or otherwise unapproved IDs before modeling input is loaded."""
    requested = tuple(requested_video_ids)
    if len(requested) != len(set(requested)):
        raise MotionFeatureError("Modeling input contains duplicate video IDs")
    held = set(held_video_ids)
    if set(requested) & held:
        raise MotionFeatureError("Held video IDs are excluded from modeling input")
    approved = set(approved_split_video_ids)
    if approved & held:
        raise MotionFeatureError("Approved modeling split contains held video IDs")
    entries_by_id: dict[str, Mapping[str, Any]] = {}
    for entry in feature_entries:
        video_id = str(entry.get("video_id", ""))
        if not video_id or video_id in entries_by_id:
            raise MotionFeatureError("Feature manifest contains missing or duplicate video IDs")
        entries_by_id[video_id] = entry
    unknown = set(requested) - approved
    if unknown:
        raise MotionFeatureError(
            f"Modeling input contains IDs outside the approved split: {sorted(unknown)[:5]}"
        )
    for video_id in requested:
        entry = entries_by_id.get(video_id)
        if entry is None:
            raise MotionFeatureError(f"Modeling feature entry is missing: {video_id}")
        if entry.get("modeling_status") != "RETAINED_APPROVED_SPLIT":
            raise MotionFeatureError(f"Video is not retained for modeling: {video_id}")
    return requested


def _read_jsonl_by_video(path: Path) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise MotionFeatureError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            video_id = row.get("video_id")
            if not isinstance(video_id, str) or not video_id:
                raise MotionFeatureError(f"Missing video_id at {path}:{line_number}")
            grouped[video_id].append(row)
    return dict(grouped)


def _finite_timestamp(value: Any, *, video_id: str, frame_index: int) -> float:
    try:
        timestamp = float(value)
    except (TypeError, ValueError) as exc:
        raise MotionFeatureError(
            f"Missing or invalid timestamp for {video_id} frame {frame_index}"
        ) from exc
    if not math.isfinite(timestamp):
        raise MotionFeatureError(f"Non-finite timestamp for {video_id} frame {frame_index}")
    return timestamp


def motion_interval_is_valid(
    previous_sample_index: int | None,
    current_sample_index: int,
    previous_timestamp: float | None,
    current_timestamp: float,
    *,
    expected_interval_seconds: float = EXPECTED_INTERVAL_SECONDS,
    interval_tolerance_seconds: float = INTERVAL_TOLERANCE_SECONDS,
) -> bool:
    """Return whether two sampled frames satisfy the offline cadence policy."""
    if (
        previous_sample_index is None
        or previous_timestamp is None
        or current_sample_index != previous_sample_index + 1
        or not math.isfinite(expected_interval_seconds)
        or expected_interval_seconds <= 0.0
        or not math.isfinite(interval_tolerance_seconds)
        or interval_tolerance_seconds < 0.0
    ):
        return False
    try:
        interval = float(current_timestamp) - float(previous_timestamp)
    except (TypeError, ValueError):
        return False
    return (
        math.isfinite(interval)
        and interval > 0.0
        and abs(interval - expected_interval_seconds) <= interval_tolerance_seconds
    )


def build_motion_channels(
    previous_features: np.ndarray | None,
    current_features: np.ndarray,
    *,
    interval_valid: bool,
    previous_pose_visibility: Sequence[Any] | None,
    current_pose_visibility: Sequence[Any],
    visibility_threshold: float = POSE_VISIBILITY_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray]:
    """Build offline-defined channels, thresholding source visibility before float32 rounding."""
    displacement = np.zeros(COORDINATE_DIMENSION, dtype=np.float32)
    validity = np.zeros(3, dtype=np.float32)
    if not interval_valid or previous_features is None:
        return displacement, validity
    if previous_features.shape != (BASE_DIMENSION,) or current_features.shape != (BASE_DIMENSION,):
        raise MotionFeatureError(f"Motion inputs must each have {BASE_DIMENSION} baseline channels")

    pose_present = previous_features[182] == 1.0 and current_features[182] == 1.0
    pose_valid_count = 0
    if pose_present:
        if (
            previous_pose_visibility is None
            or len(previous_pose_visibility) != 14
            or len(current_pose_visibility) != 14
        ):
            raise MotionFeatureError("Motion inputs must each have 14 pose visibility values")
        for point_index in range(14):
            try:
                previous_visibility = float(previous_pose_visibility[point_index])
                current_visibility = float(current_pose_visibility[point_index])
            except (TypeError, ValueError, OverflowError) as exc:
                raise MotionFeatureError("Pose visibility values must be numeric") from exc
            if (
                math.isfinite(previous_visibility)
                and math.isfinite(current_visibility)
                and previous_visibility >= visibility_threshold
                and current_visibility >= visibility_threshold
            ):
                start = point_index * 3
                current_xyz = current_features[start : start + 3].astype(np.float64)
                previous_xyz = previous_features[start : start + 3].astype(np.float64)
                if np.isfinite(current_xyz).all() and np.isfinite(previous_xyz).all():
                    displacement[start : start + 3] = (current_xyz - previous_xyz).astype(
                        np.float32
                    )
                    pose_valid_count += 1
    validity[0] = float(pose_valid_count > 0)

    for base_start, motion_start, presence_index, validity_column in (
        (42, 42, 183, 1),
        (105, 105, 184, 2),
    ):
        if (
            previous_features[presence_index] == 1.0
            and current_features[presence_index] == 1.0
        ):
            current_coordinates = current_features[base_start : base_start + 63]
            previous_coordinates = previous_features[base_start : base_start + 63]
            if np.isfinite(current_coordinates).all() and np.isfinite(
                previous_coordinates
            ).all():
                displacement[motion_start : motion_start + 63] = (
                    current_coordinates - previous_coordinates
                )
                validity[validity_column] = 1.0

    return displacement, validity


def build_video_motion_features(
    base_features: np.ndarray,
    landmark_records: Sequence[Mapping[str, Any]],
    feature_metadata: Sequence[Mapping[str, Any]],
    frame_manifest_records: Sequence[Mapping[str, Any]],
    *,
    visibility_threshold: float = POSE_VISIBILITY_THRESHOLD,
    expected_interval_seconds: float = EXPECTED_INTERVAL_SECONDS,
    interval_tolerance_seconds: float = INTERVAL_TOLERANCE_SECONDS,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Append masked displacement channels to one complete video's baseline array."""
    if not math.isfinite(visibility_threshold) or not 0.0 <= visibility_threshold <= 1.0:
        raise MotionFeatureError("visibility_threshold must be finite and in [0, 1]")
    if not math.isfinite(expected_interval_seconds) or expected_interval_seconds <= 0.0:
        raise MotionFeatureError("expected_interval_seconds must be finite and positive")
    if not math.isfinite(interval_tolerance_seconds) or interval_tolerance_seconds < 0.0:
        raise MotionFeatureError("interval_tolerance_seconds must be finite and non-negative")
    if not isinstance(base_features, np.ndarray) or base_features.dtype != np.float32:
        raise MotionFeatureError("base_features must be a float32 NumPy array")
    if base_features.ndim != 2 or base_features.shape[1] != BASE_DIMENSION:
        raise MotionFeatureError(f"Expected base_features with shape (T, {BASE_DIMENSION})")
    frame_count = base_features.shape[0]
    if frame_count == 0:
        raise MotionFeatureError("Cannot build motion features for an empty video")
    if not np.isfinite(base_features).all():
        raise MotionFeatureError("Base features contain non-finite values")
    if not (
        len(landmark_records)
        == len(feature_metadata)
        == len(frame_manifest_records)
        == frame_count
    ):
        raise MotionFeatureError("Feature, landmark, and frame-manifest counts differ")

    video_ids: set[str] = set()
    sample_indices: list[int] = []
    source_indices: list[int] = []
    timestamps: list[float] = []
    labels: set[str] = set()

    for row_index, (landmark, metadata, frame_row) in enumerate(
        zip(landmark_records, feature_metadata, frame_manifest_records)
    ):
        try:
            video_id = str(landmark["video_id"])
            sample_index = int(landmark["frame_sample_index"])
            source_index = int(landmark["original_decoded_frame_index"])
            label = str(landmark["sentence_label_exact"])
            feature_video_id = str(metadata["video_id"])
            feature_sample_index = int(metadata["frame_sample_index"])
            feature_label = str(metadata["sentence_label_exact"])
            manifest_video_id = str(frame_row["Video ID"])
            manifest_sample_index = int(frame_row["Frame sample index"])
            manifest_source_index = int(frame_row["Original decoded frame index"])
            manifest_label = str(frame_row["Sentence label (exact source value)"])
        except (KeyError, TypeError, ValueError) as exc:
            raise MotionFeatureError(f"Missing or invalid frame metadata at row {row_index}") from exc

        if not video_id or not label:
            raise MotionFeatureError(f"Missing video ID or label at row {row_index}")
        if source_index < 0:
            raise MotionFeatureError(f"Invalid source frame index for {video_id} frame {sample_index}")
        if (feature_video_id, feature_sample_index) != (video_id, sample_index):
            raise MotionFeatureError(f"Feature metadata key mismatch at row {row_index}")
        if (manifest_video_id, manifest_sample_index) != (video_id, sample_index):
            raise MotionFeatureError(f"Frame-manifest key mismatch at row {row_index}")
        if feature_label != label or manifest_label != label:
            raise MotionFeatureError(f"Label mismatch for {video_id} frame {sample_index}")
        if manifest_source_index != source_index:
            raise MotionFeatureError(f"Source frame index mismatch for {video_id} frame {sample_index}")
        if landmark.get("frame_status") != "SUCCESS":
            raise MotionFeatureError(f"Landmark frame is not successful: {video_id} frame {sample_index}")
        manifest_status = frame_row.get("Frame processing status")
        if manifest_status and manifest_status != "SUCCESS":
            raise MotionFeatureError(f"Sampled frame is not successful: {video_id} frame {sample_index}")

        landmark_timestamp = _finite_timestamp(
            landmark.get("video_relative_timestamp_seconds"),
            video_id=video_id,
            frame_index=sample_index,
        )
        feature_timestamp = _finite_timestamp(
            metadata.get("video_relative_timestamp_seconds"),
            video_id=video_id,
            frame_index=sample_index,
        )
        manifest_timestamp = _finite_timestamp(
            frame_row.get("Video-relative source timestamp (seconds)"),
            video_id=video_id,
            frame_index=sample_index,
        )
        if not (
            math.isclose(landmark_timestamp, feature_timestamp, rel_tol=0.0, abs_tol=1e-9)
            and math.isclose(landmark_timestamp, manifest_timestamp, rel_tol=0.0, abs_tol=1e-9)
        ):
            raise MotionFeatureError(f"Timestamp mismatch for {video_id} frame {sample_index}")

        if row_index and video_id != str(landmark_records[row_index - 1]["video_id"]):
            raise MotionFeatureError("A video sequence contains records from multiple videos")
        if row_index and (
            sample_index <= sample_indices[-1] or source_index <= source_indices[-1]
        ):
            raise MotionFeatureError(f"Frame indices are not strictly increasing for {video_id}")
        if row_index and landmark_timestamp <= timestamps[-1]:
            raise MotionFeatureError(f"Timestamps are not strictly increasing for {video_id}")

        video_ids.add(video_id)
        labels.add(label)
        sample_indices.append(sample_index)
        source_indices.append(source_index)
        timestamps.append(landmark_timestamp)

        try:
            reconstructed = frame_vector(dict(landmark))
        except (KeyError, TypeError, ValueError) as exc:
            raise MotionFeatureError(
                f"Cannot validate baseline feature row for {video_id} frame {sample_index}: {exc}"
            ) from exc
        if not np.array_equal(reconstructed, base_features[row_index]):
            raise MotionFeatureError(
                f"Baseline feature mismatch for {video_id} frame {sample_index}"
            )

    if len(video_ids) != 1 or len(labels) != 1:
        raise MotionFeatureError("build_video_motion_features accepts exactly one video and label")

    displacement = np.zeros((frame_count, COORDINATE_DIMENSION), dtype=np.float32)
    validity = np.zeros((frame_count, 3), dtype=np.float32)
    output_metadata: list[dict[str, Any]] = []

    for row_index, (landmark, timestamp) in enumerate(zip(landmark_records, timestamps)):
        interval_valid = False
        interval_status = "first_frame_no_predecessor"
        if row_index:
            if sample_indices[row_index] != sample_indices[row_index - 1] + 1:
                interval_status = "sample_index_gap"
            elif not motion_interval_is_valid(
                sample_indices[row_index - 1],
                sample_indices[row_index],
                timestamps[row_index - 1],
                timestamp,
                expected_interval_seconds=expected_interval_seconds,
                interval_tolerance_seconds=interval_tolerance_seconds,
            ):
                interval_status = "out_of_cadence"
            else:
                interval_valid = True
                interval_status = "valid"

        row_displacement, row_validity = build_motion_channels(
            base_features[row_index - 1] if row_index else None,
            base_features[row_index],
            interval_valid=interval_valid,
            previous_pose_visibility=(
                [
                    point["visibility"]
                    for point in landmark_records[row_index - 1][
                        "upper_body_pose_landmarks"
                    ]
                ]
                if row_index
                else None
            ),
            current_pose_visibility=[
                point["visibility"]
                for point in landmark["upper_body_pose_landmarks"]
            ],
            visibility_threshold=visibility_threshold,
        )
        displacement[row_index] = row_displacement
        validity[row_index] = row_validity

        output_metadata.append(
            {
                "video_id": str(landmark["video_id"]),
                "sentence_label_exact": str(landmark["sentence_label_exact"]),
                "frame_sample_index": sample_indices[row_index],
                "original_decoded_frame_index": source_indices[row_index],
                "video_relative_timestamp_seconds": timestamp,
                "motion_interval_valid": int(interval_valid),
                "motion_interval_status": interval_status,
                "pose_motion_valid": int(validity[row_index, 0]),
                "left_hand_motion_valid": int(validity[row_index, 1]),
                "right_hand_motion_valid": int(validity[row_index, 2]),
            }
        )

    result = np.concatenate((base_features, displacement, validity), axis=1)
    if result.shape != (frame_count, MOTION_DIMENSION):
        raise MotionFeatureError(f"Unexpected output shape: {result.shape}")
    if not np.array_equal(result[:, :BASE_DIMENSION], base_features):
        raise MotionFeatureError("Appending motion features changed baseline channels")
    return result, output_metadata


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _paths_overlap(first: Path, second: Path) -> bool:
    first = first.resolve()
    second = second.resolve()
    return first == second or first in second.parents or second in first.parents


def prepare(
    landmarks_dir: Path = LANDMARKS,
    base_features_dir: Path = BASE_FEATURES,
    frame_manifest_path: Path = FRAME_MANIFEST,
    output_dir: Path = OUTPUT,
    *,
    modeling_inventory_path: Path = MODELING_INVENTORY,
    held_records_path: Path = HELD_RECORDS,
    approved_split_path: Path = APPROVED_SPLIT,
    split_approval_record_path: Path = SPLIT_APPROVAL_RECORD,
    expected_source_count: int = SOURCE_VIDEO_COUNT,
    expected_retained_count: int = RETAINED_VIDEO_COUNT,
    expected_held_count: int = HELD_VIDEO_COUNT,
) -> None:
    """Build the separate feature version after validating every input video."""
    landmarks_dir = Path(landmarks_dir).resolve()
    base_features_dir = Path(base_features_dir).resolve()
    frame_manifest_path = Path(frame_manifest_path).resolve()
    output_dir = Path(output_dir).resolve()
    if _paths_overlap(output_dir, base_features_dir) or _paths_overlap(output_dir, landmarks_dir):
        raise MotionFeatureError("Output directory must be separate from all source directories")
    if output_dir.exists():
        raise MotionFeatureError(f"Refusing to overwrite existing output directory: {output_dir}")

    landmark_records = _read_jsonl_by_video(landmarks_dir / "per_frame_landmarks.jsonl")
    feature_metadata = _read_jsonl_by_video(base_features_dir / "frame_metadata.jsonl")
    with (frame_manifest_path).open(encoding="utf-8-sig", newline="") as stream:
        frame_rows = list(csv.DictReader(stream))
    frame_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in frame_rows:
        video_id = row.get("Video ID", "")
        if not video_id:
            raise MotionFeatureError("Frame manifest contains a row without Video ID")
        frame_records[video_id].append(row)
    with (landmarks_dir / "video_summary.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        summary = {row["Video ID"]: row for row in csv.DictReader(stream)}
    inventory_rows = _read_csv(Path(modeling_inventory_path))
    held_rows = _read_csv(Path(held_records_path))
    approved_split_rows = _read_csv(Path(approved_split_path))
    approved_split_hash = _verify_split_approval(
        Path(approved_split_path), Path(split_approval_record_path)
    )

    base_manifest_path = base_features_dir / "feature_manifest.json"
    base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    entries = base_manifest.get("videos", [])
    video_ids = [entry.get("video_id") for entry in entries]
    if (
        not entries
        or len(video_ids) != len(set(video_ids))
        or set(video_ids) != set(landmark_records)
        or set(video_ids) != set(feature_metadata)
        or set(video_ids) != set(frame_records)
        or set(video_ids) != set(summary)
    ):
        raise MotionFeatureError("Feature, landmark, frame, and summary video inventories differ")
    role_by_video = classify_modeling_roles(
        video_ids,
        inventory_rows,
        held_rows,
        approved_split_rows,
        expected_source_count=expected_source_count,
        expected_retained_count=expected_retained_count,
        expected_held_count=expected_held_count,
    )
    modeling_entries = [
        {"video_id": video_id, "modeling_status": role}
        for video_id, role in role_by_video.items()
    ]
    validate_modeling_input_ids(
        [str(row["video_id"]) for row in approved_split_rows],
        modeling_entries,
        [str(row["video_id"]) for row in approved_split_rows],
        [str(row["video_id"]) for row in held_rows],
    )
    inventory_by_id = {str(row["video_id"]): row for row in inventory_rows}
    held_by_id = {str(row["video_id"]): row for row in held_rows}
    split_by_id = {str(row["video_id"]): row for row in approved_split_rows}
    for entry in entries:
        video_id = str(entry["video_id"])
        role = role_by_video[video_id]
        role_row = inventory_by_id[video_id] if role == "RETAINED_APPROVED_SPLIT" else held_by_id[video_id]
        source_label = str(entry.get("sentence_label_exact", ""))
        if source_label != str(role_row.get("sentence_label_exact", "")):
            raise MotionFeatureError(f"Inventory label mismatch for {video_id}")
        if role == "RETAINED_APPROVED_SPLIT" and source_label != str(
            split_by_id[video_id].get("sentence_label_exact", "")
        ):
            raise MotionFeatureError(f"Approved split label mismatch for {video_id}")

    prepared: dict[str, tuple[np.ndarray, list[dict[str, Any]], str, str]] = {}
    source_npz_hashes: dict[str, str] = {}
    for entry in entries:
        video_id = str(entry["video_id"])
        landmark_rows = sorted(
            landmark_records[video_id], key=lambda row: int(row["frame_sample_index"])
        )
        metadata_rows = sorted(
            feature_metadata[video_id], key=lambda row: int(row["frame_sample_index"])
        )
        manifest_rows = sorted(
            frame_records[video_id], key=lambda row: int(row["Frame sample index"])
        )
        feature_path = (base_features_dir / entry["sequence_file"]).resolve()
        if not feature_path.is_file():
            raise MotionFeatureError(f"Missing baseline feature array: {feature_path}")
        source_npz_hash = _sha256_file(feature_path)
        with np.load(feature_path, allow_pickle=False) as archive:
            if "features" not in archive.files:
                raise MotionFeatureError(f"Baseline NPZ lacks 'features': {feature_path}")
            base_array = archive["features"]
        if int(summary[video_id]["Expected frames"]) != len(landmark_rows):
            raise MotionFeatureError(f"Landmark count differs from summary for {video_id}")
        result, rows = build_video_motion_features(
            base_array,
            landmark_rows,
            metadata_rows,
            manifest_rows,
        )
        digest = hashlib.sha256(np.ascontiguousarray(result).tobytes()).hexdigest()
        source_npz_hashes[video_id] = source_npz_hash
        prepared[video_id] = (result, rows, digest, source_npz_hash)

    output_dir.mkdir(parents=True, exist_ok=False)
    sequence_dir = output_dir / "sequences"
    sequence_dir.mkdir()
    manifest_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    interval_counts = {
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
    metadata_path = output_dir / "frame_metadata.jsonl"
    with metadata_path.open("w", encoding="utf-8", newline="\n") as metadata_stream:
        for video_id in sorted(prepared):
            features, frame_rows_out, digest, source_npz_hash = prepared[video_id]
            name = f"{video_id}.npz"
            np.savez_compressed(sequence_dir / name, features=features)
            for row in frame_rows_out:
                row["modeling_status"] = role_by_video[video_id]
                metadata_stream.write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
            label = frame_rows_out[0]["sentence_label_exact"]
            temporal_intervals = max(0, len(frame_rows_out) - 1)
            valid_counts = {
                name: sum(int(row[f"{name}_motion_valid"]) for row in frame_rows_out)
                for name in ("pose", "left_hand", "right_hand")
            }
            interval_counts["first_frames_excluded_from_interval_counts"] += int(bool(frame_rows_out))
            interval_counts["temporal_intervals"] += temporal_intervals
            interval_counts["cadence_invalid_intervals"] += sum(
                row["motion_interval_status"] in ("sample_index_gap", "out_of_cadence")
                for row in frame_rows_out
            )
            for modality, valid_count in valid_counts.items():
                interval_counts[f"{modality}_motion_valid"] += valid_count
                interval_counts[f"{modality}_motion_invalid"] += temporal_intervals - valid_count
            per_video_counts = {
                "temporal_intervals": temporal_intervals,
                "cadence_invalid_intervals": sum(
                    row["motion_interval_status"] in ("sample_index_gap", "out_of_cadence")
                    for row in frame_rows_out
                ),
            }
            for modality, valid_count in valid_counts.items():
                per_video_counts[f"{modality}_motion_valid"] = valid_count
                per_video_counts[f"{modality}_motion_invalid"] = temporal_intervals - valid_count
            manifest_rows.append(
                {
                    "video_id": video_id,
                    "sentence_label_exact": label,
                    "modeling_status": role_by_video[video_id],
                    "frame_count": int(features.shape[0]),
                    "feature_dimension": MOTION_DIMENSION,
                    "motion_interval_counts": per_video_counts,
                    "feature_content_sha256": digest,
                    "baseline_npz_source_sha256": source_npz_hash,
                    "sequence_file": f"sequences/{name}",
                }
            )
            summary_rows.append(
                {
                    "video_id": video_id,
                    "sentence_label_exact": label,
                    "modeling_status": role_by_video[video_id],
                    "frame_count": int(features.shape[0]),
                    "feature_dimension": MOTION_DIMENSION,
                }
            )

    config = {
        **CONFIG,
        "modeling_status_values": [
            "RETAINED_APPROVED_SPLIT",
            "HELD_EXCLUDED_FROM_MODELING",
        ],
        "expected_record_counts": {
            "source": expected_source_count,
            "retained": expected_retained_count,
            "held": expected_held_count,
        },
        "aggregate_motion_interval_counts": interval_counts,
        "sources": {
            "base_feature_manifest_sha256": _sha256_file(base_manifest_path),
            "base_frame_metadata_sha256": _sha256_file(base_features_dir / "frame_metadata.jsonl"),
            "landmark_records_sha256": _sha256_file(landmarks_dir / "per_frame_landmarks.jsonl"),
            "frame_manifest_sha256": _sha256_file(frame_manifest_path),
            "modeling_inventory_sha256": _sha256_file(Path(modeling_inventory_path)),
            "held_records_sha256": _sha256_file(Path(held_records_path)),
            "approved_split_sha256": approved_split_hash,
            "split_approval_record_sha256": _sha256_file(Path(split_approval_record_path)),
            "approved_split_manifest_sha256_verified": approved_split_hash,
            "baseline_npz_sha256_by_video": source_npz_hashes,
        },
    }
    (output_dir / "feature_manifest.json").write_text(
        json.dumps({"config": config, "videos": manifest_rows}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    with (output_dir / "dataset_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "video_id",
                "sentence_label_exact",
                "frame_count",
                "feature_dimension",
                "modeling_status",
            ),
        )
        writer.writeheader()
        writer.writerows(summary_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--landmarks", type=Path, default=LANDMARKS)
    parser.add_argument("--base-features", type=Path, default=BASE_FEATURES)
    parser.add_argument("--frame-manifest", type=Path, default=FRAME_MANIFEST)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    prepare(args.landmarks, args.base_features, args.frame_manifest, args.output)


if __name__ == "__main__":
    main()

"""Extract Holistic landmarks for the 492 approved ISL-CSLRT videos.

This processes the already sampled frames in frame_manifest.csv; it never
decodes or modifies source videos. Use --resume to continue an interrupted
run in the same output directory. A final JSONL is published only after all
per-video shards reconcile with the validated frame manifest.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import traceback
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import cv2
import mediapipe as mp
import numpy as np

if __package__:
    from .handedness import normalize_holistic_hands
else:  # Allow direct execution as documented in the README.
    from handedness import normalize_holistic_hands


REPO = Path(__file__).resolve().parents[2]
VIDEO_DIR = REPO / "preprocessing" / "video"
DATA_ROOT = REPO / "outputs" / "processed" / "isl_cslrt"
ANNOTATED_INVENTORY = REPO / "outputs" / "dataset_audit" / "split_feasibility" / "video_grouping_inventory.csv"
VIDEO_SUMMARY = DATA_ROOT / "video_processing_summary.csv"
FRAME_MANIFEST = DATA_ROOT / "frame_manifest.csv"
OUTPUT_ROOT = DATA_ROOT / "landmark_full_v1"
EXPECTED_VIDEO_COUNT = 492
UPPER_BODY_INDICES = tuple(range(11, 25))
HOLISTIC_CONFIG = {
    "static_image_mode": False,
    "model_complexity": 1,
    "smooth_landmarks": True,
    "enable_segmentation": False,
    "refine_face_landmarks": False,
    "min_detection_confidence": 0.5,
    "min_tracking_confidence": 0.5,
}

SHARDS_DIR_NAME = "staging/video_shards"
TEMP_SHARDS_DIR_NAME = "staging/incomplete_video_shards"
RUN_CONFIG_NAME = "run_config.json"
FRAME_HASH_MANIFEST_NAME = "frame_content_manifest.json"
STATE_NAME = "video_progress.json"
FINAL_JSONL_NAME = "per_frame_landmarks.jsonl"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def normalized_path(value: str) -> str:
    return os.path.normcase(os.path.normpath(value)).casefold()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_concatenated_files(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def frame_content_manifest(grouped: dict[str, list[dict[str, str]]]) -> dict[str, Any]:
    """Hash and decode-check each approved JPG; produce a stable manifest."""
    entries: list[dict[str, Any]] = []
    for video_id in sorted(grouped, key=str.casefold):
        for row in sorted(grouped[video_id], key=lambda item: int(item["Frame sample index"])):
            path = Path(row["Frame output path"])
            try:
                content = path.read_bytes()
            except OSError as exc:
                raise ValueError(f"Cannot read approved frame input {path}: {exc}") from exc
            image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Approved frame input is not a readable image: {path}")
            expected_size = (int(row["Extracted frame height"]), int(row["Extracted frame width"]))
            if image.shape[:2] != expected_size:
                raise ValueError(f"Frame dimensions differ from manifest for {path}: {image.shape[1]}x{image.shape[0]}")
            entries.append({
                "video_id": video_id,
                "frame_sample_index": int(row["Frame sample index"]),
                "path": str(path),
                "size_bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            })
            del image, content
    body = {"schema_version": 1, "entries": entries}
    canonical = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {**body, "manifest_sha256": hashlib.sha256(canonical).hexdigest()}


def validate_frame_content_manifest(saved: dict[str, Any], grouped: dict[str, list[dict[str, str]]]) -> dict[str, str]:
    """Rehash every frame and reject changed, missing, unreadable, or malformed input."""
    expected = frame_content_manifest(grouped)
    if saved != expected:
        expected_entries = {(r["video_id"], r["frame_sample_index"]): r for r in expected["entries"]}
        saved_entries = {(r.get("video_id"), r.get("frame_sample_index")): r for r in saved.get("entries", []) if isinstance(r, dict)}
        changed = [key for key, row in expected_entries.items() if saved_entries.get(key) != row]
        raise ValueError(f"Frame content manifest mismatch; changed/missing frame entries: {changed[:5]}")
    return {(row["video_id"], int(row["frame_sample_index"])): row["sha256"] for row in expected["entries"]}


class FrameInputChangedError(RuntimeError):
    """Raised if a frame changes between preflight hashing and inference."""


def read_verified_frame(frame: dict[str, str]) -> np.ndarray:
    path = Path(frame["Frame output path"])
    try:
        content = path.read_bytes()
    except OSError as exc:
        raise FrameInputChangedError(f"Frame disappeared or became unreadable: {path}: {exc}") from exc
    actual_hash = hashlib.sha256(content).hexdigest()
    expected_hash = frame.get("_expected_frame_sha256")
    if not expected_hash or actual_hash != expected_hash:
        raise FrameInputChangedError(f"Frame content changed after preflight: {path}")
    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    del content
    if image is None:
        raise FrameInputChangedError(f"Frame is no longer decodable: {path}")
    return image


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    try:
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        # Do not leave an incomplete metadata temp file after a handled error.
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def atomic_write_json(path: Path, value: Any) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    atomic_write_bytes(path, payload)


def atomic_write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    try:
        with temporary.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def finite_float(value: Any) -> float | None:
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    return converted if math.isfinite(converted) else None


def optional_landmark_field(landmark: Any, field: str) -> float | None:
    try:
        if not landmark.HasField(field):
            return None
    except (AttributeError, ValueError):
        if getattr(landmark, field, None) is None:
            return None
    return finite_float(getattr(landmark, field, None))


def serialize_landmarks(landmarks: Any, names: list[str] | None = None) -> list[dict[str, Any]] | None:
    if landmarks is None:
        return None
    serialized: list[dict[str, Any]] = []
    for index, landmark in enumerate(landmarks.landmark):
        item: dict[str, Any] = {
            "index": index,
            "x": finite_float(landmark.x),
            "y": finite_float(landmark.y),
            "z": finite_float(landmark.z),
        }
        if names is not None:
            item["name"] = names[index]
        for key in ("visibility", "presence"):
            value = optional_landmark_field(landmark, key)
            if value is not None:
                item[key] = value
        serialized.append(item)
    return serialized


def pose_upper_body(results: Any) -> list[dict[str, Any]] | None:
    pose = getattr(results, "pose_landmarks", None)
    if pose is None:
        return None
    pose_names = [entry.name for entry in mp.solutions.pose.PoseLandmark]
    output = []
    for index in UPPER_BODY_INDICES:
        point = pose.landmark[index]
        output.append({
            "index": index,
            "name": pose_names[index],
            "x": finite_float(point.x),
            "y": finite_float(point.y),
            "z": finite_float(point.z),
            "visibility": optional_landmark_field(point, "visibility"),
            "presence": optional_landmark_field(point, "presence"),
        })
    return output


def handedness_scores(results: Any) -> dict[str, float | None]:
    """Return only confidence scores actually provided by the result object."""
    scores: dict[str, float | None] = {"Left": None, "Right": None}
    for classification in getattr(results, "multi_handedness", []) or []:
        if not classification.classification:
            continue
        best = max(classification.classification, key=lambda item: item.score)
        if best.label in scores and math.isfinite(float(best.score)):
            scores[best.label] = float(best.score)
    return scores


def draw_overlay(image: np.ndarray, results: Any) -> np.ndarray:
    drawing = mp.solutions.drawing_utils
    styles = mp.solutions.drawing_styles
    if results.pose_landmarks:
        body_connections = {
            edge for edge in mp.solutions.pose.POSE_CONNECTIONS
            if edge[0] in UPPER_BODY_INDICES and edge[1] in UPPER_BODY_INDICES
        }
        drawing.draw_landmarks(
            image, results.pose_landmarks, body_connections,
            landmark_drawing_spec=styles.get_default_pose_landmarks_style(),
        )
    anatomical = normalize_holistic_hands(
        results.left_hand_landmarks,
        results.right_hand_landmarks,
        mirrored_input=False,
    )
    for hand in (anatomical.anatomical_left_hand, anatomical.anatomical_right_hand):
        if hand:
            drawing.draw_landmarks(
                image, hand, mp.solutions.hands.HAND_CONNECTIONS,
                styles.get_default_hand_landmarks_style(),
                styles.get_default_hand_connections_style(),
            )
    return image


def prepare_inputs(
    inventory: list[dict[str, str]],
    summaries: list[dict[str, str]],
    frame_rows: list[dict[str, str]],
    *,
    expected_video_count: int = EXPECTED_VIDEO_COUNT,
    require_files: bool = True,
) -> tuple[list[dict[str, str]], dict[str, list[dict[str, str]]]]:
    """Fail closed unless the exact approved 492 videos and frame rows reconcile."""
    if len(inventory) != expected_video_count or len(summaries) != expected_video_count:
        raise ValueError(f"Expected {expected_video_count} approved inventory and summary rows; got {len(inventory)} and {len(summaries)}")

    inventory_by_path: dict[str, dict[str, str]] = {}
    for row in inventory:
        path = row.get("Full video path", "")
        label = row.get("Workbook sentence label (original)", "")
        if not path or not label:
            raise ValueError("Approved inventory contains a blank video path or sentence label")
        key = normalized_path(path)
        if key in inventory_by_path:
            raise ValueError(f"Duplicate approved inventory path: {path}")
        inventory_by_path[key] = row

    video_by_id: dict[str, dict[str, str]] = {}
    summary_path_keys: set[str] = set()
    for row in summaries:
        video_id = row.get("Video ID", "")
        source_path = row.get("Full source video path", "")
        label = row.get("Sentence label (exact source value)", "")
        if not video_id or not re.fullmatch(r"[A-Za-z0-9_-]+", video_id):
            raise ValueError(f"Missing or unsafe video ID in summary: {video_id!r}")
        if video_id in video_by_id:
            raise ValueError(f"Duplicate video ID in processing summary: {video_id}")
        key = normalized_path(source_path)
        annotation = inventory_by_path.get(key)
        if annotation is None:
            raise ValueError(f"Processing summary path is not in approved inventory: {source_path}")
        if annotation.get("Video workbook path match status") != "EXACT relative path match":
            raise ValueError(f"Video is not an exact workbook path match: {source_path}")
        if annotation.get("Annotation entry count for normalized full path") != "1":
            raise ValueError(f"Approved inventory path does not have exactly one annotation entry: {source_path}")
        if annotation["Workbook sentence label (original)"] != label:
            raise ValueError(f"Exact sentence-label mismatch for {source_path!r}")
        if key in summary_path_keys:
            raise ValueError(f"Duplicate normalized summary path: {source_path}")
        summary_path_keys.add(key)
        # Carry audited annotation-source facts into frame records without
        # changing their raw source values or deriving labels.
        row["_annotation_workbook_path_original"] = annotation.get("Workbook file path (original)", "")
        row["_annotation_file_size_kb"] = annotation.get("File size (KB)", "")
        row["_annotation_resolution"] = annotation.get("Resolution", "")
        row["_annotation_codec"] = annotation.get("Codec", "")
        row["_annotation_fps"] = annotation.get("FPS", "")
        row["_annotation_entry_count"] = annotation.get("Annotation entry count for normalized full path", "")
        video_by_id[video_id] = row

    if summary_path_keys != set(inventory_by_path):
        raise ValueError("Approved inventory and processing-summary path sets differ")

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    seen_frames: set[tuple[str, int]] = set()
    frame_paths: set[str] = set()
    for row in frame_rows:
        video_id = row.get("Video ID", "")
        if video_id not in video_by_id:
            raise ValueError(f"Frame manifest contains an unapproved video ID: {video_id}")
        summary = video_by_id[video_id]
        if row.get("Sentence label (exact source value)") != summary["Sentence label (exact source value)"]:
            raise ValueError(f"Frame-manifest label differs from approved label for {video_id}")
        if normalized_path(row.get("Full source video path", "")) != normalized_path(summary["Full source video path"]):
            raise ValueError(f"Frame-manifest video path differs from approved path for {video_id}")
        try:
            sample_index = int(row["Frame sample index"])
            timestamp = float(row["Video-relative source timestamp (seconds)"])
            duration = float(summary["Video duration (seconds)"])
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"Invalid frame index/timestamp/duration for {video_id}: {exc}") from exc
        key = (video_id, sample_index)
        if key in seen_frames:
            raise ValueError(f"Duplicate frame sample index: {key}")
        seen_frames.add(key)
        output_frame_path = row.get("Frame output path", "")
        if not output_frame_path:
            raise ValueError(f"Missing extracted-frame path for {key}")
        frame_key = normalized_path(output_frame_path)
        if frame_key in frame_paths:
            raise ValueError(f"Duplicate extracted-frame path in manifest: {output_frame_path}")
        frame_paths.add(frame_key)
        if row.get("Frame processing status") != "SUCCESS":
            raise ValueError(f"Pre-extracted frame is not successful for {key}: {row.get('Frame processing status')}")
        if not math.isfinite(timestamp) or not 0 <= timestamp <= duration + 1e-6:
            raise ValueError(f"Frame timestamp outside video duration for {key}")
        if require_files and not Path(output_frame_path).is_file():
            raise FileNotFoundError(f"Extracted frame is missing: {output_frame_path}")
        grouped[video_id].append(row)

    if set(grouped) != set(video_by_id):
        missing = sorted(set(video_by_id) - set(grouped))
        raise ValueError(f"Some approved videos have no frame-manifest rows: {missing[:10]}")

    ordered_videos = sorted(video_by_id.values(), key=lambda row: row["Video ID"].casefold())
    for summary in ordered_videos:
        video_id = summary["Video ID"]
        rows = sorted(grouped[video_id], key=lambda row: int(row["Frame sample index"]))
        expected_count = int(summary["Extracted sampled frame count"])
        indices = [int(row["Frame sample index"]) for row in rows]
        if len(rows) != expected_count or indices != list(range(expected_count)):
            raise ValueError(f"Frame rows/count/index sequence mismatch for {video_id}: got {len(rows)}, expected {expected_count}")
        timestamps = [float(row["Video-relative source timestamp (seconds)"]) for row in rows]
        if any(left > right for left, right in zip(timestamps, timestamps[1:])):
            raise ValueError(f"Frame timestamps are not ordered for {video_id}")
        grouped[video_id] = rows
    return ordered_videos, dict(grouped)


def make_frame_record(frame: dict[str, str], summary: dict[str, str], status: str, error: str | None,
                      left: list[dict[str, Any]] | None, right: list[dict[str, Any]] | None,
                      pose: list[dict[str, Any]] | None, scores: dict[str, float | None]) -> dict[str, Any]:
    left_ok, right_ok, pose_ok = left is not None, right is not None, pose is not None
    return {
        "video_id": summary["Video ID"],
        "sentence_label_exact": summary["Sentence label (exact source value)"],
        "source_video_path": summary["Full source video path"],
        "annotation_workbook_path_original": summary.get("_annotation_workbook_path_original", ""),
        "video_duration_seconds": float(summary["Video duration (seconds)"]),
        "video_resolution": summary.get("Resolution (audited)", ""),
        "video_codec": summary.get("Codec (audited)", ""),
        "video_source_codec": summary.get("Source codec (FFprobe)", ""),
        "video_fps": summary.get("Source FPS (FFprobe)", ""),
        "video_file_size_kb": summary.get("_annotation_file_size_kb", ""),
        "annotation_resolution": summary.get("_annotation_resolution", ""),
        "annotation_codec": summary.get("_annotation_codec", ""),
        "annotation_fps": summary.get("_annotation_fps", ""),
        "annotation_entry_count": summary.get("_annotation_entry_count", ""),
        "frame_sample_index": int(frame["Frame sample index"]),
        "original_decoded_frame_index": int(frame["Original decoded frame index"]),
        "sampling_target_timestamp_seconds": finite_float(frame.get("Sampling target timestamp (seconds)")),
        "video_relative_timestamp_seconds": float(frame["Video-relative source timestamp (seconds)"]),
        "absolute_timestamp_seconds": finite_float(frame.get("Absolute source timestamp (seconds)")),
        "timestamp_source": frame.get("Timestamp source", ""),
        "source_pts": frame.get("Original source PTS", ""),
        "source_packet_duration_seconds": finite_float(frame.get("Source packet duration (seconds)")),
        "source_key_frame_flag": frame.get("Source key-frame flag", ""),
        "source_picture_type": frame.get("Source picture type", ""),
        "source_frame_path": frame["Frame output path"],
        "source_frame_width": int(frame["Source frame width"]),
        "source_frame_height": int(frame["Source frame height"]),
        "frame_width": int(frame["Extracted frame width"]),
        "frame_height": int(frame["Extracted frame height"]),
        "source_frame_processing_status": frame.get("Frame processing status", ""),
        "frame_status": status,
        "error_message": error,
        "left_hand_detected": left_ok,
        "left_hand_handedness_confidence": scores["Left"] if left_ok else None,
        "left_hand_landmarks": left,
        "right_hand_detected": right_ok,
        "right_hand_handedness_confidence": scores["Right"] if right_ok else None,
        "right_hand_landmarks": right,
        "upper_body_pose_detected": pose_ok,
        "upper_body_pose_landmarks": pose,
    }


def validate_record_schema(record: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for array_key, flag_key, expected_size in (
        ("left_hand_landmarks", "left_hand_detected", 21),
        ("right_hand_landmarks", "right_hand_detected", 21),
        ("upper_body_pose_landmarks", "upper_body_pose_detected", 14),
    ):
        array = record.get(array_key)
        flag = record.get(flag_key)
        if not isinstance(flag, bool) or flag != (array is not None):
            errors.append(f"{flag_key} disagrees with {array_key}")
        if array is None:
            continue
        if not isinstance(array, list) or len(array) != expected_size:
            errors.append(f"{array_key} must contain exactly {expected_size} points")
            continue
        for index, point in enumerate(array):
            if not isinstance(point, dict) or point.get("index") != (index if expected_size == 21 else index + 11):
                errors.append(f"{array_key} point index/order error at {index}")
                continue
            for coordinate in ("x", "y", "z"):
                if coordinate not in point:
                    errors.append(f"{array_key}[{index}] is missing coordinate {coordinate}")

    status = record.get("frame_status")
    allowed_statuses = {"SUCCESS", "FRAME_READ_FAILED", "HOLISTIC_INITIALIZATION_FAILED", "MEDIAPIPE_PROCESSING_FAILED"}
    if status not in allowed_statuses:
        errors.append(f"unknown frame processing status: {status!r}")
    if status != "SUCCESS":
        if any(record.get(key) is not None for key in ("left_hand_landmarks", "right_hand_landmarks", "upper_body_pose_landmarks")):
            errors.append("failed frame status must not contain landmark arrays")
        if not record.get("error_message"):
            errors.append("failed frame status is missing its error message")
    return errors


def validate_video_records(records: list[dict[str, Any]], summary: dict[str, str], frames: list[dict[str, str]]) -> None:
    expected = {int(row["Frame sample index"]): row for row in frames}
    found: dict[int, dict[str, Any]] = {}
    for record in records:
        try:
            index = int(record["frame_sample_index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid frame_sample_index in {summary['Video ID']}: {exc}") from exc
        if index in found:
            raise ValueError(f"Duplicate JSONL key {(summary['Video ID'], index)}")
        found[index] = record
    if set(found) != set(expected):
        raise ValueError(f"Frame-key set mismatch for {summary['Video ID']}")
    for index, record in found.items():
        source = expected[index]
        checks = (
            (record.get("video_id"), summary["Video ID"], "video_id"),
            (record.get("sentence_label_exact"), summary["Sentence label (exact source value)"], "exact label"),
            (record.get("source_video_path"), summary["Full source video path"], "exact source path"),
            (record.get("original_decoded_frame_index"), int(source["Original decoded frame index"]), "original frame index"),
            (record.get("source_frame_path"), source["Frame output path"], "frame output path"),
            (record.get("source_pts"), source.get("Original source PTS", ""), "PTS"),
            (record.get("source_key_frame_flag"), source.get("Source key-frame flag", ""), "key-frame flag"),
            (record.get("source_picture_type"), source.get("Source picture type", ""), "picture type"),
            (record.get("source_frame_width"), int(source["Source frame width"]), "source frame width"),
            (record.get("source_frame_height"), int(source["Source frame height"]), "source frame height"),
            (record.get("frame_width"), int(source["Extracted frame width"]), "extracted frame width"),
            (record.get("frame_height"), int(source["Extracted frame height"]), "extracted frame height"),
            (record.get("source_frame_processing_status"), source.get("Frame processing status", ""), "source frame status"),
        )
        for actual, wanted, name in checks:
            if actual != wanted:
                raise ValueError(f"{name} mismatch for {(summary['Video ID'], index)}")
        try:
            actual_timestamp = float(record["video_relative_timestamp_seconds"])
            expected_timestamp = float(source["Video-relative source timestamp (seconds)"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid timestamp for {(summary['Video ID'], index)}") from exc
        if not math.isfinite(actual_timestamp) or abs(actual_timestamp - expected_timestamp) > 1e-8:
            raise ValueError(f"Timestamp mismatch for {(summary['Video ID'], index)}")
        if record.get("absolute_timestamp_seconds") is not None:
            expected_absolute = source.get("Absolute source timestamp (seconds)", "")
            if expected_absolute and abs(float(record["absolute_timestamp_seconds"]) - float(expected_absolute)) > 1e-8:
                raise ValueError(f"Absolute timestamp mismatch for {(summary['Video ID'], index)}")
        target = source.get("Sampling target timestamp (seconds)", "")
        if target and record.get("sampling_target_timestamp_seconds") is not None:
            if abs(float(record["sampling_target_timestamp_seconds"]) - float(target)) > 1e-8:
                raise ValueError(f"Sampling target timestamp mismatch for {(summary['Video ID'], index)}")
        packet_duration = source.get("Source packet duration (seconds)", "")
        if packet_duration and record.get("source_packet_duration_seconds") is not None:
            if abs(float(record["source_packet_duration_seconds"]) - float(packet_duration)) > 1e-8:
                raise ValueError(f"Source packet duration mismatch for {(summary['Video ID'], index)}")
        if record.get("timestamp_source") != source.get("Timestamp source", ""):
            raise ValueError(f"Timestamp source mismatch for {(summary['Video ID'], index)}")
        for field, source_field in (
            ("video_duration_seconds", "Video duration (seconds)"),
            ("video_resolution", "Resolution (audited)"),
            ("video_codec", "Codec (audited)"),
            ("video_source_codec", "Source codec (FFprobe)"),
            ("video_fps", "Source FPS (FFprobe)"),
        ):
            if record.get(field) != (float(summary[source_field]) if field == "video_duration_seconds" else summary.get(source_field, "")):
                raise ValueError(f"Video metadata mismatch ({field}) for {(summary['Video ID'], index)}")
        for field, source_field in (
            ("annotation_workbook_path_original", "_annotation_workbook_path_original"),
            ("video_file_size_kb", "_annotation_file_size_kb"),
            ("annotation_resolution", "_annotation_resolution"),
            ("annotation_codec", "_annotation_codec"),
            ("annotation_fps", "_annotation_fps"),
            ("annotation_entry_count", "_annotation_entry_count"),
        ):
            if record.get(field) != summary.get(source_field, ""):
                raise ValueError(f"Annotation metadata mismatch ({field}) for {(summary['Video ID'], index)}")
        schema_errors = validate_record_schema(record)
        if schema_errors:
            raise ValueError(f"Invalid landmark schema for {(summary['Video ID'], index)}: {schema_errors[0]}")


def write_video_shard(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def commit_video_shard(temporary_directory: Path, records_path: Path, records: list[dict[str, Any]],
                       video_id: str, committed_directory: Path) -> str:
    """Write a digest sidecar, then atomically rename the complete shard directory."""
    if committed_directory.exists():
        raise FileExistsError(f"Refusing to replace committed shard: {committed_directory}")
    digest = sha256_file(records_path)
    atomic_write_json(temporary_directory / "shard_integrity.json", {
        "schema_version": 1,
        "video_id": video_id,
        "record_count": len(records),
        "sha256": digest,
    })
    os.replace(temporary_directory, committed_directory)
    return digest


def load_committed_shard(directory: Path, expected_video_id: str) -> list[dict[str, Any]]:
    """Verify the atomically committed shard and its integrity sidecar."""
    records_path = directory / "records.jsonl"
    integrity_path = directory / "shard_integrity.json"
    if not directory.is_dir() or not records_path.is_file() or not integrity_path.is_file():
        raise ValueError(f"Committed shard is incomplete: {directory}")
    try:
        integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Shard integrity metadata is unreadable: {integrity_path}: {exc}") from exc
    if integrity.get("schema_version") != 1 or integrity.get("video_id") != expected_video_id:
        raise ValueError(f"Shard integrity metadata does not match {expected_video_id}: {integrity_path}")
    actual_digest = sha256_file(records_path)
    if integrity.get("sha256") != actual_digest:
        raise ValueError(f"Committed shard SHA-256 mismatch: {records_path}")
    records = load_shard(records_path)
    if integrity.get("record_count") != len(records):
        raise ValueError(f"Committed shard record count mismatch: {records_path}")
    return records


def assemble_final_jsonl(shard_paths: list[Path], final_path: Path, validator: Any) -> None:
    """Atomically publish a merged JSONL only after the supplied audit passes."""
    if final_path.exists():
        raise FileExistsError(f"Refusing to replace finalized JSONL: {final_path}")
    temporary = final_path.with_name(f".{final_path.name}.{uuid.uuid4().hex}.partial")
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        for shard_path in shard_paths:
            with shard_path.open(encoding="utf-8") as shard:
                for line in shard:
                    stream.write(line if line.endswith("\n") else line + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    validator(temporary)
    if final_path.exists():
        raise FileExistsError(f"Refusing to replace finalized JSONL: {final_path}")
    os.replace(temporary, final_path)


def load_shard(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {line_number}: {exc}") from exc
    return records


def frame_failure_record(frame: dict[str, str], summary: dict[str, str], status: str, error: str) -> dict[str, Any]:
    return make_frame_record(frame, summary, status, error, None, None, None, {"Left": None, "Right": None})


def process_video(
    summary: dict[str, str],
    frames: list[dict[str, str]],
    temporary_shard: Path,
    overlay_root: Path,
) -> tuple[str, list[dict[str, Any]]]:
    video_errors: list[str] = []
    video_level_errors: list[str] = []
    records: list[dict[str, Any]] = []
    overlay_positions = {0, len(frames) // 2, len(frames) - 1}
    video_id = summary["Video ID"]
    temp_overlay_dir = overlay_root / f".{video_id}.{uuid.uuid4().hex}.partial"
    temp_overlay_dir.mkdir(parents=True, exist_ok=False)
    holistic = None
    init_error: str | None = None
    try:
        try:
            holistic = mp.solutions.holistic.Holistic(**HOLISTIC_CONFIG)
        except Exception as exc:
            init_error = f"{type(exc).__name__}: {exc}"
            video_errors.append(f"Holistic initialization failed: {init_error}")

        for position, frame in enumerate(frames):
            image: np.ndarray | None = None
            results = None
            try:
                image = read_verified_frame(frame)
                if init_error:
                    raise RuntimeError(f"Holistic initialization failed: {init_error}")
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = holistic.process(rgb)
                hands = normalize_holistic_hands(
                    results.left_hand_landmarks,
                    results.right_hand_landmarks,
                    mirrored_input=False,
                )
                left = serialize_landmarks(hands.anatomical_left_hand)
                right = serialize_landmarks(hands.anatomical_right_hand)
                pose = pose_upper_body(results)
                record = make_frame_record(
                    frame, summary, "SUCCESS", None, left, right, pose, handedness_scores(results)
                )
                if position in overlay_positions:
                    try:
                        overlay = draw_overlay(image.copy(), results)
                        overlay_name = f"sample_{int(frame['Frame sample index']):04d}.jpg"
                        if not cv2.imwrite(str(temp_overlay_dir / overlay_name), overlay):
                            raise OSError(f"Could not write overlay {overlay_name}")
                        del overlay
                    except Exception as exc:
                        record["overlay_error"] = f"{type(exc).__name__}: {exc}"
            except FrameInputChangedError:
                raise
            except Exception as exc:
                status = "FRAME_READ_FAILED" if isinstance(exc, OSError) else (
                    "HOLISTIC_INITIALIZATION_FAILED" if init_error else "MEDIAPIPE_PROCESSING_FAILED"
                )
                message = f"{type(exc).__name__}: {exc}"
                video_errors.append(f"Frame {frame['Frame sample index']}: {message}")
                record = frame_failure_record(frame, summary, status, message)
            finally:
                if image is not None:
                    del image

            records.append(record)
    finally:
        if holistic is not None:
            try:
                holistic.close()
            except Exception as exc:
                video_level_errors.append(f"Holistic close failed: {type(exc).__name__}: {exc}")

    if video_level_errors and records:
        records[-1]["video_level_errors"] = video_level_errors
    write_video_shard(temporary_shard, records)
    # Promote previews only after all records were written to a complete shard.
    if temp_overlay_dir.exists():
        final_overlay_dir = overlay_root / video_id
        if not final_overlay_dir.exists():
            try:
                os.replace(temp_overlay_dir, final_overlay_dir)
            except OSError:
                pass
    video_errors.extend(video_level_errors)
    return ("COMPLETED_WITH_ERRORS" if video_errors else "COMPLETED"), video_errors


def make_video_summary(summary: dict[str, str], frames: list[dict[str, str]], records: list[dict[str, Any]],
                       status: str, errors: list[str]) -> dict[str, Any]:
    n = len(records)
    left = sum(record["left_hand_detected"] for record in records)
    right = sum(record["right_hand_detected"] for record in records)
    pose = sum(record["upper_body_pose_detected"] for record in records)
    both = sum(record["left_hand_detected"] and record["right_hand_detected"] for record in records)
    neither = sum(not record["left_hand_detected"] and not record["right_hand_detected"] for record in records)
    process_success = sum(record["frame_status"] == "SUCCESS" for record in records)
    coordinate_counts = coordinate_statistics(records)
    return {
        "Video ID": summary["Video ID"],
        "Sentence label (exact source value)": summary["Sentence label (exact source value)"],
        "Full source video path": summary["Full source video path"],
        "Video duration (seconds)": summary["Video duration (seconds)"],
        "Resolution (audited)": summary["Resolution (audited)"],
        "Expected frames": len(frames),
        "Records written": n,
        "Frames processed successfully": process_success,
        "Processing failure frames": n - process_success,
        "Pose detections": pose,
        "Pose detection rate": pose / n if n else 0.0,
        "Anatomical left-hand detections": left,
        "Anatomical left-hand detection rate": left / n if n else 0.0,
        "Anatomical right-hand detections": right,
        "Anatomical right-hand detection rate": right / n if n else 0.0,
        "Both-hands frames": both,
        "Neither-hand frames": neither,
        "Invalid/non-finite coordinate values": coordinate_counts.get("invalid_or_nonfinite_coordinate_values", 0),
        "Finite out-of-frame x/y values": coordinate_counts.get("out_of_frame_xy_values", 0),
        "Video status": status,
        "Error messages": "\n".join(errors),
    }


def coordinate_statistics(records: Iterable[dict[str, Any]]) -> dict[str, int]:
    stats = Counter()
    for record in records:
        for key in ("left_hand_landmarks", "right_hand_landmarks", "upper_body_pose_landmarks"):
            for point in record.get(key) or []:
                for coordinate in ("x", "y", "z"):
                    value = point.get(coordinate)
                    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
                        stats["invalid_or_nonfinite_coordinate_values"] += 1
                    elif coordinate in ("x", "y") and not 0.0 <= float(value) <= 1.0:
                        stats["out_of_frame_xy_values"] += 1
    return dict(stats)


def summarize_dataset(video_rows: list[dict[str, Any]], coordinate_counts: dict[str, int], frame_total: int) -> list[str]:
    success = sum(int(row["Frames processed successfully"]) for row in video_rows)
    errors = sum(int(row["Processing failure frames"]) for row in video_rows)
    pose = sum(int(row["Pose detections"]) for row in video_rows)
    left = sum(int(row["Anatomical left-hand detections"]) for row in video_rows)
    right = sum(int(row["Anatomical right-hand detections"]) for row in video_rows)
    both = sum(int(row["Both-hands frames"]) for row in video_rows)
    neither = sum(int(row["Neither-hand frames"]) for row in video_rows)
    denominator = max(frame_total, 1)
    return [
        "# Full ISL-CSLRT Holistic extraction quality report", "",
        f"- Approved videos: {len(video_rows)}/{EXPECTED_VIDEO_COUNT}.",
        f"- Expected frame records: {frame_total}; written/reconciled frame records: {sum(int(row['Records written']) for row in video_rows)}.",
        f"- Frame inference successes: {success}/{denominator} ({success / denominator:.2%}); frame processing failures: {errors}.",
        f"- Pose detections: {pose}/{denominator} ({pose / denominator:.2%}).",
        f"- Anatomical left-hand detections: {left}/{denominator} ({left / denominator:.2%}).",
        f"- Anatomical right-hand detections: {right}/{denominator} ({right / denominator:.2%}).",
        f"- Both hands detected: {both}/{denominator} ({both / denominator:.2%}); neither detected: {neither}/{denominator} ({neither / denominator:.2%}).",
        f"- Invalid/non-finite coordinate values: {coordinate_counts.get('invalid_or_nonfinite_coordinate_values', 0)}.",
        f"- Finite normalized x/y values outside [0,1] (reported, not clipped): {coordinate_counts.get('out_of_frame_xy_values', 0)}.",
        "- Failed frame records are retained with explicit status, null landmarks, false detection flags, and error messages.",
        "- Missing detections were not interpolated. No confidence values were invented.",
        "- Anatomical hand outputs use `normalize_holistic_hands(..., mirrored_input=False)` for unmirrored offline frames.",
        "- The pose output is the pipeline's 14-point upper-body subset (pose indices 11-24).",
        "- Detection rates describe Holistic output presence, not annotation correctness or sign-level localization.",
        "",
    ]


def build_run_config(output_root: Path, frame_manifest_sha256: str) -> dict[str, Any]:
    sources = (
        ANNOTATED_INVENTORY, VIDEO_SUMMARY, FRAME_MANIFEST,
        Path(__file__).resolve(), Path(__file__).with_name("handedness.py"),
        Path(__file__).with_name("validate_isl_landmarks_full.py"),
    )
    payload: dict[str, Any] = {
        "run_name": "landmark_full_v1",
        "output_root": str(output_root),
        "approved_video_count": EXPECTED_VIDEO_COUNT,
        "annotation_source": "outputs/dataset_audit/split_feasibility/video_grouping_inventory.csv",
        "frame_source": "outputs/processed/isl_cslrt/frame_manifest.csv",
        "frame_content_manifest_sha256": frame_manifest_sha256,
        "source_hashes_sha256": {str(path.relative_to(REPO)): sha256_file(path) for path in sources},
        "mediapipe_version": mp.__version__,
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "python_version": sys.version,
        "model": "MediaPipe Solutions Holistic",
        "holistic": HOLISTIC_CONFIG,
        "handedness_normalization": {
            "output_convention": "person anatomical left/right",
            "mirrored_input": False,
            "helper": "preprocessing/video/handedness.py:normalize_holistic_hands",
            "rule": "unmirrored input preserves raw Holistic left/right fields; mirrored input swaps them",
        },
        "pose_indices": list(UPPER_BODY_INDICES),
        "frame_sampling": "Use every successful frame row from the existing 5 fps frame manifest; no additional sampling.",
        "schema_version": 2,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["run_fingerprint_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def ensure_resume_config(saved: dict[str, Any], current: dict[str, Any]) -> None:
    if saved != current:
        raise ValueError("Cannot resume: extraction settings, dependency versions, source files, or script hashes changed")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    output = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                output.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
    return output


def reconcile_final_jsonl(path: Path, videos: list[dict[str, str]], grouped: dict[str, list[dict[str, str]]]) -> list[dict[str, Any]]:
    by_id = {row["Video ID"]: row for row in videos}
    collected: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, int]] = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid final JSONL line {line_number}: {exc}") from exc
            video_id = record.get("video_id")
            if video_id not in by_id:
                raise ValueError(f"Final JSONL contains an unapproved video ID: {video_id}")
            try:
                frame_index = int(record["frame_sample_index"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid frame index on JSONL line {line_number}") from exc
            key = (video_id, frame_index)
            if key in seen:
                raise ValueError(f"Duplicate final JSONL record: {key}")
            seen.add(key)
            collected[video_id].append(record)
    if set(collected) != set(by_id):
        raise ValueError("Final JSONL video-ID set differs from the approved inventory")
    video_summaries = []
    for summary in videos:
        video_id = summary["Video ID"]
        records = collected[video_id]
        validate_video_records(records, summary, grouped[video_id])
        processing_errors = [
            f"Frame {row['frame_sample_index']} [{row['frame_status']}]: {row['error_message']}"
            for row in records if row["frame_status"] != "SUCCESS"
        ]
        processing_errors.extend(
            f"Frame {row['frame_sample_index']} overlay: {row['overlay_error']}"
            for row in records if row.get("overlay_error")
        )
        processing_errors.extend(
            message
            for row in records for message in (row.get("video_level_errors") or [])
        )
        video_status = "COMPLETED_WITH_ERRORS" if processing_errors else "COMPLETED"
        video_summaries.append(make_video_summary(summary, grouped[video_id], records, video_status, processing_errors))
    if len(seen) != sum(len(rows) for rows in grouped.values()):
        raise ValueError("Final JSONL total record count differs from the frame manifest")
    return video_summaries


def write_error_report(path: Path, video_rows: list[dict[str, Any]]) -> None:
    fields = ["Video ID", "Sentence label (exact source value)", "Full source video path", "Error messages"]
    rows = [row for row in video_rows if row["Error messages"]]
    atomic_write_csv(path, fields, rows)


def errors_from_records(records: list[dict[str, Any]]) -> list[str]:
    errors = [
        f"Frame {row['frame_sample_index']} [{row['frame_status']}]: {row['error_message']}"
        for row in records if row.get("frame_status") != "SUCCESS"
    ]
    errors.extend(
        f"Frame {row['frame_sample_index']} overlay: {row['overlay_error']}"
        for row in records if row.get("overlay_error")
    )
    errors.extend(message for row in records for message in (row.get("video_level_errors") or []))
    return errors


def write_final_artifacts(output_root: Path, final_path: Path,
                          reconciled_summaries: list[dict[str, Any]], frame_total: int) -> None:
    atomic_write_csv(output_root / "video_summary.csv", list(reconciled_summaries[0]), reconciled_summaries)
    write_error_report(output_root / "processing_errors.csv", reconciled_summaries)
    with final_path.open(encoding="utf-8") as stream:
        final_records = (json.loads(line) for line in stream if line.strip())
        coordinate_counts = coordinate_statistics(final_records)
    report = summarize_dataset(reconciled_summaries, coordinate_counts, frame_total)
    atomic_write_bytes(output_root / "dataset_quality_report.md", "\n".join(report).encode("utf-8"))
    readme = """# Full ISL-CSLRT Holistic extraction

This output contains landmarks for only the 492 exact-path annotation-mapped videos. The pipeline reads all successful sampled frames from `outputs/processed/isl_cslrt/frame_manifest.csv`; it does not modify those frames or decode source videos.

## Run or resume

From the repository root in PowerShell:

```powershell
.venv\\Scripts\\python.exe preprocessing\\video\\extract_isl_landmarks_full.py
.venv\\Scripts\\python.exe preprocessing\\video\\extract_isl_landmarks_full.py --resume
```

The first command refuses a non-empty output directory. `frame_content_manifest.json` stores SHA-256, byte size, ID, index, and path for each approved JPG. Resume rehashes and decode-checks every frame against that manifest before accepting any shard. This full rehash is intentional: metadata-only shortcuts cannot reliably detect changed bytes. Frames are hashed again from the exact bytes decoded for inference to catch changes between preflight and processing.

`run_config.json` fingerprints extraction settings, dependency versions, inventory/summary/frame-manifest files, the frame-content manifest, and the extractor, validator, and handedness-helper scripts. Committed shards live in atomic per-video directories with `records.jsonl` and `shard_integrity.json`; resume verifies each shard digest before reuse. A merge is written to a uniquely named `.partial` file and retained if interrupted. The final filename is published only after reconciliation. `video_progress.json` stores the final JSONL digest after successful finalization.

## Independently validate the finalized JSONL

```powershell
.venv\\Scripts\\python.exe preprocessing\\video\\validate_isl_landmarks_full.py
```

`per_frame_landmarks.jsonl` stores one record for every sampled frame. `video_summary.csv` reports per-video detection and coordinate quality statistics; `dataset_quality_report.md` reports dataset totals; `processing_errors.csv` lists failed frames/videos. The `staging/video_shards` directory is the resumable video-level checkpoint and is retained after finalization.

Hand fields are anatomical sides: the shared helper swaps raw fields only for mirrored input. These offline frames are unmirrored and pass `mirrored_input=False`. Missing detections remain null; no landmarks or confidence values are invented.
"""
    atomic_write_bytes(output_root / "README.md", readme.encode("utf-8"))


def load_validated_inputs(require_files: bool = True) -> tuple[list[dict[str, str]], dict[str, list[dict[str, str]]], int]:
    inventory = read_csv(ANNOTATED_INVENTORY)
    summaries = read_csv(VIDEO_SUMMARY)
    frames = read_csv(FRAME_MANIFEST)
    videos, grouped = prepare_inputs(inventory, summaries, frames, require_files=require_files)
    expected_total = sum(len(rows) for rows in grouped.values())
    return videos, grouped, expected_total


def run(output_root: Path, resume: bool) -> int:
    output_root = output_root.resolve()
    try:
        output_root.relative_to(DATA_ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"Output directory must be inside {DATA_ROOT}") from exc
    if output_root == DATA_ROOT.resolve():
        raise ValueError("Output directory cannot be the processed dataset root")
    protected = (
        DATA_ROOT / "landmark_pilot",
        DATA_ROOT / "landmark_pilot_30",
        DATA_ROOT / "landmark_pilot_handedness_v2",
    )
    if any(output_root == path.resolve() or path.resolve() in output_root.parents for path in protected):
        raise ValueError("Output directory overlaps an existing pilot output; choose a separate full-run directory")

    nonempty = output_root.exists() and any(output_root.iterdir())
    if nonempty and not resume:
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_root}; pass --resume to continue this run")
    if resume and not nonempty:
        raise FileNotFoundError("Cannot resume: output directory does not exist or is empty")

    videos, grouped, expected_frame_total = load_validated_inputs()
    config_path = output_root / RUN_CONFIG_NAME
    frame_manifest_path = output_root / FRAME_HASH_MANIFEST_NAME
    if resume:
        if not config_path.is_file() or not frame_manifest_path.is_file():
            raise ValueError("Cannot resume: run_config.json or frame_content_manifest.json is missing")
        try:
            saved_config = json.loads(config_path.read_text(encoding="utf-8"))
            saved_frame_manifest = json.loads(frame_manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot resume: saved run metadata is unreadable: {exc}") from exc
        saved_manifest_digest = saved_frame_manifest.get("manifest_sha256", "")
        run_config = build_run_config(output_root, saved_manifest_digest)
        ensure_resume_config(saved_config, run_config)
        frame_hashes = validate_frame_content_manifest(saved_frame_manifest, grouped)
    else:
        saved_frame_manifest = frame_content_manifest(grouped)
        frame_hashes = {
            (row["video_id"], int(row["frame_sample_index"])): row["sha256"]
            for row in saved_frame_manifest["entries"]
        }
        run_config = build_run_config(output_root, saved_frame_manifest["manifest_sha256"])

    for video_id, rows in grouped.items():
        for row in rows:
            row["_expected_frame_sha256"] = frame_hashes[(video_id, int(row["Frame sample index"]))]

    final_path = output_root / FINAL_JSONL_NAME
    if resume and final_path.exists():
        # A finalized file is accepted only after shard and full JSONL reconciliation.
        reconciled = reconcile_final_jsonl(final_path, videos, grouped)
        shard_dir = output_root / SHARDS_DIR_NAME
        shard_paths = [shard_dir / summary["Video ID"] / "records.jsonl" for summary in videos]
        for summary in videos:
            shard = load_committed_shard(shard_dir / summary["Video ID"], summary["Video ID"])
            validate_video_records(shard, summary, grouped[summary["Video ID"]])
        if sha256_file(final_path) != sha256_concatenated_files(shard_paths):
            raise ValueError("Final JSONL digest differs from the validated committed shard sequence")
        write_final_artifacts(output_root, final_path, reconciled, expected_frame_total)
        atomic_write_json(output_root / STATE_NAME, {
            "run_fingerprint_sha256": run_config["run_fingerprint_sha256"],
            "completed_video_ids": sorted(row["Video ID"] for row in reconciled),
            "completed_video_count": len(reconciled), "expected_video_count": len(videos),
            "final_jsonl": FINAL_JSONL_NAME, "final_record_count": expected_frame_total,
            "final_jsonl_sha256": sha256_file(final_path), "finalized": True,
        })
        print(f"Existing finalized JSONL is valid ({len(reconciled)} videos); ancillary reports refreshed without appending records.")
        return 0

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / SHARDS_DIR_NAME).mkdir(parents=True, exist_ok=True)
    (output_root / TEMP_SHARDS_DIR_NAME).mkdir(parents=True, exist_ok=True)
    (output_root / "overlays").mkdir(parents=True, exist_ok=True)
    if not resume:
        atomic_write_json(frame_manifest_path, saved_frame_manifest)
        atomic_write_json(config_path, run_config)

    shards_dir = output_root / SHARDS_DIR_NAME
    temporary_shards = output_root / TEMP_SHARDS_DIR_NAME
    state_path = output_root / STATE_NAME
    completed: dict[str, dict[str, Any]] = {}
    expected_ids = {row["Video ID"] for row in videos}
    unexpected = {path.name for path in shards_dir.iterdir()} - expected_ids
    if unexpected:
        raise ValueError(f"Unexpected committed shard entries found: {sorted(unexpected)[:10]}")

    for video_number, summary in enumerate(videos, 1):
        video_id = summary["Video ID"]
        shard_dir = shards_dir / video_id
        frames = grouped[video_id]
        if shard_dir.exists():
            records = load_committed_shard(shard_dir, video_id)
            validate_video_records(records, summary, frames)
            processing_errors = errors_from_records(records)
            completed[video_id] = make_video_summary(
                summary, frames, records,
                "COMPLETED_WITH_ERRORS" if processing_errors else "COMPLETED", processing_errors,
            )
            continue

        temporary_directory = temporary_shards / f"{video_id}.{uuid.uuid4().hex}.partial"
        temporary_directory.mkdir(parents=True, exist_ok=False)
        temporary_shard = temporary_directory / "records.jsonl"
        try:
            status, errors = process_video(summary, frames, temporary_shard, output_root / "overlays")
            records = load_shard(temporary_shard)
            validate_video_records(records, summary, frames)
            commit_video_shard(temporary_directory, temporary_shard, records, video_id, shard_dir)
            record_errors = errors_from_records(records) or errors
            effective_status = "COMPLETED_WITH_ERRORS" if record_errors else "COMPLETED"
            completed[video_id] = make_video_summary(summary, frames, records, effective_status, record_errors)
            atomic_write_json(state_path, {
                "run_fingerprint_sha256": run_config["run_fingerprint_sha256"],
                "completed_video_ids": sorted(completed), "completed_video_count": len(completed),
                "expected_video_count": len(videos), "last_completed_video_id": video_id,
            })
            atomic_write_csv(
                output_root / "video_progress.csv",
                ["Video ID", "Video status", "Expected frames", "Records written", "Error messages"],
                [{"Video ID": row["Video ID"], "Video status": row["Video status"],
                  "Expected frames": row["Expected frames"], "Records written": row["Records written"],
                  "Error messages": row["Error messages"]}
                 for row in sorted(completed.values(), key=lambda item: item["Video ID"].casefold())],
            )
            print(f"[{video_number}/{len(videos)}] {video_id}: {status} ({len(frames)} frame records)", flush=True)
        except KeyboardInterrupt:
            print(f"Interrupted during {video_id}. Committed shards remain resumable; no final JSONL was published.", file=sys.stderr)
            return 130

    if set(completed) != expected_ids:
        raise RuntimeError("Not all approved videos have validated committed shards; final JSONL not created")

    atomic_write_json(state_path, {
        "run_fingerprint_sha256": run_config["run_fingerprint_sha256"],
        "completed_video_ids": sorted(completed), "completed_video_count": len(completed),
        "expected_video_count": len(videos), "finalization_status": "MERGING", "finalized": False,
    })
    merged_summaries: list[dict[str, Any]] = []
    def validate_before_publish(path: Path) -> None:
        merged_summaries.extend(reconcile_final_jsonl(path, videos, grouped))
    try:
        assemble_final_jsonl(
            [shards_dir / summary["Video ID"] / "records.jsonl" for summary in videos],
            final_path,
            validate_before_publish,
        )
    except KeyboardInterrupt:
        atomic_write_json(state_path, {
            "run_fingerprint_sha256": run_config["run_fingerprint_sha256"],
            "completed_video_ids": sorted(completed), "completed_video_count": len(completed),
            "expected_video_count": len(videos), "finalized": False,
            "merge_interrupted": True,
            "merge_partials": sorted(path.name for path in output_root.glob(f".{FINAL_JSONL_NAME}.*.partial")),
        })
        print("Interrupted during final merge. No finalized JSONL was published; partial merge retained for diagnosis.", file=sys.stderr)
        return 130

    write_final_artifacts(output_root, final_path, merged_summaries, expected_frame_total)
    atomic_write_json(state_path, {
        "run_fingerprint_sha256": run_config["run_fingerprint_sha256"],
        "completed_video_ids": sorted(completed), "completed_video_count": len(completed),
        "expected_video_count": len(videos), "final_jsonl": FINAL_JSONL_NAME,
        "final_record_count": expected_frame_total,
        "final_jsonl_sha256": sha256_file(final_path), "finalized": True,
    })
    print(f"Finalized {FINAL_JSONL_NAME}: {expected_frame_total} records across {len(videos)} approved videos.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--resume", action="store_true", help="Resume only if the existing run fingerprint matches.")
    args = parser.parse_args()
    try:
        return run(args.output_root, args.resume)
    except KeyboardInterrupt:
        print("Interrupted. Committed video shards remain resumable; final JSONL is not published until reconciliation.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Extraction stopped safely: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Independent read-only validation of finalized full-extraction JSONL.

This script does not import the extractor and does not run MediaPipe. It checks
the finalized records against the approved annotation inventory, video summary,
and original frame manifest, then prints a validation report.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO / "outputs" / "processed" / "isl_cslrt"
INVENTORY = REPO / "outputs" / "dataset_audit" / "split_feasibility" / "video_grouping_inventory.csv"
VIDEO_SUMMARY = DATA_ROOT / "video_processing_summary.csv"
FRAME_MANIFEST = DATA_ROOT / "frame_manifest.csv"
DEFAULT_OUTPUT = DATA_ROOT / "landmark_full_v1"
EXPECTED_VIDEOS = 492
STATE_NAME = "video_progress.json"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def path_key(value: str) -> str:
    return os.path.normcase(os.path.normpath(value)).casefold()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_landmarks(record: dict[str, Any], counts: Counter[str], errors: list[str], warnings: list[str], key: str) -> None:
    for array_key, flag_key, expected in (
        ("left_hand_landmarks", "left_hand_detected", 21),
        ("right_hand_landmarks", "right_hand_detected", 21),
        ("upper_body_pose_landmarks", "upper_body_pose_detected", 14),
    ):
        values = record.get(array_key)
        flag = record.get(flag_key)
        if not isinstance(flag, bool) or flag != (values is not None):
            errors.append(f"{key}: {flag_key} does not match null/non-null array")
        if values is None:
            counts[f"{array_key}_missing"] += 1
            continue
        if not isinstance(values, list) or len(values) != expected:
            errors.append(f"{key}: {array_key} expected {expected} points")
            continue
        counts[f"{array_key}_detected"] += 1
        for i, point in enumerate(values):
            expected_index = i if expected == 21 else i + 11
            if not isinstance(point, dict) or point.get("index") != expected_index:
                errors.append(f"{key}: {array_key} landmark ordering mismatch at {i}")
                continue
            for coord in ("x", "y", "z"):
                value = point.get(coord)
                if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
                    counts["invalid_coordinate_values"] += 1
                    errors.append(f"{key}: {array_key}[{i}].{coord} must be numeric and finite")
                elif coord in ("x", "y") and not 0 <= float(value) <= 1:
                    counts["out_of_frame_xy_values"] += 1
                    warnings.append(f"{key}: {array_key}[{i}].{coord}={value} is outside normalized [0,1]")


def validate(output_root: Path) -> tuple[list[str], list[str], Counter[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    counts: Counter[str] = Counter()
    final_jsonl = output_root / "per_frame_landmarks.jsonl"
    state_path = output_root / STATE_NAME
    for required in (INVENTORY, VIDEO_SUMMARY, FRAME_MANIFEST, final_jsonl, state_path):
        if not required.is_file():
            raise FileNotFoundError(required)

    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unreadable finalization state: {exc}") from exc
    if not isinstance(state, dict):
        raise ValueError("Finalization state must be a JSON object")
    if state.get("finalized") is not True or state.get("final_jsonl") != final_jsonl.name:
        errors.append("Progress state does not mark this JSONL as finalized")
    if state.get("final_jsonl_sha256") != sha256_file(final_jsonl):
        errors.append("Final JSONL SHA-256 does not match finalized progress state")

    inventory = read_csv(INVENTORY)
    summaries = read_csv(VIDEO_SUMMARY)
    frames = read_csv(FRAME_MANIFEST)
    if len(inventory) != EXPECTED_VIDEOS or len(summaries) != EXPECTED_VIDEOS:
        errors.append(f"Expected {EXPECTED_VIDEOS} approved/in-summary videos; got {len(inventory)}/{len(summaries)}")

    approved: dict[str, dict[str, str]] = {}
    for row in inventory:
        key = path_key(row["Full video path"])
        if key in approved:
            errors.append(f"Duplicate approved path: {row['Full video path']}")
        if row.get("Video workbook path match status") != "EXACT relative path match":
            errors.append(f"Inventory path is not an exact workbook match: {row['Full video path']}")
        if row.get("Annotation entry count for normalized full path") != "1":
            errors.append(f"Inventory path does not have exactly one annotation entry: {row['Full video path']}")
        approved[key] = row

    by_id = {row["Video ID"]: row for row in summaries}
    if len(by_id) != len(summaries):
        errors.append("Duplicate Video ID in processing summary")
    approved_paths: set[str] = set()
    for row in summaries:
        key = path_key(row["Full source video path"])
        approved_paths.add(key)
        if not approved.get(key) or approved[key]["Workbook sentence label (original)"] != row["Sentence label (exact source value)"]:
            errors.append(f"Summary path/label does not match approved annotation: {row['Full source video path']}")
    if approved_paths != set(approved):
        errors.append("Approved inventory and processing-summary path sets differ")

    frame_by_key: dict[tuple[str, int], dict[str, str]] = {}
    for frame in frames:
        try:
            key = (frame["Video ID"], int(frame["Frame sample index"]))
        except (KeyError, ValueError):
            errors.append("Malformed frame-manifest ID/index")
            continue
        if key in frame_by_key:
            errors.append(f"Duplicate frame-manifest key: {key}")
        frame_by_key[key] = frame

    seen: set[tuple[str, int]] = set()
    records_per_video: Counter[str] = Counter()
    previous: dict[str, tuple[int, float]] = {}
    with final_jsonl.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                video_id = record["video_id"]
                sample_index = int(record["frame_sample_index"])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                errors.append(f"Malformed JSONL record at line {line_no}: {exc}")
                continue
            key = (video_id, sample_index)
            if key in seen:
                errors.append(f"Duplicate JSONL key: {key}")
            seen.add(key)
            records_per_video[video_id] += 1
            counts["records"] += 1
            summary = by_id.get(video_id)
            source = frame_by_key.get(key)
            if summary is None:
                errors.append(f"Unapproved JSONL video ID: {video_id}")
                continue
            if source is None:
                errors.append(f"JSONL key not in frame manifest: {key}")
                continue
            annotation = approved.get(path_key(summary["Full source video path"]), {})
            for actual, wanted, description in (
                (record.get("sentence_label_exact"), summary["Sentence label (exact source value)"], "exact sentence label"),
                (record.get("source_video_path"), summary["Full source video path"], "exact source video path"),
                (record.get("source_frame_path"), source["Frame output path"], "source frame path"),
                (record.get("original_decoded_frame_index"), int(source["Original decoded frame index"]), "original decoded frame index"),
                (record.get("source_pts"), source.get("Original source PTS", ""), "PTS"),
                (record.get("source_key_frame_flag"), source.get("Source key-frame flag", ""), "key-frame flag"),
                (record.get("source_picture_type"), source.get("Source picture type", ""), "picture type"),
                (record.get("frame_width"), int(source["Extracted frame width"]), "extracted width"),
                (record.get("frame_height"), int(source["Extracted frame height"]), "extracted height"),
                (record.get("source_frame_width"), int(source["Source frame width"]), "source width"),
                (record.get("source_frame_height"), int(source["Source frame height"]), "source height"),
                (record.get("source_frame_processing_status"), source.get("Frame processing status", ""), "source frame processing status"),
                (record.get("source_key_frame_flag"), source.get("Source key-frame flag", ""), "key-frame flag"),
                (record.get("source_picture_type"), source.get("Source picture type", ""), "picture type"),
                (record.get("annotation_workbook_path_original"), annotation.get("Workbook file path (original)", ""), "original workbook path"),
                (record.get("video_file_size_kb"), annotation.get("File size (KB)", ""), "source file size"),
                (record.get("annotation_resolution"), annotation.get("Resolution", ""), "annotation resolution"),
                (record.get("annotation_codec"), annotation.get("Codec", ""), "annotation codec"),
                (record.get("annotation_fps"), annotation.get("FPS", ""), "annotation FPS"),
                (record.get("annotation_entry_count"), annotation.get("Annotation entry count for normalized full path", ""), "annotation entry count"),
            ):
                if actual != wanted:
                    errors.append(f"{key}: {description} mismatch")
            try:
                timestamp = float(record["video_relative_timestamp_seconds"])
                expected_timestamp = float(source["Video-relative source timestamp (seconds)"])
                duration = float(summary["Video duration (seconds)"])
                if not math.isfinite(timestamp) or abs(timestamp - expected_timestamp) > 1e-8 or not 0 <= timestamp <= duration + 1e-6:
                    errors.append(f"{key}: timestamp mismatch or outside video duration")
                expected_absolute = source.get("Absolute source timestamp (seconds)", "")
                actual_absolute = record.get("absolute_timestamp_seconds")
                if expected_absolute and (actual_absolute is None or abs(float(actual_absolute) - float(expected_absolute)) > 1e-8):
                    errors.append(f"{key}: absolute timestamp mismatch")
                expected_target = source.get("Sampling target timestamp (seconds)", "")
                actual_target = record.get("sampling_target_timestamp_seconds")
                if expected_target and (actual_target is None or abs(float(actual_target) - float(expected_target)) > 1e-8):
                    errors.append(f"{key}: sampling target timestamp mismatch")
                packet_duration = source.get("Source packet duration (seconds)", "")
                actual_packet_duration = record.get("source_packet_duration_seconds")
                if packet_duration and (actual_packet_duration is None or abs(float(actual_packet_duration) - float(packet_duration)) > 1e-8):
                    errors.append(f"{key}: source packet duration mismatch")
                if record.get("timestamp_source") != source.get("Timestamp source", ""):
                    errors.append(f"{key}: timestamp source mismatch")
                for actual, wanted, description in (
                    (record.get("video_duration_seconds"), float(summary["Video duration (seconds)"]), "video duration"),
                    (record.get("video_resolution"), summary.get("Resolution (audited)", ""), "resolution"),
                    (record.get("video_codec"), summary.get("Codec (audited)", ""), "codec"),
                    (record.get("video_source_codec"), summary.get("Source codec (FFprobe)", ""), "source codec"),
                    (record.get("video_fps"), summary.get("Source FPS (FFprobe)", ""), "source FPS"),
                ):
                    if actual != wanted:
                        errors.append(f"{key}: {description} metadata mismatch")
                prior = previous.get(video_id)
                if prior and (sample_index <= prior[0] or timestamp < prior[1]):
                    errors.append(f"{key}: frame indices/timestamps not increasing")
                previous[video_id] = (sample_index, timestamp)
            except (KeyError, TypeError, ValueError):
                errors.append(f"{key}: invalid timestamp metadata")
            check_landmarks(record, counts, errors, warnings, f"{video_id}:{sample_index}")
            status = record.get("frame_status")
            if status == "SUCCESS":
                counts["processing_success"] += 1
            elif status in {"FRAME_READ_FAILED", "HOLISTIC_INITIALIZATION_FAILED", "MEDIAPIPE_PROCESSING_FAILED"}:
                counts["processing_failures"] += 1
                if not record.get("error_message"):
                    errors.append(f"{key}: failed frame has no error message")
                if any(record.get(field) is not None for field in ("left_hand_landmarks", "right_hand_landmarks", "upper_body_pose_landmarks")):
                    errors.append(f"{key}: failed frame contains landmark arrays")
            else:
                errors.append(f"{key}: invalid frame_status {status!r}")

    expected_keys = set(frame_by_key)
    if seen != expected_keys:
        errors.append(f"JSONL/frame-manifest key coverage differs: missing={len(expected_keys-seen)}, extra={len(seen-expected_keys)}")
    for video_id, summary in by_id.items():
        expected = int(summary["Extracted sampled frame count"])
        if records_per_video[video_id] != expected:
            errors.append(f"{video_id}: records={records_per_video[video_id]}, expected={expected}")

    if counts["records"] != len(frames):
        errors.append(f"Total JSONL records {counts['records']} != frame-manifest rows {len(frames)}")
    return errors, warnings, counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, help="Optional path for a Markdown validation report")
    args = parser.parse_args()
    errors, warnings, counts = validate(args.output_root.resolve())
    lines = [
        "Independent full-landmark output validation",
        f"JSONL records: {counts['records']}",
        f"Processing successes: {counts['processing_success']}",
        f"Processing failures: {counts['processing_failures']}",
        f"Pose detections: {counts['upper_body_pose_landmarks_detected']}",
        f"Anatomical left-hand detections: {counts['left_hand_landmarks_detected']}",
        f"Anatomical right-hand detections: {counts['right_hand_landmarks_detected']}",
        f"Invalid/non-finite coordinate values: {counts['invalid_coordinate_values']}",
        f"Finite out-of-frame x/y values: {counts['out_of_frame_xy_values']}",
        f"Validation errors: {len(errors)}",
        f"Validation warnings: {len(warnings)}",
    ]
    lines.extend([f"- {error}" for error in errors[:100]])
    lines.extend([f"- WARNING: {warning}" for warning in warnings[:100]])
    print("\n".join(lines))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text("# Independent full-landmark output validation\n\n" + "\n".join(f"- {line}" for line in lines) + "\n", encoding="utf-8")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

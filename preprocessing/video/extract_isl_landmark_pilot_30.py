"""Extract MediaPipe Holistic landmarks for a deterministic 30-video pilot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from extract_isl_landmark_pilot import (
    UPPER_BODY,
    draw_overlay,
    finite_float,
    handedness_scores,
    pose_upper_body,
    read_csv,
    serialize_landmarks,
)
from handedness import normalize_holistic_hands


REPO = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO / "outputs" / "processed" / "isl_cslrt"
VIDEO_SUMMARY = DATA_ROOT / "video_processing_summary.csv"
FRAME_MANIFEST = DATA_ROOT / "frame_manifest.csv"
ANNOTATED_INVENTORY = REPO / "outputs" / "dataset_audit" / "split_feasibility" / "video_grouping_inventory.csv"
BASE_PILOT_CONFIG = DATA_ROOT / "landmark_pilot" / "pilot_config.json"
OUTPUT_ROOT = DATA_ROOT / "landmark_pilot_30"
VIDEO_COUNT = 30
QUOTAS = {"short": 10, "medium": 10, "long": 10}
BUCKET_ORDER = ("short", "medium", "long")


def stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def annotated_candidates() -> list[dict[str, str]]:
    summaries = read_csv(VIDEO_SUMMARY)
    inventory = read_csv(ANNOTATED_INVENTORY)
    if len(summaries) != 492 or len(inventory) != 492:
        raise ValueError(f"Expected both audited annotated inventories to contain 492 rows; got {len(summaries)} and {len(inventory)}")
    if len({row["Video ID"] for row in summaries}) != 492:
        raise ValueError("The video processing summary contains duplicate or missing stable video IDs")
    inventory_by_path = {row["Full video path"].casefold(): row for row in inventory}
    if len(inventory_by_path) != 492:
        raise ValueError("The audited annotation inventory contains duplicate normalized full paths")
    for row in summaries:
        path_key = row["Full source video path"].casefold()
        source = inventory_by_path.get(path_key)
        if source is None or source["Workbook sentence label (original)"] != row["Sentence label (exact source value)"]:
            raise ValueError(f"Video summary path/label does not exactly match the audited inventory: {row['Full source video path']}")
    if {row["Full source video path"].casefold() for row in summaries} != set(inventory_by_path):
        raise ValueError("Video summary and audited inventory path sets differ")

    ordered = sorted(summaries, key=lambda row: (float(row["Video duration (seconds)"]), row["Video ID"].casefold()))
    count = len(ordered)
    for rank, row in enumerate(ordered):
        row["Duration stratum"] = BUCKET_ORDER[min(2, (rank * 3) // count)]
    return ordered


def select_maximum_label_coverage(candidates: list[dict[str, str]]) -> list[dict[str, str]]:
    """Maximum-cardinality label-to-duration-tercile matching, then stable file choice."""
    by_label_bucket: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for row in candidates:
        by_label_bucket[row["Sentence label (exact source value)"]][row["Duration stratum"]].append(row)

    slots = [(bucket, index) for bucket in BUCKET_ORDER for index in range(QUOTAS[bucket])]
    slot_to_label: dict[tuple[str, int], str] = {}

    def assign(label: str, visited_slots: set[tuple[str, int]]) -> bool:
        compatible = [bucket for bucket in BUCKET_ORDER if by_label_bucket[label].get(bucket)]
        compatible.sort(key=lambda bucket: stable_hash(f"isl-pilot-30-bucket-v1\x1f{label}\x1f{bucket}"))
        for bucket in compatible:
            for slot in (slot for slot in slots if slot[0] == bucket):
                if slot in visited_slots:
                    continue
                visited_slots.add(slot)
                incumbent = slot_to_label.get(slot)
                if incumbent is None or assign(incumbent, visited_slots):
                    slot_to_label[slot] = label
                    return True
        return False

    labels = sorted(by_label_bucket, key=lambda label: stable_hash(f"isl-pilot-30-label-v1\x1f{label}"))
    for label in labels:
        assign(label, set())

    selected: list[dict[str, str]] = []
    selected_paths: set[str] = set()
    selected_labels: set[str] = set()
    for slot in slots:
        label = slot_to_label.get(slot)
        if label is None:
            continue
        bucket = slot[0]
        eligible = [row for row in by_label_bucket[label][bucket] if row["Full source video path"].casefold() not in selected_paths]
        eligible.sort(key=lambda row: stable_hash(f"isl-pilot-30-video-v1\x1f{row['Video ID']}\x1f{row['Full source video path']}"))
        if eligible:
            selected.append(eligible[0])
            selected_paths.add(eligible[0]["Full source video path"].casefold())
            selected_labels.add(label)

    # The matching maximizes distinct labels. Fill any remaining duration slots
    # with additional videos, preferring labels not yet represented.
    for bucket in BUCKET_ORDER:
        bucket_count = sum(row["Duration stratum"] == bucket for row in selected)
        remaining = [row for row in candidates if row["Duration stratum"] == bucket and row["Full source video path"].casefold() not in selected_paths]
        remaining.sort(key=lambda row: (
            row["Sentence label (exact source value)"] in selected_labels,
            stable_hash(f"isl-pilot-30-fill-v1\x1f{row['Video ID']}\x1f{row['Sentence label (exact source value)']}"),
        ))
        for row in remaining[:QUOTAS[bucket] - bucket_count]:
            selected.append(row)
            selected_paths.add(row["Full source video path"].casefold())
            selected_labels.add(row["Sentence label (exact source value)"])

    if len(selected) != VIDEO_COUNT or len({row["Full source video path"].casefold() for row in selected}) != VIDEO_COUNT:
        raise ValueError(f"Could not select exactly {VIDEO_COUNT} unique videos")
    counts = Counter(row["Duration stratum"] for row in selected)
    if dict(counts) != QUOTAS:
        raise ValueError(f"Duration quotas not satisfied: {dict(counts)}")
    selected.sort(key=lambda row: (BUCKET_ORDER.index(row["Duration stratum"]), row["Video ID"].casefold()))
    return selected


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "Video ID", "Sentence label (exact source value)", "Full source video path", "Duration stratum",
        "Video duration (seconds)", "Source resolution", "Frames in source manifest", "Frames processed",
        "Left-hand detections", "Right-hand detections", "Upper-body pose detections",
        "Frames with both hands", "Frames with no hand detections", "Frames with no pose detection",
        "Processing status", "Error messages",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_readme(output_root: Path) -> None:
    text = """# ISL-CSLRT 30-video MediaPipe Holistic pilot

This run applies the same MediaPipe Solutions Holistic model, 0.5 detection/tracking thresholds, normalized landmark schema, frame order, coordinates, and confidence handling as the five-video pilot. It processes exactly 30 videos selected from the complete audited 492-video annotated inventory. The duration groups are corpus-wide duration terciles, with 10 selected videos in each group. Selection uses a deterministic maximum-cardinality matching of distinct exact sentence labels to duration groups; the stable hash tie-breaker and selected video records are in `pilot_config.json`.

## Reproduce

From the repository root, run:

```powershell
.venv\\Scripts\\python.exe preprocessing\\video\\extract_isl_landmark_pilot_30.py
```

The script reads the existing `video_processing_summary.csv`, `frame_manifest.csv`, audited `video_grouping_inventory.csv`, and the settings in the original five-video pilot's `pilot_config.json`. It checks exact source path/label agreement before processing. It refuses to overwrite a non-empty output folder. To run again, provide a different in-repository output path with `--output-root`.

## Files

- `pilot_summary.csv`: one summary row per selected video, including detection counts and errors.
- `per_frame_landmarks.jsonl`: one record per extracted frame, with source path, exact sentence label, frame/sample indices, PTS and timestamps, detection flags, and landmarks.
- `overlays/<video-id>/sample_*.jpg`: first, middle, and last frame overlays for each selected video.
- `pilot_config.json`: runtime settings and the exact selected video IDs, labels, paths, durations, and duration strata.
- `landmark_quality_report.md`: selection, detection totals, errors, automated checks, and limitations.

Missing hands or pose are represented by `null` landmark arrays and false detection flags. Detected hands contain 21 landmarks; upper-body pose contains the same 14 landmarks as the five-video pilot (pose indices 11–24). Pose visibility/presence and hand handedness confidence are retained when MediaPipe provides them; the shared normalization helper does not invent confidence values. Coordinates are normalized to the input image. Offline frames are unmirrored, so raw Holistic hand fields are preserved as anatomical left/right; mirrored inference paths swap the raw fields.

No videos, extracted frames, or annotation files are modified. The 195 unmapped videos are not in the input summary or this pilot.
"""
    (output_root / "README.md").write_text(text, encoding="utf-8")


def write_report(output_root: Path, selected: list[dict[str, str]], results: list[dict[str, Any]], errors_by_status: Counter[str], overlay_count: int) -> None:
    total_frames = sum(int(row["Frames in source manifest"]) for row in results)
    processed_frames = sum(int(row["Frames processed"]) for row in results)
    left = sum(int(row["Left-hand detections"]) for row in results)
    right = sum(int(row["Right-hand detections"]) for row in results)
    both = sum(int(row["Frames with both hands"]) for row in results)
    no_hands = sum(int(row["Frames with no hand detections"]) for row in results)
    poses = sum(int(row["Upper-body pose detections"]) for row in results)
    no_pose = sum(int(row["Frames with no pose detection"]) for row in results)
    video_errors = [row for row in results if row["Processing status"] != "COMPLETED"]
    labels = {row["Sentence label (exact source value)"] for row in selected}
    lines = [
        "# ISL-CSLRT 30-video landmark pilot quality report", "",
        "## Selection and processing scope", "",
        f"- Annotated inventory audited: 492 videos; selection source was the matching extraction summary cross-checked against the exact workbook-mapped inventory.",
        f"- Videos processed: {len(results)}; duration terciles: " + ", ".join(f"{b}={sum(r['Duration stratum'] == b for r in selected)}" for b in BUCKET_ORDER) + ".",
        f"- Distinct exact sentence labels selected: {len(labels)} of {VIDEO_COUNT} videos.",
        f"- Deterministic selection: maximum-cardinality matching from exact sentence labels to duration terciles, 10 videos per tercile; SHA-256 ordering resolves ties.",
        f"- MediaPipe {mp.__version__}, Solutions Holistic; settings are copied from the five-video pilot configuration.",
        f"- Frames in selected sequences: {total_frames}; successfully processed: {processed_frames}.",
        f"- Overlay images written: {overlay_count}; expected up to {VIDEO_COUNT * 3} (first, middle, last).", "",
        "### Selected videos", "",
        "| Duration group | Video ID | Exact sentence label | Duration (s) | Frames |",
        "|---|---|---|---:|---:|",
    ]
    result_by_id = {row["Video ID"]: row for row in results}
    for video in selected:
        result = result_by_id.get(video["Video ID"], {})
        lines.append(
            f"| {video['Duration stratum']} | `{video['Video ID']}` | {video['Sentence label (exact source value)']} | "
            f"{float(video['Video duration (seconds)']):.3f} | {result.get('Frames in source manifest', '')} |"
        )
    lines.extend([
        "", "## Detection statistics", "",
        f"- Frames with left-hand landmarks: {left}/{total_frames}.",
        f"- Frames with right-hand landmarks: {right}/{total_frames}.",
        f"- Frames with both hands detected: {both}/{total_frames}.",
        f"- Frames with no hand detections: {no_hands}/{total_frames}.",
        f"- Frames with upper-body pose landmarks: {poses}/{total_frames}.",
        f"- Frames with no pose detection: {no_pose}/{total_frames}.",
        "", "## Quality checks and limitations", "",
        f"- Every selected path and exact sentence label was cross-checked against `video_grouping_inventory.csv`; selected frames came from the frame manifest with exact matching IDs, paths, and labels.",
        f"- Missing detections are explicit nulls with false detection flags; no coordinates are substituted. Per-frame paths, source frame indices, PTS, and timestamps are retained in the JSONL.",
        f"- Processing-error videos: {len(video_errors)}; frame processing errors by type: {dict(errors_by_status) or 'none'}.",
        "- Per-video detection counts and error messages are in `pilot_summary.csv`; review each first/middle/last overlay before scaling up.",
        "- Holistic detection is not a quality guarantee. Hand arrays are normalized with the shared helper to anatomical sides; offline source frames are unmirrored, so raw fields are preserved. The pose representation is the pilot's 14-point upper-body subset, not all 33 pose points.",
        "- Frames were already sampled at 5 fps; short transitions may be missing between samples. This pilot does not validate sentence meaning, signer identity, or session independence.",
        "- Only the selected 30 mapped videos were processed. The 195 unmapped videos, model training, and train/validation/test assignment were excluded.",
        "", "## Processing errors", "",
    ])
    if video_errors:
        for row in video_errors:
            lines.append(f"- `{row['Video ID']}` ({row['Sentence label (exact source value)']}): {row['Error messages']}")
    else:
        lines.append("- No frame read, MediaPipe inference, or overlay-write errors occurred.")
    lines.append("")
    (output_root / "landmark_quality_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    if REPO.resolve() not in output_root.parents:
        parser.error("Output root must stay inside the repository")
    if output_root.exists() and any(output_root.iterdir()):
        parser.error(f"Refusing to overwrite existing output directory: {output_root}")
    for path in (VIDEO_SUMMARY, FRAME_MANIFEST, ANNOTATED_INVENTORY, BASE_PILOT_CONFIG):
        if not path.is_file():
            parser.error(f"Required existing audit/config file is missing: {path}")
    if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "holistic"):
        parser.error("Installed MediaPipe does not expose solutions.holistic.Holistic")

    base_config = json.loads(BASE_PILOT_CONFIG.read_text(encoding="utf-8"))
    holistic_config = dict(base_config["holistic"])
    holistic_config["enable_segmentation"] = False
    holistic_config["refine_face_landmarks"] = False
    selected = select_maximum_label_coverage(annotated_candidates())
    frame_rows = read_csv(FRAME_MANIFEST)
    selected_ids = {row["Video ID"] for row in selected}
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in frame_rows:
        if row["Video ID"] in selected_ids:
            grouped[row["Video ID"]].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda row: int(row["Frame sample index"]))
    if set(grouped) != selected_ids:
        raise ValueError("At least one selected video has no corresponding frame-manifest rows")

    output_root.mkdir(parents=True, exist_ok=True)
    overlay_root = output_root / "overlays"
    overlay_root.mkdir()
    jsonl_path = output_root / "per_frame_landmarks.jsonl"
    summary_path = output_root / "pilot_summary.csv"
    video_results: list[dict[str, Any]] = []
    errors_by_status: Counter[str] = Counter()
    overlay_count = 0
    summary_fields = [
        "Video ID", "Sentence label (exact source value)", "Full source video path", "Duration stratum",
        "Video duration (seconds)", "Source resolution", "Frames in source manifest", "Frames processed",
        "Left-hand detections", "Right-hand detections", "Upper-body pose detections",
        "Frames with both hands", "Frames with no hand detections", "Frames with no pose detection",
        "Processing status", "Error messages",
    ]
    try:
        with jsonl_path.open("w", encoding="utf-8", newline="\n") as jsonl_stream:
            for video_number, video in enumerate(selected, 1):
                video_id = video["Video ID"]
                frames = grouped[video_id]
                label = video["Sentence label (exact source value)"]
                source_path = video["Full source video path"]
                if not frames or any(
                    row["Frame processing status"] != "SUCCESS"
                    or row["Sentence label (exact source value)"] != label
                    or row["Full source video path"].casefold() != source_path.casefold()
                    for row in frames
                ):
                    raise ValueError(f"Frame manifest rows are missing, unsuccessful, or inconsistent for {video_id}")

                counters = Counter()
                video_errors: list[str] = []
                overlay_positions = {0, len(frames) // 2, len(frames) - 1}
                overlay_dir = overlay_root / video_id
                overlay_dir.mkdir()
                holistic = None
                initialization_error = None
                try:
                    holistic = mp.solutions.holistic.Holistic(**holistic_config)
                except Exception as exc:
                    initialization_error = f"{type(exc).__name__}: {exc}"
                    video_errors.append(f"Holistic initialization failed: {initialization_error}")
                try:
                    for position, frame_row in enumerate(frames):
                        image_path = Path(frame_row["Frame output path"])
                        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                        results = None
                        frame_error = None
                        if image is None:
                            status = "FRAME_READ_FAILED"
                            left = right = pose = None
                            scores = {"Left": None, "Right": None}
                            frame_error = f"OpenCV could not read frame: {image_path}"
                        elif initialization_error is not None:
                            status = "HOLISTIC_INITIALIZATION_FAILED"
                            left = right = pose = None
                            scores = {"Left": None, "Right": None}
                            frame_error = initialization_error
                        else:
                            try:
                                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                                rgb.flags.writeable = False
                                results = holistic.process(rgb)
                                anatomical_hands = normalize_holistic_hands(
                                    results.left_hand_landmarks,
                                    results.right_hand_landmarks,
                                    mirrored_input=False,
                                )
                                left = serialize_landmarks(anatomical_hands.anatomical_left_hand)
                                right = serialize_landmarks(anatomical_hands.anatomical_right_hand)
                                pose = pose_upper_body(results)
                                scores = handedness_scores(results)
                                status = "SUCCESS"
                            except Exception as exc:
                                status = "MEDIAPIPE_PROCESSING_FAILED"
                                left = right = pose = None
                                scores = {"Left": None, "Right": None}
                                frame_error = f"{type(exc).__name__}: {exc}"
                        if status != "SUCCESS":
                            errors_by_status[status] += 1
                            video_errors.append(f"Frame {frame_row['Frame sample index']}: {frame_error}")
                        left_ok, right_ok, pose_ok = left is not None, right is not None, pose is not None
                        counters["processed"] += int(status == "SUCCESS")
                        counters["left"] += int(left_ok)
                        counters["right"] += int(right_ok)
                        counters["pose"] += int(pose_ok)
                        counters["both"] += int(left_ok and right_ok)
                        counters["no_hands"] += int(not left_ok and not right_ok)
                        counters["no_pose"] += int(not pose_ok)

                        record = {
                            "video_id": video_id,
                            "sentence_label_exact": label,
                            "source_video_path": source_path,
                            "duration_stratum": video["Duration stratum"],
                            "frame_sample_index": int(frame_row["Frame sample index"]),
                            "original_decoded_frame_index": int(frame_row["Original decoded frame index"]),
                            "video_relative_timestamp_seconds": float(frame_row["Video-relative source timestamp (seconds)" ]),
                            "absolute_timestamp_seconds": finite_float(frame_row["Absolute source timestamp (seconds)" ]),
                            "timestamp_source": frame_row["Timestamp source"],
                            "source_pts": frame_row["Original source PTS"],
                            "source_frame_path": str(image_path),
                            "frame_width": int(frame_row["Extracted frame width"]),
                            "frame_height": int(frame_row["Extracted frame height"]),
                            "frame_status": status,
                            "error_message": frame_error,
                            "left_hand_detected": left_ok,
                            "left_hand_handedness_confidence": scores["Left"] if left_ok else None,
                            "left_hand_landmarks": left,
                            "right_hand_detected": right_ok,
                            "right_hand_handedness_confidence": scores["Right"] if right_ok else None,
                            "right_hand_landmarks": right,
                            "upper_body_pose_detected": pose_ok,
                            "upper_body_pose_landmarks": pose,
                        }
                        jsonl_stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

                        if position in overlay_positions and image is not None and results is not None:
                            overlay_path = overlay_dir / f"sample_{int(frame_row['Frame sample index']):04d}.jpg"
                            if cv2.imwrite(str(overlay_path), draw_overlay(image.copy(), results)):
                                overlay_count += 1
                            else:
                                video_errors.append(f"Could not write overlay: {overlay_path}")
                    jsonl_stream.flush()
                except Exception as exc:
                    video_errors.append(f"Video-level processing error: {type(exc).__name__}: {exc}")
                finally:
                    if holistic is not None:
                        try:
                            holistic.close()
                        except Exception as exc:
                            video_errors.append(f"Holistic close error: {type(exc).__name__}: {exc}")

                video_status = "COMPLETED" if not video_errors else "COMPLETED_WITH_ERRORS"
                results_row = {
                    "Video ID": video_id,
                    "Sentence label (exact source value)": label,
                    "Full source video path": source_path,
                    "Duration stratum": video["Duration stratum"],
                    "Video duration (seconds)": video["Video duration (seconds)"],
                    "Source resolution": video["Resolution (audited)"],
                    "Frames in source manifest": len(frames),
                    "Frames processed": counters["processed"],
                    "Left-hand detections": counters["left"],
                    "Right-hand detections": counters["right"],
                    "Upper-body pose detections": counters["pose"],
                    "Frames with both hands": counters["both"],
                    "Frames with no hand detections": counters["no_hands"],
                    "Frames with no pose detection": counters["no_pose"],
                    "Processing status": video_status,
                    "Error messages": "\n".join(video_errors),
                }
                video_results.append(results_row)
                print(
                    f"[{video_number}/{VIDEO_COUNT}] {video_status}: {label} | "
                    f"frames={counters['processed']}/{len(frames)} hands(L/R)={counters['left']}/{counters['right']} pose={counters['pose']}",
                    flush=True,
                )

        write_summary(summary_path, video_results)
        config = {
            **base_config,
            "run_name": "landmark_pilot_30",
            "handedness_normalization": {
                "output_convention": "person anatomical left/right",
                "mirrored_input": False,
                "rule": "unmirrored input preserves raw Holistic left/right fields; mirrored input swaps them",
                "helper": "preprocessing/video/handedness.py:normalize_holistic_hands",
            },
            "selection": {
                "source": "outputs/processed/isl_cslrt/video_processing_summary.csv, cross-checked against outputs/dataset_audit/split_feasibility/video_grouping_inventory.csv",
                "candidate_count": 492,
                "selected_count": len(selected),
                "duration_definition": "terciles over the 492 mapped-video durations, ordered by duration then stable video ID",
                "duration_quotas": QUOTAS,
                "method": "maximum-cardinality matching of exact sentence labels to duration tercile slots; deterministic SHA-256 tie-breaks",
                "selected_videos": [
                    {
                        "video_id": row["Video ID"],
                        "sentence_label_exact": row["Sentence label (exact source value)"],
                        "source_video_path": row["Full source video path"],
                        "duration_seconds": float(row["Video duration (seconds)" ]),
                        "duration_stratum": row["Duration stratum"],
                    }
                    for row in selected
                ],
            },
            "output_root": str(output_root),
        }
        (output_root / "pilot_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        write_readme(output_root)
        write_report(output_root, selected, video_results, errors_by_status, overlay_count)
        print(f"Summary: {summary_path}")
        print(f"Per-frame JSONL: {jsonl_path}")
        print(f"Overlays: {overlay_root}")
        return 0 if len(video_results) == VIDEO_COUNT else 1
    except Exception:
        print(traceback.format_exc(), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

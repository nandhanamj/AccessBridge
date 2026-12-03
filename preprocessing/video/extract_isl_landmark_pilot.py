"""Run a five-video MediaPipe Holistic landmark pilot on extracted frames."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from handedness import normalize_holistic_hands


REPO = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO / "outputs" / "processed" / "isl_cslrt"
REVIEW_MANIFEST = DATA_ROOT / "visual_review" / "visual_review_manifest.csv"
FRAME_MANIFEST = DATA_ROOT / "frame_manifest.csv"
OUTPUT_ROOT = DATA_ROOT / "landmark_pilot"
PILOT_COUNT = 5
QUOTAS = {"short": 2, "medium": 2, "long": 1}
UPPER_BODY = tuple(range(11, 25))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def choose_five(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    if len(rows) != 20:
        raise ValueError(f"Expected the 20-row visual review manifest, found {len(rows)}")
    chosen: list[dict[str, str]] = []
    labels: set[str] = set()
    ids: set[str] = set()
    for bucket, quota in QUOTAS.items():
        candidates = [row for row in rows if row["Duration stratum"] == bucket]
        key = lambda row: hashlib.sha256(
            ("accessbridge-isl-landmark-pilot-v1\x1f" + row["Video ID"] + "\x1f" + row["Sentence label (exact source value)"]).encode("utf-8")
        ).hexdigest()
        candidates.sort(key=key)
        new_label_rows = [row for row in candidates if row["Sentence label (exact source value)"] not in labels]
        for row in new_label_rows[:quota]:
            chosen.append(row)
            labels.add(row["Sentence label (exact source value)"])
            ids.add(row["Video ID"])
        if len([row for row in chosen if row["Duration stratum"] == bucket]) < quota:
            for row in candidates:
                if row["Video ID"] not in ids:
                    chosen.append(row)
                    labels.add(row["Sentence label (exact source value)"])
                    ids.add(row["Video ID"])
                    if len([item for item in chosen if item["Duration stratum"] == bucket]) == quota:
                        break
    if len(chosen) != PILOT_COUNT or len(labels) != PILOT_COUNT:
        raise ValueError("Could not select five videos with distinct labels and 2/2/1 duration coverage")
    return chosen


def finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def landmark_optional_field(landmark: Any, field_name: str) -> float | None:
    try:
        if not landmark.HasField(field_name):
            return None
    except (AttributeError, ValueError):
        value = getattr(landmark, field_name, None)
        if value is None:
            return None
    return finite_float(getattr(landmark, field_name, None))


def serialize_landmarks(landmarks: Any, names: list[str] | tuple[str, ...] | None = None) -> list[dict[str, Any]] | None:
    if landmarks is None:
        return None
    serialized = []
    for index, landmark in enumerate(landmarks.landmark):
        item: dict[str, Any] = {
            "index": index,
            "x": finite_float(landmark.x),
            "y": finite_float(landmark.y),
            "z": finite_float(landmark.z),
        }
        if names is not None:
            item["name"] = names[index]
        visibility = landmark_optional_field(landmark, "visibility")
        presence = landmark_optional_field(landmark, "presence")
        if visibility is not None:
            item["visibility"] = visibility
        if presence is not None:
            item["presence"] = presence
        serialized.append(item)
    return serialized


def handedness_scores(results: Any) -> dict[str, float | None]:
    scores: dict[str, float | None] = {"Left": None, "Right": None}
    for classification in getattr(results, "multi_handedness", []) or []:
        if not classification.classification:
            continue
        best = max(classification.classification, key=lambda value: value.score)
        if best.label in scores:
            current = scores[best.label]
            scores[best.label] = max(current, float(best.score)) if current is not None else float(best.score)
    return scores


def pose_upper_body(results: Any) -> list[dict[str, Any]] | None:
    pose = getattr(results, "pose_landmarks", None)
    if pose is None:
        return None
    pose_names = [item.name for item in mp.solutions.pose.PoseLandmark]
    output = []
    for index in UPPER_BODY:
        landmark = pose.landmark[index]
        output.append({
            "index": index,
            "name": pose_names[index],
            "x": finite_float(landmark.x),
            "y": finite_float(landmark.y),
            "z": finite_float(landmark.z),
            "visibility": landmark_optional_field(landmark, "visibility"),
            "presence": landmark_optional_field(landmark, "presence"),
        })
    return output


def draw_overlay(image_bgr: np.ndarray, results: Any) -> np.ndarray:
    drawing = mp.solutions.drawing_utils
    specs = mp.solutions.drawing_styles
    if results.pose_landmarks:
        body_connections = {
            edge for edge in mp.solutions.pose.POSE_CONNECTIONS
            if edge[0] in UPPER_BODY and edge[1] in UPPER_BODY
        }
        drawing.draw_landmarks(
            image_bgr, results.pose_landmarks, body_connections,
            landmark_drawing_spec=specs.get_default_pose_landmarks_style(),
        )
    hands = normalize_holistic_hands(
        results.left_hand_landmarks,
        results.right_hand_landmarks,
        mirrored_input=False,
    )
    if hands.anatomical_left_hand:
        drawing.draw_landmarks(
            image_bgr, hands.anatomical_left_hand, mp.solutions.hands.HAND_CONNECTIONS,
            specs.get_default_hand_landmarks_style(), specs.get_default_hand_connections_style(),
        )
    if hands.anatomical_right_hand:
        drawing.draw_landmarks(
            image_bgr, hands.anatomical_right_hand, mp.solutions.hands.HAND_CONNECTIONS,
            specs.get_default_hand_landmarks_style(), specs.get_default_hand_connections_style(),
        )
    return image_bgr


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    if REPO.resolve() not in output_root.parents:
        parser.error("Output root must remain inside the repository")
    if output_root.exists() and any(output_root.iterdir()):
        parser.error(f"Refusing to overwrite existing pilot outputs: {output_root}")
    if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "holistic"):
        parser.error("This script requires the MediaPipe solutions.holistic API")
    for required in (REVIEW_MANIFEST, FRAME_MANIFEST):
        if not required.is_file():
            parser.error(f"Required source manifest is missing: {required}")

    review_rows = read_csv(REVIEW_MANIFEST)
    selected = choose_five(review_rows)
    all_frames = read_csv(FRAME_MANIFEST)
    selected_ids = {row["Video ID"] for row in selected}
    frame_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in all_frames:
        if row["Video ID"] in selected_ids:
            frame_groups[row["Video ID"]].append(row)
    for rows in frame_groups.values():
        rows.sort(key=lambda row: int(row["Frame sample index"]))
    if set(frame_groups) != selected_ids:
        raise ValueError("Selected pilot IDs do not all have frame-manifest entries")

    output_root.mkdir(parents=True, exist_ok=True)
    overlay_root = output_root / "overlays"
    overlay_root.mkdir()
    jsonl_path = output_root / "per_frame_landmarks.jsonl"
    summary_path = output_root / "pilot_summary.csv"
    jsonl_counts: Counter[str] = Counter()
    video_results: list[dict[str, Any]] = []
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
                frames = frame_groups[video_id]
                expected_label = video["Sentence label (exact source value)"]
                expected_path = video["Full source video path"]
                if any(
                    row["Sentence label (exact source value)"] != expected_label
                    or row["Full source video path"].casefold() != expected_path.casefold()
                    for row in frames
                ):
                    raise ValueError(f"Frame manifest traceability mismatch for {video_id}")
                if not frames or any(row["Frame processing status"] != "SUCCESS" for row in frames):
                    raise ValueError(f"Selected visual-review sequence has missing/failed frames: {video_id}")

                left_detected = right_detected = pose_detected = both_hands = no_hands = no_pose = processed = 0
                video_errors: list[str] = []
                overlay_indices = {0, len(frames) // 2, len(frames) - 1}
                overlay_dir = overlay_root / video_id
                overlay_dir.mkdir()
                holistic = mp.solutions.holistic.Holistic(
                    static_image_mode=False,
                    model_complexity=1,
                    smooth_landmarks=True,
                    enable_segmentation=False,
                    refine_face_landmarks=False,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                try:
                    for frame_position, frame_row in enumerate(frames):
                        frame_error = ""
                        image_path = Path(frame_row["Frame output path"])
                        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                        results = None
                        if image_bgr is None:
                            frame_error = f"OpenCV could not read extracted frame: {image_path}"
                            video_errors.append(frame_error)
                            status = "FRAME_READ_FAILED"
                            left = right = pose = None
                            hand_scores = {"Left": None, "Right": None}
                        else:
                            try:
                                rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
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
                                hand_scores = handedness_scores(results)
                                status = "SUCCESS"
                            except Exception as exc:
                                frame_error = f"MediaPipe processing error: {type(exc).__name__}: {exc}"
                                video_errors.append(frame_error)
                                status = "MEDIAPIPE_PROCESSING_FAILED"
                                left = right = pose = None
                                hand_scores = {"Left": None, "Right": None}

                        left_present, right_present, pose_present = left is not None, right is not None, pose is not None
                        left_detected += int(left_present)
                        right_detected += int(right_present)
                        pose_detected += int(pose_present)
                        both_hands += int(left_present and right_present)
                        no_hands += int(not left_present and not right_present)
                        no_pose += int(not pose_present)
                        processed += int(status == "SUCCESS")
                        if status != "SUCCESS":
                            jsonl_counts[status] += 1

                        record = {
                            "video_id": video_id,
                            "sentence_label_exact": expected_label,
                            "source_video_path": expected_path,
                            "duration_stratum": video["Duration stratum"],
                            "frame_sample_index": int(frame_row["Frame sample index"]),
                            "original_decoded_frame_index": int(frame_row["Original decoded frame index"]),
                            "video_relative_timestamp_seconds": float(frame_row["Video-relative source timestamp (seconds)"]),
                            "absolute_timestamp_seconds": finite_float(frame_row["Absolute source timestamp (seconds)"]),
                            "timestamp_source": frame_row["Timestamp source"],
                            "source_pts": frame_row["Original source PTS"],
                            "source_frame_path": str(image_path),
                            "frame_width": int(frame_row["Extracted frame width"]),
                            "frame_height": int(frame_row["Extracted frame height"]),
                            "frame_status": status,
                            "error_message": frame_error or None,
                            "left_hand_detected": left_present,
                            "left_hand_handedness_confidence": hand_scores["Left"] if left_present else None,
                            "left_hand_landmarks": left,
                            "right_hand_detected": right_present,
                            "right_hand_handedness_confidence": hand_scores["Right"] if right_present else None,
                            "right_hand_landmarks": right,
                            "upper_body_pose_detected": pose_present,
                            "upper_body_pose_landmarks": pose,
                        }
                        jsonl_stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                        if frame_position in overlay_indices and image_bgr is not None and results is not None:
                            overlay = draw_overlay(image_bgr.copy(), results)
                            overlay_name = f"sample_{int(frame_row['Frame sample index']):04d}.jpg"
                            overlay_path = overlay_dir / overlay_name
                            if not cv2.imwrite(str(overlay_path), overlay):
                                video_errors.append(f"Could not write overlay image: {overlay_path}")
                            else:
                                overlay_count += 1
                    jsonl_stream.flush()
                finally:
                    holistic.close()

                status = "COMPLETED" if len(video_errors) == 0 else "COMPLETED_WITH_ERRORS"
                video_results.append({
                    "Video ID": video_id,
                    "Sentence label (exact source value)": expected_label,
                    "Full source video path": expected_path,
                    "Duration stratum": video["Duration stratum"],
                    "Video duration (seconds)": video["Video duration (seconds)"],
                    "Source resolution": video["Resolution"],
                    "Frames in source manifest": len(frames),
                    "Frames processed": processed,
                    "Left-hand detections": left_detected,
                    "Right-hand detections": right_detected,
                    "Upper-body pose detections": pose_detected,
                    "Frames with both hands": both_hands,
                    "Frames with no hand detections": no_hands,
                    "Frames with no pose detection": no_pose,
                    "Processing status": status,
                    "Error messages": "\n".join(video_errors),
                })
                print(
                    f"[{video_number}/{PILOT_COUNT}] {status}: {expected_label} | "
                    f"frames={processed}/{len(frames)} hands(L/R)={left_detected}/{right_detected} pose={pose_detected}",
                    flush=True,
                )

        with summary_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=summary_fields)
            writer.writeheader()
            writer.writerows(video_results)

        config = {
            "mediapipe_version": mp.__version__,
            "opencv_version": cv2.__version__,
            "numpy_version": np.__version__,
            "model": "MediaPipe Solutions Holistic",
            "handedness_normalization": {
                "output_convention": "person anatomical left/right",
                "mirrored_input": False,
                "rule": "unmirrored input preserves raw Holistic left/right fields; mirrored input swaps them",
                "helper": "preprocessing/video/handedness.py:normalize_holistic_hands",
            },
            "selection": {
                "source": "outputs/processed/isl_cslrt/visual_review/visual_review_manifest.csv",
                "count": PILOT_COUNT,
                "duration_stratum_quotas": QUOTAS,
                "deterministic_order": "SHA-256(accessbridge-isl-landmark-pilot-v1 + video ID + exact sentence label), select distinct labels within each stratum",
            },
            "holistic": {
                "static_image_mode": False,
                "model_complexity": 1,
                "smooth_landmarks": True,
                "min_detection_confidence": 0.5,
                "min_tracking_confidence": 0.5,
            },
            "pose_indices": list(UPPER_BODY),
            "overlay_frames_per_video": "first, middle, last successfully read frame",
        }
        (output_root / "pilot_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        write_readme(output_root)
        write_quality_report(output_root, video_results, jsonl_counts, overlay_count)
        print(f"Summary: {summary_path}")
        print(f"Per-frame JSONL: {jsonl_path}")
        print(f"Overlays: {overlay_root}")
        return 0 if len(video_results) == PILOT_COUNT else 1
    except Exception:
        print(traceback.format_exc(), file=sys.stderr)
        return 1


def write_readme(output_root: Path) -> None:
    text = """# ISL-CSLRT MediaPipe landmark pilot

This pilot processes exactly five videos selected from the existing 20-video visual-review manifest: two short, two medium, and one long sequence, with five distinct exact sentence labels. The deterministic selection key and runtime settings are saved in `pilot_config.json`.

## Reproduce

From the repository root, run:

```powershell
.venv\\Scripts\\python.exe preprocessing\\video\\extract_isl_landmark_pilot.py
```

The script reads `outputs/processed/isl_cslrt/visual_review/visual_review_manifest.csv` and `frame_manifest.csv`, then processes only the selected five video IDs. It requires the installed MediaPipe Solutions Holistic API, OpenCV, and NumPy. It refuses to overwrite a non-empty output directory; move the config/output path in a copy of the script if a separate repeat run is needed.

## Outputs

- `pilot_summary.csv`: one row per video, with detection counts and status.
- `per_frame_landmarks.jsonl`: one JSON object per sampled frame. It stores exact labels and paths, source/sample frame indices, timestamps, detection booleans, and landmarks. Missing hand or pose detections are JSON `null`; no coordinates are fabricated. Pose coordinates include visibility/presence when exposed by MediaPipe. Hand confidence records the matching MediaPipe handedness classification score when available.
- `overlays/<video-id>/sample_*.jpg`: first, middle, and last frame overlays per video, when readable.
- `pilot_config.json`: selected IDs' algorithm and model/runtime settings.
- `landmark_quality_report.md`: processing and detection summary plus interpretation caveats.

Coordinates are MediaPipe normalized image coordinates and z values. The 14 pose points are shoulders, elbows, wrists, pinkies, index fingers, thumbs, and hips (indices 11–24). Hand arrays are normalized to anatomical sides with `handedness.normalize_holistic_hands`; this offline pipeline passes unmirrored frames, so raw Holistic left/right fields are preserved. Mirrored inference paths must pass `mirrored_input=True` and swap the fields. A detected pose does not guarantee that all points are visible or reliable.
"""
    (output_root / "README.md").write_text(text, encoding="utf-8")


def write_quality_report(
    output_root: Path,
    video_results: list[dict[str, Any]],
    frame_error_counts: Counter[str],
    overlay_count: int,
) -> None:
    processed = sum(int(row["Frames processed"]) for row in video_results)
    total = sum(int(row["Frames in source manifest"]) for row in video_results)
    left = sum(int(row["Left-hand detections"]) for row in video_results)
    right = sum(int(row["Right-hand detections"]) for row in video_results)
    pose = sum(int(row["Upper-body pose detections"]) for row in video_results)
    both = sum(int(row["Frames with both hands"]) for row in video_results)
    no_hands = sum(int(row["Frames with no hand detections"]) for row in video_results)
    no_pose = sum(int(row["Frames with no pose detection"]) for row in video_results)
    errors = [row for row in video_results if row["Processing status"] != "COMPLETED"]
    lines = [
        "# Landmark pilot quality report", "",
        "## Scope and runtime", "",
        f"- Videos selected and processed: {len(video_results)} (pilot cap: {PILOT_COUNT}).",
        "- Selection coverage: " + ", ".join(f"{bucket}={sum(row['Duration stratum'] == bucket for row in video_results)}" for bucket in QUOTAS) + ".",
        f"- Exact sentence labels represented: {len({row['Sentence label (exact source value)'] for row in video_results})}.",
        f"- MediaPipe version: {mp.__version__}; API: Solutions Holistic.",
        f"- Sampled frames in source manifest: {total}; successfully processed by Holistic: {processed}.",
        f"- Overlay images written: {overlay_count} (up to first/middle/last per video).", "",
        "## Detection counts", "",
        f"- Frames with left-hand landmarks: {left}/{total}.",
        f"- Frames with right-hand landmarks: {right}/{total}.",
        f"- Frames with both hands: {both}/{total}.",
        f"- Frames with no hand detection: {no_hands}/{total}.",
        f"- Frames with upper-body pose landmarks: {pose}/{total}.",
        f"- Frames with no pose detection: {no_pose}/{total}.",
        "- Per-video detection counts and any errors are in `pilot_summary.csv`.", "",
        "## Automated checks and limitations", "",
        "Every processed record carries the source video ID, exact sentence label, full original source video path, extracted-frame path, sample index, original decoded frame index, and timestamps from the extraction manifest. Missing hands/pose are represented as null landmark arrays with explicit false detection flags. Per-point pose visibility/presence and hand handedness scores are saved when provided by the API; hand coordinates themselves do not have per-landmark confidence values in this API.",
        "",
        "Detection is not a quality guarantee. Stored hand arrays use the shared helper's anatomical left/right convention; this offline run uses unmirrored input and preserves the raw Holistic fields. Holistic may still miss hands or produce low-visibility pose points. The upper-body pose subset contains 14 points (shoulders through hands and hips), not all 33 pose landmarks. Review the overlay images and JSONL before scaling up. Static extracted frames are sampled at 5 fps, so brief movements may be absent between samples.",
        "",
        "## Processing issues", "",
    ]
    if errors or frame_error_counts:
        lines.extend([f"- Videos with processing errors: {len(errors)}."])
        lines.extend(f"- Frame error `{kind}`: {count}." for kind, count in sorted(frame_error_counts.items()))
        for row in errors:
            lines.append(f"- `{row['Video ID']}` ({row['Sentence label (exact source value)']}): {row['Error messages']}")
    else:
        lines.append("- No frame read or MediaPipe processing errors occurred in the pilot.")
    lines.append("")
    (output_root / "landmark_quality_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())

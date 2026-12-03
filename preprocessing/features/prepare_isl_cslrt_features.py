"""Prepare deterministic 185-channel per-video ISL-CSLRT sequences."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / "outputs/processed/isl_cslrt/landmark_full_v1"
OUTPUT = REPO / "outputs/processed/isl_cslrt/features_v1"
POSE_INDICES = tuple(range(11, 25))
CONFIG = {
    "schema_version": 1, "feature_dimension": 185, "coordinate_system": "original image-relative x,y,z",
    "coordinate_order": "pose xyz (indices 11-24), anatomical-left hand xyz (0-20), anatomical-right hand xyz (0-20)",
    "visibility_order": "pose visibility (indices 11-24)",
    "mask_order": ["pose_present", "left_hand_present", "right_hand_present"],
    "missing_hand_coordinates": 0.0, "interpolation": False, "coordinate_clipping": False,
    "sequence_policy": "natural variable length, one array per video",
}


def load_records(source: Path) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with (source / "per_frame_landmarks.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                groups[row["video_id"]].append(row)
    for records in groups.values():
        records.sort(key=lambda r: r["frame_sample_index"])
    return dict(sorted(groups.items()))


def frame_vector(row: dict[str, Any]) -> np.ndarray:
    values: list[float] = []
    pose = row["upper_body_pose_landmarks"]
    if [p["index"] for p in pose] != list(POSE_INDICES):
        raise ValueError(f"Unexpected pose ordering in {row['video_id']} frame {row['frame_sample_index']}")
    for p in pose:
        values.extend((p["x"], p["y"], p["z"]))
    for side in ("left", "right"):
        points = row[f"{side}_hand_landmarks"]
        if bool(row[f"{side}_hand_detected"]) != (points is not None):
            raise ValueError(f"{side} detection mask mismatch for {row['video_id']}")
        if points is None:
            values.extend([0.0] * 63)
        else:
            if len(points) != 21:
                raise ValueError(f"Unexpected {side} hand point count")
            for p in points:
                values.extend((p["x"], p["y"], p["z"]))
    values.extend(p["visibility"] for p in pose)
    values.extend((float(row["upper_body_pose_detected"]), float(row["left_hand_detected"]), float(row["right_hand_detected"])))
    result = np.asarray(values, dtype=np.float32)
    if result.shape != (185,):
        raise ValueError(f"Expected 185 features, got {result.shape}")
    return result


def prepare(source: Path = SOURCE, output: Path = OUTPUT) -> None:
    groups = load_records(source)
    with (source / "video_summary.csv").open(encoding="utf-8-sig", newline="") as f:
        approved = {r["Video ID"]: r for r in csv.DictReader(f)}
    if set(groups) != set(approved):
        raise ValueError("JSONL videos do not exactly match approved video summary")
    output.mkdir(parents=True, exist_ok=True)
    seq_dir = output / "sequences"
    seq_dir.mkdir(exist_ok=True)
    manifest_rows = []
    metadata_path = output / "frame_metadata.jsonl"
    summary_rows = []
    with metadata_path.open("w", encoding="utf-8", newline="\n") as meta:
        for vid, records in groups.items():
            labels = {r["sentence_label_exact"] for r in records}
            if len(labels) != 1:
                raise ValueError(f"Inconsistent labels for {vid}")
            features = np.stack([frame_vector(r) for r in records])
            name = f"{vid}.npz"
            np.savez_compressed(seq_dir / name, features=features)
            for r in records:
                meta.write(json.dumps({"video_id": vid, "sentence_label_exact": r["sentence_label_exact"], "frame_sample_index": r["frame_sample_index"], "video_relative_timestamp_seconds": r["video_relative_timestamp_seconds"]}, ensure_ascii=False, separators=(",", ":")) + "\n")
            manifest_rows.append({"video_id": vid, "sentence_label_exact": next(iter(labels)), "frame_count": len(records), "sequence_file": f"sequences/{name}"})
            summary_rows.append({"video_id": vid, "sentence_label_exact": next(iter(labels)), "frame_count": len(records), "feature_dimension": 185})
    manifest = {"config": CONFIG, "source": "outputs/processed/isl_cslrt/landmark_full_v1/per_frame_landmarks.jsonl", "videos": manifest_rows}
    (output / "feature_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "dataset_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "sentence_label_exact", "frame_count", "feature_dimension"])
        w.writeheader(); w.writerows(summary_rows)
    digest = hashlib.sha256((source / "per_frame_landmarks.jsonl").read_bytes()).hexdigest()
    (output / "feature_manifest.json").write_text(json.dumps({**manifest, "source_sha256": digest}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == "__main__":
    main()

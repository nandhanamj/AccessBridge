"""Independent source-to-feature validation for ISL-CSLRT features_v1."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / "outputs/processed/isl_cslrt/landmark_full_v1"
FEATURES = REPO / "outputs/processed/isl_cslrt/features_v1"


def validate(source: Path = SOURCE, features_dir: Path = FEATURES) -> None:
    expected: dict[str, list[dict]] = {}
    with (source / "per_frame_landmarks.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            expected.setdefault(r["video_id"], []).append(r)
    for rows in expected.values():
        rows.sort(key=lambda r: r["frame_sample_index"])
    with (source / "video_summary.csv").open(encoding="utf-8-sig", newline="") as f:
        approved = {r["Video ID"]: r for r in csv.DictReader(f)}
    manifest = json.loads((features_dir / "feature_manifest.json").read_text(encoding="utf-8"))
    entries = manifest["videos"]
    ids = [x["video_id"] for x in entries]
    if len(ids) != len(set(ids)) or set(ids) != set(approved) or set(ids) != set(expected):
        raise AssertionError("Approved videos must each occur exactly once")
    metadata = {}
    with (features_dir / "frame_metadata.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            metadata.setdefault(r["video_id"], []).append(r)
    if set(metadata) != set(expected):
        raise AssertionError("Frame metadata video inventory mismatch")
    for entry in entries:
        vid = entry["video_id"]
        source_rows = expected[vid]
        source_rows.sort(key=lambda r: r["frame_sample_index"])
        arr = np.load(features_dir / entry["sequence_file"], allow_pickle=False)["features"]
        if arr.shape != (len(source_rows), 185) or int(approved[vid]["Expected frames"]) != len(source_rows):
            raise AssertionError(f"Frame count or feature shape mismatch: {vid}")
        meta_rows = sorted(metadata[vid], key=lambda r: r["frame_sample_index"])
        if len(meta_rows) != len(source_rows):
            raise AssertionError(f"Metadata count mismatch: {vid}")
        for i, (src, meta) in enumerate(zip(source_rows, meta_rows)):
            if meta["sentence_label_exact"] != src["sentence_label_exact"] or meta["frame_sample_index"] != src["frame_sample_index"] or meta["video_relative_timestamp_seconds"] != src["video_relative_timestamp_seconds"]:
                raise AssertionError(f"Label/index/timestamp mismatch: {vid} frame {i}")
            if not np.array_equal(arr[i, 182:185], np.array([src["upper_body_pose_detected"], src["left_hand_detected"], src["right_hand_detected"]], dtype=np.float32)):
                raise AssertionError(f"Detection mask mismatch: {vid} frame {i}")
            for off, side in ((42, "left"), (105, "right")):
                hand = src[f"{side}_hand_landmarks"]
                block = arr[i, off:off + 63]
                if bool(src[f"{side}_hand_detected"]) != (hand is not None):
                    raise AssertionError(f"Source detection mask/null mismatch: {vid}")
                if hand is None and np.any(block != 0):
                    raise AssertionError(f"Missing hand fill is not zero: {vid} frame {i}")
                if hand is not None:
                    flattened = np.asarray([c for p in hand for c in (p["x"], p["y"], p["z"])], dtype=np.float32)
                    if not np.array_equal(block, flattened):
                        raise AssertionError(f"Hand feature mismatch: {vid} frame {i}")
            if not np.isfinite(arr[i][np.r_[0:42, 105:168, 168:185]]).all():
                raise AssertionError(f"Non-finite valid feature: {vid} frame {i}")
        if entry["frame_count"] != len(source_rows) or entry["sentence_label_exact"] != source_rows[0]["sentence_label_exact"]:
            raise AssertionError(f"Manifest metadata mismatch: {vid}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--features", type=Path, default=FEATURES)
    a = p.parse_args()
    validate(a.source, a.features)
    print("Feature validation passed")


if __name__ == "__main__":
    main()

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from preprocessing.features.prepare_isl_cslrt_features import frame_vector, prepare
from preprocessing.features.validate_isl_cslrt_features import validate


def record(index: int, left=None, right=None):
    pose = [{"index": n, "x": n / 30, "y": -0.1, "z": 0.2, "visibility": 0.9, "presence": None} for n in range(11, 25)]
    hand = lambda: [{"x": 0.1, "y": 1.1, "z": -0.2} for _ in range(21)]
    left = hand() if left else None
    right = hand() if right else None
    return {"video_id": "v1", "sentence_label_exact": "exact label", "frame_sample_index": index,
            "video_relative_timestamp_seconds": index * 0.2, "frame_status": "SUCCESS",
            "upper_body_pose_landmarks": pose, "upper_body_pose_detected": True,
            "left_hand_landmarks": left, "left_hand_detected": left is not None,
            "right_hand_landmarks": right, "right_hand_detected": right is not None}


class FeaturePipelineTests(unittest.TestCase):
    def test_schema_and_explicit_missing_hand_mask(self):
        row = record(0, left=False, right=True)
        x = frame_vector(row)
        self.assertEqual(x.shape, (185,))
        self.assertTrue(np.all(x[42:105] == 0))
        np.testing.assert_array_equal(x[182:185], [1, 0, 1])
        self.assertAlmostEqual(float(x[0]), 11 / 30, places=6)
        self.assertAlmostEqual(float(x[1]), -0.1, places=6)  # out-of-frame values stay intact

    def test_prepare_and_independent_validation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); source = root / "source"; out = root / "features"
            source.mkdir()
            rows = [record(0, False, True), record(1, True, False)]
            (source / "per_frame_landmarks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            with (source / "video_summary.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["Video ID", "Expected frames"]); w.writeheader(); w.writerow({"Video ID": "v1", "Expected frames": 2})
            prepare(source, out)
            validate(source, out)
            seq = np.load(out / "sequences/v1.npz", allow_pickle=False)["features"]
            self.assertEqual(seq.shape, (2, 185))
            saved = [json.loads(x) for x in (out / "frame_metadata.jsonl").read_text().splitlines()]
            self.assertEqual([r["frame_sample_index"] for r in saved], [0, 1])
            self.assertEqual([r["video_relative_timestamp_seconds"] for r in saved], [0.0, 0.2])


if __name__ == "__main__":
    unittest.main()

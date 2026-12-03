"""Safety tests for full extraction and its independent output validator."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from preprocessing.video import validate_isl_landmarks_full as independent_validator
from preprocessing.video.extract_isl_landmarks_full import (
    assemble_final_jsonl,
    build_run_config,
    commit_video_shard,
    ensure_resume_config,
    frame_content_manifest,
    load_committed_shard,
    make_frame_record,
    prepare_inputs,
    read_verified_frame,
    validate_frame_content_manifest,
    validate_video_records,
    write_video_shard,
)


def fixture_tables(frame_path: str = r"C:\processed\sequences\isl_abc123\frame_000000.jpg"):
    source_video = r"C:\corpus\Videos_Sentence_Level\hello\hello.mp4"
    inventory = [{
        "Full video path": source_video,
        "Workbook sentence label (original)": "hello there",
        "Video workbook path match status": "EXACT relative path match",
        "Annotation entry count for normalized full path": "1",
        "Workbook file path (original)": r"Videos_Sentence_Level\hello\hello.mp4",
        "File size (KB)": "12.5", "Resolution": "1920x1080", "Codec": "h264", "FPS": "25/1",
    }]
    summary = [{
        "Video ID": "isl_abc123", "Full source video path": source_video,
        "Sentence label (exact source value)": "hello there", "Video duration (seconds)": "1.0",
        "Resolution (audited)": "1920x1080", "Codec (audited)": "h264",
        "Source codec (FFprobe)": "h264", "Source FPS (FFprobe)": "25/1",
        "Extracted sampled frame count": "1",
    }]
    frame = {
        "Video ID": "isl_abc123", "Full source video path": source_video,
        "Sentence label (exact source value)": "hello there", "Frame sample index": "0",
        "Original decoded frame index": "0", "Sampling target timestamp (seconds)": "0.0",
        "Video-relative source timestamp (seconds)": "0.0", "Absolute source timestamp (seconds)": "0.0",
        "Original source PTS": "0", "Timestamp source": "best_effort_timestamp_time",
        "Source packet duration (seconds)": "0.04", "Source key-frame flag": "1", "Source picture type": "I",
        "Source frame width": "16", "Source frame height": "16",
        "Extracted frame width": "16", "Extracted frame height": "16",
        "Frame output path": frame_path, "Frame processing status": "SUCCESS",
    }
    return inventory, summary, [frame]


def create_test_jpg(path: Path, value: int = 25) -> None:
    import cv2
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", np.full((16, 16, 3), value, dtype=np.uint8))
    if not ok:
        raise RuntimeError("Could not create test JPEG")
    path.write_bytes(encoded.tobytes())


def test_landmarks() -> list[dict[str, object]]:
    return [{"index": i, "x": 0.5, "y": 0.5, "z": 9.0} for i in range(21)]


class FullLandmarkExtractionTests(unittest.TestCase):
    def test_input_preflight_requires_exact_annotation_label_and_inventory_path(self) -> None:
        inventory, summaries, frames = fixture_tables()
        videos, grouped = prepare_inputs(inventory, summaries, frames, expected_video_count=1, require_files=False)
        self.assertEqual(len(videos), 1)
        self.assertEqual(grouped["isl_abc123"][0]["Sentence label (exact source value)"], "hello there")
        summaries[0]["Sentence label (exact source value)"] = "Hello there"
        with self.assertRaisesRegex(ValueError, "Exact sentence-label mismatch"):
            prepare_inputs(inventory, summaries, frames, expected_video_count=1, require_files=False)

    def test_frame_record_preserves_path_timestamps_and_null_hands(self) -> None:
        _, summaries, frames = fixture_tables()
        record = make_frame_record(frames[0], summaries[0], "SUCCESS", None, None, None, None,
                                   {"Left": None, "Right": None})
        self.assertEqual(record["source_video_path"], summaries[0]["Full source video path"])
        self.assertEqual(record["source_frame_path"], frames[0]["Frame output path"])
        self.assertEqual(record["original_decoded_frame_index"], 0)
        self.assertEqual(record["video_relative_timestamp_seconds"], 0.0)
        self.assertIsNone(record["left_hand_landmarks"])
        self.assertIsNone(record["right_hand_landmarks"])
        self.assertIsNone(record["left_hand_handedness_confidence"])

    def test_video_reconciliation_rejects_duplicate_and_missing_records(self) -> None:
        _, summaries, frames = fixture_tables()
        record = make_frame_record(frames[0], summaries[0], "SUCCESS", None, None, None, None,
                                   {"Left": None, "Right": None})
        validate_video_records([record], summaries[0], frames)
        with self.assertRaisesRegex(ValueError, "Duplicate JSONL key"):
            validate_video_records([record, record], summaries[0], frames)
        with self.assertRaisesRegex(ValueError, "Frame-key set mismatch"):
            validate_video_records([], summaries[0], frames)

    def test_changed_jpg_content_before_resume_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.jpg"
            create_test_jpg(path)
            _, _, frames = fixture_tables(str(path))
            grouped = {"isl_abc123": frames}
            saved = frame_content_manifest(grouped)
            self.assertEqual(len(validate_frame_content_manifest(saved, grouped)), 1)
            create_test_jpg(path, value=220)
            with self.assertRaisesRegex(ValueError, "Frame content manifest mismatch"):
                validate_frame_content_manifest(saved, grouped)

    def test_missing_jpg_before_resume_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.jpg"
            create_test_jpg(path)
            _, _, frames = fixture_tables(str(path))
            grouped = {"isl_abc123": frames}
            saved = frame_content_manifest(grouped)
            path.unlink()
            with self.assertRaisesRegex(ValueError, "Cannot read approved frame input"):
                validate_frame_content_manifest(saved, grouped)

    def test_unreadable_jpg_is_rejected_during_hash_manifest_creation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.jpg"
            path.write_bytes(b"not a jpeg")
            _, _, frames = fixture_tables(str(path))
            with self.assertRaisesRegex(ValueError, "not a readable image"):
                frame_content_manifest({"isl_abc123": frames})

    def test_frame_mutation_after_preflight_aborts_before_inference(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.jpg"
            create_test_jpg(path)
            _, _, frames = fixture_tables(str(path))
            manifest = frame_content_manifest({"isl_abc123": frames})
            frames[0]["_expected_frame_sha256"] = manifest["entries"][0]["sha256"]
            create_test_jpg(path, value=180)
            with self.assertRaisesRegex(RuntimeError, "changed after preflight"):
                read_verified_frame(frames[0])

    def test_changed_extraction_configuration_is_rejected(self) -> None:
        baseline = {"run_fingerprint_sha256": "a", "holistic": {"model_complexity": 1}}
        changed = {"run_fingerprint_sha256": "b", "holistic": {"model_complexity": 2}}
        with self.assertRaisesRegex(ValueError, "settings"):
            ensure_resume_config(baseline, changed)

    def test_committed_shard_digest_is_verified_and_modification_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            temp_dir = root / "incomplete" / "isl_abc123.tmp"
            temp_dir.mkdir(parents=True)
            records_path = temp_dir / "records.jsonl"
            write_video_shard(records_path, [{"video_id": "isl_abc123", "frame_sample_index": 0}])
            committed = root / "committed" / "isl_abc123"
            committed.parent.mkdir()
            commit_video_shard(temp_dir, records_path, [{"video_id": "isl_abc123", "frame_sample_index": 0}],
                               "isl_abc123", committed)
            self.assertEqual(len(load_committed_shard(committed, "isl_abc123")), 1)
            with (committed / "records.jsonl").open("a", encoding="utf-8") as stream:
                stream.write("{}\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_committed_shard(committed, "isl_abc123")

    def test_interrupted_shard_commit_leaves_no_committed_shard(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            temp_dir = root / "incomplete" / "isl_abc123.tmp"
            temp_dir.mkdir(parents=True)
            records_path = temp_dir / "records.jsonl"
            records = [{"video_id": "isl_abc123", "frame_sample_index": 0}]
            write_video_shard(records_path, records)
            committed = root / "committed" / "isl_abc123"
            committed.parent.mkdir()
            import os
            real_replace = os.replace
            def interrupt_directory_promotion(source, destination):
                if Path(source) == temp_dir:
                    raise KeyboardInterrupt
                return real_replace(source, destination)
            with mock.patch("preprocessing.video.extract_isl_landmarks_full.os.replace", side_effect=interrupt_directory_promotion):
                with self.assertRaises(KeyboardInterrupt):
                    commit_video_shard(temp_dir, records_path, records, "isl_abc123", committed)
            self.assertFalse(committed.exists())
            self.assertTrue((temp_dir / "shard_integrity.json").is_file())

    def test_final_merge_interruption_never_publishes_final_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shard = root / "shard.jsonl"
            write_video_shard(shard, [{"video_id": "a", "frame_sample_index": 0}])
            final = root / "per_frame_landmarks.jsonl"
            def interrupt_validation(_: Path) -> None:
                raise KeyboardInterrupt
            with self.assertRaises(KeyboardInterrupt):
                assemble_final_jsonl([shard], final, interrupt_validation)
            self.assertFalse(final.exists())
            self.assertEqual(len(list(root.glob(".per_frame_landmarks.jsonl.*.partial"))), 1)

    def test_validator_flags_non_numeric_and_non_finite_coordinates(self) -> None:
        errors: list[str] = []
        warnings: list[str] = []
        from collections import Counter
        record = {"left_hand_detected": True, "left_hand_landmarks": test_landmarks(),
                  "right_hand_detected": False, "right_hand_landmarks": None,
                  "upper_body_pose_detected": False, "upper_body_pose_landmarks": None}
        record["left_hand_landmarks"][0]["x"] = "bad"
        record["left_hand_landmarks"][1]["y"] = float("inf")
        independent_validator.check_landmarks(record, Counter(), errors, warnings, "test:0")
        self.assertTrue(any(".x must be numeric and finite" in error for error in errors))
        self.assertTrue(any(".y must be numeric and finite" in error for error in errors))

    def test_validator_warns_for_out_of_frame_xy_but_accepts_unbounded_finite_z(self) -> None:
        errors: list[str] = []
        warnings: list[str] = []
        from collections import Counter
        record = {"left_hand_detected": True, "left_hand_landmarks": test_landmarks(),
                  "right_hand_detected": False, "right_hand_landmarks": None,
                  "upper_body_pose_detected": False, "upper_body_pose_landmarks": None}
        record["left_hand_landmarks"][0]["x"] = 1.25
        record["left_hand_landmarks"][0]["z"] = -8.5
        independent_validator.check_landmarks(record, Counter(), errors, warnings, "test:0")
        self.assertEqual(errors, [])
        self.assertEqual(len(warnings), 1)
        self.assertIn("outside normalized [0,1]", warnings[0])


class IndependentValidatorIntegrationTests(unittest.TestCase):
    def test_validate_returns_coordinate_errors_and_out_of_range_warnings_separately(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inventory, summaries, frames = fixture_tables()
            videos, grouped = prepare_inputs(inventory, summaries, frames, expected_video_count=1, require_files=False)
            summary = videos[0]
            landmarks = test_landmarks()
            landmarks[0]["x"] = 1.3
            landmarks[0]["z"] = 4.0
            landmarks[1]["y"] = None
            record = make_frame_record(frames[0], summary, "SUCCESS", None, landmarks, None, None,
                                       {"Left": None, "Right": None})
            (root / "per_frame_landmarks.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
            self._write_csv(root / "inventory.csv", inventory)
            summary_for_csv = {key: value for key, value in summaries[0].items() if not key.startswith("_")}
            self._write_csv(root / "summary.csv", summary_for_csv)
            with (root / "frames.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(frames[0]))
                writer.writeheader(); writer.writerows(frames)
            (root / "video_progress.json").write_text(json.dumps({
                "finalized": True,
                "final_jsonl": "per_frame_landmarks.jsonl",
                "final_jsonl_sha256": hashlib.sha256((root / "per_frame_landmarks.jsonl").read_bytes()).hexdigest(),
            }), encoding="utf-8")
            with mock.patch.multiple(
                independent_validator,
                INVENTORY=root / "inventory.csv",
                VIDEO_SUMMARY=root / "summary.csv",
                FRAME_MANIFEST=root / "frames.csv",
                EXPECTED_VIDEOS=1,
            ):
                errors, warnings, counts = independent_validator.validate(root)
            self.assertTrue(any("must be numeric and finite" in error for error in errors))
            self.assertTrue(any("outside normalized [0,1]" in warning for warning in warnings))
            self.assertEqual(counts["invalid_coordinate_values"], 1)
            self.assertEqual(counts["out_of_frame_xy_values"], 1)
            capture = io.StringIO()
            with mock.patch.object(sys, "argv", ["validate", "--output-root", str(root)]), mock.patch.multiple(
                independent_validator,
                INVENTORY=root / "inventory.csv",
                VIDEO_SUMMARY=root / "summary.csv",
                FRAME_MANIFEST=root / "frames.csv",
                EXPECTED_VIDEOS=1,
            ), mock.patch("sys.stdout", new=capture):
                self.assertEqual(independent_validator.main(), 1, capture.getvalue())

            # Out-of-frame x remains a warning only; finite z may be outside [0,1].
            record["left_hand_landmarks"][1]["y"] = 0.5
            final_path = root / "per_frame_landmarks.jsonl"
            final_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            state = json.loads((root / "video_progress.json").read_text(encoding="utf-8"))
            state["final_jsonl_sha256"] = hashlib.sha256(final_path.read_bytes()).hexdigest()
            (root / "video_progress.json").write_text(json.dumps(state), encoding="utf-8")
            capture = io.StringIO()
            with mock.patch.object(sys, "argv", ["validate", "--output-root", str(root)]), mock.patch.multiple(
                independent_validator,
                INVENTORY=root / "inventory.csv",
                VIDEO_SUMMARY=root / "summary.csv",
                FRAME_MANIFEST=root / "frames.csv",
                EXPECTED_VIDEOS=1,
            ), mock.patch("sys.stdout", new=capture):
                self.assertEqual(independent_validator.main(), 0, capture.getvalue())

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, str]] | dict[str, str]) -> None:
        if isinstance(rows, dict):
            rows = [rows]
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)


if __name__ == "__main__":
    unittest.main()

"""Synthetic-only tests for loading and preprocessing motion-feature sequences."""
from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from preprocessing.features.nested_cv_pipeline import (
    NestedCVError,
    NestedCVInputPipeline,
    TrainingOnlyCoordinateNormalizer,
)
from preprocessing.features.sequence_batching import collate_sequences
from preprocessing.features.sequence_loader import (
    MOTION_FEATURE_DIMENSION,
    SequenceLoadError,
    VideoSequence,
    VideoSequenceLoader,
)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class SyntheticMotionDataset:
    def __init__(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        outputs = self.root / "outputs"
        self.design_dir = outputs / "dataset_audit" / "final_split_design"
        self.inventory_dir = outputs / "processed" / "isl_cslrt" / "modeling_inventory_v1"
        self.baseline_dir = outputs / "processed" / "isl_cslrt" / "features_v1"
        self.motion_dir = outputs / "processed" / "isl_cslrt" / "features_motion_v1"
        for directory in (
            self.design_dir,
            self.inventory_dir,
            self.baseline_dir / "sequences",
            self.motion_dir / "sequences",
        ):
            directory.mkdir(parents=True, exist_ok=True)

        schema = {
            "feature_dimension": 356,
            "groups": [
                {"name": "baseline_features", "start_index": 0, "end_index": 184, "channel_count": 185, "description": "Original features."},
                {"name": "pose_displacement", "start_index": 185, "end_index": 226, "channel_count": 42, "description": "Pose displacement."},
                {"name": "anatomical_left_hand_displacement", "start_index": 227, "end_index": 289, "channel_count": 63, "description": "Left-hand displacement."},
                {"name": "anatomical_right_hand_displacement", "start_index": 290, "end_index": 352, "channel_count": 63, "description": "Right-hand displacement."},
            ],
            "validity_flags": [
                {"name": "pose_motion_valid", "index": 353, "meaning": "At least one pose landmark is valid."},
                {"name": "left_hand_motion_valid", "index": 354, "meaning": "Left-hand displacement is valid."},
                {"name": "right_hand_motion_valid", "index": 355, "meaning": "Right-hand displacement is valid."},
            ],
        }
        self.retained_ids = [f"class{label}-fold{fold}" for label in range(3) for fold in range(1, 6)]
        self.held_ids = ["held-video"]
        inventory_rows: list[dict[str, object]] = []
        split_rows: list[dict[str, object]] = []
        held_rows: list[dict[str, object]] = []
        baseline_entries: list[dict[str, object]] = []
        motion_entries: list[dict[str, object]] = []
        source_hashes: dict[str, str] = {}
        self.fold_by_id: dict[str, int] = {}
        interval_aggregate = {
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
        metadata_rows: list[dict[str, object]] = []

        for video_index, video_id in enumerate(self.retained_ids + self.held_ids):
            is_retained = video_id in self.retained_ids
            label = f"class {video_index // 5}" if is_retained else "held class"
            fold = video_index % 5 + 1 if is_retained else 1
            self.fold_by_id[video_id] = fold
            status = "RETAINED_APPROVED_SPLIT" if is_retained else "HELD_EXCLUDED_FROM_MODELING"
            baseline = np.zeros((2, 185), dtype=np.float32)
            baseline[:, :42] = np.asarray([0.0, 1.0], dtype=np.float32)[:, None]
            baseline[:, 42:105] = np.asarray([0.0, 2.0], dtype=np.float32)[:, None]
            baseline[:, 105:168] = np.asarray([0.0, 3.0], dtype=np.float32)[:, None]
            baseline[:, 168:182] = 1.0
            baseline[:, 182:185] = 1.0
            baseline_path = self.baseline_dir / "sequences" / f"{video_id}.npz"
            np.savez_compressed(baseline_path, features=baseline)
            baseline_file_hash = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
            source_hashes[video_id] = baseline_file_hash
            content_hash = hashlib.sha256(np.ascontiguousarray(baseline).tobytes()).hexdigest()
            baseline_entries.append({"video_id": video_id, "sequence_file": f"sequences/{video_id}.npz"})

            motion = np.zeros((2, 356), dtype=np.float32)
            motion[:, :185] = baseline
            motion[1, 185:353] = 1.0
            motion[1, 353:356] = 1.0
            motion_path = self.motion_dir / "sequences" / f"{video_id}.npz"
            np.savez_compressed(motion_path, features=motion)
            motion_hash = hashlib.sha256(np.ascontiguousarray(motion).tobytes()).hexdigest()
            interval_counts = {
                "temporal_intervals": 1,
                "cadence_invalid_intervals": 0,
                "pose_motion_valid": 1,
                "pose_motion_invalid": 0,
                "left_hand_motion_valid": 1,
                "left_hand_motion_invalid": 0,
                "right_hand_motion_valid": 1,
                "right_hand_motion_invalid": 0,
            }
            motion_entries.append({
                "video_id": video_id,
                "sentence_label_exact": label,
                "modeling_status": status,
                "frame_count": 2,
                "feature_dimension": 356,
                "sequence_file": f"sequences/{video_id}.npz",
                "feature_content_sha256": motion_hash,
                "baseline_npz_source_sha256": baseline_file_hash,
                "motion_interval_counts": interval_counts,
            })
            if is_retained:
                common = {
                    "video_id": video_id,
                    "sentence_label_exact": label,
                    "frame_count": 2,
                    "duplicate_group_id": "",
                    "feature_sequence_path": f"../features_v1/sequences/{video_id}.npz",
                    "feature_content_sha256": content_hash,
                }
                inventory_rows.append({
                    **common,
                    "inventory_order": len(inventory_rows) + 1,
                    "feature_dimension": 185,
                    "selection_status": "retained_unique_video",
                })
                split_rows.append({
                    **common,
                    "outer_test_fold": fold,
                    "fold_assignment": f"test in fold {fold}",
                    "random_seed": 20261203,
                    "feature_sequence_path": f"../../processed/isl_cslrt/features_v1/sequences/{video_id}.npz",
                    "manifest_status": "PROPOSED_NOT_APPROVED",
                })
            else:
                held_rows.append({
                    "video_id": video_id,
                    "sentence_label_exact": label,
                    "frame_count": 2,
                    "feature_sequence_path": f"../features_v1/sequences/{video_id}.npz",
                })

            interval_aggregate["first_frames_excluded_from_interval_counts"] += 1
            interval_aggregate["temporal_intervals"] += 1
            for prefix in ("pose", "left_hand", "right_hand"):
                interval_aggregate[f"{prefix}_motion_valid"] += 1
                interval_aggregate[f"{prefix}_motion_invalid"] += 0
            metadata_rows.extend([
                {
                    "video_id": video_id,
                    "sentence_label_exact": label,
                    "modeling_status": status,
                    "frame_sample_index": 0,
                    "original_decoded_frame_index": 0,
                    "video_relative_timestamp_seconds": 0.0,
                    "motion_interval_valid": 0,
                    "motion_interval_status": "first_frame_no_predecessor",
                    "pose_motion_valid": 0,
                    "left_hand_motion_valid": 0,
                    "right_hand_motion_valid": 0,
                },
                {
                    "video_id": video_id,
                    "sentence_label_exact": label,
                    "modeling_status": status,
                    "frame_sample_index": 1,
                    "original_decoded_frame_index": 1,
                    "video_relative_timestamp_seconds": 0.2,
                    "motion_interval_valid": 1,
                    "motion_interval_status": "valid",
                    "pose_motion_valid": 1,
                    "left_hand_motion_valid": 1,
                    "right_hand_motion_valid": 1,
                },
            ])

        _write_csv(self.design_dir / "manifest.csv", split_rows)
        _write_csv(self.inventory_dir / "modeling_inventory.csv", inventory_rows)
        _write_csv(self.inventory_dir / "held_records.csv", held_rows)
        self.manifest_path = self.design_dir / "manifest.csv"
        self.inventory_path = self.inventory_dir / "modeling_inventory.csv"
        self.held_path = self.inventory_dir / "held_records.csv"
        self.approval_record_path = self.design_dir / "split_approval_record.md"
        self.approval_record_path.write_text("synthetic HUMAN_APPROVED record\n", encoding="utf-8")
        baseline_manifest = {
            "config": {"feature_dimension": 185},
            "videos": baseline_entries,
        }
        baseline_manifest_path = self.baseline_dir / "feature_manifest.json"
        baseline_manifest_path.write_text(json.dumps(baseline_manifest), encoding="utf-8")
        self.motion_manifest_path = self.motion_dir / "feature_manifest.json"
        motion_manifest = {
            "config": {
                "feature_dimension": 356,
                "base_feature_dimension": 185,
                "pose_visibility_threshold": 0.5,
                "channel_schema": schema,
                "expected_interval_seconds": 0.2,
                "interval_tolerance_seconds": 1e-6,
                "expected_record_counts": {"source": 16, "retained": 15, "held": 1},
                "aggregate_motion_interval_counts": interval_aggregate,
                "sources": {
                    "baseline_npz_sha256_by_video": source_hashes,
                    "approved_split_sha256": hashlib.sha256(
                        self.manifest_path.read_bytes()
                    ).hexdigest(),
                    "approved_split_manifest_sha256_verified": hashlib.sha256(
                        self.manifest_path.read_bytes()
                    ).hexdigest(),
                    "split_approval_record_sha256": hashlib.sha256(
                        self.approval_record_path.read_bytes()
                    ).hexdigest(),
                    "modeling_inventory_sha256": hashlib.sha256(
                        self.inventory_path.read_bytes()
                    ).hexdigest(),
                    "held_records_sha256": hashlib.sha256(
                        self.held_path.read_bytes()
                    ).hexdigest(),
                    "base_feature_manifest_sha256": hashlib.sha256(
                        baseline_manifest_path.read_bytes()
                    ).hexdigest(),
                },
            },
            "videos": motion_entries,
        }
        self.motion_manifest_path.write_text(json.dumps(motion_manifest), encoding="utf-8")
        with (self.motion_dir / "frame_metadata.jsonl").open("w", encoding="utf-8") as stream:
            for row in metadata_rows:
                stream.write(json.dumps(row) + "\n")

    def close(self) -> None:
        self.temp.cleanup()


class MotionLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = SyntheticMotionDataset()

    def tearDown(self) -> None:
        self.data.close()

    def loader(
        self,
        *,
        motion_manifest_path: Path | None = None,
        approval_record_path: Path | None = None,
        baseline_feature_manifest_path: Path | None = None,
    ) -> VideoSequenceLoader:
        with patch(
            "preprocessing.features.sequence_loader.BASE_FEATURES_ROOT",
            self.data.baseline_dir,
        ):
            return VideoSequenceLoader(
                self.data.manifest_path,
                self.data.inventory_path,
                feature_version="motion",
                motion_feature_manifest_path=motion_manifest_path or self.data.motion_manifest_path,
                held_records_path=self.data.held_path,
                approval_record_path=approval_record_path or self.data.approval_record_path,
                baseline_feature_manifest_path=baseline_feature_manifest_path,
            )

    def test_motion_loading_preserves_approved_folds_and_excludes_held_ids(self) -> None:
        loader = self.loader()
        self.assertEqual(set(loader.video_ids), set(self.data.retained_ids))
        self.assertTrue(set(loader.video_ids).isdisjoint(self.data.held_ids))
        for sample in loader.load_all():
            self.assertEqual(sample.features.shape, (2, MOTION_FEATURE_DIMENSION))
            self.assertEqual(sample.feature_dimension, MOTION_FEATURE_DIMENSION)
            self.assertEqual(sample.outer_test_fold, self.data.fold_by_id[sample.video_id])
            self.assertIsNotNone(sample.motion_valid_mask)
            self.assertTrue(sample.motion_valid_mask[1].all())
            with np.load(
                self.data.baseline_dir / "sequences" / f"{sample.video_id}.npz",
                allow_pickle=False,
            ) as archive:
                np.testing.assert_array_equal(sample.features[:, :185], archive["features"])
        with self.assertRaisesRegex(SequenceLoadError, "Unknown video_id"):
            loader.load_video(self.data.held_ids[0])

    def test_nested_pipeline_keeps_held_records_out_of_every_partition(self) -> None:
        with patch(
            "preprocessing.features.sequence_loader.BASE_FEATURES_ROOT",
            self.data.baseline_dir,
        ):
            planner = NestedCVInputPipeline(
                self.data.manifest_path,
                self.data.inventory_path,
                self.data.held_path,
                feature_version="motion",
                motion_feature_manifest_path=self.data.motion_manifest_path,
                approval_record_path=self.data.approval_record_path,
            )
        plan = planner.plan_outer_fold(1)
        held = set(self.data.held_ids)
        self.assertFalse(held & {sample.video_id for sample in plan.development_sequences})
        self.assertFalse(held & {sample.video_id for sample in plan.outer_test_sequences})
        for inner in plan.inner_folds:
            self.assertFalse(held & {sample.video_id for sample in inner.training_sequences})
            self.assertFalse(held & {sample.video_id for sample in inner.validation_sequences})
        prepared = planner.prepare_inner_fold(plan, 1, batch_size=2)
        self.assertEqual(prepared.normalization.feature_dimension, 356)
        self.assertTrue(
            all(batch.features.shape[2] == 356 for batch in prepared.training_batches)
        )
        self.assertTrue(
            all(batch.features.shape[2] == 356 for batch in prepared.validation_batches)
        )
        self.assertTrue(
            all(batch.motion_valid_mask is not None for batch in prepared.training_batches)
        )

    def test_corrupt_schema_and_role_are_rejected(self) -> None:
        original = json.loads(self.data.motion_manifest_path.read_text(encoding="utf-8"))
        broken_schema = json.loads(json.dumps(original))
        broken_schema["config"]["channel_schema"]["groups"][1]["start_index"] = 186
        schema_path = self.data.motion_dir / "bad_schema.json"
        schema_path.write_text(json.dumps(broken_schema), encoding="utf-8")
        with self.assertRaisesRegex(SequenceLoadError, "channel group"):
            VideoSequenceLoader(
                self.data.manifest_path, self.data.inventory_path,
                feature_version="motion", motion_feature_manifest_path=schema_path,
                held_records_path=self.data.held_path,
                approval_record_path=self.data.approval_record_path,
            )
        broken_role = json.loads(json.dumps(original))
        broken_role["videos"][0]["modeling_status"] = "HELD_EXCLUDED_FROM_MODELING"
        role_path = self.data.motion_dir / "bad_role.json"
        role_path.write_text(json.dumps(broken_role), encoding="utf-8")
        with self.assertRaisesRegex(SequenceLoadError, "Incorrect modeling role"):
            VideoSequenceLoader(
                self.data.manifest_path, self.data.inventory_path,
                feature_version="motion", motion_feature_manifest_path=role_path,
                held_records_path=self.data.held_path,
                approval_record_path=self.data.approval_record_path,
            )
        broken_hash = json.loads(json.dumps(original))
        broken_hash["config"]["sources"]["baseline_npz_sha256_by_video"][self.data.retained_ids[0]] = "0" * 64
        hash_path = self.data.motion_dir / "bad_source_hash.json"
        hash_path.write_text(json.dumps(broken_hash), encoding="utf-8")
        with self.assertRaisesRegex(SequenceLoadError, "source hash metadata mismatch"):
            self.loader(motion_manifest_path=hash_path)

    def test_missing_provenance_files_and_hashes_fail_closed(self) -> None:
        with self.assertRaisesRegex(SequenceLoadError, "source file for split_approval_record_sha256 is missing"):
            self.loader(
                approval_record_path=self.data.design_dir / "missing_approval.md"
            )
        with self.assertRaisesRegex(SequenceLoadError, "source file for base_feature_manifest_sha256 is missing"):
            self.loader(
                baseline_feature_manifest_path=self.data.baseline_dir / "missing_manifest.json"
            )

        manifest = json.loads(self.data.motion_manifest_path.read_text(encoding="utf-8"))
        del manifest["config"]["sources"]["held_records_sha256"]
        missing_hash_path = self.data.motion_dir / "missing_source_hash.json"
        missing_hash_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(SequenceLoadError, "lacks a valid held_records_sha256"):
            self.loader(motion_manifest_path=missing_hash_path)

    def test_mismatched_provenance_hash_fails_closed(self) -> None:
        manifest = json.loads(self.data.motion_manifest_path.read_text(encoding="utf-8"))
        manifest["config"]["sources"]["modeling_inventory_sha256"] = "0" * 64
        mismatch_path = self.data.motion_dir / "mismatched_inventory_hash.json"
        mismatch_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(SequenceLoadError, "source hash mismatch for modeling_inventory_sha256"):
            self.loader(motion_manifest_path=mismatch_path)


class MotionNormalizationTests(unittest.TestCase):
    @staticmethod
    def make_sequence(
        video_id: str,
        displacement: tuple[float, float, float],
        *,
        validation_value: float | None = None,
    ) -> VideoSequence:
        features = np.zeros((2, 356), dtype=np.float32)
        features[:, 182:185] = 1.0
        mask = np.zeros((2, 168), dtype=np.bool_)
        mask[1, (0, 42, 105)] = True
        features[1, 185 + 0] = displacement[0]
        features[1, 185 + 42] = displacement[1]
        features[1, 185 + 105] = displacement[2]
        features[1, 353:356] = 1.0
        if validation_value is not None:
            features[1, 185] = validation_value
        return VideoSequence(video_id, "class", 1, features, mask)

    def test_motion_statistics_use_training_only_and_skip_invalid_coordinates(self) -> None:
        train_a = self.make_sequence("train-a", (1.0, 10.0, 2.0))
        train_b = self.make_sequence("train-b", (3.0, 30.0, 4.0))
        validation = self.make_sequence("validation", (5.0, 50.0, 6.0), validation_value=100000.0)
        train_batch = collate_sequences([train_a, train_b], partition="train")
        stats = TrainingOnlyCoordinateNormalizer.fit(
            [train_batch], expected_training_video_ids=["train-a", "train-b"]
        )
        self.assertEqual(stats.feature_dimension, 356)
        self.assertEqual(stats.training_video_ids, ("train-a", "train-b"))
        self.assertEqual(stats.motion_mean[0], 2.0)
        self.assertEqual(stats.motion_mean[42], 20.0)
        self.assertEqual(stats.motion_mean[105], 3.0)
        self.assertEqual(stats.motion_observed_count[1], 0)
        transformed = TrainingOnlyCoordinateNormalizer.transform([validation], stats)[0]
        self.assertAlmostEqual(float(transformed.features[1, 185]), (100000.0 - 2.0) / 1.0)
        self.assertTrue(np.all(transformed.features[:, 186] == 0.0))
        np.testing.assert_array_equal(transformed.features[:, 353:356], validation.features[:, 353:356])

    def test_nonzero_invalid_motion_is_rejected_instead_of_fitting_statistics(self) -> None:
        sample = self.make_sequence("train", (1.0, 2.0, 3.0))
        sample.features[1, 186] = 999.0
        batch = collate_sequences([sample], partition="train")
        with self.assertRaisesRegex(NestedCVError, "zero-filled"):
            TrainingOnlyCoordinateNormalizer.fit(
                [batch], expected_training_video_ids=["train"]
            )

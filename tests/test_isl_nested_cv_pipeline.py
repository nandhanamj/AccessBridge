"""Synthetic and dataset integration tests for nested ISL input preparation."""
from __future__ import annotations

import csv
import hashlib
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from preprocessing.features.nested_cv_pipeline import (
    NestedCVError,
    NestedCVInputPipeline,
    TrainingOnlyCoordinateNormalizer,
)
from preprocessing.features.sequence_batching import PaddedSequenceBatch, collate_sequences
from preprocessing.features.sequence_loader import VideoSequence, VideoSequenceLoader, SequenceLoadError


REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "outputs/dataset_audit/final_split_design/proposed_nested_5fold_manifest.csv"
INVENTORY = REPO / "outputs/processed/isl_cslrt/modeling_inventory_v1/modeling_inventory.csv"
HELD = REPO / "outputs/processed/isl_cslrt/modeling_inventory_v1/held_records.csv"


def seq(video_id: str, label: str, values: list[float], *, left: int = 1, right: int = 1) -> VideoSequence:
    features = np.zeros((len(values), 185), dtype=np.float32)
    for index, value in enumerate(values):
        features[index, :42] = value
        features[index, 42:105] = value * 10 if left else 0.0
        features[index, 105:168] = value * 2 if right else 0.0
        features[index, 168:182] = 0.25 + value * 0.01
        features[index, 182:185] = (1.0, float(left), float(right))
    return VideoSequence(video_id, label, 1, features)


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class NormalizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.present = seq("train-present", "A", [2.0], left=1, right=1)
        self.absent = seq("train-absent", "B", [4.0, 6.0], left=0, right=1)
        self.validation = seq("validation", "A", [100.0], left=1, right=1)
        self.original_present = self.present.features.copy()
        self.original_absent = self.absent.features.copy()
        self.original_validation = self.validation.features.copy()

    def make_stats(self):
        padded = collate_sequences([self.present, self.absent], partition="train")
        # A huge padded value must not contribute because its valid_mask is False.
        padded.features[0, 1, :] = np.float32(1_000_000)
        stats = TrainingOnlyCoordinateNormalizer.fit(
            [padded], expected_training_video_ids=["train-present", "train-absent"]
        )
        return padded, stats

    def test_statistics_only_use_training_video_ids(self) -> None:
        _, stats = self.make_stats()
        self.assertEqual(stats.training_video_ids, ("train-absent", "train-present"))
        self.assertEqual(stats.method, "image_relative_per_channel_mean_std")

    def test_mask_channels_are_not_normalized(self) -> None:
        _, stats = self.make_stats()
        transformed = TrainingOnlyCoordinateNormalizer.transform([self.present], stats)[0]
        np.testing.assert_array_equal(transformed.features[:, 182:185], self.present.features[:, 182:185])

    def test_missing_hand_coordinates_are_excluded_from_statistics(self) -> None:
        _, stats = self.make_stats()
        # Channel 42 is the first left-hand coordinate; only one real training
        # frame had left_hand_present=1. Missing-hand zero fills are excluded.
        self.assertEqual(stats.observed_count[42], 1)
        self.assertEqual(stats.mean[42], 20.0)
        self.assertEqual(stats.scale[42], 1.0)  # one observed value: safe no-op scale

    def test_padded_timesteps_are_excluded_from_statistics(self) -> None:
        padded, stats = self.make_stats()
        self.assertFalse(padded.valid_mask[0, 1])
        self.assertEqual(stats.observed_count[0], 3)
        self.assertEqual(stats.mean[0], 4.0)

    def test_validation_data_cannot_affect_fitted_statistics(self) -> None:
        _, stats = self.make_stats()
        mean_before = stats.mean.copy()
        scale_before = stats.scale.copy()
        transformed_validation = TrainingOnlyCoordinateNormalizer.transform([self.validation], stats)[0]
        np.testing.assert_array_equal(stats.mean, mean_before)
        np.testing.assert_array_equal(stats.scale, scale_before)
        self.assertAlmostEqual(float(transformed_validation.features[0, 0]), (100.0 - 4.0) / stats.scale[0], places=5)

    def test_fit_rejects_validation_or_outer_test_batches(self) -> None:
        val_batch = collate_sequences([self.validation], partition="validation")
        with self.assertRaisesRegex(NestedCVError, "require training batches"):
            TrainingOnlyCoordinateNormalizer.fit([val_batch], expected_training_video_ids=["validation"])

    def test_fit_requires_exact_expected_training_id_set(self) -> None:
        train_batch = collate_sequences([self.present], partition="train")
        with self.assertRaisesRegex(NestedCVError, "did not receive all expected"):
            TrainingOnlyCoordinateNormalizer.fit(
                [train_batch], expected_training_video_ids=["train-present", "other"]
            )

    def test_transform_preserves_original_arrays_visibility_and_missing_fill(self) -> None:
        _, stats = self.make_stats()
        transformed = TrainingOnlyCoordinateNormalizer.transform([self.present, self.absent], stats)
        np.testing.assert_array_equal(self.present.features, self.original_present)
        np.testing.assert_array_equal(self.absent.features, self.original_absent)
        for before, after in zip((self.present, self.absent), transformed):
            np.testing.assert_array_equal(after.features[:, 168:185], before.features[:, 168:185])
        np.testing.assert_array_equal(transformed[1].features[:, 42:105], np.zeros((2, 63), dtype=np.float32))

    def test_valid_mask_kept_correct_when_normalized_sequences_are_rebatched(self) -> None:
        _, stats = self.make_stats()
        transformed = TrainingOnlyCoordinateNormalizer.transform([self.present, self.absent], stats)
        batch = collate_sequences(transformed, partition="train")
        np.testing.assert_array_equal(batch.lengths, [1, 2])
        np.testing.assert_array_equal(batch.valid_mask, [[True, False], [True, True]])


class SyntheticNestedPlannerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.design = self.root / "outputs/dataset_audit/final_split_design"
        self.invdir = self.root / "outputs/processed/isl_cslrt/modeling_inventory_v1"
        self.feature_root = self.root / "outputs/processed/isl_cslrt/features_v1"
        self.design.mkdir(parents=True)
        self.invdir.mkdir(parents=True)
        (self.feature_root / "sequences").mkdir(parents=True)
        manifest_rows = []
        inventory_rows = []
        self.arrays = {}
        for label_index in range(3):
            label = f"class {label_index}"
            for fold in range(1, 6):
                video_id = f"c{label_index}-f{fold}"
                features = seq(video_id, label, [float(label_index + fold), float(label_index + fold + 1)]).features
                path = self.feature_root / "sequences" / f"{video_id}.npz"
                np.savez_compressed(path, features=features)
                digest = hashlib.sha256(np.ascontiguousarray(features).tobytes()).hexdigest()
                self.arrays[video_id] = features.copy()
                inventory_rows.append({
                    "inventory_order": len(inventory_rows) + 1,
                    "video_id": video_id,
                    "sentence_label_exact": label,
                    "feature_sequence_path": f"../features_v1/sequences/{video_id}.npz",
                    "frame_count": 2,
                    "feature_dimension": 185,
                    "feature_content_sha256": digest,
                    "duplicate_group_id": "",
                    "selection_status": "retained_unique_video",
                })
                manifest_rows.append({
                    "video_id": video_id,
                    "sentence_label_exact": label,
                    "outer_test_fold": fold,
                    "fold_assignment": f"test in fold {fold}",
                    "random_seed": 20261203,
                    "duplicate_group_id": "",
                    "duplicate_group_information": "unique",
                    "feature_sequence_path": f"../../processed/isl_cslrt/features_v1/sequences/{video_id}.npz",
                    "frame_count": 2,
                    "manifest_status": "PROPOSED_NOT_APPROVED",
                })
        self.manifest_path = self.design / "manifest.csv"
        self.inventory_path = self.invdir / "modeling_inventory.csv"
        self.held_path = self.invdir / "held_records.csv"
        write_csv(self.manifest_path, manifest_rows, list(manifest_rows[0]))
        write_csv(self.inventory_path, inventory_rows, list(inventory_rows[0]))
        write_csv(
            self.held_path,
            [{"video_id": "held-video", "sentence_label_exact": "held label"}],
            ["video_id", "sentence_label_exact"],
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def planner(self) -> NestedCVInputPipeline:
        return NestedCVInputPipeline(self.manifest_path, self.inventory_path, self.held_path)

    def test_exactly_five_outer_folds_and_every_video_test_once(self) -> None:
        planner = self.planner()
        plans = planner.plan_all_outer_folds()
        self.assertEqual(len(plans), 5)
        tests = [s.video_id for plan in plans for s in plan.outer_test_sequences]
        self.assertEqual(len(tests), 15)
        self.assertEqual(len(set(tests)), 15)

    def test_outer_test_never_enters_inner_partitions(self) -> None:
        for plan in self.planner().plan_all_outer_folds():
            test_ids = {s.video_id for s in plan.outer_test_sequences}
            for inner in plan.inner_folds:
                ids = {s.video_id for s in inner.training_sequences + inner.validation_sequences}
                self.assertFalse(ids & test_ids)

    def test_development_videos_validate_once_across_three_folds(self) -> None:
        for plan in self.planner().plan_all_outer_folds():
            self.assertEqual(len(plan.inner_folds), 3)
            validation_ids = [s.video_id for inner in plan.inner_folds for s in inner.validation_sequences]
            self.assertEqual(Counter(validation_ids), Counter(s.video_id for s in plan.development_sequences))

    def test_inner_train_validation_are_disjoint_and_complete(self) -> None:
        for plan in self.planner().plan_all_outer_folds():
            dev_ids = {s.video_id for s in plan.development_sequences}
            for inner in plan.inner_folds:
                train_ids = {s.video_id for s in inner.training_sequences}
                val_ids = {s.video_id for s in inner.validation_sequences}
                self.assertFalse(train_ids & val_ids)
                self.assertEqual(train_ids | val_ids, dev_ids)
                self.assertEqual(len(train_ids), len(inner.training_sequences))
                self.assertEqual(len(val_ids), len(inner.validation_sequences))

    def test_held_record_is_not_used(self) -> None:
        plan = self.planner().plan_outer_fold(1)
        all_ids = {s.video_id for s in plan.development_sequences + plan.outer_test_sequences}
        self.assertNotIn("held-video", all_ids)

    def test_repeat_planning_with_same_seed_is_identical(self) -> None:
        a = self.planner().plan_all_outer_folds()
        b = self.planner().plan_all_outer_folds()
        signature = lambda plans: tuple(
            tuple(tuple(s.video_id for s in inner.validation_sequences) for inner in plan.inner_folds)
            for plan in plans
        )
        self.assertEqual(signature(a), signature(b))

    def test_inner_assignments_are_class_stratified(self) -> None:
        for plan in self.planner().plan_all_outer_folds():
            label_set = {s.sentence_label_exact for s in plan.development_sequences}
            for inner in plan.inner_folds:
                self.assertEqual({s.sentence_label_exact for s in inner.validation_sequences}, label_set)
                self.assertEqual({s.sentence_label_exact for s in inner.training_sequences}, label_set)

    def test_manifest_without_outer_fold_information_fails_clearly(self) -> None:
        rows = []
        with self.manifest_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            row.pop("outer_test_fold")
        broken = self.design / "missing-fold.csv"
        write_csv(broken, rows, list(rows[0]))
        with self.assertRaises((SequenceLoadError, NestedCVError)):
            NestedCVInputPipeline(broken, self.inventory_path, self.held_path)

    def test_invalid_outer_fold_fails_clearly(self) -> None:
        with self.assertRaisesRegex(NestedCVError, "outer_fold must"):
            self.planner().plan_outer_fold(6)

    def test_pipeline_prepares_separate_train_validation_batches(self) -> None:
        planner = self.planner()
        outer = planner.plan_outer_fold(1)
        prepared = planner.prepare_inner_fold(outer, 1, batch_size=2)
        self.assertTrue(all(batch.partition == "train" for batch in prepared.training_batches))
        self.assertTrue(all(batch.partition == "validation" for batch in prepared.validation_batches))
        train_ids = {vid for batch in prepared.training_batches for vid in batch.video_ids.tolist()}
        val_ids = {vid for batch in prepared.validation_batches for vid in batch.video_ids.tolist()}
        test_ids = {s.video_id for s in prepared.outer_test_sequences}
        self.assertFalse(train_ids & val_ids)
        self.assertFalse(test_ids & (train_ids | val_ids))


class DatasetIntegrationNestedPipelineTests(unittest.TestCase):
    def test_actual_manifest_plans_and_prepares_one_inner_fold(self) -> None:
        planner = NestedCVInputPipeline(MANIFEST, INVENTORY, HELD)
        plans = planner.plan_all_outer_folds()
        self.assertEqual(len(plans), 5)
        self.assertTrue(all(plan.inner_assignment_source == "deterministic_class_stratification" for plan in plans))
        self.assertTrue(all(len(plan.inner_folds) == 3 for plan in plans))
        plan = plans[0]
        inner = plan.inner_folds[0]
        test_originals = {s.video_id: s.features.copy() for s in plan.outer_test_sequences}
        prepared = planner.prepare_inner_fold(plan, inner.inner_fold, batch_size=32)
        self.assertEqual(set(prepared.normalization.training_video_ids), {s.video_id for s in inner.training_sequences})
        self.assertEqual(prepared.outer_test_sequences, plan.outer_test_sequences)
        for sample in prepared.outer_test_sequences:
            np.testing.assert_array_equal(sample.features, test_originals[sample.video_id])
        self.assertTrue(all(batch.features.shape[2] == 185 for batch in prepared.training_batches + prepared.validation_batches))
        self.assertTrue(all(batch.valid_mask.shape == batch.features.shape[:2] for batch in prepared.training_batches + prepared.validation_batches))

    def test_actual_inventory_support_and_rare_class_feasibility(self) -> None:
        planner = NestedCVInputPipeline(MANIFEST, INVENTORY, HELD)
        for plan in planner.plan_all_outer_folds():
            self.assertEqual(len({s.sentence_label_exact for s in plan.development_sequences}), 98)
            self.assertGreaterEqual(min(Counter(s.sentence_label_exact for s in plan.development_sequences).values()), 3)
            for inner in plan.inner_folds:
                self.assertGreaterEqual(min(Counter(s.sentence_label_exact for s in inner.training_sequences).values()), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

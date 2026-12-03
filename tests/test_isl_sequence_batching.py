"""Synthetic and integration tests for partition-safe sequence collation."""
from __future__ import annotations

import csv
import unittest
from pathlib import Path

import numpy as np

from preprocessing.features.sequence_batching import (
    SequenceBatchError,
    collate_sequences,
    iter_padded_batches,
)
from preprocessing.features.sequence_loader import VideoSequence, VideoSequenceLoader


REPO = Path(__file__).resolve().parents[1]
DESIGN = REPO / "outputs/dataset_audit/final_split_design"
INVENTORY = REPO / "outputs/processed/isl_cslrt/modeling_inventory_v1/modeling_inventory.csv"
MANIFEST = DESIGN / "proposed_nested_5fold_manifest.csv"


def sample(video_id: str, length: int, *, label: str = "label", left: int = 1, right: int = 1) -> VideoSequence:
    data = np.arange(length * 185, dtype=np.float32).reshape(length, 185)
    # Set recognizable visibility and modality-mask channels.
    data[:, 168:182] = 0.375
    data[:, 182] = 1.0
    data[:, 183] = float(left)
    data[:, 184] = float(right)
    return VideoSequence(video_id, label, 1, data)


class SyntheticBatchingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.short = sample("short", 2, label="exact short")
        self.long = sample("long", 4, label="exact long")
        self.original_short = self.short.features.copy()
        self.original_long = self.long.features.copy()

    def test_output_shapes_dtypes_lengths_and_exact_labels(self) -> None:
        batch = collate_sequences([self.short, self.long], partition="train")
        self.assertEqual(batch.features.shape, (2, 4, 185))
        self.assertEqual(batch.features.dtype, np.float32)
        self.assertEqual(batch.lengths.shape, (2,))
        self.assertEqual(batch.lengths.dtype, np.int64)
        self.assertEqual(batch.valid_mask.shape, (2, 4))
        self.assertEqual(batch.valid_mask.dtype, np.bool_)
        self.assertEqual(batch.video_ids.shape, (2,))
        self.assertEqual(batch.labels.shape, (2,))
        self.assertEqual(batch.video_ids.tolist(), ["short", "long"])
        self.assertEqual(batch.labels.tolist(), ["exact short", "exact long"])
        self.assertEqual(batch.partition, "train")

    def test_original_lengths_and_right_padding_with_zeros(self) -> None:
        batch = collate_sequences([self.short, self.long], partition="validation")
        np.testing.assert_array_equal(batch.lengths, [2, 4])
        np.testing.assert_array_equal(batch.valid_mask, [[True, True, False, False], [True] * 4])
        np.testing.assert_array_equal(batch.features[0, 2:, :], np.zeros((2, 185), dtype=np.float32))

    def test_real_feature_values_and_source_arrays_are_unchanged(self) -> None:
        batch = collate_sequences([self.short, self.long], partition="train")
        np.testing.assert_array_equal(batch.features[0, :2], self.original_short)
        np.testing.assert_array_equal(batch.features[1, :4], self.original_long)
        np.testing.assert_array_equal(self.short.features, self.original_short)
        np.testing.assert_array_equal(self.long.features, self.original_long)

    def test_real_frame_with_missing_hands_is_valid_and_masks_are_preserved(self) -> None:
        no_hands = sample("no-hands", 2, left=0, right=0)
        batch = collate_sequences([no_hands], partition="test")
        self.assertTrue(batch.valid_mask.all())
        np.testing.assert_array_equal(batch.features[0, :, 183:185], np.zeros((2, 2), dtype=np.float32))
        self.assertTrue(np.all(batch.features[0, :, 168:182] == np.float32(0.375)))
        np.testing.assert_array_equal(batch.features[0, :2, 182:185], no_hands.features[:, 182:185])

    def test_padding_mask_is_distinct_from_detection_mask(self) -> None:
        no_hands = sample("no-hands", 1, left=0, right=0)
        batch = collate_sequences([no_hands, self.long], partition="validation")
        self.assertTrue(batch.valid_mask[0, 0])  # A real frame despite absent hands.
        self.assertFalse(batch.valid_mask[0, 1])  # Padding, not a missing-hand observation.
        np.testing.assert_array_equal(batch.features[0, 1], np.zeros(185, dtype=np.float32))
        np.testing.assert_array_equal(batch.features[0, 0, 183:185], [0.0, 0.0])

    def test_different_lengths_are_kept_without_truncation_or_windows(self) -> None:
        samples = [sample("a", 1), sample("b", 3), sample("c", 6)]
        batch = collate_sequences(samples, partition="train")
        np.testing.assert_array_equal(batch.lengths, [1, 3, 6])
        self.assertEqual(batch.features.shape, (3, 6, 185))
        for i, item in enumerate(samples):
            np.testing.assert_array_equal(batch.features[i, :item.frame_count], item.features)
            self.assertTrue(batch.valid_mask[i, :item.frame_count].all())
            self.assertFalse(batch.valid_mask[i, item.frame_count:].any())

    def test_single_video_batch_has_no_padding(self) -> None:
        batch = collate_sequences([self.short], partition="test")
        self.assertEqual(batch.features.shape, (1, 2, 185))
        np.testing.assert_array_equal(batch.lengths, [2])
        np.testing.assert_array_equal(batch.valid_mask, [[True, True]])

    def test_multiple_batches_include_smaller_final_batch(self) -> None:
        items = [sample(f"v{i}", i % 3 + 1) for i in range(5)]
        batches = list(iter_padded_batches(items, 2, partition="train"))
        self.assertEqual([len(batch.video_ids) for batch in batches], [2, 2, 1])
        self.assertEqual(sum(len(batch.video_ids) for batch in batches), len(items))
        self.assertEqual([vid for batch in batches for vid in batch.video_ids.tolist()], [f"v{i}" for i in range(5)])

    def test_training_shuffle_reproducible_and_does_not_mutate_input(self) -> None:
        items = [sample(f"v{i}", 1) for i in range(12)]
        original_refs = list(items)
        original_ids = [item.video_id for item in items]
        order_a = [vid for batch in iter_padded_batches(items, 3, partition="train", shuffle=True, seed=733) for vid in batch.video_ids]
        order_b = [vid for batch in iter_padded_batches(items, 3, partition="train", shuffle=True, seed=733) for vid in batch.video_ids]
        self.assertEqual(order_a, order_b)
        self.assertNotEqual(order_a, original_ids)
        self.assertEqual(items, original_refs)
        self.assertEqual([item.video_id for item in items], original_ids)

    def test_shuffle_uses_local_rng_and_requires_explicit_training_seed(self) -> None:
        items = [sample(f"v{i}", 1) for i in range(5)]
        before = np.random.get_state()
        list(iter_padded_batches(items, 2, partition="train", shuffle=True, seed=4))
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        with self.assertRaisesRegex(SequenceBatchError, "explicit integer seed"):
            list(iter_padded_batches(items, 2, partition="train", shuffle=True))

    def test_validation_and_test_keep_order_and_reject_shuffle(self) -> None:
        items = [sample(f"v{i}", 1) for i in range(5)]
        for partition in ("validation", "test"):
            batches = list(iter_padded_batches(items, 2, partition=partition))
            self.assertEqual([vid for batch in batches for vid in batch.video_ids], [x.video_id for x in items])
            with self.assertRaisesRegex(SequenceBatchError, "only for the training"):
                list(iter_padded_batches(items, 2, partition=partition, shuffle=True, seed=1))

    def test_duplicate_ids_empty_inputs_and_invalid_batch_sizes_raise(self) -> None:
        with self.assertRaisesRegex(SequenceBatchError, "Duplicate video_id"):
            collate_sequences([self.short, self.short], partition="train")
        with self.assertRaisesRegex(SequenceBatchError, "empty"):
            collate_sequences([], partition="train")
        with self.assertRaisesRegex(SequenceBatchError, "empty"):
            list(iter_padded_batches([], 2, partition="train"))
        for bad_size in (0, -1, 1.5, True, "2"):
            with self.subTest(batch_size=bad_size), self.assertRaisesRegex(SequenceBatchError, "positive integer"):
                list(iter_padded_batches([self.short], bad_size, partition="train"))

    def test_wrong_feature_dimensions_non_finite_and_zero_length_raise(self) -> None:
        for features, expected in (
            (np.zeros((2, 184), dtype=np.float32), "feature shape"),
            (np.asarray([[np.nan] + [0.0] * 184], dtype=np.float32), "Non-finite"),
            (np.zeros((0, 185), dtype=np.float32), "Zero-length"),
        ):
            bad = VideoSequence("bad", "label", 1, features)
            with self.subTest(expected=expected), self.assertRaisesRegex(SequenceBatchError, expected):
                collate_sequences([bad], partition="train")

    def test_invalid_ids_labels_and_incompatible_objects_raise(self) -> None:
        for bad in (
            VideoSequence("", "label", 1, np.zeros((1, 185), dtype=np.float32)),
            VideoSequence("v", "   ", 1, np.zeros((1, 185), dtype=np.float32)),
            {"video_id": "v"},
        ):
            with self.subTest(bad=type(bad).__name__), self.assertRaises(SequenceBatchError):
                collate_sequences([bad], partition="train")

    def test_inconsistent_dtypes_or_invalid_partition_raise(self) -> None:
        mixed = [self.short, VideoSequence("double", "label", 1, np.ones((1, 185), dtype=np.float64))]
        with self.assertRaisesRegex(SequenceBatchError, "Inconsistent feature dtypes"):
            collate_sequences(mixed, partition="train")
        with self.assertRaisesRegex(SequenceBatchError, "partition must"):
            collate_sequences([self.short], partition="dev")  # type: ignore[arg-type]

    def test_motion_dimensions_pad_without_merging_motion_and_time_masks(self) -> None:
        short_features = np.zeros((1, 356), dtype=np.float32)
        long_features = np.zeros((3, 356), dtype=np.float32)
        short_mask = np.zeros((1, 168), dtype=np.bool_)
        long_mask = np.zeros((3, 168), dtype=np.bool_)
        short_features[0, 183] = 0.0
        short_features[0, 354] = 0.0
        long_features[1, 227] = 0.75
        long_mask[1, 42] = True
        long_features[1, 354] = 1.0
        short = VideoSequence("motion-short", "short", 1, short_features, short_mask)
        long = VideoSequence("motion-long", "long", 1, long_features, long_mask)

        batch = collate_sequences([short, long], partition="validation")

        self.assertEqual(batch.features.shape, (2, 3, 356))
        self.assertEqual(batch.motion_valid_mask.shape, (2, 3, 168))
        np.testing.assert_array_equal(batch.valid_mask, [[True, False, False], [True, True, True]])
        self.assertFalse(batch.motion_valid_mask[0].any())
        self.assertTrue(batch.valid_mask[1, 1])
        self.assertTrue(batch.motion_valid_mask[1, 1, 42])
        self.assertFalse(batch.motion_valid_mask[1, 2].any())
        self.assertEqual(batch.features[1, 1, 227], np.float32(0.75))

    def test_motion_batch_rejects_missing_or_malformed_modality_mask(self) -> None:
        features = np.zeros((2, 356), dtype=np.float32)
        with self.assertRaisesRegex(SequenceBatchError, "requires a boolean"):
            collate_sequences([VideoSequence("missing-mask", "label", 1, features)], partition="train")
        with self.assertRaisesRegex(SequenceBatchError, "requires a boolean"):
            collate_sequences(
                [VideoSequence("bad-mask", "label", 1, features, np.zeros((2, 167), dtype=np.bool_))],
                partition="train",
            )


class DatasetIntegrationBatchingTests(unittest.TestCase):
    def test_actual_loader_sequences_batch_separately_by_caller_partition(self) -> None:
        loader = VideoSequenceLoader(MANIFEST, INVENTORY)
        with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
            manifest = list(csv.DictReader(f))
        test_ids = [row["video_id"] for row in manifest if int(row["outer_test_fold"]) == 1][:2]
        train_ids = [row["video_id"] for row in manifest if int(row["outer_test_fold"]) != 1][:3]
        train = [loader.load_video(video_id) for video_id in train_ids]
        test = [loader.load_video(video_id) for video_id in test_ids]
        train_batch = collate_sequences(train, partition="train")
        test_batch = collate_sequences(test, partition="test")
        self.assertEqual(train_batch.partition, "train")
        self.assertEqual(test_batch.partition, "test")
        self.assertFalse(set(train_batch.video_ids) & set(test_batch.video_ids))
        self.assertEqual(train_batch.features.shape[2], 185)
        self.assertEqual(test_batch.features.shape[2], 185)


if __name__ == "__main__":
    unittest.main(verbosity=2)

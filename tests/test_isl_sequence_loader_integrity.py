"""Integration and synthetic-failure tests for the ISL video sequence loader."""
from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from preprocessing.features.sequence_loader import SequenceLoadError, VideoSequenceLoader


REPO = Path(__file__).resolve().parents[1]
DESIGN_DIR = REPO / "outputs/dataset_audit/final_split_design"
INVENTORY_DIR = REPO / "outputs/processed/isl_cslrt/modeling_inventory_v1"
FEATURE_ROOT = REPO / "outputs/processed/isl_cslrt/features_v1"
MANIFEST_PATH = DESIGN_DIR / "proposed_nested_5fold_manifest.csv"
INVENTORY_PATH = INVENTORY_DIR / "modeling_inventory.csv"
EXPECTED_FOLDS = {1: 97, 2: 95, 3: 100, 4: 94, 5: 97}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class SequenceLoaderIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.loader = VideoSequenceLoader(MANIFEST_PATH, INVENTORY_PATH)
        cls.inventory = {r["video_id"]: r for r in read_csv(INVENTORY_PATH)}
        cls.held = {r["video_id"] for r in read_csv(INVENTORY_DIR / "held_records.csv")}
        cls.manifest_rows = read_csv(MANIFEST_PATH)

    def test_complete_video_sequences_load_without_frame_splitting(self) -> None:
        samples = self.loader.load_all()
        self.assertEqual(len(samples), 483)
        self.assertEqual(len({s.video_id for s in samples}), 483)
        for sample in samples:
            expected = self.inventory[sample.video_id]
            self.assertEqual(sample.sentence_label_exact, expected["sentence_label_exact"])
            self.assertEqual(sample.frame_count, int(expected["frame_count"]))
            self.assertEqual(sample.features.shape, (sample.frame_count, 185))
            self.assertFalse(sample.features.flags.writeable)
        self.assertTrue(self.held.isdisjoint(s.video_id for s in samples))

    def test_manifest_paths_resolve_from_manifest_directory(self) -> None:
        for row in self.manifest_rows:
            resolved = self.loader.resolve_feature_path(row["feature_sequence_path"])
            self.assertTrue(resolved.is_file())
            self.assertEqual(resolved, (DESIGN_DIR / row["feature_sequence_path"]).resolve())
            self.assertEqual(resolved.name, f"{row['video_id']}.npz")

    def test_each_fold_has_expected_complete_video_partition(self) -> None:
        for fold, expected_test_count in EXPECTED_FOLDS.items():
            train, test = self.loader.load_outer_fold(fold)
            self.assertEqual(len(test), expected_test_count)
            self.assertEqual(len(train), 483 - expected_test_count)
            self.assertTrue(all(s.outer_test_fold == fold for s in test))
            self.assertTrue(all(s.outer_test_fold != fold for s in train))

    def test_no_video_overlap_and_each_video_test_once_train_four_times(self) -> None:
        test_counts: Counter[str] = Counter()
        train_counts: Counter[str] = Counter()
        for fold in range(1, 6):
            train, test = self.loader.load_outer_fold(fold)
            train_ids = {s.video_id for s in train}
            test_ids = {s.video_id for s in test}
            self.assertFalse(train_ids & test_ids)
            self.assertEqual(train_ids | test_ids, set(self.loader.video_ids))
            test_counts.update(test_ids)
            train_counts.update(train_ids)
        self.assertEqual(set(test_counts), set(self.loader.video_ids))
        self.assertTrue(all(test_counts[vid] == 1 for vid in self.loader.video_ids))
        self.assertTrue(all(train_counts[vid] == 4 for vid in self.loader.video_ids))

    def test_frame_level_disjointness_follows_whole_video_assignment(self) -> None:
        fold_for_video = {r["video_id"]: int(r["outer_test_fold"]) for r in self.manifest_rows}
        frames: dict[str, list[dict]] = defaultdict(list)
        with (FEATURE_ROOT / "frame_metadata.jsonl").open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row["video_id"] in fold_for_video:
                    frames[row["video_id"]].append(row)
        self.assertEqual(set(frames), set(fold_for_video))
        frame_owner: dict[tuple[str, int], int] = {}
        for video_id, rows in frames.items():
            self.assertEqual(len(rows), int(self.inventory[video_id]["frame_count"]))
            indices = [int(row["frame_sample_index"]) for row in rows]
            self.assertEqual(sorted(indices), list(range(len(rows))))
            self.assertTrue(all(row["sentence_label_exact"] == self.inventory[video_id]["sentence_label_exact"] for row in rows))
            for index in indices:
                key = (video_id, index)
                self.assertNotIn(key, frame_owner)
                frame_owner[key] = fold_for_video[video_id]

        for fold in range(1, 6):
            train, test = self.loader.load_outer_fold(fold)
            train_ids = {s.video_id for s in train}
            test_ids = {s.video_id for s in test}
            train_frames = {key for key in frame_owner if key[0] in train_ids}
            test_frames = {key for key in frame_owner if key[0] in test_ids}
            self.assertFalse(train_frames & test_frames)
            self.assertTrue(all(frame_owner[key] != fold for key in train_frames))
            self.assertTrue(all(frame_owner[key] == fold for key in test_frames))

    def test_labels_ids_lengths_and_finite_values_match_inventory(self) -> None:
        for sample in self.loader.load_all():
            source = self.inventory[sample.video_id]
            self.assertEqual(sample.video_id, source["video_id"])
            self.assertEqual(sample.sentence_label_exact, source["sentence_label_exact"])
            self.assertEqual(sample.frame_count, int(source["frame_count"]))
            self.assertEqual(sample.features.shape[1], 185)
            self.assertTrue(np.isfinite(sample.features).all(), sample.video_id)
            digest = hashlib.sha256(np.ascontiguousarray(sample.features).tobytes()).hexdigest()
            self.assertEqual(digest, source["feature_content_sha256"])

    def test_variable_lengths_are_not_padded_by_sequence_loader(self) -> None:
        self.assertFalse(hasattr(self.loader, "load_batch"))
        self.assertFalse(hasattr(self.loader, "pad_sequences"))
        lengths = {sample.frame_count for sample in self.loader.load_all()}
        self.assertGreater(len(lengths), 1)
        # Each loaded sample preserves its natural (T, 185) shape; no padding mask is emitted.
        for sample in self.loader.load_all():
            self.assertEqual(sample.features.shape, (sample.frame_count, 185))

    def test_inner_three_fold_partitions_are_confined_to_outer_training_videos(self) -> None:
        for outer_fold in range(1, 6):
            outer_train, outer_test = self.loader.load_outer_fold(outer_fold)
            outer_train_by_label: dict[str, list[str]] = defaultdict(list)
            for sample in outer_train:
                outer_train_by_label[sample.sentence_label_exact].append(sample.video_id)
            outer_test_ids = {s.video_id for s in outer_test}
            self.assertEqual(len(outer_train_by_label), 98)
            self.assertTrue(all(len(ids) >= 3 for ids in outer_train_by_label.values()))

            inner_assignment: dict[str, int] = {}
            for label in sorted(outer_train_by_label, key=lambda value: (value.casefold(), value)):
                ordered = sorted(outer_train_by_label[label], key=lambda vid: hashlib.sha256(f"inner-{outer_fold}-{label}-{vid}".encode()).hexdigest())
                offset = int(hashlib.sha256(f"inner-{outer_fold}-{label}".encode()).hexdigest()[:8], 16) % 3
                for index, video_id in enumerate(ordered):
                    inner_assignment[video_id] = (offset + index) % 3

            for inner_fold in range(3):
                inner_validation = {vid for vid, assigned in inner_assignment.items() if assigned == inner_fold}
                inner_training = set(inner_assignment) - inner_validation
                self.assertTrue(inner_validation)
                self.assertFalse(inner_training & inner_validation)
                self.assertFalse(outer_test_ids & (inner_training | inner_validation))
                self.assertEqual(inner_training | inner_validation, {s.video_id for s in outer_train})
                self.assertEqual({s.sentence_label_exact for s in outer_train if s.video_id in inner_validation}, set(outer_train_by_label))
                self.assertEqual({s.sentence_label_exact for s in outer_train if s.video_id in inner_training}, set(outer_train_by_label))

    def test_manifest_labels_and_fold_sizes_match_inventory(self) -> None:
        supports = Counter(row["sentence_label_exact"] for row in self.inventory.values())
        manifest_labels = Counter(row["sentence_label_exact"] for row in self.manifest_rows)
        self.assertEqual(manifest_labels, supports)
        self.assertEqual(len(manifest_labels), 98)
        self.assertEqual(Counter(int(row["outer_test_fold"]) for row in self.manifest_rows), EXPECTED_FOLDS)


class SyntheticFailureHandlingTests(unittest.TestCase):
    def make_fixture(self, sequence_file: str = "valid", array: np.ndarray | None = None):
        temp = tempfile.TemporaryDirectory()
        root = Path(temp.name)
        manifest_dir = root / "design"
        inventory_dir = root / "inventory"
        feature_dir = root / "features" / "sequences"
        manifest_dir.mkdir(); inventory_dir.mkdir(); feature_dir.mkdir(parents=True)
        if sequence_file == "valid":
            features = np.zeros((2, 185), dtype=np.float32) if array is None else array
            np.savez_compressed(feature_dir / "v1.npz", features=features)
            raw = np.ascontiguousarray(features).tobytes()
            digest = hashlib.sha256(raw).hexdigest()
        elif sequence_file == "invalid":
            (feature_dir / "v1.npz").write_bytes(b"not an npz")
            digest = "unused"
        else:
            digest = "unused"  # Missing-file case.
        common = {
            "video_id": "v1", "sentence_label_exact": "exact label", "outer_test_fold": 1,
            "frame_count": 2, "feature_dimension": 185, "feature_content_sha256": digest,
            "duplicate_group_id": "", "feature_sequence_path": "../features/sequences/v1.npz",
        }
        inv_fields = list(common) + ["inventory_order", "selection_status"]
        inv = {**common, "inventory_order": 1, "selection_status": "retained_unique_video"}
        write_csv(inventory_dir / "modeling_inventory.csv", [inv], inv_fields)
        manifest = {
            "video_id": "v1", "sentence_label_exact": "exact label", "outer_test_fold": 1,
            "fold_assignment": "test in fold 1; train in the other four", "random_seed": 20261203,
            "duplicate_group_id": "", "duplicate_group_information": "unique",
            "feature_sequence_path": "../features/sequences/v1.npz", "frame_count": 2,
            "manifest_status": "PROPOSED_NOT_APPROVED",
        }
        write_csv(manifest_dir / "manifest.csv", [manifest], list(manifest))
        return temp, manifest_dir / "manifest.csv", inventory_dir / "modeling_inventory.csv"

    def test_missing_feature_file_is_reported(self) -> None:
        temp, manifest, inventory = self.make_fixture(sequence_file="missing")
        with temp:
            with self.assertRaisesRegex(SequenceLoadError, "Missing feature NPZ"):
                VideoSequenceLoader(manifest, inventory)

    def test_corrupt_feature_file_is_reported_explicitly(self) -> None:
        temp, manifest, inventory = self.make_fixture(sequence_file="invalid")
        with temp:
            loader = VideoSequenceLoader(manifest, inventory)
            with self.assertRaisesRegex(SequenceLoadError, "Cannot safely load NPZ"):
                loader.load_video("v1")

    def test_wrong_shape_and_non_finite_values_are_reported(self) -> None:
        for bad_array, message in (
            (np.zeros((3, 185), dtype=np.float32), "Invalid feature shape"),
            (np.full((2, 185), np.nan, dtype=np.float32), "Non-finite feature values"),
        ):
            temp, manifest, inventory = self.make_fixture(array=bad_array)
            with temp:
                loader = VideoSequenceLoader(manifest, inventory)
                with self.assertRaisesRegex(SequenceLoadError, message):
                    loader.load_video("v1")


if __name__ == "__main__":
    unittest.main(verbosity=2)

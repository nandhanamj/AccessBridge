"""Synthetic-only tests for runner safeguards and data-partition utilities."""
from __future__ import annotations

import ast
import csv
import hashlib
import contextlib
import io
import inspect
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from preprocessing.features.nested_cv_pipeline import NestedCVError, TrainingOnlyCoordinateNormalizer
from preprocessing.features.sequence_batching import PaddedSequenceBatch, collate_sequences
from preprocessing.features.sequence_loader import VideoSequence
from training.isl_lstm.runner import (
    ModelCandidate,
    FeaturePreflightError,
    RunnerConfig,
    RunnerConfigurationError,
    assert_partition_isolation,
    build_parser,
    classification_metrics,
    create_experiment_directory,
    derive_run_seed,
    main,
    run_training,
    _make_model,
    _prepare_training_data,
    _verify_training_approval,
    validate_cli_safeguards,
    verify_approval,
    verify_feature_npz,
)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class ApprovalVerifierTests(unittest.TestCase):
    def create_approval_fixture(self, root: Path):
        design = root / "design"
        manifest = design / "proposed_nested_5fold_manifest.csv"
        inventory_path = root / "processed" / "modeling_inventory_v1" / "modeling_inventory.csv"
        held_path = root / "processed" / "modeling_inventory_v1" / "held_records.csv"
        audit = design / "final_split_approval_audit.md"
        approval = design / "split_approval_record.md"
        fold_sizes = [97, 95, 100, 94, 97]
        omission_quotas = [14, 14, 13, 13, 13]
        omission_folds = [fold for fold, count in enumerate(omission_quotas, 1) for _ in range(count)]
        extra_degrees = [13, 11, 15, 9, 12]
        extra_pairs = []
        for _ in range(30):
            pair = sorted(sorted(range(5), key=lambda fold: (-extra_degrees[fold], fold))[:2])
            extra_degrees[pair[0]] -= 1
            extra_degrees[pair[1]] -= 1
            extra_pairs.append((pair[0] + 1, pair[1] + 1))
        self.assertEqual(extra_degrees, [0] * 5)
        class_fold_counts = {}
        for class_index in range(98):
            counts = {fold: 1 for fold in range(1, 6)}
            if class_index < 30:
                for fold in extra_pairs[class_index]:
                    counts[fold] += 1
            elif class_index == 30:
                pass  # support five: one sample per outer fold
            else:
                counts[omission_folds[class_index - 31]] = 0
            class_fold_counts[f"class_{class_index:02d}"] = counts
        rows = []
        inventory = []
        index = 0
        for fold, size in enumerate(fold_sizes, 1):
            fold_labels = [label for label, counts in class_fold_counts.items() for _ in range(counts[fold])]
            self.assertEqual(len(fold_labels), size)
            for label in fold_labels:
                video_id = f"synthetic_{index:03d}"
                relative_manifest = f"../processed/features_v1/sequences/{video_id}.npz"
                relative_inventory = f"../features_v1/sequences/{video_id}.npz"
                rows.append({
                    "video_id": video_id,
                    "sentence_label_exact": label,
                    "outer_test_fold": str(fold),
                    "fold_assignment": f"test in fold {fold}; train in the other four outer folds",
                    "random_seed": "20261203",
                    "duplicate_group_id": "",
                    "feature_sequence_path": relative_manifest,
                    "frame_count": "3",
                    "manifest_status": "PROPOSED_NOT_APPROVED",
                })
                inventory.append({
                    "video_id": video_id,
                    "sentence_label_exact": label,
                    "feature_sequence_path": relative_inventory,
                    "frame_count": "3",
                    "feature_content_sha256": "a" * 64,
                    "duplicate_group_id": "",
                })
                index += 1
        fields = list(rows[0])
        write_csv(manifest, fields, rows)
        write_csv(inventory_path, list(inventory[0]), inventory)
        write_csv(held_path, ["video_id"], [{"video_id": f"held_{i}"} for i in range(9)])
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        approval.write_text(
            "Approval date:** 2026-12-03\nApproval status:** `HUMAN_APPROVED`\n"
            "Approval scope: proposed nested 5-fold video-level split\n"
            "Manifest: outputs/dataset_audit/final_split_design/proposed_nested_5fold_manifest.csv\n"
            f"**Manifest SHA-256:** `{digest}`\n"
            "Reference: final_split_approval_audit.md\n63 tests passed, 0 failed\n15 checked\n"
            "No signer-independent or session-independent evaluation claim. Rare classes may be absent.\n"
            "483 retained video IDs and 98 classes.\n",
            encoding="utf-8",
        )
        audit.write_text("READY FOR HUMAN APPROVAL\n", encoding="utf-8")
        return manifest, approval, audit, inventory_path, held_path

    def test_synthetic_approval_record_manifest_and_inventory_validate(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = self.create_approval_fixture(Path(temp))
            summary = verify_approval(*paths)
            self.assertEqual(summary.video_count, 483)
            self.assertEqual(summary.class_count, 98)
            self.assertEqual(summary.fold_sizes, {1: 97, 2: 95, 3: 100, 4: 94, 5: 97})
            self.assertEqual(len(summary.video_ids), 483)

    def test_manifest_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = self.create_approval_fixture(Path(temp))
            paths[0].write_bytes(paths[0].read_bytes() + b"\n")
            with self.assertRaisesRegex(RunnerConfigurationError, "SHA-256"):
                verify_approval(*paths)

    def test_missing_human_approval_status_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = list(self.create_approval_fixture(Path(temp)))
            paths[1].write_text("Approval status: PROPOSED_NOT_APPROVED", encoding="utf-8")
            with self.assertRaisesRegex(RunnerConfigurationError, "HUMAN_APPROVED"):
                verify_approval(*paths)

    def test_changed_fold_metadata_is_rejected_even_with_matching_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = list(self.create_approval_fixture(Path(temp)))
            manifest, approval = paths[0], paths[1]
            with manifest.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            rows[0]["outer_test_fold"] = "2"
            write_csv(manifest, list(rows[0]), rows)
            text = approval.read_text(encoding="utf-8")
            new_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
            # Replace the saved digest with the new digest so this reaches split validation.
            text = re.sub(
                r"(\*\*Manifest SHA-256:\*\* `)[0-9a-f]{64}`",
                rf"\g<1>{new_hash}`",
                text,
            )
            approval.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(RunnerConfigurationError, "fold sizes"):
                verify_approval(*paths)


class RunnerSafeguardTests(unittest.TestCase):
    def test_custom_approval_and_audit_paths_are_forwarded_without_training(self):
        custom = {
            "manifest_path": Path("synthetic/custom_manifest.csv"),
            "approval_path": Path("synthetic/custom_approval.md"),
            "audit_path": Path("synthetic/custom_audit.md"),
            "inventory_path": Path("synthetic/custom_inventory.csv"),
            "held_path": Path("synthetic/custom_held.csv"),
        }
        with patch("training.isl_lstm.runner.verify_approval", return_value=object()) as verifier:
            _verify_training_approval(**custom)
        verifier.assert_called_once_with(**custom)

        # Statically verify the training function passes its caller-supplied
        # approval/audit arguments into the pure verifier helper. No training
        # authorization is provided and run_training is never called here.
        training_tree = ast.parse(inspect.getsource(run_training))
        training_calls = [
            node for node in ast.walk(training_tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_verify_training_approval"
        ]
        self.assertEqual(len(training_calls), 1)
        training_kwargs = {item.arg: item.value for item in training_calls[0].keywords}
        self.assertIsInstance(training_kwargs["approval_path"], ast.Name)
        self.assertEqual(training_kwargs["approval_path"].id, "approval_path")
        self.assertIsInstance(training_kwargs["audit_path"], ast.Name)
        self.assertEqual(training_kwargs["audit_path"].id, "audit_path")

        main_tree = ast.parse(inspect.getsource(main))
        cli_calls = [
            node for node in ast.walk(main_tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "run_training"
        ]
        self.assertEqual(len(cli_calls), 1)
        cli_kwargs = {item.arg: item.value for item in cli_calls[0].keywords}
        for name in ("approval_path", "audit_path"):
            value = cli_kwargs[name]
            self.assertIsInstance(value, ast.Attribute)
            self.assertEqual(value.attr, name.removesuffix("_path"))
            self.assertEqual(value.value.id, "args")

    def test_partition_isolation_rejects_overlaps_and_incomplete_development(self):
        assert_partition_isolation(["a", "b"], ["c"], ["d"], expected_development_ids={"a", "b", "c"})
        with self.assertRaisesRegex(RunnerConfigurationError, "overlap"):
            assert_partition_isolation(["a"], ["a"], ["b"])
        with self.assertRaisesRegex(RunnerConfigurationError, "cover"):
            assert_partition_isolation(["a"], ["b"], ["c"], expected_development_ids={"a", "b", "x"})

    def test_batch_tensor_conversion_preserves_length_mask_separation(self):
        features = np.zeros((2, 4, 185), dtype=np.float32)
        features[0, :2, 183:185] = 0.0  # Valid frames with absent hand detections.
        batch = PaddedSequenceBatch(
            features=features,
            lengths=np.asarray([2, 4], dtype=np.int64),
            valid_mask=np.asarray([[True, True, False, False], [True] * 4], dtype=np.bool_),
            video_ids=np.asarray(["one", "two"]),
            labels=np.asarray(["a", "b"]),
            partition="train",
        )
        from training.isl_lstm.runner import _batch_tensors
        x, lengths, mask, targets = _batch_tensors(batch, {"a": 0, "b": 1}, torch.device("cpu"))
        self.assertEqual(tuple(x.shape), (2, 4, 185))
        self.assertEqual(lengths.tolist(), [2, 4])
        self.assertTrue(torch.equal(mask, torch.tensor(batch.valid_mask)))
        self.assertTrue(mask[0, 0])
        self.assertFalse(mask[0, 2])
        self.assertEqual(float(x[0, 0, 183]), 0.0)
        self.assertEqual(targets.tolist(), [0, 1])

    def test_normalizer_rejects_validation_fit_and_nontraining_ids(self):
        train = VideoSequence("train", "label", 1, np.ones((2, 185), dtype=np.float32))
        validation = VideoSequence("val", "label", 1, np.full((2, 185), 2.0, dtype=np.float32))
        train.features[:, 182:185] = 1.0
        validation.features[:, 182:185] = 1.0
        train_batch = collate_sequences([train], partition="train")
        validation_batch = collate_sequences([validation], partition="validation")
        with self.assertRaisesRegex(NestedCVError, "require training batches"):
            TrainingOnlyCoordinateNormalizer.fit([validation_batch], expected_training_video_ids=["val"])
        with self.assertRaisesRegex(NestedCVError, "Non-training video"):
            TrainingOnlyCoordinateNormalizer.fit([train_batch], expected_training_video_ids=["other"])
        stats = TrainingOnlyCoordinateNormalizer.fit([train_batch], expected_training_video_ids=["train"])
        self.assertEqual(stats.training_video_ids, ("train",))

    def test_runner_preparation_normalization_is_independent_of_validation_values(self):
        train_features = np.zeros((3, 185), dtype=np.float32)
        train_features[:, :42] = np.asarray([[1.0] * 42, [3.0] * 42, [5.0] * 42])
        train_features[:, 182] = 1.0
        train = VideoSequence("train", "label", 1, train_features)
        validation_features = np.zeros((2, 185), dtype=np.float32)
        validation_features[:, :42] = 10_000.0
        validation_features[:, 182] = 1.0
        validation = VideoSequence("validation", "label", 1, validation_features)
        config = RunnerConfig(epochs=1, batch_size=2, statistics_batch_size=2)
        stats_a, train_batches_a, validation_batches_a = _prepare_training_data([train], [validation], config, 7)
        changed_features = validation_features.copy()
        changed_features[:, :168] += 500_000.0
        changed_validation = VideoSequence("validation", "label", 1, changed_features)
        stats_b, _, _ = _prepare_training_data([train], [changed_validation], config, 7)
        np.testing.assert_array_equal(stats_a.mean, stats_b.mean)
        np.testing.assert_array_equal(stats_a.scale, stats_b.scale)
        self.assertEqual(stats_a.training_video_ids, ("train",))
        self.assertTrue(all(batch.partition == "train" for batch in train_batches_a))
        self.assertTrue(all(batch.partition == "validation" for batch in validation_batches_a))

    def test_configuration_and_seed_derivation_are_deterministic(self):
        config_path = Path(__file__).resolve().parents[1] / "training/isl_lstm/runner_config.json"
        first = RunnerConfig.from_json(config_path)
        second = RunnerConfig.from_json(config_path)
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(first.device, "cpu")
        self.assertEqual(derive_run_seed(2026, 3, 2, 1), derive_run_seed(2026, 3, 2, 1))
        self.assertNotEqual(derive_run_seed(2026, 3, 2, 1), derive_run_seed(2026, 3, 2, 2))
        self.assertEqual(len(first.candidates), 2)
        self.assertIsInstance(first.candidates[0], ModelCandidate)
        self.assertEqual(first.feature_version, "baseline")

    def test_motion_feature_selection_and_model_input_dimension(self):
        config = RunnerConfig(feature_version="motion")
        self.assertEqual(config.feature_version, "motion")
        parser = build_parser()
        args = parser.parse_args(["--feature-version", "motion"])
        self.assertEqual(args.feature_version, "motion")
        motion_model = _make_model(ModelCandidate(hidden_dim=8, num_layers=1), 3, torch.device("cpu"), input_dim=356)
        self.assertEqual(motion_model.lstm.input_size, 356)
        baseline_model = _make_model(ModelCandidate(hidden_dim=8, num_layers=1), 3, torch.device("cpu"))
        self.assertEqual(baseline_model.lstm.input_size, 185)

    def test_integer_configuration_rejects_booleans_and_floats(self):
        invalid_candidates = (
            {"hidden_dim": True}, {"hidden_dim": 12.0},
            {"num_layers": False}, {"num_layers": 2.0},
        )
        for options in invalid_candidates:
            with self.subTest(options=options), self.assertRaises(RunnerConfigurationError):
                ModelCandidate(**options)
        invalid_runner_configs = (
            {"epochs": True}, {"epochs": 3.0},
            {"batch_size": False}, {"batch_size": 2.5},
            {"statistics_batch_size": True}, {"statistics_batch_size": 4.0},
        )
        for options in invalid_runner_configs:
            with self.subTest(options=options), self.assertRaises(RunnerConfigurationError):
                RunnerConfig(**options)

    def test_float_hyperparameters_reject_booleans_nonfinite_and_bad_ranges(self):
        invalid_candidates = (
            {"dropout": True}, {"dropout": float("nan")}, {"dropout": 1.0}, {"dropout": -0.1},
            {"learning_rate": True}, {"learning_rate": 0.0}, {"learning_rate": float("inf")},
            {"weight_decay": False}, {"weight_decay": -0.1}, {"weight_decay": float("nan")},
        )
        for options in invalid_candidates:
            with self.subTest(options=options), self.assertRaises(RunnerConfigurationError):
                ModelCandidate(**options)
        self.assertEqual(ModelCandidate(dropout=0.0, learning_rate=0.001, weight_decay=0.0).dropout, 0.0)

    def test_synthetic_npz_integrity_preflight_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "synthetic.npz"
            features = np.arange(3 * 185, dtype=np.float32).reshape(3, 185)
            np.savez(path, features=features)
            digest = hashlib.sha256(np.ascontiguousarray(features).tobytes()).hexdigest()
            result = verify_feature_npz(path, expected_frame_count=3, expected_sha256=digest)
            self.assertEqual(result["frame_count"], 3)
            self.assertEqual(result["feature_dimension"], 185)
            with self.assertRaisesRegex(FeaturePreflightError, "shape"):
                verify_feature_npz(path, expected_frame_count=4, expected_sha256=digest)
            with self.assertRaisesRegex(FeaturePreflightError, "SHA-256"):
                verify_feature_npz(path, expected_frame_count=3, expected_sha256="0" * 64)
            bad_path = Path(temp) / "nonfinite.npz"
            bad_features = features.copy()
            bad_features[0, 0] = np.nan
            np.savez(bad_path, features=bad_features)
            with self.assertRaisesRegex(FeaturePreflightError, "non-finite"):
                verify_feature_npz(bad_path, expected_frame_count=3, expected_sha256="unused")
            with self.assertRaisesRegex(FeaturePreflightError, "Missing NPZ"):
                verify_feature_npz(Path(temp) / "missing.npz", expected_frame_count=3, expected_sha256=digest)
            object_path = Path(temp) / "object_array.npz"
            np.savez(object_path, features=np.asarray([[object()]], dtype=object))
            with self.assertRaisesRegex(FeaturePreflightError, "Cannot safely open NPZ"):
                verify_feature_npz(object_path, expected_frame_count=1, expected_sha256="unused")

    def test_output_directory_creation_never_overwrites_existing_run(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            existing = root / "run_previous"
            existing.mkdir()
            sentinel = existing / "keep.txt"
            sentinel.write_text("unchanged", encoding="utf-8")
            one = create_experiment_directory(root)
            two = create_experiment_directory(root)
            self.assertNotEqual(one, two)
            self.assertTrue(one.is_dir() and two.is_dir())
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "unchanged")

    def test_cli_defaults_to_inspection_and_requires_separate_flags(self):
        parser = build_parser()
        self.assertEqual(validate_cli_safeguards(parser.parse_args([])), "inspect")
        self.assertEqual(validate_cli_safeguards(parser.parse_args(["--dry-run"])), "inspect")
        self.assertEqual(validate_cli_safeguards(parser.parse_args(["--preflight-features"])), "preflight")
        self.assertEqual(
            validate_cli_safeguards(parser.parse_args(["--confirm-training"])),
            "train_inner_selection",
        )
        self.assertEqual(
            validate_cli_safeguards(parser.parse_args(["--confirm-training", "--evaluate-outer-folds"])),
            "train_and_evaluate",
        )
        with self.assertRaisesRegex(RunnerConfigurationError, "also requires"):
            validate_cli_safeguards(parser.parse_args(["--evaluate-outer-folds"]))
        with self.assertRaisesRegex(RunnerConfigurationError, "separate read-only"):
            validate_cli_safeguards(parser.parse_args(["--preflight-features", "--confirm-training"]))
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(RunnerConfigurationError, "confirmed CLI"):
                run_training(RunnerConfig(), Path(temp))

    def test_dry_run_does_not_create_experiment_output(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = ApprovalVerifierTests().create_approval_fixture(Path(temp) / "fixtures")
            output_root = Path(temp) / "experiments"
            args = [
                "--dry-run", "--manifest", str(paths[0]), "--approval", str(paths[1]),
                "--audit", str(paths[2]), "--inventory", str(paths[3]),
                "--held-records", str(paths[4]), "--experiment-root", str(output_root),
            ]
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main(args), 0)
            self.assertIn('"training_started": false', stdout.getvalue())
            self.assertFalse(output_root.exists())

    def test_metric_definitions_on_synthetic_predictions(self):
        result = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], 2)
        self.assertEqual(result["accuracy"], 0.75)
        self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 0.8) / 2)
        self.assertAlmostEqual(result["weighted_f1"], (2 / 3 + 0.8) / 2)
        self.assertEqual([item["support"] for item in result["per_class"]], [2, 2])

    def test_metrics_mark_absent_class_undefined_and_exclude_it_from_macro(self):
        result = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], 3)
        absent = result["per_class"][2]
        self.assertEqual(absent["status"], "absent_from_true_labels")
        self.assertEqual(absent["support"], 0)
        self.assertIsNone(absent["recall"])
        self.assertIsNone(absent["f1"])
        self.assertEqual(result["macro_f1"], (2 / 3 + 0.8) / 2)
        self.assertIn("support > 0", result["macro_f1_convention"])
        false_positive_only = classification_metrics([0, 0, 1, 1], [0, 2, 1, 1], 3)["per_class"][2]
        self.assertEqual(false_positive_only["status"], "absent_from_true_labels")
        self.assertEqual(false_positive_only["predicted_count"], 1)
        self.assertEqual(false_positive_only["precision"], 0.0)
        self.assertIsNone(false_positive_only["recall"])
        self.assertIsNone(false_positive_only["f1"])

    def test_metrics_zero_predictions_have_undefined_precision_but_zero_recall_f1(self):
        result = classification_metrics([0, 0, 1], [0, 0, 0], 3)
        no_predictions = result["per_class"][1]
        self.assertEqual(no_predictions["status"], "evaluated")
        self.assertEqual(no_predictions["support"], 1)
        self.assertEqual(no_predictions["predicted_count"], 0)
        self.assertIsNone(no_predictions["precision"])
        self.assertEqual(no_predictions["recall"], 0.0)
        self.assertEqual(no_predictions["f1"], 0.0)
        self.assertEqual(result["macro_f1"], 0.4)


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Synthetic-only tests for the ISL LSTM model and utilities; never trains."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from training.isl_lstm.model import LSTMConfig, LSTMSequenceClassifier, build_model
from training.isl_lstm.utilities import (
    build_label_mapping,
    cross_entropy_loss,
    decode_predictions,
    load_checkpoint,
    predict_indices,
    save_checkpoint,
    select_device,
)
from preprocessing.features.sequence_loader import VideoSequence
import numpy as np


class LSTMSequenceClassifierTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.config = LSTMConfig(input_dim=185, hidden_dim=24, num_layers=2, dropout=0.25, num_classes=4)
        self.model = build_model(self.config).cpu().eval()

    def test_initialization_and_batch_first_configuration(self):
        self.assertIsInstance(self.model, LSTMSequenceClassifier)
        self.assertTrue(self.model.lstm.batch_first)
        self.assertEqual(self.model.lstm.num_layers, 2)
        self.assertEqual(self.model.classifier.out_features, 4)

    def test_forward_shapes_lengths_and_valid_mask(self):
        x = torch.randn(3, 7, 185)
        lengths = torch.tensor([7, 4, 2])
        mask = torch.arange(7).unsqueeze(0) < lengths.unsqueeze(1)
        logits = self.model(x, lengths)
        self.assertEqual(tuple(logits.shape), (3, 4))
        torch.testing.assert_close(logits, self.model(x, valid_mask=mask))
        torch.testing.assert_close(logits, self.model(x, [7, 4, 2]))

    def test_floating_point_lengths_are_rejected(self):
        features = torch.randn(2, 4, 185)
        with self.assertRaisesRegex(ValueError, "integer dtype"):
            self.model(features, torch.tensor([4.0, 2.0]))
        with self.assertRaisesRegex(ValueError, "integer dtype"):
            self.model(features, [4.0, 2.0])
        with self.assertRaisesRegex(ValueError, "integer dtype"):
            self.model(
                features,
                torch.tensor([4.0, 2.0]),
                valid_mask=torch.tensor([[True] * 4, [True, True, False, False]]),
            )

    def test_padding_invariance(self):
        x = torch.randn(2, 5, 185)
        lengths = torch.tensor([5, 3])
        reference = self.model(x, lengths)
        padded = torch.cat([x, torch.randn(2, 6, 185)], dim=1)
        torch.testing.assert_close(reference, self.model(padded, lengths), rtol=1e-5, atol=1e-6)

    def test_validation_rejects_invalid_shapes_and_lengths(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            self.model(torch.randn(2, 185))
        with self.assertRaisesRegex(ValueError, "input dimension"):
            self.model(torch.randn(2, 3, 184))
        for lengths in ([0, 2], [4, 2], [1], [[1], [2]]):
            with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                self.model(torch.randn(2, 3, 185), lengths)
        with self.assertRaisesRegex(ValueError, "prefix"):
            self.model(torch.randn(1, 3, 185), valid_mask=torch.tensor([[True, False, True]]))
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.model(torch.randn(1, 3, 185), [2], valid_mask=torch.tensor([[True, True, True]]))

    def test_invalid_configuration(self):
        for kwargs in ({"input_dim": 0}, {"num_classes": -1}, {"num_layers": True}, {"dropout": 1.0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LSTMConfig(**kwargs)

    def test_loss_prediction_mapping_and_cpu(self):
        sequences = [
            VideoSequence("a", "z label", 1, np.zeros((1, 185), np.float32)),
            VideoSequence("b", "a label", 1, np.zeros((1, 185), np.float32)),
        ]
        mapping = build_label_mapping(sequences)
        self.assertEqual(mapping, {"a label": 0, "z label": 1})
        self.assertEqual(decode_predictions([1, 0], mapping), ["z label", "a label"])
        logits = torch.randn(2, 4)
        loss = cross_entropy_loss(logits, torch.tensor([0, 2]))
        self.assertTrue(torch.isfinite(loss))
        x = torch.randn(2, 3, 185)
        self.assertEqual(tuple(predict_indices(self.model, x, [3, 2]).shape), (2,))
        self.assertEqual(select_device().type, "cpu")
        self.assertEqual(next(self.model.parameters()).device.type, "cpu")

    def test_untrained_checkpoint_save_load(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "untrained.pt"
            mapping = {"class 0": 0, "class 1": 1, "class 2": 2, "class 3": 3}
            sample = torch.randn(2, 4, 185)
            expected = self.model(sample, [4, 2])
            save_checkpoint(path, self.model, mapping, extra={"trained": False})
            restored, restored_mapping, extra = load_checkpoint(path)
            restored.eval()
            self.assertEqual(restored_mapping, mapping)
            self.assertEqual(extra, {"trained": False})
            torch.testing.assert_close(expected, restored(sample, [4, 2]))

    def test_checkpoint_rejects_class_count_mismatch(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "invalid.pt"
            mapping = {"class 0": 0, "class 1": 1, "class 2": 2}
            with self.assertRaisesRegex(ValueError, "exactly.*num_classes"):
                save_checkpoint(path, self.model, mapping)

    def test_checkpoint_still_requires_contiguous_class_indices(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "invalid.pt"
            mapping = {"class 0": 0, "class 1": 1, "class 2": 3, "class 3": 4}
            with self.assertRaisesRegex(ValueError, "contiguous indices"):
                save_checkpoint(path, self.model, mapping)


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Synthetic-only tests for experimental ISL motion inference."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from preprocessing.features.nested_cv_pipeline import (
    CoordinateNormalizationStats,
    TrainingOnlyCoordinateNormalizer,
)
from preprocessing.features.sequence_loader import VideoSequence
from training.isl_lstm.live_inference import (
    EXPERIMENTAL_CHECKPOINT_ACKNOWLEDGEMENT,
    LiveISLMotionInference,
    normalize_motion_sequence,
)


def make_normalization() -> dict[str, object]:
    return {
        "method": "image_relative_and_valid_motion_per_channel_mean_std",
        "feature_dimension": 356,
        "mean": np.linspace(-0.2, 0.2, 168).tolist(),
        "scale": np.linspace(0.5, 1.5, 168).tolist(),
        "observed_count": [10] * 168,
        "training_video_ids": ["synthetic-train"],
        "motion_mean": np.linspace(-0.1, 0.1, 168).tolist(),
        "motion_scale": np.linspace(0.6, 1.6, 168).tolist(),
        "motion_observed_count": [8] * 168,
    }


def make_sequence(length: int) -> tuple[np.ndarray, np.ndarray]:
    features = np.zeros((length, 356), dtype=np.float32)
    features[:, :168] = np.linspace(-0.4, 0.6, 168, dtype=np.float32)
    features[:, 168:182] = 0.9
    features[:, 182:185] = 1.0
    motion_mask = np.zeros((length, 168), dtype=np.bool_)
    for frame in range(1, length):
        features[frame, 185:353] = np.linspace(-0.25, 0.35, 168, dtype=np.float32)
        motion_mask[frame, :42] = True
        motion_mask[frame, 42:105] = True
        motion_mask[frame, 105:168] = True
        features[frame, 353:356] = 1.0
    return features, motion_mask


class FakeModel:
    def __init__(self, class_count: int = 3):
        self.config = SimpleNamespace(input_dim=356, num_classes=class_count)
        self.eval = Mock()
        self.forward = Mock()
        self.forward.side_effect = self._logits
        self.calls = []

    def _logits(self, features, lengths):
        self.calls.append((features, lengths))
        return torch.tensor([[0.2, 1.4, -0.5]], dtype=torch.float32, device=features.device)

    def __call__(self, features, lengths):
        return self.forward(features, lengths)


def make_inference(model=None, extra=None):
    model = model or FakeModel()
    labels = {"gloss A": 0, "gloss B": 1, "gloss C": 2}
    extra = extra or {
        "outer_fold": 2,
        "normalization": make_normalization(),
    }
    return model, labels, extra


class NormalizeMotionSequenceTests(unittest.TestCase):
    def test_matches_training_normalizer_on_synthetic_sequence(self):
        features, motion_mask = make_sequence(4)
        normalization = make_normalization()
        actual = normalize_motion_sequence(
            features,
            normalization,
            motion_valid_mask=motion_mask,
        )
        stats = CoordinateNormalizationStats(
            mean=np.asarray(normalization["mean"], dtype=np.float64),
            scale=np.asarray(normalization["scale"], dtype=np.float64),
            observed_count=np.asarray(normalization["observed_count"], dtype=np.int64),
            training_video_ids=("synthetic-train",),
            method=str(normalization["method"]),
            feature_dimension=356,
            motion_mean=np.asarray(normalization["motion_mean"], dtype=np.float64),
            motion_scale=np.asarray(normalization["motion_scale"], dtype=np.float64),
            motion_observed_count=np.asarray(
                normalization["motion_observed_count"], dtype=np.int64
            ),
        )
        sequence = VideoSequence("synthetic", "label", 1, features, motion_mask)
        expected = TrainingOnlyCoordinateNormalizer.transform([sequence], stats)[0].features
        np.testing.assert_array_equal(actual, expected)

    def test_invalid_motion_coordinates_remain_exactly_zero(self):
        features, motion_mask = make_sequence(2)
        features[1, 168 + 2] = 0.1
        features[1, 185 + 6 : 185 + 9] = 0.0
        motion_mask[1, 6:9] = False
        features[1, 353] = 1.0
        actual = normalize_motion_sequence(features, make_normalization(), motion_valid_mask=motion_mask)
        self.assertEqual(actual[1, 185 + 6], 0.0)
        self.assertEqual(actual[0, 185:353].sum(), 0.0)

    def test_does_not_mutate_input_and_preserves_flags_and_visibility(self):
        features, motion_mask = make_sequence(3)
        original = features.copy()
        actual = normalize_motion_sequence(
            features,
            make_normalization(),
            motion_valid_mask=motion_mask,
        )
        self.assertEqual(actual.dtype, np.float32)
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_array_equal(features, original)
        np.testing.assert_array_equal(actual[:, 168:185], original[:, 168:185])
        np.testing.assert_array_equal(actual[:, 353:356], original[:, 353:356])

    def test_derives_motion_mask_for_complete_sequence(self):
        features, _ = make_sequence(3)
        actual = normalize_motion_sequence(features, make_normalization())
        self.assertNotEqual(actual[1, 185], 0.0)
        self.assertNotEqual(actual[2, 185 + 167], 0.0)

    def test_rejects_malformed_feature_arrays(self):
        normalization = make_normalization()
        with self.assertRaisesRegex(ValueError, "shape"):
            normalize_motion_sequence(np.zeros((3, 355), dtype=np.float32), normalization)
        with self.assertRaisesRegex(ValueError, "between 1 and 39"):
            normalize_motion_sequence(np.zeros((0, 356), dtype=np.float32), normalization)
        with self.assertRaisesRegex(ValueError, "between 1 and 39"):
            normalize_motion_sequence(np.zeros((40, 356), dtype=np.float32), normalization)
        with self.assertRaisesRegex(TypeError, "float32"):
            normalize_motion_sequence(np.zeros((2, 356), dtype=np.float64), normalization)
        bad = np.zeros((2, 356), dtype=np.float32)
        bad[0, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            normalize_motion_sequence(bad, normalization)

    def test_rejects_non_binary_presence_or_motion_flags(self):
        features, motion_mask = make_sequence(3)
        features[1, 182] = 0.5
        with self.assertRaisesRegex(ValueError, "Presence channels"):
            normalize_motion_sequence(features, make_normalization(), motion_valid_mask=motion_mask)
        features, motion_mask = make_sequence(3)
        features[1, 353] = 0.5
        with self.assertRaisesRegex(ValueError, "Motion validity flags"):
            normalize_motion_sequence(features, make_normalization(), motion_valid_mask=motion_mask)

    def test_rejects_mask_mismatch_and_nonzero_invalid_coordinates(self):
        features, motion_mask = make_sequence(2)
        mask = motion_mask.copy()
        mask[1, 42:105] = False
        with self.assertRaisesRegex(ValueError, "disagrees"):
            normalize_motion_sequence(features, make_normalization(), motion_valid_mask=mask)
        features[1, 168 + 1] = 0.1
        features[1, 185 + 5] = 1.0
        mask = motion_mask.copy()
        mask[1, 3:6] = False
        mask[1, 5] = False
        with self.assertRaisesRegex(ValueError, "exactly zero"):
            normalize_motion_sequence(features, make_normalization(), motion_valid_mask=mask)

    def test_rejects_invalid_normalization_metadata(self):
        features, motion_mask = make_sequence(3)
        for key, value, message in (
            ("mean", [0.0] * 167, "shape"),
            ("motion_scale", [0.0] * 168, "positive"),
            ("scale", [float("nan")] * 168, "finite"),
            ("feature_dimension", 185, "feature_dimension"),
            ("method", "image_relative_per_channel_mean_std", "method"),
            ("method", "wrong", "method"),
            ("observed_count", [1] * 167, "shape"),
        ):
            normalization = make_normalization()
            normalization[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                normalize_motion_sequence(
                    features, normalization, motion_valid_mask=motion_mask
                )

    def test_rolling_window_requires_explicit_mask_when_first_row_has_motion(self):
        features, motion_mask = make_sequence(3)
        rolling = features[1:].copy()
        rolling_mask = motion_mask[1:].copy()
        with self.assertRaisesRegex(ValueError, "sequence boundary"):
            normalize_motion_sequence(
                rolling,
                make_normalization(),
                motion_valid_mask=rolling_mask,
            )
        normalized = normalize_motion_sequence(
            rolling,
            make_normalization(),
            motion_valid_mask=rolling_mask,
            previous_frame=features[0],
            previous_sample_index=10,
            first_sample_index=11,
        )
        self.assertEqual(normalized.shape, (2, 356))
        full_normalized = normalize_motion_sequence(
            features,
            make_normalization(),
            motion_valid_mask=motion_mask,
        )
        np.testing.assert_array_equal(normalized, full_normalized[1:])

    def test_previous_frame_requires_consecutive_sample_indices(self):
        features, motion_mask = make_sequence(2)
        rolling = features[1:].copy()
        mask = motion_mask[1:].copy()
        previous = features[0].copy()

        with self.assertRaisesRegex(ValueError, "requires previous_sample_index"):
            normalize_motion_sequence(
                rolling,
                make_normalization(),
                motion_valid_mask=mask,
                previous_frame=previous,
            )
        with self.assertRaisesRegex(ValueError, "immediately before"):
            normalize_motion_sequence(
                rolling,
                make_normalization(),
                motion_valid_mask=mask,
                previous_frame=previous,
                previous_sample_index=10,
                first_sample_index=12,
            )
        with self.assertRaisesRegex(ValueError, "non-negative integer"):
            normalize_motion_sequence(
                rolling,
                make_normalization(),
                motion_valid_mask=mask,
                previous_frame=previous,
                previous_sample_index=True,
                first_sample_index=2,
            )
        result = normalize_motion_sequence(
            rolling,
            make_normalization(),
            motion_valid_mask=mask,
            previous_frame=previous,
            previous_sample_index=10,
            first_sample_index=11,
        )
        self.assertEqual(result.shape, (1, 356))

    def test_explicit_first_row_pose_mask_requires_current_pose_and_visibility(self):
        features, motion_mask = make_sequence(2)
        rolling = features[1:].copy()
        rolling_mask = motion_mask[1:].copy()
        previous_frame = features[0].copy()

        rolling[0, 168] = 0.1
        with self.assertRaisesRegex(ValueError, "motion_valid_mask disagrees"):
            normalize_motion_sequence(
                rolling,
                make_normalization(),
                motion_valid_mask=rolling_mask,
                previous_frame=previous_frame,
                previous_sample_index=0,
                first_sample_index=1,
            )

        rolling = features[1:].copy()
        rolling[0, 182] = 0.0
        with self.assertRaisesRegex(ValueError, "Pose-motion flag disagrees"):
            normalize_motion_sequence(
                rolling,
                make_normalization(),
                motion_valid_mask=motion_mask[1:],
                previous_frame=previous_frame,
                previous_sample_index=0,
                first_sample_index=1,
            )

    def test_explicit_first_row_hand_masks_require_current_presence(self):
        features, motion_mask = make_sequence(2)
        for presence_channel, motion_flag, message in (
            (183, 354, "Left-motion flag disagrees"),
            (184, 355, "Right-motion flag disagrees"),
        ):
            with self.subTest(presence_channel=presence_channel):
                rolling = features[1:].copy()
                rolling[0, presence_channel] = 0.0
                with self.assertRaisesRegex(ValueError, message):
                    normalize_motion_sequence(
                        rolling,
                        make_normalization(),
                        motion_valid_mask=motion_mask[1:],
                        previous_frame=features[0],
                        previous_sample_index=0,
                        first_sample_index=1,
                    )

    def test_previous_frame_observations_gate_first_row_motion(self):
        features, motion_mask = make_sequence(2)
        rolling = features[1:].copy()
        mask = motion_mask[1:].copy()
        previous = features[0].copy()

        previous[182] = 0.0
        with self.assertRaisesRegex(ValueError, "Pose-motion flag disagrees"):
            normalize_motion_sequence(
                rolling,
                make_normalization(),
                motion_valid_mask=mask,
                previous_frame=previous,
                previous_sample_index=0,
                first_sample_index=1,
            )

        previous = features[0].copy()
        previous[168] = 0.49
        with self.assertRaisesRegex(ValueError, "motion_valid_mask disagrees"):
            normalize_motion_sequence(
                rolling,
                make_normalization(),
                motion_valid_mask=mask,
                previous_frame=previous,
                previous_sample_index=0,
                first_sample_index=1,
            )

        for presence_channel, message in (
            (183, "Left-motion flag disagrees"),
            (184, "Right-motion flag disagrees"),
        ):
            previous = features[0].copy()
            previous[presence_channel] = 0.0
            with self.subTest(presence_channel=presence_channel):
                with self.assertRaisesRegex(ValueError, message):
                    normalize_motion_sequence(
                        rolling,
                        make_normalization(),
                        motion_valid_mask=mask,
                        previous_frame=previous,
                        previous_sample_index=0,
                        first_sample_index=1,
                    )

    def test_previous_frame_requires_valid_shape_dtype_values_and_masks(self):
        features, motion_mask = make_sequence(2)
        rolling = features[1:].copy()
        mask = motion_mask[1:].copy()
        previous = features[0].copy()
        args = {
            "motion_valid_mask": mask,
            "previous_sample_index": 0,
            "first_sample_index": 1,
        }

        with self.assertRaisesRegex(ValueError, "shape"):
            normalize_motion_sequence(
                rolling,
                make_normalization(),
                previous_frame=previous[:-1],
                **args,
            )
        with self.assertRaisesRegex(TypeError, "float32"):
            normalize_motion_sequence(
                rolling,
                make_normalization(),
                previous_frame=previous.astype(np.float64),
                **args,
            )
        non_finite = previous.copy()
        non_finite[0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            normalize_motion_sequence(
                rolling,
                make_normalization(),
                previous_frame=non_finite,
                **args,
            )
        for channel, message in (
            (182, "presence channels"),
            (354, "motion validity flags"),
        ):
            malformed = previous.copy()
            malformed[channel] = 0.5
            with self.subTest(channel=channel):
                with self.assertRaisesRegex(ValueError, message):
                    normalize_motion_sequence(
                        rolling,
                        make_normalization(),
                        previous_frame=malformed,
                        **args,
                    )


class LiveISLMotionInferenceTests(unittest.TestCase):
    def test_requires_acknowledgement_before_checkpoint_loading(self):
        with patch("training.isl_lstm.live_inference.load_checkpoint") as loader:
            with self.assertRaisesRegex(ValueError, "acknowledge_experimental_checkpoint"):
                LiveISLMotionInference("outer_fold_1_final.pt")
            loader.assert_not_called()
        self.assertIn("not a final production model", EXPERIMENTAL_CHECKPOINT_ACKNOWLEDGEMENT)

    def test_uses_explicit_path_and_existing_loader(self):
        model, labels, extra = make_inference()
        with patch(
            "training.isl_lstm.live_inference.load_checkpoint",
            return_value=(model, labels, extra),
        ) as loader:
            inference = LiveISLMotionInference(
                "selected-fold.pt",
                acknowledge_experimental_checkpoint=True,
                device="cpu",
            )
        loader.assert_called_once()
        self.assertEqual(str(loader.call_args.args[0]), "selected-fold.pt")
        self.assertEqual(inference.outer_fold, 2)

    def test_accepts_actual_motion_checkpoint_normalization_identifier(self):
        model, labels, extra = make_inference()
        self.assertEqual(
            extra["normalization"]["method"],
            "image_relative_and_valid_motion_per_channel_mean_std",
        )
        with patch(
            "training.isl_lstm.live_inference.load_checkpoint",
            return_value=(model, labels, extra),
        ):
            inference = LiveISLMotionInference(
                "selected-fold.pt",
                acknowledge_experimental_checkpoint=True,
            )
        self.assertEqual(inference.outer_fold, 2)

    def test_predict_decodes_probabilities_and_passes_length(self):
        model, labels, extra = make_inference()
        with patch(
            "training.isl_lstm.live_inference.load_checkpoint",
            return_value=(model, labels, extra),
        ):
            inference = LiveISLMotionInference(
                "selected-fold.pt",
                acknowledge_experimental_checkpoint=True,
            )

        for length in (1, 20, 30, 39):
            features, mask = make_sequence(length)
            prediction = inference.predict(features, motion_valid_mask=mask)
            self.assertEqual(prediction.gloss, "gloss B")
            self.assertEqual(prediction.class_index, 1)
            self.assertGreater(prediction.confidence, 0.0)
            self.assertEqual(prediction.probabilities.shape, (3,))
            self.assertAlmostEqual(float(prediction.probabilities.sum()), 1.0, places=6)
            passed_features, passed_lengths = model.calls[-1]
            self.assertEqual(tuple(passed_features.shape), (1, length, 356))
            self.assertEqual(passed_features.dtype, torch.float32)
            self.assertEqual(passed_features.device.type, "cpu")
            self.assertEqual(passed_lengths.dtype, torch.long)
            self.assertEqual(passed_lengths.tolist(), [length])
        model.eval.assert_called()

    def test_rejects_non_outer_fold_metadata_or_invalid_labels(self):
        model, labels, extra = make_inference(extra={"normalization": make_normalization()})
        with patch(
            "training.isl_lstm.live_inference.load_checkpoint",
            return_value=(model, labels, extra),
        ):
            with self.assertRaisesRegex(ValueError, "outer fold"):
                LiveISLMotionInference(
                    "checkpoint.pt",
                    acknowledge_experimental_checkpoint=True,
                )

        model, labels, extra = make_inference()
        with patch(
            "training.isl_lstm.live_inference.load_checkpoint",
            return_value=(model, {"gloss A": 1, "gloss B": 1, "gloss C": 2}, extra),
        ):
            with self.assertRaisesRegex(ValueError, "contiguous"):
                LiveISLMotionInference(
                    "checkpoint.pt",
                    acknowledge_experimental_checkpoint=True,
                )


if __name__ == "__main__":
    unittest.main()

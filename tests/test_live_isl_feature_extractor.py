"""Focused synthetic tests for the isolated live ISL feature extractor."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from preprocessing.features.live_isl_feature_extractor import (
    LiveISLFeatureExtractor,
    MOTION_FEATURE_DIMENSION,
)
from preprocessing.features.prepare_isl_cslrt_features import frame_vector


def point(index: int, offset: float = 0.0, *, visibility: float = 0.9):
    return SimpleNamespace(index=index, x=0.1 + offset, y=0.2 + offset, z=-0.3 + offset, visibility=visibility)


def hand(offset: float = 0.0):
    return SimpleNamespace(
        landmark=[SimpleNamespace(index=index, x=0.3 + offset, y=0.4 + offset, z=-0.5 + offset)
                  for index in range(21)]
    )


def pose(offset: float = 0.0, visibility: float = 0.9):
    return SimpleNamespace(
        landmark=[point(index, offset, visibility=visibility) for index in range(11, 25)]
    )


def holistic(*, pose_value=..., left=..., right=...):
    return SimpleNamespace(
        pose_landmarks=point if False else pose_value,
        left_hand_landmarks=None if left is ... else left,
        right_hand_landmarks=None if right is ... else right,
    )


class LiveISLFeatureExtractorTests(unittest.TestCase):
    def test_shape_dtype_and_channel_order(self) -> None:
        extractor = LiveISLFeatureExtractor()
        vector = extractor.extract_frame(holistic(pose_value=pose(), left=hand(), right=hand()), 0.0, 0)
        self.assertEqual(vector.shape, (356,))
        self.assertEqual(vector.dtype, np.float32)
        np.testing.assert_array_equal(vector[353:], [0.0, 0.0, 0.0])

    def test_unmirrored_anatomical_hands_are_preserved(self) -> None:
        left = hand(0.1)
        right = hand(0.2)
        vector = LiveISLFeatureExtractor(mirrored_input=False).extract_frame(
            holistic(pose_value=pose(), left=left, right=right), 0.0, 0
        )
        np.testing.assert_allclose(vector[42:45], [0.4, 0.5, -0.4], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(vector[105:108], [0.5, 0.6, -0.3], rtol=1e-6, atol=1e-7)

    def test_mirrored_hands_are_swapped(self) -> None:
        left = hand(0.1)
        right = hand(0.2)
        vector = LiveISLFeatureExtractor(mirrored_input=True).extract_frame(
            holistic(pose_value=pose(), left=left, right=right), 0.0, 0
        )
        np.testing.assert_allclose(vector[42:45], [0.5, 0.6, -0.3], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(vector[105:108], [0.4, 0.5, -0.4], rtol=1e-6, atol=1e-7)

    def test_missing_pose_uses_neutral_vector(self) -> None:
        vector = LiveISLFeatureExtractor().extract_frame(
            holistic(pose_value=None), 0.0, 0
        )
        np.testing.assert_array_equal(vector[0:42], np.zeros(42))
        np.testing.assert_array_equal(vector[168:182], np.zeros(14))
        self.assertEqual(vector[182], 0.0)

    def test_missing_hands_are_zero_and_not_interpolated(self) -> None:
        vector = LiveISLFeatureExtractor().extract_frame(
            holistic(pose_value=pose(), left=None, right=None), 0.0, 0
        )
        np.testing.assert_array_equal(vector[42:105], np.zeros(63))
        np.testing.assert_array_equal(vector[105:168], np.zeros(63))
        np.testing.assert_array_equal(vector[183:185], [0.0, 0.0])

    def test_hand_detection_recovery_does_not_bridge_missing_sample(self) -> None:
        extractor = LiveISLFeatureExtractor()
        extractor.extract_frame(
            holistic(pose_value=pose(), left=hand(), right=hand()), 0.0, 0
        )
        missing = extractor.extract_frame(
            holistic(pose_value=pose(), left=None, right=hand(0.1)), 0.2, 1
        )
        recovered = extractor.extract_frame(
            holistic(pose_value=pose(), left=hand(0.8), right=hand(0.2)), 0.4, 2
        )
        consecutive = extractor.extract_frame(
            holistic(pose_value=pose(), left=hand(1.0), right=hand(0.3)), 0.6, 3
        )

        self.assertEqual(missing[183], 0.0)
        self.assertEqual(missing[354], 0.0)
        self.assertEqual(recovered[183], 1.0)
        self.assertEqual(recovered[354], 0.0)
        self.assertEqual(recovered[227], 0.0)
        self.assertEqual(consecutive[354], 1.0)
        self.assertAlmostEqual(float(consecutive[227]), 0.2, places=6)

    def test_first_frame_motion_is_zero(self) -> None:
        vector = LiveISLFeatureExtractor().extract_frame(
            holistic(pose_value=pose(), left=hand(), right=hand()), 10.0, 7
        )
        np.testing.assert_array_equal(vector[185:], np.zeros(171))

    def test_valid_displacement_and_flags(self) -> None:
        extractor = LiveISLFeatureExtractor()
        extractor.extract_frame(holistic(pose_value=pose(), left=hand(), right=hand()), 0.0, 0)
        vector = extractor.extract_frame(
            holistic(pose_value=pose(0.1), left=hand(0.2), right=hand(0.3)), 0.2, 1
        )
        np.testing.assert_allclose(vector[185:188], [0.1, 0.1, 0.1], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(vector[227:230], [0.2, 0.2, 0.2], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(vector[290:293], [0.3, 0.3, 0.3], rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(vector[353:], [1.0, 1.0, 1.0])

    def test_intervals_just_inside_offline_tolerance_are_not_scaled(self) -> None:
        for timestamp in (0.2 - 0.5e-6, 0.2 + 0.5e-6):
            with self.subTest(timestamp=timestamp):
                extractor = LiveISLFeatureExtractor()
                extractor.extract_frame(holistic(pose_value=pose(), left=hand(), right=hand()), 0.0, 0)
                vector = extractor.extract_frame(
                    holistic(pose_value=pose(0.1), left=hand(0.1), right=hand(0.1)), timestamp, 1
                )
                np.testing.assert_allclose(vector[185:188], [0.1] * 3, rtol=1e-6, atol=1e-7)
                np.testing.assert_array_equal(vector[353:], [1.0, 1.0, 1.0])

    def test_intervals_just_outside_offline_tolerance_are_zeroed(self) -> None:
        for timestamp in (0.2 - 2e-6, 0.2 + 2e-6):
            with self.subTest(timestamp=timestamp):
                extractor = LiveISLFeatureExtractor()
                extractor.extract_frame(holistic(pose_value=pose(), left=hand(), right=hand()), 0.0, 0)
                vector = extractor.extract_frame(
                    holistic(pose_value=pose(0.1), left=hand(0.1), right=hand(0.1)), timestamp, 1
                )
                np.testing.assert_array_equal(vector[185:], np.zeros(171))

    def test_scaling_can_be_disabled(self) -> None:
        extractor = LiveISLFeatureExtractor(
            interval_tolerance_seconds=0.02,
            scale_displacement=False,
        )
        extractor.extract_frame(holistic(pose_value=pose(), left=hand(), right=hand()), 0.0, 0)
        vector = extractor.extract_frame(
            holistic(pose_value=pose(0.1), left=hand(0.1), right=hand(0.1)), 0.181, 1
        )
        np.testing.assert_allclose(vector[185:188], [0.1, 0.1, 0.1], rtol=1e-6, atol=1e-7)

    def test_explicit_scaling_remains_available_as_an_opt_in(self) -> None:
        extractor = LiveISLFeatureExtractor(
            interval_tolerance_seconds=0.02,
            scale_displacement=True,
        )
        extractor.extract_frame(holistic(pose_value=pose(), left=hand(), right=hand()), 0.0, 0)
        vector = extractor.extract_frame(
            holistic(pose_value=pose(0.1), left=hand(0.1), right=hand(0.1)), 0.181, 1
        )
        np.testing.assert_allclose(
            vector[185:188], [0.1 * 0.2 / 0.181] * 3, rtol=1e-6, atol=1e-7
        )

    def test_non_finite_or_non_increasing_timestamps_are_rejected(self) -> None:
        for timestamp in (float("nan"), float("inf"), -float("inf"), -1.0):
            with self.subTest(timestamp=timestamp):
                extractor = LiveISLFeatureExtractor()
                extractor.extract_frame(holistic(pose_value=pose(), left=hand(), right=hand()), 1.0, 0)
                with self.assertRaisesRegex(ValueError, "timestamp"):
                    extractor.extract_frame(
                        holistic(pose_value=pose(0.1), left=hand(0.1), right=hand(0.1)),
                        timestamp,
                        1,
                    )

        extractor = LiveISLFeatureExtractor()
        extractor.extract_frame(holistic(pose_value=pose(), left=hand(), right=hand()), 1.0, 0)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            extractor.extract_frame(
                holistic(pose_value=pose(0.1), left=hand(0.1), right=hand(0.1)), 1.0, 1
            )

    def test_invalid_sample_indices_do_not_displace(self) -> None:
        extractor = LiveISLFeatureExtractor()
        extractor.extract_frame(holistic(pose_value=pose(), left=hand(), right=hand()), 0.0, 0)
        vector = extractor.extract_frame(
            holistic(pose_value=pose(0.1), left=hand(0.1), right=hand(0.1)), 0.2, 2
        )
        np.testing.assert_array_equal(vector[185:], np.zeros(171))

    def test_invalid_interval_then_valid_interval_does_not_bridge(self) -> None:
        extractor = LiveISLFeatureExtractor()
        extractor.extract_frame(holistic(pose_value=pose(), left=hand(), right=hand()), 0.0, 0)
        rejected = extractor.extract_frame(
            holistic(pose_value=pose(0.1), left=hand(0.1), right=hand(0.1)), 0.31, 1
        )
        np.testing.assert_array_equal(rejected[185:], np.zeros(171))
        valid = extractor.extract_frame(
            holistic(pose_value=pose(0.2), left=hand(0.2), right=hand(0.2)), 0.51, 2
        )
        np.testing.assert_allclose(valid[185:188], [0.1, 0.1, 0.1], rtol=1e-6, atol=1e-7)

    def test_invalid_timestamp_interval_and_missing_sample_do_not_displace(self) -> None:
        extractor = LiveISLFeatureExtractor()
        extractor.extract_frame(holistic(pose_value=pose(), left=hand(), right=hand()), 0.0, 0)
        vector = extractor.extract_frame(
            holistic(pose_value=pose(0.1), left=hand(0.2), right=hand(0.3)), 0.31, 1
        )
        np.testing.assert_array_equal(vector[185:], np.zeros(171))
        vector = extractor.extract_frame(
            holistic(pose_value=pose(0.2), left=hand(0.4), right=hand(0.6)), 0.51, 3
        )
        np.testing.assert_array_equal(vector[185:], np.zeros(171))

    def test_non_finite_coordinates_return_finite_output(self) -> None:
        bad_pose = pose()
        bad_pose.landmark[0].x = float("nan")
        bad_hand = hand()
        bad_hand.landmark[0].z = float("inf")
        vector = LiveISLFeatureExtractor().extract_frame(
            holistic(pose_value=bad_pose, left=bad_hand, right=bad_hand), 0.0, 0
        )
        self.assertTrue(np.isfinite(vector).all())
        self.assertEqual(vector.dtype, np.float32)

    def test_reset_prevents_cross_sequence_displacement(self) -> None:
        extractor = LiveISLFeatureExtractor()
        extractor.extract_frame(holistic(pose_value=pose(), left=hand(), right=hand()), 0.0, 0)
        extractor.reset()
        vector = extractor.extract_frame(
            holistic(pose_value=pose(0.5), left=hand(0.5), right=hand(0.5)), 0.2, 1
        )
        np.testing.assert_array_equal(vector[185:], np.zeros(171))

    def test_baseline_equals_frame_vector(self) -> None:
        pose_result = pose()
        left = hand()
        right = hand(0.2)
        row_pose = [
            {"index": index, "x": 0.1, "y": 0.2, "z": -0.3, "visibility": 0.9}
            for index in range(11, 25)
        ]
        row_left = [{"index": index, "x": 0.3, "y": 0.4, "z": -0.5} for index in range(21)]
        row_right = [{"index": index, "x": 0.5, "y": 0.6, "z": -0.3} for index in range(21)]
        row = {
            "video_id": "live",
            "frame_sample_index": 0,
            "upper_body_pose_landmarks": row_pose,
            "upper_body_pose_detected": True,
            "left_hand_landmarks": row_left,
            "left_hand_detected": True,
            "right_hand_landmarks": row_right,
            "right_hand_detected": True,
        }
        vector = LiveISLFeatureExtractor().extract_frame(
            holistic(pose_value=pose_result, left=left, right=hand(0.2)), 0.0, 0
        )
        np.testing.assert_array_equal(vector[:185], frame_vector(row))


if __name__ == "__main__":
    unittest.main()

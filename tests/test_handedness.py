"""Unit tests for anatomical mapping of raw Holistic hand landmark objects."""

from __future__ import annotations

import unittest

from preprocessing.video.handedness import normalize_holistic_hands


class NormalizeHolisticHandsTests(unittest.TestCase):
    def test_unmirrored_both_hands_preserves_fields(self) -> None:
        raw_left, raw_right = object(), object()
        result = normalize_holistic_hands(raw_left, raw_right, mirrored_input=False)
        self.assertIs(result.anatomical_left_hand, raw_left)
        self.assertIs(result.anatomical_right_hand, raw_right)

    def test_mirrored_both_hands_swaps_fields(self) -> None:
        raw_left, raw_right = object(), object()
        result = normalize_holistic_hands(raw_left, raw_right, mirrored_input=True)
        self.assertIs(result.anatomical_left_hand, raw_right)
        self.assertIs(result.anatomical_right_hand, raw_left)

    def test_unmirrored_missing_left_preserves_missing_value(self) -> None:
        raw_right = object()
        result = normalize_holistic_hands(None, raw_right, mirrored_input=False)
        self.assertIsNone(result.anatomical_left_hand)
        self.assertIs(result.anatomical_right_hand, raw_right)

    def test_mirrored_missing_left_maps_present_raw_right_to_anatomical_left(self) -> None:
        raw_right = object()
        result = normalize_holistic_hands(None, raw_right, mirrored_input=True)
        self.assertIs(result.anatomical_left_hand, raw_right)
        self.assertIsNone(result.anatomical_right_hand)

    def test_unmirrored_missing_right_preserves_missing_value(self) -> None:
        raw_left = object()
        result = normalize_holistic_hands(raw_left, None, mirrored_input=False)
        self.assertIs(result.anatomical_left_hand, raw_left)
        self.assertIsNone(result.anatomical_right_hand)

    def test_mirrored_missing_right_maps_present_raw_left_to_anatomical_right(self) -> None:
        raw_left = object()
        result = normalize_holistic_hands(raw_left, None, mirrored_input=True)
        self.assertIsNone(result.anatomical_left_hand)
        self.assertIs(result.anatomical_right_hand, raw_left)

    def test_both_missing_stays_missing_for_both_orientations(self) -> None:
        for mirrored in (False, True):
            with self.subTest(mirrored_input=mirrored):
                result = normalize_holistic_hands(None, None, mirrored_input=mirrored)
                self.assertIsNone(result.anatomical_left_hand)
                self.assertIsNone(result.anatomical_right_hand)

    def test_mirroring_flag_must_be_explicit_boolean(self) -> None:
        for invalid in (None, 0, 1, "true"):
            with self.subTest(mirrored_input=invalid):
                with self.assertRaises(TypeError):
                    normalize_holistic_hands(None, None, mirrored_input=invalid)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

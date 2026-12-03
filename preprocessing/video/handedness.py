"""Normalize MediaPipe Holistic hand outputs to anatomical sides.

This helper only routes landmark objects; it does not alter coordinates,
infer missing hands, or estimate handedness confidence.
"""

from __future__ import annotations

from typing import Any, NamedTuple


class AnatomicalHands(NamedTuple):
    """Holistic landmark objects named by the person's anatomical sides."""

    anatomical_left_hand: Any | None
    anatomical_right_hand: Any | None


def normalize_holistic_hands(
    raw_left_hand: Any | None,
    raw_right_hand: Any | None,
    *,
    mirrored_input: bool,
) -> AnatomicalHands:
    """Map raw Holistic fields to AccessBridge's anatomical hand convention.

    For mirrored inference input, swap the raw left/right fields. For
    unmirrored input, preserve them. The flag must describe the image passed to
    inference, not merely how a preview window is displayed.

    Missing detections remain ``None``. The returned objects are the same
    objects supplied by the caller; no coordinates or confidence values are
    created or modified.
    """
    if not isinstance(mirrored_input, bool):
        raise TypeError("mirrored_input must be a bool describing the image passed to inference")

    if mirrored_input:
        return AnatomicalHands(
            anatomical_left_hand=raw_right_hand,
            anatomical_right_hand=raw_left_hand,
        )

    return AnatomicalHands(
        anatomical_left_hand=raw_left_hand,
        anatomical_right_hand=raw_right_hand,
    )

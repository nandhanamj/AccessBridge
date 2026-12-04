"""Stateful live webcam feature extraction for the 356-channel ISL model."""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from preprocessing.features.prepare_isl_cslrt_features import frame_vector
from preprocessing.video.handedness import normalize_holistic_hands


BASELINE_FEATURE_DIMENSION = 185
COORDINATE_DIMENSION = 168
MOTION_FEATURE_DIMENSION = 356
POSE_INDICES = tuple(range(11, 25))
POSE_VISIBILITY_THRESHOLD = 0.5
EXPECTED_INTERVAL_SECONDS = 0.2
INTERVAL_TOLERANCE_SECONDS = 0.02


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (AttributeError, TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _landmark_value(landmark: Any, name: str) -> Any:
    if isinstance(landmark, Mapping):
        return landmark.get(name)
    return getattr(landmark, name, None)


def _point_list(container: Any) -> list[Any]:
    if container is None:
        return []
    if isinstance(container, Mapping):
        for key in ("landmarks", "landmark", "points"):
            value = container.get(key)
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                return list(value)
        for key in ("upper_body_pose_landmarks", "left_hand_landmarks", "right_hand_landmarks"):
            value = container.get(key)
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                return list(value)
        return []
    points = getattr(container, "landmark", None)
    if points is not None:
        return list(points)
    if isinstance(container, Sequence) and not isinstance(container, (str, bytes)):
        return list(container)
    return []


def _pose_row(results: Any) -> tuple[list[dict[str, float | int]], bool]:
    if isinstance(results, Mapping):
        container = results.get("pose_landmarks", results.get("upper_body_pose_landmarks"))
        explicit_detected = results.get("upper_body_pose_detected")
    else:
        container = getattr(results, "pose_landmarks", None)
        explicit_detected = None

    points = _point_list(container)
    by_index: dict[int, Any] = {}
    for index, point in enumerate(points):
        declared = _landmark_value(point, "index")
        try:
            actual_index = int(declared) if declared is not None else index
        except (TypeError, ValueError):
            actual_index = index
        by_index[actual_index] = point

    if not all(index in by_index for index in POSE_INDICES) and len(points) == 14:
        selected = points
    else:
        selected = [by_index[index] for index in POSE_INDICES if index in by_index]

    neutral = [
        {"index": index, "x": 0.0, "y": 0.0, "z": 0.0, "visibility": 0.0}
        for index in POSE_INDICES
    ]

    if len(selected) != 14:
        return neutral, False

    pose: list[dict[str, float | int]] = []
    for offset, (index, point) in enumerate(zip(POSE_INDICES, selected)):
        x = _finite_float(_landmark_value(point, "x"))
        y = _finite_float(_landmark_value(point, "y"))
        z = _finite_float(_landmark_value(point, "z"))
        visibility = _finite_float(_landmark_value(point, "visibility"))

        raw_x = _landmark_value(point, "x")
        raw_y = _landmark_value(point, "y")
        raw_z = _landmark_value(point, "z")
        raw_visibility = _landmark_value(point, "visibility")
        finite = all(
            math.isfinite(float(value))
            for value in (raw_x, raw_y, raw_z, raw_visibility)
            if value is not None
        )
        if raw_x is None or raw_y is None or raw_z is None:
            finite = False

        pose.append({
            "index": index,
            "x": x if finite else 0.0,
            "y": y if finite else 0.0,
            "z": z if finite else 0.0,
            "visibility": visibility if finite else 0.0,
        })

    detected = explicit_detected if isinstance(explicit_detected, bool) else True
    for point in selected:
        if not all(
            isinstance(value, (int, float))
            and math.isfinite(float(value))
            for value in (
                _landmark_value(point, "x"),
                _landmark_value(point, "y"),
                _landmark_value(point, "z"),
            )
        ):
            detected = False
            break
    if not detected:
        return neutral, False
    return pose, True


def _hand_points(container: Any) -> list[Any] | None:
    points = _point_list(container)
    if len(points) != 21:
        return None
    result: list[Any] = []
    for point in points:
        x = _finite_float(_landmark_value(point, "x"))
        y = _finite_float(_landmark_value(point, "y"))
        z = _finite_float(_landmark_value(point, "z"))
        raw_values = (
            _landmark_value(point, "x"),
            _landmark_value(point, "y"),
            _landmark_value(point, "z"),
        )
        if any(value is None for value in raw_values):
            return None
        try:
            if not all(math.isfinite(float(value)) for value in raw_values):
                return None
        except (TypeError, ValueError):
            return None
        result.append({"index": len(result), "x": x, "y": y, "z": z})
    return result


class LiveISLFeatureExtractor:
    """Build one 356-channel feature vector per already-sampled live frame."""

    def __init__(
        self,
        *,
        mirrored_input: bool = False,
        pose_visibility_threshold: float = POSE_VISIBILITY_THRESHOLD,
        expected_interval_seconds: float = EXPECTED_INTERVAL_SECONDS,
        interval_tolerance_seconds: float = INTERVAL_TOLERANCE_SECONDS,
        scale_displacement: bool = True,
    ) -> None:
        if not isinstance(mirrored_input, bool):
            raise TypeError("mirrored_input must be a bool")
        if not math.isfinite(pose_visibility_threshold) or not 0.0 <= pose_visibility_threshold <= 1.0:
            raise ValueError("pose_visibility_threshold must be finite and in [0, 1]")
        if not math.isfinite(expected_interval_seconds) or expected_interval_seconds <= 0:
            raise ValueError("expected_interval_seconds must be finite and positive")
        if not math.isfinite(interval_tolerance_seconds) or interval_tolerance_seconds < 0:
            raise ValueError("interval_tolerance_seconds must be finite and non-negative")
        if not isinstance(scale_displacement, bool):
            raise TypeError("scale_displacement must be a bool")

        self.mirrored_input = mirrored_input
        self.pose_visibility_threshold = float(pose_visibility_threshold)
        self.expected_interval_seconds = float(expected_interval_seconds)
        self.interval_tolerance_seconds = float(interval_tolerance_seconds)
        self.scale_displacement = scale_displacement
        self._state_lock = threading.RLock()
        self.reset()

    def reset(self) -> None:
        with self._state_lock:
            self._previous_baseline: np.ndarray | None = None
            self._previous_timestamp: float | None = None
            self._previous_sample_index: int | None = None
            self._previous_pose_visible: np.ndarray | None = None
            self._previous_left_points: list[dict[str, float | int]] | None = None
            self._previous_right_points: list[dict[str, float | int]] | None = None

    def extract_frame(
        self,
        results: Any,
        timestamp: float,
        sample_index: int,
        *,
        mirrored_input: bool | None = None,
    ) -> np.ndarray:
        with self._state_lock:
            return self._extract_frame(
                results,
                timestamp,
                sample_index,
                mirrored_input=mirrored_input,
            )

    @property
    def state_lock(self):
        """Reentrant lock shared by extraction, callback handoff, and resets."""
        return self._state_lock

    def _extract_frame(
        self,
        results: Any,
        timestamp: float,
        sample_index: int,
        *,
        mirrored_input: bool | None = None,
    ) -> np.ndarray:
        if isinstance(sample_index, bool) or not isinstance(sample_index, int):
            raise ValueError("sample_index must be an integer")
        try:
            timestamp_value = float(timestamp)
        except (TypeError, ValueError) as exc:
            raise ValueError("timestamp must be numeric") from exc
        if not math.isfinite(timestamp_value):
            timestamp_value = float("nan")

        use_mirrored = self.mirrored_input if mirrored_input is None else mirrored_input
        if not isinstance(use_mirrored, bool):
            raise TypeError("mirrored_input must be a bool")

        if isinstance(results, Mapping):
            raw_left = results.get("left_hand_landmarks")
            raw_right = results.get("right_hand_landmarks")
        else:
            raw_left = getattr(results, "left_hand_landmarks", None)
            raw_right = getattr(results, "right_hand_landmarks", None)

        hands = normalize_holistic_hands(raw_left, raw_right, mirrored_input=use_mirrored)
        left_points = _hand_points(hands.anatomical_left_hand)
        right_points = _hand_points(hands.anatomical_right_hand)
        pose, pose_detected = _pose_row(results)

        row = {
            "video_id": "live",
            "frame_sample_index": sample_index,
            "upper_body_pose_landmarks": pose,
            "upper_body_pose_detected": pose_detected,
            "left_hand_landmarks": left_points,
            "left_hand_detected": left_points is not None,
            "right_hand_landmarks": right_points,
            "right_hand_detected": right_points is not None,
        }
        baseline = np.asarray(frame_vector(row), dtype=np.float32)

        displacement = np.zeros(COORDINATE_DIMENSION, dtype=np.float32)
        validity = np.zeros(3, dtype=np.float32)

        interval_valid = (
            self._previous_baseline is not None
            and self._previous_sample_index is not None
            and sample_index == self._previous_sample_index + 1
            and self._previous_timestamp is not None
            and math.isfinite(self._previous_timestamp)
            and math.isfinite(timestamp_value)
            and timestamp_value > self._previous_timestamp
            and abs(
                timestamp_value - self._previous_timestamp
                - self.expected_interval_seconds
            )
            <= self.interval_tolerance_seconds + 1e-12
        )

        if interval_valid:
            assert self._previous_baseline is not None
            assert self._previous_pose_visible is not None
            actual_interval = timestamp_value - self._previous_timestamp
            scale = (
                self.expected_interval_seconds / actual_interval
                if self.scale_displacement
                else 1.0
            )

            pose_valid_count = 0
            if pose_detected:
                current_visibility = np.asarray(
                    [float(point["visibility"]) for point in pose], dtype=np.float64
                )
                for point_index in range(14):
                    if (
                        bool(self._previous_pose_visible[point_index])
                        and current_visibility[point_index] >= self.pose_visibility_threshold
                    ):
                        start = point_index * 3
                        current_xyz = baseline[start:start + 3].astype(np.float64)
                        previous_xyz = self._previous_baseline[start:start + 3].astype(np.float64)
                        if np.isfinite(current_xyz).all() and np.isfinite(previous_xyz).all():
                            displacement[start:start + 3] = (current_xyz - previous_xyz).astype(np.float32)
                            pose_valid_count += 1
            validity[0] = float(pose_valid_count > 0)

            for side, base_start, motion_start, validity_column in (
                ("left", 42, 42, 1),
                ("right", 105, 105, 2),
            ):
                current_points = left_points if side == "left" else right_points
                previous_points = (
                    self._previous_left_points
                    if side == "left"
                    else self._previous_right_points
                )
                if current_points is not None and previous_points is not None:
                    current_coordinates = baseline[base_start:base_start + 63]
                    previous_coordinates = self._previous_baseline[
                        base_start:base_start + 63
                    ]
                    if np.isfinite(current_coordinates).all() and np.isfinite(previous_coordinates).all():
                        displacement[motion_start:motion_start + 63] = (
                            current_coordinates - previous_coordinates
                        ).astype(np.float32)
                        validity[validity_column] = 1.0

            if self.scale_displacement:
                displacement *= np.float32(scale)

        output = np.concatenate((baseline, displacement.astype(np.float32), validity.astype(np.float32)))
        if output.shape != (MOTION_FEATURE_DIMENSION,) or output.dtype != np.float32:
            raise RuntimeError("Live feature vector has an invalid shape or dtype")
        if not np.isfinite(output).all():
            output = np.nan_to_num(output, copy=False, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        pose_visibility = np.asarray(
            [
                float(point["visibility"]) >= self.pose_visibility_threshold
                for point in pose
            ],
            dtype=np.bool_,
        ) if pose_detected else np.zeros(14, dtype=np.bool_)

        self._previous_baseline = baseline.copy()
        self._previous_timestamp = timestamp_value
        self._previous_sample_index = sample_index
        self._previous_pose_visible = pose_visibility
        self._previous_left_points = left_points
        self._previous_right_points = right_points
        return output

    process_frame = extract_frame
    add_frame = extract_frame

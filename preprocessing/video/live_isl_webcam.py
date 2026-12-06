"""Live OpenCV/MediaPipe webcam capture for the isolated ISL feature extractor."""

from __future__ import annotations

import math
import multiprocessing
import sys
import threading
import time
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import mediapipe as mp
except ImportError:
    mp = None
import numpy as np

from preprocessing.features.live_isl_feature_extractor import LiveISLFeatureExtractor
from preprocessing.video.live_camera_capture import (
    CameraReadTiming,
    CapturedFrame,
    ProcessCameraCapture,
)
from preprocessing.video.handedness import normalize_holistic_hands

try:
    from preprocessing.video.extract_isl_landmarks_full import HOLISTIC_CONFIG
except ImportError:
    # Exact fallback for environments that can run the synthetic webcam tests
    # without MediaPipe/OpenCV installed.
    HOLISTIC_CONFIG = {
        "static_image_mode": False,
        "model_complexity": 1,
        "smooth_landmarks": True,
        "enable_segmentation": False,
        "refine_face_landmarks": False,
        "min_detection_confidence": 0.5,
        "min_tracking_confidence": 0.5,
    }


DEFAULT_CAMERA_INDEX = 0
DEFAULT_FEATURE_SAMPLING_FPS = 5.0
WINDOW_TITLE = "AccessBridge - Live ISL Feature Extraction"
ANATOMICAL_LEFT_COLOR = (0, 220, 80)
ANATOMICAL_RIGHT_COLOR = (255, 100, 220)
_CAPTURE_FRAME_WAIT_SECONDS = 0.1


def _capture_shutdown_confirmed(capture: Any) -> bool:
    try:
        return capture.is_stopped is True
    except AttributeError:
        pass
    except (OSError, RuntimeError, ValueError):
        return False

    try:
        is_alive = capture.is_alive
        if callable(is_alive):
            is_alive = is_alive()
    except (AttributeError, OSError, RuntimeError, ValueError):
        return False
    return is_alive is False


class LiveISLWebcamSession:
    """Own parent-side processing and one process-isolated camera session.

    The capture-processing thread is the sole sample producer. ``feature_vectors``
    retains only the configured recent history; ``feature_sample_count`` remains
    exact for the session lifetime.
    """

    def __init__(
        self,
        *,
        camera_index: int = DEFAULT_CAMERA_INDEX,
        feature_sampling_fps: float = DEFAULT_FEATURE_SAMPLING_FPS,
        preview: bool = True,
        feature_callback: Callable[[np.ndarray], None] | None = None,
        sample_callback: Callable[[np.ndarray, int, float], Any] | None = None,
        session_end_callback: Callable[[], Any] | None = None,
        camera_read_timing_callback: Callable[[CameraReadTiming], None] | None = None,
        frame_callback: Callable[[CapturedFrame], Any] | None = None,
        holistic_factory: Callable[..., Any] | None = None,
        feature_extractor_factory: Callable[..., LiveISLFeatureExtractor] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        cv2_module: Any = cv2,
        capture_startup_timeout: float = 5.0,
        capture_shutdown_grace_period: float = 1.0,
        capture_join_timeout: float = 1.0,
        feature_history_capacity: int = 25,
        capture_context: Any | None = None,
    ) -> None:
        if isinstance(camera_index, bool) or not isinstance(camera_index, int) or camera_index < 0:
            raise ValueError("camera_index must be a non-negative integer")
        if not np.isfinite(feature_sampling_fps) or feature_sampling_fps <= 0:
            raise ValueError("feature_sampling_fps must be finite and positive")
        if (
            isinstance(feature_history_capacity, bool)
            or not isinstance(feature_history_capacity, int)
            or feature_history_capacity < 1
        ):
            raise ValueError("feature_history_capacity must be a positive integer")
        for name, callback in (
            ("camera_read_timing_callback", camera_read_timing_callback),
            ("frame_callback", frame_callback),
        ):
            if callback is not None and not callable(callback):
                raise TypeError(f"{name} must be callable")

        self.camera_index = camera_index
        self.feature_sampling_fps = float(feature_sampling_fps)
        self.preview = bool(preview)
        self.feature_callback = feature_callback
        self.sample_callback = sample_callback
        self.session_end_callback = session_end_callback
        self.camera_read_timing_callback = camera_read_timing_callback
        self.frame_callback = frame_callback
        self.holistic_factory = (
            holistic_factory
            or (
                mp.solutions.holistic.Holistic
                if mp is not None
                else None
            )
        )
        self.feature_extractor_factory = (
            feature_extractor_factory or LiveISLFeatureExtractor
        )
        self.monotonic = monotonic
        self.cv2 = cv2_module
        self.capture_startup_timeout = capture_startup_timeout
        self.capture_shutdown_grace_period = capture_shutdown_grace_period
        self.capture_join_timeout = capture_join_timeout
        self.feature_history_capacity = feature_history_capacity
        self.capture_context = capture_context
        self.feature_vectors: list[np.ndarray] = []
        self._feature_sample_count = 0
        self.cleanup_failures: list[str] = []
        self.latest_feature_vector: np.ndarray | None = None
        self.feature_extractor: LiveISLFeatureExtractor | None = None
        self._holistic: Any | None = None
        self._stop_requested = threading.Event()
        self._processing_lock = threading.RLock()
        self._generation = 0
        self._generation_started_at = float("-inf")
        self._capture: ProcessCameraCapture | None = None
        self._camera_read_timing_errors: tuple[str, ...] = ()
        self._camera_read_timing_summary_received = False

    def request_stop(self) -> None:
        """Stop the child camera process, forcing termination after its grace period."""
        self._stop_requested.set()
        capture = self._capture
        if capture is not None:
            capture.request_stop()
            self._snapshot_camera_read_timing_status(capture)
            if (
                _capture_shutdown_confirmed(capture)
                and self._capture is capture
            ):
                self._capture = None

    @property
    def capture_stopped(self) -> bool:
        """Return whether capture shutdown is positively confirmed."""
        capture = self._capture
        return capture is None or _capture_shutdown_confirmed(capture)

    @property
    def feature_sample_count(self) -> int:
        """Return the lifetime number of extracted feature samples."""
        return self._feature_sample_count

    @property
    def camera_read_timing_errors(self) -> tuple[str, ...]:
        capture = self._capture
        if capture is not None:
            return capture.camera_read_timing_errors
        return self._camera_read_timing_errors

    @property
    def camera_read_timing_summary_received(self) -> bool:
        capture = self._capture
        if capture is not None:
            return capture.camera_read_timing_summary_received
        return self._camera_read_timing_summary_received

    def _snapshot_camera_read_timing_status(
        self,
        capture: ProcessCameraCapture,
    ) -> None:
        self._camera_read_timing_errors = tuple(
            getattr(capture, "camera_read_timing_errors", ())
        )
        self._camera_read_timing_summary_received = bool(
            getattr(capture, "camera_read_timing_summary_received", False)
        )

    def reset_generation(self) -> int:
        """Invalidate buffered/pre-reset frames before the next feature sequence."""
        with self._processing_lock:
            capture = self._capture
            if capture is None:
                raise RuntimeError("The live webcam session is not running")
            generation = capture.reset_generation()
            self._generation = generation
            self._generation_started_at = self.monotonic()
            return generation

    def start_capture(self) -> None:
        """Start the spawned capture process and complete its startup handshake."""
        if self._capture is not None:
            return
        if self._stop_requested.is_set():
            raise RuntimeError("The live webcam session has already been stopped")
        capture = ProcessCameraCapture(
            self.camera_index,
            startup_timeout=self.capture_startup_timeout,
            shutdown_grace_period=self.capture_shutdown_grace_period,
            join_timeout=self.capture_join_timeout,
            context=self.capture_context,
            camera_read_timing_callback=self.camera_read_timing_callback,
        )
        self._capture = capture
        try:
            capture.start()
        except BaseException:
            if _capture_shutdown_confirmed(capture):
                self._snapshot_camera_read_timing_status(capture)
                self._capture = None
            raise

    def run(self) -> int:
        """Run the webcam session until q/Esc, camera failure, or exception."""
        cleanup_failed = False
        pending_candidates: list[tuple[CapturedFrame, Any]] = []
        try:
            if not callable(self.holistic_factory):
                raise RuntimeError(
                    "MediaPipe Holistic is unavailable; install MediaPipe or "
                    "provide a callable holistic_factory"
                )
            self.start_capture()

            self.feature_extractor = self.feature_extractor_factory(
                mirrored_input=False
            )
            self._holistic = self.holistic_factory(**HOLISTIC_CONFIG)
            if self.preview:
                self.cv2.namedWindow(WINDOW_TITLE, self.cv2.WINDOW_NORMAL)

            sampling_interval = 1.0 / self.feature_sampling_fps
            last_sample_timestamp: float | None = None
            sample_index = 0
            last_camera_timestamp: float | None = None
            last_delivered_timestamp: float | None = None
            last_delivered_frame_id: int | None = None
            last_selected_frame_id = -1
            sampling_generation = self._generation
            target_anchor: float | None = None
            target_index = 0
            smoothed_camera_fps = 0.0
            smoothed_feature_fps = 0.0

            def emit_candidate(candidate: tuple[CapturedFrame, Any]) -> None:
                nonlocal last_sample_timestamp, sample_index, smoothed_feature_fps

                selected_frame, selected_results = candidate
                selected_timestamp = selected_frame.timestamp
                assert self.feature_extractor is not None
                extractor_lock = getattr(
                    self.feature_extractor,
                    "state_lock",
                    None,
                )
                guard = (
                    extractor_lock
                    if extractor_lock is not None
                    else nullcontext()
                )
                with guard:
                    feature_vector = self.feature_extractor.extract_frame(
                        selected_results,
                        selected_timestamp,
                        sample_index,
                        mirrored_input=False,
                    )
                    if (
                        not isinstance(feature_vector, np.ndarray)
                        or feature_vector.shape != (356,)
                        or feature_vector.dtype != np.float32
                    ):
                        raise RuntimeError(
                            "Live feature extractor returned an invalid feature vector"
                        )

                    self.latest_feature_vector = feature_vector
                    self.feature_vectors.append(feature_vector.copy())
                    if len(self.feature_vectors) > self.feature_history_capacity:
                        del self.feature_vectors[0]
                    self._feature_sample_count += 1
                    if self.sample_callback is not None:
                        self.sample_callback(
                            feature_vector.copy(),
                            sample_index,
                            selected_timestamp,
                        )

                    if last_sample_timestamp is not None:
                        feature_elapsed = selected_timestamp - last_sample_timestamp
                        if feature_elapsed > 0:
                            feature_fps = 1.0 / feature_elapsed
                            smoothed_feature_fps = (
                                feature_fps
                                if smoothed_feature_fps == 0
                                else 0.9 * smoothed_feature_fps + 0.1 * feature_fps
                            )

                    last_sample_timestamp = selected_timestamp
                    sample_index += 1
                if self.feature_callback is not None:
                    self.feature_callback(feature_vector)

            while not self._stop_requested.is_set():
                capture = self._capture
                assert capture is not None
                captured = capture.frames.get(timeout=_CAPTURE_FRAME_WAIT_SECONDS)
                if captured is None:
                    capture_error = capture.check_error()
                    if capture_error is not None:
                        print(
                            f"Webcam capture failed: {capture_error}",
                            file=sys.stderr,
                        )
                        return 1
                    if not capture.is_alive or self._stop_requested.is_set():
                        break
                    continue
                with self._processing_lock:
                    if captured.generation != self._generation:
                        continue
                    if captured.generation != sampling_generation:
                        pending_candidates.clear()
                        target_anchor = None
                        target_index = 0
                        sampling_generation = captured.generation
                    current_timestamp = captured.timestamp
                    if (
                        isinstance(current_timestamp, bool)
                        or not isinstance(current_timestamp, (int, float))
                        or not math.isfinite(current_timestamp)
                    ):
                        raise ValueError(
                            "Captured frame timestamp must be finite"
                        )
                    if current_timestamp < self._generation_started_at:
                        continue
                    if (
                        isinstance(captured.frame_id, bool)
                        or not isinstance(captured.frame_id, int)
                        or captured.frame_id < 0
                    ):
                        raise ValueError("Captured frame ID must be a non-negative integer")
                    if (
                        last_delivered_frame_id is not None
                        and captured.frame_id <= last_delivered_frame_id
                    ):
                        raise ValueError("Captured frame IDs must be strictly increasing")
                    if (
                        last_delivered_timestamp is not None
                        and current_timestamp <= last_delivered_timestamp
                    ):
                        raise ValueError(
                            "Captured frame timestamps must be strictly increasing"
                        )
                    last_delivered_frame_id = captured.frame_id
                    last_delivered_timestamp = current_timestamp
                    if self.frame_callback is not None:
                        self.frame_callback(captured)
                    frame_bgr = captured.frame

                    frame_rgb = self.cv2.cvtColor(frame_bgr, self.cv2.COLOR_BGR2RGB)
                    frame_rgb.flags.writeable = False
                    results = self._holistic.process(frame_rgb)
                    frame_rgb.flags.writeable = True

                    anatomical_hands = normalize_holistic_hands(
                        results.left_hand_landmarks,
                        results.right_hand_landmarks,
                        mirrored_input=False,
                    )

                    if last_camera_timestamp is not None:
                        camera_elapsed = current_timestamp - last_camera_timestamp
                        if camera_elapsed > 0:
                            camera_fps = 1.0 / camera_elapsed
                            smoothed_camera_fps = (
                                camera_fps
                                if smoothed_camera_fps == 0
                                else 0.9 * smoothed_camera_fps + 0.1 * camera_fps
                            )
                    last_camera_timestamp = current_timestamp

                    if target_anchor is None:
                        target_anchor = current_timestamp
                    # The prior resolution leaves at most one candidate buffered.
                    pending_candidates.append((captured, results))

                    while pending_candidates and not self._stop_requested.is_set():
                        target_timestamp = (
                            target_anchor + target_index * sampling_interval
                        )
                        before = [
                            candidate
                            for candidate in pending_candidates
                            if candidate[0].frame_id > last_selected_frame_id
                            and candidate[0].timestamp < target_timestamp
                        ]
                        after = [
                            candidate
                            for candidate in pending_candidates
                            if candidate[0].frame_id > last_selected_frame_id
                            and candidate[0].timestamp >= target_timestamp
                        ]
                        if not after:
                            pending_candidates = before[-1:]
                            break

                        choices = ([before[-1]] if before else []) + [after[0]]
                        selected_candidate = min(
                            choices,
                            key=lambda candidate: (
                                abs(candidate[0].timestamp - target_timestamp),
                                candidate[0].frame_id,
                            ),
                        )
                        last_selected_frame_id = selected_candidate[0].frame_id
                        pending_candidates = [
                            candidate
                            for candidate in pending_candidates
                            if candidate[0].frame_id > last_selected_frame_id
                        ]
                        target_index += 1
                        emit_candidate(selected_candidate)
                        if self._generation != sampling_generation:
                            pending_candidates.clear()
                            target_anchor = None
                            target_index = 0
                            sampling_generation = self._generation
                            break

                    if self.preview:
                        self._draw_hand_landmarks(frame_bgr, anatomical_hands)
                        mirrored_bgr = self.cv2.flip(frame_bgr, 1)
                        self._draw_status(
                            mirrored_bgr,
                            results,
                            anatomical_hands,
                            smoothed_camera_fps,
                            smoothed_feature_fps,
                        )
                        self.cv2.imshow(WINDOW_TITLE, mirrored_bgr)
                        key = self.cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), ord("Q"), 27):
                            break
        except Exception as exc:
            print(
                f"Live ISL webcam stopped: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return 1
        finally:
            pending_candidates.clear()
            capture = self._capture
            if capture is not None:
                try:
                    capture.request_stop()
                except Exception as exc:
                    cleanup_failed = True
                    message = (
                        f"Capture process cleanup failed: {type(exc).__name__}: {exc}"
                    )
                    self.cleanup_failures.append(message)
                    print(message, file=sys.stderr)
                self._snapshot_camera_read_timing_status(capture)
                diagnostic = getattr(capture, "shutdown_diagnostic", None)
                if getattr(diagnostic, "termination_outcome", None) == "forced":
                    cleanup_failed = True
                    message = "Capture process required forced termination"
                    if message not in self.cleanup_failures:
                        self.cleanup_failures.append(message)
                    print(message, file=sys.stderr)
                camera_release_error = getattr(
                    diagnostic,
                    "camera_release_error",
                    None,
                )
                if camera_release_error is not None:
                    cleanup_failed = True
                    message = f"Camera release failed: {camera_release_error}"
                    if message not in self.cleanup_failures:
                        self.cleanup_failures.append(message)
                    print(message, file=sys.stderr)
                elif getattr(
                    diagnostic,
                    "camera_release_status",
                    "unknown",
                ) not in ("confirmed", "not_applicable"):
                    cleanup_failed = True
                    message = (
                        "Camera release was not confirmed by the capture child "
                        f"(status={getattr(diagnostic, 'camera_release_status', 'unknown')})"
                    )
                    if message not in self.cleanup_failures:
                        self.cleanup_failures.append(message)
                    print(message, file=sys.stderr)
                if _capture_shutdown_confirmed(capture):
                    self._capture = None
            if self._holistic is not None:
                close = getattr(self._holistic, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception as exc:
                        cleanup_failed = True
                        message = f"Holistic close failed: {type(exc).__name__}: {exc}"
                        self.cleanup_failures.append(message)
                        print(message, file=sys.stderr)
                self._holistic = None
            if self.preview:
                try:
                    self.cv2.destroyAllWindows()
                except Exception as exc:
                    cleanup_failed = True
                    message = (
                        f"OpenCV window cleanup failed: {type(exc).__name__}: {exc}"
                    )
                    self.cleanup_failures.append(message)
                    print(message, file=sys.stderr)
            if self.session_end_callback is not None:
                try:
                    self.session_end_callback()
                except Exception as exc:
                    cleanup_failed = True
                    message = f"Session reset failed: {type(exc).__name__}: {exc}"
                    self.cleanup_failures.append(message)
                    print(message, file=sys.stderr)

        return 1 if cleanup_failed else 0

    def _draw_hand_landmarks(self, frame_bgr: np.ndarray, anatomical_hands: Any) -> None:
        """Draw color-coded anatomical hand skeletons on the preview source frame."""
        if mp is None:
            raise RuntimeError("MediaPipe drawing utilities are unavailable")

        drawing = mp.solutions.drawing_utils
        hands_api = mp.solutions.hands
        for landmarks, color in (
            (anatomical_hands.anatomical_left_hand, ANATOMICAL_LEFT_COLOR),
            (anatomical_hands.anatomical_right_hand, ANATOMICAL_RIGHT_COLOR),
        ):
            if landmarks is None:
                continue
            drawing.draw_landmarks(
                frame_bgr,
                landmarks,
                hands_api.HAND_CONNECTIONS,
                landmark_drawing_spec=drawing.DrawingSpec(
                    color=color,
                    thickness=2,
                    circle_radius=2,
                ),
                connection_drawing_spec=drawing.DrawingSpec(
                    color=color,
                    thickness=2,
                ),
            )

    @staticmethod
    def _raw_handedness_summary(results: Any) -> str:
        entries: list[str] = []
        for group in getattr(results, "multi_handedness", None) or []:
            for classification in getattr(group, "classification", None) or []:
                label = getattr(classification, "label", None)
                score_value = getattr(classification, "score", None)
                try:
                    score = float(score_value)
                except (TypeError, ValueError):
                    score = float("nan")
                if label is not None and math.isfinite(score):
                    entries.append(f"{label} {score:.2f}")
                elif label is not None:
                    entries.append(str(label))
                elif math.isfinite(score):
                    entries.append(f"{score:.2f}")
        return (
            "Raw MP labels/scores: " + " | ".join(entries)
            if entries
            else "Raw MP labels/scores: unavailable"
        )

    def _draw_status(
        self,
        frame_bgr: np.ndarray,
        results: Any,
        anatomical_hands: Any,
        camera_fps: float,
        feature_fps: float,
    ) -> None:
        """Draw hand status, capture rates, and the current frame dimensions."""
        pose_detected = getattr(results, "pose_landmarks", None) is not None
        left_detected = anatomical_hands.anatomical_left_hand is not None
        right_detected = anatomical_hands.anatomical_right_hand is not None
        frame_height, frame_width = frame_bgr.shape[:2]
        lines = (
            ("Feature extraction: RUNNING", (245, 245, 245)),
            (f"Camera FPS: {camera_fps:.1f}", (245, 245, 245)),
            (f"Sampling FPS: {feature_fps:.1f}", (245, 245, 245)),
            (f"Frame: {frame_width}x{frame_height}", (245, 245, 245)),
            (
                f"Pose: {'DETECTED' if pose_detected else 'NOT DETECTED'}",
                (245, 245, 245),
            ),
            (
                f"Anatomical LEFT: {'DETECTED' if left_detected else 'NOT DETECTED'}",
                ANATOMICAL_LEFT_COLOR,
            ),
            (
                f"Anatomical RIGHT: {'DETECTED' if right_detected else 'NOT DETECTED'}",
                ANATOMICAL_RIGHT_COLOR,
            ),
            (self._raw_handedness_summary(results), (245, 245, 245)),
            ("Mirrored preview | Q/Esc to quit", (245, 245, 245)),
        )
        panel_width = min(frame_width, 620)
        panel_height = min(frame_height, 12 + len(lines) * 19)
        self.cv2.rectangle(frame_bgr, (0, 0), (panel_width, panel_height), (20, 20, 20), -1)
        for row, (text, color) in enumerate(lines):
            self.cv2.putText(
                frame_bgr,
                text,
                (16, 24 + row * 19),
                self.cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                self.cv2.LINE_AA,
            )


def run_live_isl_webcam(
    *,
    camera_index: int = DEFAULT_CAMERA_INDEX,
    feature_sampling_fps: float = DEFAULT_FEATURE_SAMPLING_FPS,
    preview: bool = True,
    feature_callback: Callable[[np.ndarray], None] | None = None,
    sample_callback: Callable[[np.ndarray, int, float], Any] | None = None,
    session_end_callback: Callable[[], Any] | None = None,
    feature_history_capacity: int = 25,
) -> int:
    """Run one live ISL webcam session."""
    return LiveISLWebcamSession(
        camera_index=camera_index,
        feature_sampling_fps=feature_sampling_fps,
        preview=preview,
        feature_callback=feature_callback,
        sample_callback=sample_callback,
        session_end_callback=session_end_callback,
        feature_history_capacity=feature_history_capacity,
    ).run()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(run_live_isl_webcam())

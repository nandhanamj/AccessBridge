"""Live OpenCV/MediaPipe webcam capture for the isolated ISL feature extractor."""

from __future__ import annotations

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


class LiveISLWebcamSession:
    """Own the camera, Holistic instance, sampler, and live feature extractor."""

    def __init__(
        self,
        *,
        camera_index: int = DEFAULT_CAMERA_INDEX,
        feature_sampling_fps: float = DEFAULT_FEATURE_SAMPLING_FPS,
        preview: bool = True,
        feature_callback: Callable[[np.ndarray], None] | None = None,
        sample_callback: Callable[[np.ndarray, int, float], Any] | None = None,
        session_end_callback: Callable[[], Any] | None = None,
        camera_factory: Callable[[int], Any] | None = None,
        holistic_factory: Callable[..., Any] | None = None,
        feature_extractor_factory: Callable[..., LiveISLFeatureExtractor] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        cv2_module: Any = cv2,
    ) -> None:
        if isinstance(camera_index, bool) or not isinstance(camera_index, int) or camera_index < 0:
            raise ValueError("camera_index must be a non-negative integer")
        if not np.isfinite(feature_sampling_fps) or feature_sampling_fps <= 0:
            raise ValueError("feature_sampling_fps must be finite and positive")

        self.camera_index = camera_index
        self.feature_sampling_fps = float(feature_sampling_fps)
        self.preview = bool(preview)
        self.feature_callback = feature_callback
        self.sample_callback = sample_callback
        self.session_end_callback = session_end_callback
        self.camera_factory = camera_factory or cv2_module.VideoCapture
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
        self.feature_vectors: list[np.ndarray] = []
        self.latest_feature_vector: np.ndarray | None = None
        self.feature_extractor: LiveISLFeatureExtractor | None = None
        self._camera: Any | None = None
        self._holistic: Any | None = None
        self._stop_requested = threading.Event()

    def request_stop(self) -> None:
        """Ask the capture loop to stop after its current camera read."""
        self._stop_requested.set()

    def run(self) -> int:
        """Run the webcam session until q/Esc, camera failure, or exception."""
        camera: Any | None = None
        cleanup_failed = False
        try:
            camera = self.camera_factory(self.camera_index)
            self._camera = camera
            if not camera.isOpened():
                print(
                    f"Could not open webcam {self.camera_index}.",
                    file=sys.stderr,
                )
                return 1

            self.feature_extractor = self.feature_extractor_factory(
                mirrored_input=True
            )
            self._holistic = self.holistic_factory(**HOLISTIC_CONFIG)
            if self.preview:
                self.cv2.namedWindow(WINDOW_TITLE, self.cv2.WINDOW_NORMAL)

            sampling_interval = 1.0 / self.feature_sampling_fps
            last_sample_timestamp: float | None = None
            sample_index = 0
            last_camera_timestamp = self.monotonic()
            smoothed_camera_fps = 0.0
            smoothed_feature_fps = 0.0

            while not self._stop_requested.is_set():
                success, frame_bgr = camera.read()
                if self._stop_requested.is_set():
                    break
                if not success or frame_bgr is None:
                    print("Webcam frame could not be read; stopping preview.", file=sys.stderr)
                    return 1

                mirrored_bgr = self.cv2.flip(frame_bgr, 1)
                frame_rgb = self.cv2.cvtColor(mirrored_bgr, self.cv2.COLOR_BGR2RGB)
                frame_rgb.flags.writeable = False
                results = self._holistic.process(frame_rgb)
                frame_rgb.flags.writeable = True

                anatomical_hands = normalize_holistic_hands(
                    results.left_hand_landmarks,
                    results.right_hand_landmarks,
                    mirrored_input=True,
                )

                current_timestamp = self.monotonic()
                camera_elapsed = current_timestamp - last_camera_timestamp
                last_camera_timestamp = current_timestamp
                if camera_elapsed > 0:
                    camera_fps = 1.0 / camera_elapsed
                    smoothed_camera_fps = (
                        camera_fps
                        if smoothed_camera_fps == 0
                        else 0.9 * smoothed_camera_fps + 0.1 * camera_fps
                    )

                should_sample = (
                    last_sample_timestamp is None
                    or current_timestamp - last_sample_timestamp >= sampling_interval
                )
                if should_sample:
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
                            results,
                            current_timestamp,
                            sample_index,
                            mirrored_input=True,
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
                        if self.sample_callback is not None:
                            self.sample_callback(
                                feature_vector.copy(),
                                sample_index,
                                current_timestamp,
                            )

                        if last_sample_timestamp is not None:
                            feature_elapsed = current_timestamp - last_sample_timestamp
                            if feature_elapsed > 0:
                                feature_fps = 1.0 / feature_elapsed
                                smoothed_feature_fps = (
                                    feature_fps
                                    if smoothed_feature_fps == 0
                                    else 0.9 * smoothed_feature_fps + 0.1 * feature_fps
                                )

                        last_sample_timestamp = current_timestamp
                        sample_index += 1
                    if self.feature_callback is not None:
                        self.feature_callback(feature_vector)

                if self.preview:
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
            if self._holistic is not None:
                close = getattr(self._holistic, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception as exc:
                        cleanup_failed = True
                        print(
                            f"Holistic close failed: {type(exc).__name__}: {exc}",
                            file=sys.stderr,
                        )
                self._holistic = None
            if camera is not None:
                try:
                    camera.release()
                except Exception as exc:
                    cleanup_failed = True
                    print(
                        f"Camera release failed: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
            self._camera = None
            if self.preview:
                try:
                    self.cv2.destroyAllWindows()
                except Exception as exc:
                    cleanup_failed = True
                    print(
                        f"OpenCV window cleanup failed: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
            if self.session_end_callback is not None:
                try:
                    self.session_end_callback()
                except Exception as exc:
                    cleanup_failed = True
                    print(
                        f"Session reset failed: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )

        return 1 if cleanup_failed else 0

    def _draw_status(
        self,
        frame_bgr: np.ndarray,
        results: Any,
        anatomical_hands: Any,
        camera_fps: float,
        feature_fps: float,
    ) -> None:
        """Draw a small status panel without custom skeletal overlays."""
        self.cv2.rectangle(frame_bgr, (0, 0), (430, 150), (20, 20, 20), -1)
        pose_detected = getattr(results, "pose_landmarks", None) is not None
        left_detected = anatomical_hands.anatomical_left_hand is not None
        right_detected = anatomical_hands.anatomical_right_hand is not None
        lines = (
            f"Feature extraction: RUNNING",
            f"Camera FPS: {camera_fps:.1f}",
            f"Feature FPS: {feature_fps:.1f}",
            f"Pose: {'DETECTED' if pose_detected else 'NOT DETECTED'}",
            f"Left hand: {'DETECTED' if left_detected else 'NOT DETECTED'}",
            f"Right hand: {'DETECTED' if right_detected else 'NOT DETECTED'}",
            "Mirrored preview | Q/Esc to quit",
        )
        for row, text in enumerate(lines):
            self.cv2.putText(
                frame_bgr,
                text,
                (16, 24 + row * 19),
                self.cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (245, 245, 245),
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
) -> int:
    """Run one live ISL webcam session."""
    return LiveISLWebcamSession(
        camera_index=camera_index,
        feature_sampling_fps=feature_sampling_fps,
        preview=preview,
        feature_callback=feature_callback,
        sample_callback=sample_callback,
        session_end_callback=session_end_callback,
    ).run()


if __name__ == "__main__":
    raise SystemExit(run_live_isl_webcam())

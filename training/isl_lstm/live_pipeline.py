"""Application-level lifecycle for the experimental live ISL pipeline."""

from __future__ import annotations

import logging
import math
import threading
from pathlib import Path
from typing import Callable

from preprocessing.features.live_isl_feature_extractor import (
    LiveISLFeatureExtractor,
)
from preprocessing.video.live_isl_webcam import LiveISLWebcamSession

from .live_async_inference import LiveAsyncInferenceWorker
from .live_coordinator import (
    MAX_SEQUENCE_LENGTH,
    CoordinatedPrediction,
    LiveISLInferenceCoordinator,
)
from .live_inference import LiveISLMotionInference


_LOGGER = logging.getLogger(__name__)


class LiveISLPipeline:
    """Assemble and own one experimental webcam-to-inference session.

    Checkpoint loading is deferred until ``start``. The capture thread only
    extracts and submits features; model inference remains on the worker thread.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        acknowledge_experimental_checkpoint: bool = False,
        camera_index: int = 0,
        inference_interval_seconds: float = 1.0,
        warmup_frames: int = 20,
        window_size: int = MAX_SEQUENCE_LENGTH,
        queue_capacity: int = 2,
        prediction_callback: Callable[[CoordinatedPrediction], None],
    ) -> None:
        if not isinstance(checkpoint_path, (str, Path)) or not str(checkpoint_path).strip():
            raise ValueError("An explicit checkpoint_path is required")
        if not isinstance(acknowledge_experimental_checkpoint, bool):
            raise TypeError("acknowledge_experimental_checkpoint must be a bool")
        if isinstance(camera_index, bool) or not isinstance(camera_index, int) or camera_index < 0:
            raise ValueError("camera_index must be a non-negative integer")
        if (
            isinstance(inference_interval_seconds, bool)
            or not math.isfinite(inference_interval_seconds)
            or inference_interval_seconds <= 0
        ):
            raise ValueError("inference_interval_seconds must be finite and positive")
        if isinstance(window_size, bool) or not isinstance(window_size, int):
            raise TypeError("window_size must be an integer")
        if not 1 <= window_size <= MAX_SEQUENCE_LENGTH:
            raise ValueError("window_size must be between 1 and 39")
        if isinstance(warmup_frames, bool) or not isinstance(warmup_frames, int):
            raise TypeError("warmup_frames must be an integer")
        if not 1 <= warmup_frames <= window_size:
            raise ValueError("warmup_frames must be between 1 and window_size")
        if isinstance(queue_capacity, bool) or not isinstance(queue_capacity, int) or queue_capacity < 1:
            raise ValueError("queue_capacity must be a positive integer")
        if not callable(prediction_callback):
            raise TypeError("prediction_callback must be callable")

        self.checkpoint_path = Path(checkpoint_path)
        self.acknowledge_experimental_checkpoint = acknowledge_experimental_checkpoint
        self.camera_index = camera_index
        self.inference_interval_seconds = float(inference_interval_seconds)
        self.warmup_frames = warmup_frames
        self.window_size = window_size
        self.queue_capacity = queue_capacity
        self.prediction_callback = prediction_callback

        self._lifecycle = threading.Condition(threading.RLock())
        self._state = "new"
        self._callback_thread_id: int | None = None
        self._stop_error: BaseException | None = None
        self._capture_error: Exception | None = None
        self._webcam_exit_code: int | None = None
        self._inference: LiveISLMotionInference | None = None
        self._feature_extractor: LiveISLFeatureExtractor | None = None
        self._coordinator: LiveISLInferenceCoordinator | None = None
        self._worker: LiveAsyncInferenceWorker | None = None
        self._webcam: LiveISLWebcamSession | None = None
        self._capture_thread: threading.Thread | None = None

    @property
    def feature_extractor(self) -> LiveISLFeatureExtractor | None:
        return self._feature_extractor

    @property
    def coordinator(self) -> LiveISLInferenceCoordinator | None:
        return self._coordinator

    @property
    def worker(self) -> LiveAsyncInferenceWorker | None:
        return self._worker

    @property
    def webcam_session(self) -> LiveISLWebcamSession | None:
        return self._webcam

    @property
    def webcam_exit_code(self) -> int | None:
        with self._lifecycle:
            return self._webcam_exit_code

    def start(self) -> None:
        """Load the selected checkpoint, start inference, then start capture."""
        with self._lifecycle:
            if self._state != "new":
                raise RuntimeError("The live ISL pipeline can only be started once")
            self._state = "starting"
            start_error: BaseException | None = None
            try:
                self._inference = LiveISLMotionInference(
                    self.checkpoint_path,
                    acknowledge_experimental_checkpoint=(
                        self.acknowledge_experimental_checkpoint
                    ),
                )
                self._feature_extractor = LiveISLFeatureExtractor(
                    mirrored_input=True
                )
                self._coordinator = LiveISLInferenceCoordinator(
                    self._inference,
                    feature_extractor=self._feature_extractor,
                    warmup_frames=self.warmup_frames,
                    window_size=self.window_size,
                    inference_interval_seconds=self.inference_interval_seconds,
                )
                self._worker = LiveAsyncInferenceWorker(
                    self._coordinator,
                    prediction_callback=self._deliver_prediction,
                    queue_capacity=self.queue_capacity,
                )
                self._webcam = LiveISLWebcamSession(
                    camera_index=self.camera_index,
                    sample_callback=self._worker.submit_sample,
                    session_end_callback=self._worker.reset,
                    feature_extractor_factory=lambda **_kwargs: self._feature_extractor,
                )
                self._worker.start()
                self._capture_thread = threading.Thread(
                    target=self._run_webcam,
                    name="live-isl-webcam",
                    daemon=False,
                )
                self._capture_thread.start()
                self._state = "running"
            except BaseException as exc:
                self._state = "stopping"
                start_error = exc

        if start_error is not None:
            self._cleanup_failed_start()
            raise start_error

    def _cleanup_failed_start(self) -> None:
        webcam = self._webcam
        capture_thread = self._capture_thread
        worker = self._worker
        if capture_thread is not None and capture_thread.is_alive():
            if webcam is not None:
                try:
                    webcam.request_stop()
                except Exception:
                    _LOGGER.exception("Failed to request webcam shutdown after startup failure")
            capture_thread.join()
        if worker is not None:
            try:
                worker.stop()
            except Exception:
                _LOGGER.exception("Failed to stop inference worker after startup failure")
        with self._lifecycle:
            self._state = "stopped"
            self._lifecycle.notify_all()

    def _run_webcam(self) -> None:
        try:
            assert self._webcam is not None
            result = self._webcam.run()
        except Exception as exc:
            with self._lifecycle:
                self._capture_error = exc
            _LOGGER.exception("Live ISL webcam session failed")
        else:
            with self._lifecycle:
                self._webcam_exit_code = result

    def _deliver_prediction(self, prediction: CoordinatedPrediction) -> None:
        thread_id = threading.get_ident()
        with self._lifecycle:
            if self._state in ("stopping", "stopped"):
                return
            self._callback_thread_id = thread_id
        try:
            self.prediction_callback(prediction)
        finally:
            with self._lifecycle:
                self._callback_thread_id = None
                self._lifecycle.notify_all()

    def reset(self) -> None:
        """Reset the shared extractor/coordinator and invalidate queued results."""
        with self._lifecycle:
            if self._state != "running" or self._worker is None:
                raise RuntimeError("The live ISL pipeline is not running")
            worker = self._worker
        worker.reset()

    def stop(self) -> None:
        """Stop capture and wait for it to finish before stopping inference."""
        current_thread_id = threading.get_ident()
        with self._lifecycle:
            if self._callback_thread_id == current_thread_id:
                raise RuntimeError(
                    "stop() cannot run inside the prediction callback; request it from the application thread"
                )
            if self._state == "new":
                self._state = "stopped"
                self._lifecycle.notify_all()
                return
            if self._state == "stopped":
                return
            if self._state == "stopping":
                while self._state == "stopping":
                    self._lifecycle.wait()
                if self._stop_error is not None:
                    raise self._stop_error
                return
            self._state = "stopping"
            webcam = self._webcam
            capture_thread = self._capture_thread
            worker = self._worker

        stop_error: BaseException | None = None
        if webcam is not None:
            try:
                webcam.request_stop()
            except BaseException as exc:
                stop_error = exc
        if capture_thread is not None:
            try:
                if capture_thread is threading.current_thread():
                    raise RuntimeError("The webcam capture thread cannot stop itself")
                capture_thread.join()
            except BaseException as exc:
                if stop_error is None:
                    stop_error = exc
        if worker is not None:
            try:
                worker.stop()
            except BaseException as exc:
                if stop_error is None:
                    stop_error = exc

        with self._lifecycle:
            self._stop_error = stop_error
            self._state = "stopped"
            self._lifecycle.notify_all()
        if stop_error is not None:
            raise stop_error
        if self._capture_error is not None:
            raise RuntimeError("The live ISL webcam session failed") from self._capture_error


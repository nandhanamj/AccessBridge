"""Application-level lifecycle for the experimental live ISL pipeline."""

from __future__ import annotations

import logging
import math
import sys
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

    Checkpoint loading is deferred until ``start``. A spawned child owns camera
    reads, the parent capture thread processes the latest frame, and model
    inference remains on the worker thread.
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
        deferred_sample_capacity: int = 25,
        feature_history_capacity: int = 25,
        capture_startup_timeout: float = 5.0,
        capture_shutdown_grace_period: float = 1.0,
        capture_join_timeout: float = 1.0,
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
        if (
            isinstance(deferred_sample_capacity, bool)
            or not isinstance(deferred_sample_capacity, int)
            or deferred_sample_capacity < 1
        ):
            raise ValueError("deferred_sample_capacity must be a positive integer")
        if (
            isinstance(feature_history_capacity, bool)
            or not isinstance(feature_history_capacity, int)
            or feature_history_capacity < 1
        ):
            raise ValueError("feature_history_capacity must be a positive integer")
        for name, value in (
            ("capture_startup_timeout", capture_startup_timeout),
            ("capture_shutdown_grace_period", capture_shutdown_grace_period),
            ("capture_join_timeout", capture_join_timeout),
        ):
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not callable(prediction_callback):
            raise TypeError("prediction_callback must be callable")

        self.checkpoint_path = Path(checkpoint_path)
        self.acknowledge_experimental_checkpoint = acknowledge_experimental_checkpoint
        self.camera_index = camera_index
        self.inference_interval_seconds = float(inference_interval_seconds)
        self.warmup_frames = warmup_frames
        self.window_size = window_size
        self.queue_capacity = queue_capacity
        self.deferred_sample_capacity = deferred_sample_capacity
        self.feature_history_capacity = feature_history_capacity
        self.capture_startup_timeout = float(capture_startup_timeout)
        self.capture_shutdown_grace_period = float(capture_shutdown_grace_period)
        self.capture_join_timeout = float(capture_join_timeout)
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
        self._webcam_shutdown_confirmed = True
        self._capture_thread_joined = True
        self._worker_shutdown_confirmed = True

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
                    deferred_sample_capacity=self.deferred_sample_capacity,
                )
                self._worker_shutdown_confirmed = False
                self._webcam = LiveISLWebcamSession(
                    camera_index=self.camera_index,
                    capture_startup_timeout=self.capture_startup_timeout,
                    capture_shutdown_grace_period=self.capture_shutdown_grace_period,
                    capture_join_timeout=self.capture_join_timeout,
                    feature_history_capacity=self.feature_history_capacity,
                    sample_callback=self._worker.submit_sample,
                    session_end_callback=self._worker.reset,
                    feature_extractor_factory=lambda **_kwargs: self._feature_extractor,
                )
                self._webcam_shutdown_confirmed = False
                self._worker.start()
                self._webcam.start_capture()
                self._capture_thread = threading.Thread(
                    target=self._run_webcam,
                    name="live-isl-webcam",
                    daemon=False,
                )
                self._capture_thread_joined = False
                self._capture_thread.start()
                self._state = "running"
            except BaseException as exc:
                self._state = "stopping"
                start_error = exc

        if start_error is not None:
            self._cleanup_failed_start()
            raise start_error

    def _cleanup_failed_start(self) -> BaseException | None:
        cleanup_error = self._attempt_cleanup()
        with self._lifecycle:
            self._stop_error = cleanup_error
            self._state = "cleanup_pending" if cleanup_error is not None else "stopped"
            self._lifecycle.notify_all()
        return cleanup_error

    def _attempt_cleanup(self) -> BaseException | None:
        webcam = self._webcam
        capture_thread = self._capture_thread
        worker = self._worker

        first_error: BaseException | None = None

        def record_cleanup_error(resource: str, error: BaseException) -> None:
            nonlocal first_error
            if first_error is None:
                first_error = error
            self._log_cleanup_failure(resource, error)

        if webcam is None:
            self._webcam_shutdown_confirmed = True
        elif not self._webcam_shutdown_confirmed:
            try:
                webcam.request_stop()
                if webcam.capture_stopped is not True:
                    raise RuntimeError("Webcam capture shutdown is not confirmed")
                self._webcam_shutdown_confirmed = True
            except BaseException as exc:
                record_cleanup_error("webcam shutdown", exc)

        if capture_thread is None:
            self._capture_thread_joined = True
        elif not self._capture_thread_joined:
            try:
                if capture_thread is threading.current_thread():
                    raise RuntimeError("The webcam capture thread cannot join itself")
                if capture_thread.is_alive():
                    capture_thread.join()
                if capture_thread.is_alive():
                    raise RuntimeError("The webcam capture thread is still alive")
                self._capture_thread_joined = True
            except BaseException as exc:
                record_cleanup_error("capture thread join", exc)

        if worker is None:
            self._worker_shutdown_confirmed = True
        elif not self._worker_shutdown_confirmed:
            try:
                worker.stop()
                if worker.is_alive is not False:
                    raise RuntimeError("Inference worker shutdown is not confirmed")
                self._worker_shutdown_confirmed = True
            except BaseException as exc:
                record_cleanup_error("inference worker shutdown", exc)

        return first_error

    @staticmethod
    def _log_cleanup_failure(resource: str, error: BaseException) -> None:
        try:
            error_message = str(error)
        except BaseException:
            error_message = "<exception message unavailable>"
        message = (
            f"Failed during {resource}: {type(error).__name__}: {error_message}"
        )
        try:
            _LOGGER.error("%s", message)
        except BaseException:
            try:
                print(message, file=sys.stderr)
            except BaseException:
                pass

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

    def _raise_webcam_failure(self) -> None:
        with self._lifecycle:
            capture_error = self._capture_error
            exit_code = self._webcam_exit_code
        if capture_error is not None:
            raise RuntimeError("The live ISL webcam session failed") from capture_error
        if exit_code not in (None, 0):
            raise RuntimeError(
                f"The live ISL webcam session exited with status {exit_code}"
            )

    def _deliver_prediction(self, prediction: CoordinatedPrediction) -> None:
        """Invoke the application callback inside the worker's delivery gate."""
        thread_id = threading.get_ident()
        with self._lifecycle:
            if self._state != "running":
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
            coordinator = self._coordinator
        if coordinator is None:
            raise RuntimeError("The live ISL pipeline is not running")
        delivery_gate = coordinator.delivery_gate
        delivery_gate.acquire()
        try:
            with self._lifecycle:
                if self._state != "running" or self._worker is None:
                    raise RuntimeError("The live ISL pipeline is not running")
                worker = self._worker
                webcam = self._webcam
            capture_error: BaseException | None = None
            if webcam is not None:
                try:
                    webcam.reset_generation()
                except BaseException as exc:
                    capture_error = exc
            try:
                worker.reset()
            except BaseException:
                if capture_error is None:
                    raise
            if capture_error is not None:
                raise capture_error
        finally:
            delivery_gate.release()

    def stop(self) -> None:
        """Stop capture, then inference; parent processing/callbacks can block.

        Camera reads are isolated and forcibly bounded, but a blocked MediaPipe,
        feature callback, inference call, or prediction callback can still delay
        the corresponding parent worker's join indefinitely.
        """
        current_thread_id = threading.get_ident()
        with self._lifecycle:
            coordinator = self._coordinator
        delivery_gate = None if coordinator is None else coordinator.delivery_gate
        if delivery_gate is not None:
            delivery_gate.acquire()
        wait_for_other_stop = False
        action = "cleanup"
        try:
            with self._lifecycle:
                if self._callback_thread_id == current_thread_id:
                    raise RuntimeError(
                        "stop() cannot run inside the prediction callback; request it from the application thread"
                    )
                if self._state == "new":
                    self._state = "stopped"
                    self._lifecycle.notify_all()
                    action = "done"
                elif self._state == "stopped":
                    action = "check_failure"
                elif self._state == "stopping":
                    wait_for_other_stop = True
                    action = "wait"
                else:
                    self._state = "stopping"
                    self._stop_error = None
        finally:
            if delivery_gate is not None:
                delivery_gate.release()

        if action == "done":
            return
        if action == "check_failure":
            self._raise_webcam_failure()
            return
        if wait_for_other_stop:
            with self._lifecycle:
                while self._state == "stopping":
                    self._lifecycle.wait()
                if self._state == "cleanup_pending":
                    if self._stop_error is not None:
                        raise self._stop_error
                    raise RuntimeError("Pipeline cleanup is still pending")
                if self._stop_error is not None:
                    raise self._stop_error
            self._raise_webcam_failure()
            return

        stop_error = self._attempt_cleanup()

        with self._lifecycle:
            self._stop_error = stop_error
            self._state = "cleanup_pending" if stop_error is not None else "stopped"
            self._lifecycle.notify_all()
        if stop_error is not None:
            raise stop_error
        self._raise_webcam_failure()


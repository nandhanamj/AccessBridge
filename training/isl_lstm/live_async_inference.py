"""Single-worker asynchronous inference for live ISL feature windows."""

from __future__ import annotations

import logging
import queue
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .live_coordinator import (
    CoordinatedPrediction,
    InferenceWindow,
    LiveISLInferenceCoordinator,
)
from .live_inference import LivePrediction


_LOGGER = logging.getLogger(__name__)
_STOP = object()


@dataclass(frozen=True)
class _QueuedWindow:
    window: InferenceWindow
    generation: int


class LiveAsyncInferenceWorker:
    """Run coordinator-scheduled inference windows on one bounded worker queue.

    Queue capacity counts waiting windows; at most one additional window can be
    in flight. If the queue is full, the newest inference window is dropped.
    Feature samples are still passed through the coordinator in order, so this
    policy does not create motion gaps. A sample-index gap resets both the
    coordinator and its feature extractor and invalidates queued work.

    Start the worker before capture, pass ``submit_sample`` as the webcam's
    metadata callback, pass ``reset`` as its session-end callback, then call
    ``stop`` after capture ends. Use this worker's ``reset`` rather than
    resetting its coordinator directly.
    """

    def __init__(
        self,
        coordinator: LiveISLInferenceCoordinator,
        *,
        prediction_callback: Callable[[CoordinatedPrediction], None],
        queue_capacity: int = 2,
        error_callback: Callable[[Exception], None] | None = None,
    ) -> None:
        if (
            isinstance(queue_capacity, bool)
            or not isinstance(queue_capacity, int)
            or queue_capacity < 1
        ):
            raise ValueError("queue_capacity must be a positive integer")
        if not callable(prediction_callback):
            raise TypeError("prediction_callback must be callable")
        if error_callback is not None and not callable(error_callback):
            raise TypeError("error_callback must be callable")
        extractor_lock = getattr(coordinator.feature_extractor, "state_lock", None)
        if extractor_lock is None or not callable(getattr(extractor_lock, "__enter__", None)):
            raise TypeError(
                "Async inference requires a reentrant feature-extractor state_lock"
            )

        self.coordinator = coordinator
        self.prediction_callback = prediction_callback
        self.error_callback = error_callback
        self._queue: queue.Queue[_QueuedWindow | object] = queue.Queue(
            maxsize=queue_capacity
        )
        self._condition = threading.Condition(threading.RLock())
        self._ingress_lock = threading.RLock()
        self._submit_local = threading.local()
        self._thread: threading.Thread | None = None
        self._started = False
        self._stopping = False
        self._stopped = False
        self._resetting = False
        self._generation = 0
        self._dropped_window_count = 0
        self._delivery_active = False
        self._delivery_thread_id: int | None = None
        coordinator.set_async_callbacks(
            self._enqueue_window,
            self._on_coordinator_reset,
        )

    def start(self) -> None:
        """Start the worker; repeated calls while running are harmless.

        A stopped worker cannot be restarted. Create a new worker and coordinator
        for another worker lifecycle.
        """
        with self._condition:
            if self._started:
                if self._stopping or self._stopped:
                    raise RuntimeError("A stopped inference worker cannot be restarted")
                return
            self._started = True
            self._thread = threading.Thread(
                target=self._run,
                name="live-isl-inference",
                daemon=False,
            )
            try:
                self._thread.start()
            except Exception:
                self._started = False
                self._thread = None
                raise

    def submit_sample(
        self,
        feature_vector: np.ndarray,
        sample_index: int,
        timestamp: float,
    ) -> None:
        """Submit one sampled vector without running model inference inline."""
        current_thread_id = threading.get_ident()
        while True:
            wait_for_reset = False
            failure: Exception | None = None
            with self._feature_extractor_guard():
                with self._ingress_lock:
                    with self._condition:
                        if self._resetting:
                            if self._delivery_thread_id == current_thread_id:
                                raise RuntimeError(
                                    "Cannot submit a sample from a prediction callback during reset"
                                )
                            wait_for_reset = True
                        elif not self._started or self._stopping or self._stopped:
                            raise RuntimeError("The inference worker is not accepting samples")

                    if not wait_for_reset:
                        self._submit_local.active = True
                        try:
                            self.coordinator.on_sample(
                                feature_vector,
                                sample_index,
                                timestamp,
                            )
                        except Exception as exc:
                            failure = exc
                            with self._condition:
                                if not self._resetting:
                                    self._begin_reset_locked()
                            try:
                                self.coordinator.reset()
                            except Exception as reset_error:
                                failure = reset_error
                        finally:
                            self._submit_local.active = False

            if wait_for_reset:
                with self._condition:
                    while self._resetting:
                        self._condition.wait()
                continue
            if failure is not None:
                self._finish_reset_wait()
                raise failure
            return

    def reset(self) -> None:
        """Invalidate pending/in-flight old-sequence results and reset both states."""
        with self._feature_extractor_guard():
            with self._ingress_lock:
                with self._condition:
                    self._begin_reset_locked()
                reset_error: Exception | None = None
                try:
                    self.coordinator.reset()
                except Exception as exc:
                    reset_error = exc
        self._finish_reset_wait()
        if reset_error is not None:
            raise reset_error

    @contextmanager
    def _feature_extractor_guard(self):
        state_lock = self.coordinator.feature_extractor.state_lock
        with self._condition:
            is_prediction_callback = (
                self._delivery_thread_id == threading.get_ident()
            )
        if is_prediction_callback:
            if not state_lock.acquire(blocking=False):
                raise RuntimeError(
                    "Cannot wait for feature-extractor state from a prediction callback"
                )
            try:
                yield
            finally:
                state_lock.release()
        else:
            with state_lock:
                yield

    def _begin_reset_locked(self) -> None:
        if self._stopping or self._stopped:
            raise RuntimeError("Cannot reset a stopped inference worker")
        if self._resetting:
            raise RuntimeError("A sequence reset is already in progress")
        self._resetting = True
        self._generation += 1
        self._discard_queued_windows_locked()

    def _on_coordinator_reset(self) -> None:
        with self._condition:
            if self._resetting:
                return
            self._resetting = True
            self._generation += 1
            self._discard_queued_windows_locked()

        if not getattr(self._submit_local, "active", False):
            self._finish_reset_wait()

    def _finish_reset_wait(self) -> None:
        current_thread_id = threading.get_ident()
        with self._condition:
            while (
                self._delivery_active
                and self._delivery_thread_id != current_thread_id
            ):
                self._condition.wait()
            self._resetting = False
            self._condition.notify_all()

    def stop(self) -> None:
        """Stop accepting work, discard pending windows, and wait for worker exit."""
        with self._ingress_lock:
            with self._condition:
                if not self._started:
                    self._stopped = True
                    return
                if not self._stopping:
                    self._stopping = True
                    self._generation += 1
                    self._discard_queued_windows_locked()
                    self._queue.put_nowait(_STOP)
                thread = self._thread

        if thread is not None and thread is not threading.current_thread():
            thread.join()
            with self._condition:
                self._stopped = True

    def join(self, timeout: float | None = None) -> None:
        """Wait for worker termination if it has been started."""
        with self._condition:
            thread = self._thread
        if thread is not None:
            if thread is threading.current_thread():
                raise RuntimeError("The worker cannot join itself")
            thread.join(timeout)

    @property
    def dropped_window_count(self) -> int:
        with self._condition:
            return self._dropped_window_count

    @property
    def pending_window_count(self) -> int:
        return self._queue.qsize()

    @property
    def is_alive(self) -> bool:
        with self._condition:
            return self._thread is not None and self._thread.is_alive()

    @property
    def is_accepting(self) -> bool:
        with self._condition:
            return (
                self._started
                and not self._stopping
                and not self._stopped
                and not self._resetting
            )

    @property
    def is_resetting(self) -> bool:
        with self._condition:
            return self._resetting

    def _enqueue_window(self, window: InferenceWindow) -> None:
        with self._condition:
            if (
                not self._started
                or self._stopping
                or self._stopped
                or self._resetting
            ):
                raise RuntimeError("The inference worker is not accepting windows")
            queued = _QueuedWindow(window=window, generation=self._generation)
            try:
                self._queue.put_nowait(queued)
            except queue.Full:
                self._dropped_window_count += 1
                _LOGGER.warning(
                    "Dropping newest live ISL inference window because the queue is full"
                )

    def _discard_queued_windows_locked(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return
            else:
                self._queue.task_done()

    def _run(self) -> None:
        try:
            while True:
                item = self._queue.get()
                try:
                    if item is _STOP:
                        return
                    assert isinstance(item, _QueuedWindow)
                    with self._condition:
                        if self._stopping or item.generation != self._generation:
                            continue

                    try:
                        prediction = self._predict(item.window)
                    except Exception as exc:
                        self._report_error(exc)
                        continue

                    coordinated = CoordinatedPrediction(
                        prediction=prediction,
                        window_end_sample_index=item.window.window_end_sample_index,
                    )
                    with self._condition:
                        if self._stopping or item.generation != self._generation:
                            continue
                        self._delivery_active = True
                        self._delivery_thread_id = threading.get_ident()

                    try:
                        self.prediction_callback(coordinated)
                    except Exception as exc:
                        self._report_error(exc)
                    finally:
                        with self._condition:
                            self._delivery_active = False
                            self._delivery_thread_id = None
                            self._condition.notify_all()
                finally:
                    self._queue.task_done()
        finally:
            with self._condition:
                self._stopped = True
                self._condition.notify_all()

    def _predict(self, window: InferenceWindow) -> LivePrediction:
        if window.previous_frame is None:
            return self.coordinator.inference.predict(window.features)
        return self.coordinator.inference.predict(
            window.features,
            previous_frame=window.previous_frame,
            previous_sample_index=window.previous_sample_index,
            first_sample_index=window.first_sample_index,
        )

    def _report_error(self, error: Exception) -> None:
        if self.error_callback is not None:
            try:
                self.error_callback(error)
                return
            except Exception:
                _LOGGER.exception("Live ISL inference error callback failed")
        _LOGGER.error(
            "Live ISL background inference failed: %s",
            error,
            exc_info=(type(error), error, error.__traceback__),
        )

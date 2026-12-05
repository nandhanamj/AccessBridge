"""Single-worker asynchronous inference for live ISL feature windows."""

from __future__ import annotations

import logging
import queue
import threading
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable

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
    coordinator_generation: int


@dataclass(frozen=True)
class _DeferredSample:
    feature_vector: Any
    sample_index: int
    timestamp: float


class DeferredSampleOverflowError(RuntimeError):
    """Raised when preserving every deferred feature sample exceeds capacity."""


class ConcurrentFeatureSampleProducerError(RuntimeError):
    """Raised when feature samples arrive from an unsupported second producer."""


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

    The capture thread is the sole external sample producer; reentrant sample
    submission from the active prediction callback is also supported. Reset,
    shutdown, and delivery acquire the coordinator's reentrant delivery gate
    before other blocking locks. Submission acquires the feature-extractor
    lock and ingress first, but only attempts the gate nonblocking; if delivery
    owns it, the feature sample is deferred and those locks are released.
    Deferred samples are ordered and bounded. Reaching capacity fails the
    session explicitly instead of dropping a feature sample. Inference queue
    overflow continues to drop only inference windows. The default deferred
    capacity of 25 is five seconds at the webcam's default 5 Hz sample rate;
    deployments with different callback behavior may configure it explicitly.

    Deferred-sample outcome counters are lifetime totals: processed samples
    reached the coordinator, invalidated samples were cleared while pending,
    rejected samples could not be enqueued because the queue was full or
    copying or staging failed, and failed samples were removed from the queue
    but could not be accepted. If rejected-sample accounting itself fails, its
    count is unavailable because it is no longer exact.
    """

    def __init__(
        self,
        coordinator: LiveISLInferenceCoordinator,
        *,
        prediction_callback: Callable[[CoordinatedPrediction], None],
        queue_capacity: int = 2,
        deferred_sample_capacity: int = 25,
        error_callback: Callable[[Exception], None] | None = None,
    ) -> None:
        if (
            isinstance(queue_capacity, bool)
            or not isinstance(queue_capacity, int)
            or queue_capacity < 1
        ):
            raise ValueError("queue_capacity must be a positive integer")
        if (
            isinstance(deferred_sample_capacity, bool)
            or not isinstance(deferred_sample_capacity, int)
            or deferred_sample_capacity < 1
        ):
            raise ValueError("deferred_sample_capacity must be a positive integer")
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
        self.deferred_sample_capacity = deferred_sample_capacity
        self._queue: queue.Queue[_QueuedWindow | object] = queue.Queue(
            maxsize=queue_capacity
        )
        self._condition = threading.Condition(threading.RLock())
        self._ingress_lock = threading.RLock()
        self._deferred_lock = threading.Lock()
        self._deferred_samples: deque[_DeferredSample] = deque()
        self._processed_deferred_sample_count = 0
        self._invalidated_deferred_sample_count = 0
        self._rejected_deferred_sample_count = 0
        self._rejected_deferred_sample_count_is_exact = True
        self._failed_deferred_sample_count = 0
        self._producer_thread_id: int | None = None
        self._overloaded_error: DeferredSampleOverflowError | None = None
        self._worker_failure_error: RuntimeError | None = None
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
            deferred = False
            failures: list[Exception] = []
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
                        elif self._worker_failure_error is not None:
                            raise RuntimeError(
                                "The inference worker is unusable because rejected-sample "
                                "accounting failed"
                            ) from self._worker_failure_error
                        elif not self._started or self._stopping or self._stopped:
                            raise RuntimeError("The inference worker is not accepting samples")
                        elif self._overloaded_error is not None:
                            with self._deferred_lock:
                                self._rejected_deferred_sample_count += 1
                            raise self._overloaded_error
                        elif (
                            self._producer_thread_id is not None
                            and self._producer_thread_id != current_thread_id
                            and self._delivery_thread_id != current_thread_id
                        ):
                            raise ConcurrentFeatureSampleProducerError(
                                "Feature samples require one producer thread; "
                                "callback re-entry is the only supported exception"
                            )
                        else:
                            if self._producer_thread_id is None:
                                self._producer_thread_id = current_thread_id

                    if not wait_for_reset:
                        delivery_gate = self.coordinator.delivery_gate
                        if not delivery_gate.acquire(blocking=False):
                            self._defer_sample(feature_vector, sample_index, timestamp)
                            deferred = True
                        else:
                            try:
                                failures.extend(self._process_deferred_samples_locked())
                                failure = self._accept_sample_locked(
                                    feature_vector,
                                    sample_index,
                                    timestamp,
                                )
                            finally:
                                delivery_gate.release()

            if wait_for_reset:
                with self._condition:
                    while self._resetting:
                        self._condition.wait()
                continue
            for deferred_error in failures:
                self._report_error(deferred_error)
            if deferred:
                self._drain_deferred_samples()
                return
            if failure is not None:
                raise failure
            return

    def reset(self) -> None:
        """Invalidate pending/in-flight old-sequence results and reset both states."""
        delivery_gate = self.coordinator.delivery_gate
        delivery_gate.acquire()
        try:
            with self._feature_extractor_guard():
                with self._ingress_lock:
                    with self._condition:
                        self._begin_reset_locked()
                        self._overloaded_error = None
                    self._discard_deferred_samples()
                    reset_error: Exception | None = None
                    try:
                        self.coordinator.reset()
                    except Exception as exc:
                        reset_error = exc
        finally:
            delivery_gate.release()
        self._finish_reset_wait()
        if reset_error is not None:
            raise reset_error

    @contextmanager
    def _feature_extractor_guard(self):
        state_lock = self.coordinator.feature_extractor.state_lock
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
        self._clear_deferred_samples()

        if not getattr(self._submit_local, "active", False):
            self._finish_reset_wait()

    def _defer_sample(
        self,
        feature_vector: np.ndarray,
        sample_index: int,
        timestamp: float,
    ) -> None:
        accounting_failure: RuntimeError | None = None
        with self._deferred_lock:
            if len(self._deferred_samples) >= self.deferred_sample_capacity:
                error = DeferredSampleOverflowError(
                    "Deferred feature-sample capacity "
                    f"{self.deferred_sample_capacity} reached at sample {sample_index}; "
                    "the live session must stop before sample continuity is lost"
                )
                self._rejected_deferred_sample_count += 1
            else:
                error = None
                try:
                    snapshot = (
                        feature_vector.copy()
                        if isinstance(feature_vector, np.ndarray)
                        else feature_vector
                    )
                    deferred_sample = _DeferredSample(
                        snapshot,
                        sample_index,
                        timestamp,
                    )
                    staged_samples = deque(self._deferred_samples)
                    staged_samples.append(deferred_sample)
                except BaseException as enqueue_error:
                    try:
                        self._rejected_deferred_sample_count += 1
                    except BaseException as accounting_error:
                        self._rejected_deferred_sample_count_is_exact = False
                        enqueue_error.__cause__ = accounting_error
                        accounting_failure = RuntimeError(
                            "The inference worker is unusable because rejected-sample "
                            "accounting failed"
                        )
                        accounting_failure.__cause__ = enqueue_error
                    if accounting_failure is None:
                        raise
                else:
                    self._deferred_samples = staged_samples
        if accounting_failure is not None:
            with self._condition:
                self._worker_failure_error = accounting_failure
                self._condition.notify_all()
            raise accounting_failure
        if error is not None:
            with self._condition:
                self._overloaded_error = error
                self._condition.notify_all()
            raise error

    def _discard_deferred_samples(self) -> int:
        with self._deferred_lock:
            discarded = len(self._deferred_samples)
            self._deferred_samples.clear()
            self._invalidated_deferred_sample_count += discarded
            return discarded

    @property
    def pending_deferred_sample_count(self) -> int:
        with self._deferred_lock:
            return len(self._deferred_samples)

    @property
    def discarded_deferred_sample_count(self) -> int:
        """Return the count invalidated from the deferred queue."""
        with self._deferred_lock:
            return self._invalidated_deferred_sample_count

    @property
    def processed_deferred_sample_count(self) -> int:
        """Return deferred samples successfully accepted by the coordinator."""
        with self._deferred_lock:
            return self._processed_deferred_sample_count

    @property
    def invalidated_deferred_sample_count(self) -> int:
        """Return queued deferred samples cleared without processing."""
        with self._deferred_lock:
            return self._invalidated_deferred_sample_count

    @property
    def rejected_deferred_sample_count(self) -> int | None:
        """Return the rejected count, or None if accounting is no longer exact."""
        with self._deferred_lock:
            if not self._rejected_deferred_sample_count_is_exact:
                return None
            return self._rejected_deferred_sample_count

    @property
    def failed_deferred_sample_count(self) -> int:
        """Return deferred samples popped but not accepted by the coordinator."""
        with self._deferred_lock:
            return self._failed_deferred_sample_count

    def _clear_deferred_samples(self) -> None:
        self._discard_deferred_samples()

    def _process_deferred_samples_locked(self) -> list[Exception]:
        failures: list[Exception] = []
        while True:
            with self._deferred_lock:
                if not self._deferred_samples:
                    return failures
                sample = self._deferred_samples.popleft()
            try:
                failure = self._accept_sample_locked(
                    sample.feature_vector,
                    sample.sample_index,
                    sample.timestamp,
                )
            except BaseException:
                with self._deferred_lock:
                    self._failed_deferred_sample_count += 1
                self._discard_deferred_samples()
                raise
            with self._deferred_lock:
                if failure is None:
                    self._processed_deferred_sample_count += 1
                else:
                    self._failed_deferred_sample_count += 1
            if failure is not None:
                failures.append(failure)
                self._discard_deferred_samples()
                return failures

    def _accept_sample_locked(
        self,
        feature_vector: np.ndarray,
        sample_index: int,
        timestamp: float,
    ) -> Exception | None:
        self._submit_local.active = True
        failure: Exception | None = None
        try:
            self.coordinator._on_async_sample(
                feature_vector,
                sample_index,
                timestamp,
            )
        except Exception as exc:
            failure = exc
            with self._condition:
                if not self._resetting:
                    self._begin_reset_locked()
            self._discard_deferred_samples()
            try:
                self.coordinator.reset()
            except Exception as reset_error:
                failure = reset_error
        finally:
            self._submit_local.active = False
        if failure is not None:
            self._finish_reset_wait()
        return failure

    def _drain_deferred_samples(self) -> None:
        delivery_gate = self.coordinator.delivery_gate
        if not delivery_gate.acquire(blocking=False):
            return
        failures: list[Exception] = []
        try:
            with self._ingress_lock:
                with self._condition:
                    if self._worker_failure_error is not None:
                        return
                    if self._stopping or self._stopped:
                        self._discard_deferred_samples()
                        return
                failures = self._process_deferred_samples_locked()
        finally:
            delivery_gate.release()
        for failure in failures:
            self._report_error(failure)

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
        delivery_gate = self.coordinator.delivery_gate
        delivery_gate.acquire()
        stopped_before_start = False
        try:
            with self._ingress_lock:
                with self._condition:
                    failed = self._worker_failure_error is not None
                if failed:
                    self._discard_deferred_samples()
                    failures = []
                else:
                    failures = self._process_deferred_samples_locked()
                with self._condition:
                    if not self._started:
                        self._stopped = True
                        stopped_before_start = True
                        thread = None
                    else:
                        if not self._stopping:
                            self._stopping = True
                            self._generation += 1
                            self._discard_queued_windows_locked()
                            self._queue.put_nowait(_STOP)
                        thread = self._thread
        finally:
            delivery_gate.release()

        for failure in failures:
            self._report_error(failure)
        if stopped_before_start:
            return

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
                and self._overloaded_error is None
                and self._worker_failure_error is None
            )

    @property
    def is_resetting(self) -> bool:
        with self._condition:
            return self._resetting

    def _enqueue_window(self, window: InferenceWindow) -> None:
        coordinator_generation = self.coordinator.generation
        with self._condition:
            if (
                not self._started
                or self._stopping
                or self._stopped
                or self._resetting
            ):
                raise RuntimeError("The inference worker is not accepting windows")
            queued = _QueuedWindow(
                window=window,
                generation=self._generation,
                coordinator_generation=coordinator_generation,
            )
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
                        generation=item.coordinator_generation,
                    )
                    try:
                        is_current = self.coordinator.prediction_is_current(
                            coordinated
                        )
                    except Exception as exc:
                        self._report_error(exc)
                        continue
                    if not is_current:
                        continue

                    delivery_gate = self.coordinator.delivery_gate
                    delivery_gate.acquire()
                    callback_error: Exception | None = None
                    try:
                        with self._condition:
                            if self._stopping or item.generation != self._generation:
                                continue
                            self._delivery_active = True
                            self._delivery_thread_id = threading.get_ident()

                        try:
                            if self.coordinator.try_reserve_prediction_delivery(
                                coordinated
                            ):
                                self.prediction_callback(coordinated)
                        except Exception as exc:
                            callback_error = exc
                    finally:
                        with self._condition:
                            if self._delivery_thread_id == threading.get_ident():
                                self._delivery_active = False
                                self._delivery_thread_id = None
                                self._condition.notify_all()
                        delivery_gate.release()
                    if callback_error is not None:
                        self._report_error(callback_error)
                    self._drain_deferred_samples()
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

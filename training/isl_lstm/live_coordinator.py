"""Coordinate sampled webcam features with rolling ISL LSTM inference."""

from __future__ import annotations

import math
import threading
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

from .live_inference import LivePrediction


FEATURE_DIMENSION = 356
MAX_SEQUENCE_LENGTH = 39


class InferenceRunner(Protocol):
    def predict(
        self,
        features: np.ndarray,
        *,
        previous_frame: np.ndarray | None = None,
        previous_sample_index: int | None = None,
        first_sample_index: int | None = None,
    ) -> LivePrediction: ...


class ResettableFeatureExtractor(Protocol):
    def reset(self) -> None: ...


class CoordinatorSubmissionBusyError(RuntimeError):
    """Raised when synchronous submission would block behind delivery/reset."""


class ConcurrentSampleProducerError(RuntimeError):
    """Raised when a synchronous coordinator is used by multiple producers."""


@dataclass(frozen=True)
class _Sample:
    feature: np.ndarray
    sample_index: int
    timestamp: float


@dataclass(frozen=True)
class CoordinatedPrediction:
    """Keep the original inference result with its source window endpoint."""

    prediction: LivePrediction
    window_end_sample_index: int
    generation: int | None = None

    def is_stale(self, newest_processed_sample_index: int) -> bool:
        if (
            isinstance(newest_processed_sample_index, (bool, np.bool_))
            or not isinstance(newest_processed_sample_index, (int, np.integer))
            or newest_processed_sample_index < self.window_end_sample_index
        ):
            raise ValueError(
                "newest_processed_sample_index must be an integer at least as large "
                "as window_end_sample_index"
            )
        return newest_processed_sample_index > self.window_end_sample_index


@dataclass(frozen=True)
class InferenceWindow:
    """Immutable snapshot scheduled by the coordinator for inference."""

    features: np.ndarray
    previous_frame: np.ndarray | None
    previous_sample_index: int | None
    first_sample_index: int
    window_end_sample_index: int


class LiveISLInferenceCoordinator:
    """Buffer consecutive webcam samples and schedule variable-length inference.

    Pass ``on_sample`` as the webcam session's metadata callback and configure
    ``session_end_callback=reset``. The same feature-extractor instance must be
    supplied here and returned by the webcam's feature-extractor factory.
    Synchronous ``on_sample`` has one producer thread and fails fast if delivery
    or reset owns the gate; async callers must submit through the worker.
    """

    def __init__(
        self,
        inference: InferenceRunner,
        *,
        feature_extractor: ResettableFeatureExtractor,
        prediction_callback: Callable[[CoordinatedPrediction], None] | None = None,
        window_size: int = MAX_SEQUENCE_LENGTH,
        warmup_frames: int = 20,
        inference_interval_seconds: float = 1.0,
    ) -> None:
        if isinstance(window_size, bool) or not isinstance(window_size, int):
            raise TypeError("window_size must be an integer")
        if not 1 <= window_size <= MAX_SEQUENCE_LENGTH:
            raise ValueError("window_size must be between 1 and 39")
        if isinstance(warmup_frames, bool) or not isinstance(warmup_frames, int):
            raise TypeError("warmup_frames must be an integer")
        if not 1 <= warmup_frames <= window_size:
            raise ValueError("warmup_frames must be between 1 and window_size")
        if (
            isinstance(inference_interval_seconds, bool)
            or not math.isfinite(inference_interval_seconds)
            or inference_interval_seconds <= 0
        ):
            raise ValueError("inference_interval_seconds must be finite and positive")

        self.inference = inference
        if not callable(getattr(feature_extractor, "reset", None)):
            raise TypeError("feature_extractor must provide reset()")
        self.feature_extractor = feature_extractor
        self.prediction_callback = prediction_callback
        self._inference_window_callback: Callable[[InferenceWindow], None] | None = None
        self._reset_observer: Callable[[], None] | None = None
        self.window_size = window_size
        self.warmup_frames = warmup_frames
        self.inference_interval_seconds = float(inference_interval_seconds)
        self._samples: deque[_Sample] = deque()
        self._predecessor: _Sample | None = None
        self._last_sample_index: int | None = None
        self._last_sample_timestamp: float | None = None
        self._last_inference_timestamp: float | None = None
        self._state_lock = threading.RLock()
        self._delivery_gate = threading.RLock()
        self._inference_lock = threading.Lock()
        self._generation = 0
        self._synchronous_producer_thread_id: int | None = None
        self._async_dispatch_enabled = False

    def set_async_callbacks(
        self,
        window_callback: Callable[[InferenceWindow], None],
        reset_observer: Callable[[], None],
    ) -> None:
        """Enable async dispatch and reset observation before accepting samples."""
        if not callable(window_callback) or not callable(reset_observer):
            raise TypeError("async callbacks must be callable")
        with self._state_lock:
            if self._last_sample_index is not None or self._samples:
                raise RuntimeError("Async dispatch must be configured before sampling")
            if self._inference_window_callback is not None:
                raise RuntimeError("Async dispatch is already configured")
            if self._reset_observer is not None:
                raise RuntimeError("A reset observer is already configured")
            if self.prediction_callback is not None:
                raise RuntimeError(
                    "Async dispatch cannot be combined with the synchronous prediction_callback"
                )
            self._inference_window_callback = window_callback
            self._reset_observer = reset_observer
            self._async_dispatch_enabled = True

    def reset(self) -> None:
        """Reset both this coordinator and its shared feature extractor."""
        observer = None
        extractor_lock = getattr(self.feature_extractor, "state_lock", None)
        guard = extractor_lock if extractor_lock is not None else nullcontext()
        with self._delivery_gate:
            try:
                with guard:
                    with self._state_lock:
                        self._clear_locked()
                        observer = self._reset_observer
                        self.feature_extractor.reset()
            finally:
                if observer is not None:
                    observer()

    def _clear_locked(self) -> None:
        self._samples.clear()
        self._predecessor = None
        self._last_sample_index = None
        self._last_sample_timestamp = None
        self._last_inference_timestamp = None
        self._generation += 1

    @property
    def delivery_gate(self):
        """Serialize sample acceptance and callback-start delivery transactions."""
        return self._delivery_gate

    def prediction_is_current(
        self,
        prediction: CoordinatedPrediction,
    ) -> bool:
        """Check freshness as a preflight; this does not reserve delivery."""
        with self._state_lock:
            if (
                prediction.generation is not None
                and prediction.generation != self._generation
            ):
                return False
            return self._last_sample_index == prediction.window_end_sample_index

    def try_reserve_prediction_delivery(
        self,
        prediction: CoordinatedPrediction,
    ) -> bool:
        """Validate delivery while the caller holds delivery_gate.

        A successful check is the callback-start linearization point only when
        the caller retains delivery_gate through invocation of the callback.
        Sample acceptance and reset use the same gate, so neither can pass this
        check and overtake callback start.
        """
        with self._state_lock:
            if (
                prediction.generation is not None
                and prediction.generation != self._generation
            ):
                return False
            return self._last_sample_index == prediction.window_end_sample_index

    def on_sample(
        self,
        feature_vector: np.ndarray,
        sample_index: int,
        timestamp: float,
    ) -> CoordinatedPrediction | None:
        """Accept one synchronous sample from the sequence's sole producer.

        The gate acquisition is deliberately nonblocking: webcam submission
        runs while holding the shared extractor lock, whereas reset may own
        this gate while waiting for that lock. A contention error fails the
        synchronous session closed rather than participating in that cycle.
        """
        if not self._delivery_gate.acquire(blocking=False):
            raise CoordinatorSubmissionBusyError(
                "Synchronous sample submission overlapped coordinator delivery or reset"
            )
        try:
            with self._state_lock:
                if self._async_dispatch_enabled:
                    raise RuntimeError(
                        "Async samples must be submitted through the inference worker"
                    )
                current_thread_id = threading.get_ident()
                if self._synchronous_producer_thread_id is None:
                    self._synchronous_producer_thread_id = current_thread_id
                elif self._synchronous_producer_thread_id != current_thread_id:
                    raise ConcurrentSampleProducerError(
                        "Synchronous coordinator samples require one producer thread"
                    )
            try:
                return self._process_sample(feature_vector, sample_index, timestamp)
            except Exception:
                self.reset()
                raise
        finally:
            self._delivery_gate.release()

    def _on_async_sample(
        self,
        feature_vector: np.ndarray,
        sample_index: int,
        timestamp: float,
    ) -> CoordinatedPrediction | None:
        """Accept a sample already serialized by the async worker."""
        if not self._async_dispatch_enabled:
            raise RuntimeError("Async sample dispatch has not been configured")
        try:
            return self._process_sample(feature_vector, sample_index, timestamp)
        except Exception:
            self.reset()
            raise

    def _process_sample(
        self,
        feature_vector: np.ndarray,
        sample_index: int,
        timestamp: float,
    ) -> CoordinatedPrediction | None:
        if not isinstance(feature_vector, np.ndarray):
            raise TypeError("feature_vector must be a NumPy array")
        if feature_vector.shape != (FEATURE_DIMENSION,):
            raise ValueError("feature_vector must have shape (356,)")
        if feature_vector.dtype != np.float32:
            raise TypeError("feature_vector must have dtype numpy.float32")
        if not np.isfinite(feature_vector).all():
            raise ValueError("feature_vector must contain only finite values")
        if (
            isinstance(sample_index, (bool, np.bool_))
            or not isinstance(sample_index, (int, np.integer))
            or sample_index < 0
        ):
            raise ValueError("sample_index must be a non-negative integer")
        try:
            sample_timestamp = float(timestamp)
        except (TypeError, ValueError) as exc:
            raise ValueError("timestamp must be numeric") from exc
        if not math.isfinite(sample_timestamp):
            raise ValueError("timestamp must be finite")

        sample_index = int(sample_index)
        inference_window: InferenceWindow | None = None
        window_callback: Callable[[InferenceWindow], None] | None = None
        with self._state_lock:
            if self._last_sample_index is not None:
                if sample_index != self._last_sample_index + 1:
                    raise ValueError(
                        "Sample-index gap detected; reset the feature extractor and "
                        "coordinator before continuing"
                    )
                if (
                    self._last_sample_timestamp is not None
                    and sample_timestamp <= self._last_sample_timestamp
                ):
                    raise ValueError(
                        "Sample timestamps must be strictly increasing; reset both components"
                    )
            elif np.any(feature_vector[185:356] != 0.0):
                raise ValueError(
                    "A new coordinator sequence must start with zero motion; "
                    "reset the feature extractor first"
                )

            sample = _Sample(
                feature=feature_vector.copy(),
                sample_index=sample_index,
                timestamp=sample_timestamp,
            )
            self._samples.append(sample)
            self._last_sample_index = sample_index
            self._last_sample_timestamp = sample_timestamp

            if len(self._samples) > self.window_size:
                self._predecessor = self._samples.popleft()

            if len(self._samples) < self.warmup_frames:
                return None
            if (
                self._last_inference_timestamp is not None
                and sample_timestamp - self._last_inference_timestamp
                < self.inference_interval_seconds
            ):
                return None

            self._last_inference_timestamp = sample_timestamp
            generation = self._generation
            features = np.stack([item.feature for item in self._samples])
            predecessor = self._predecessor
            first_sample_index = self._samples[0].sample_index
            window_end_sample_index = self._samples[-1].sample_index
            window_callback = self._inference_window_callback
            if window_callback is not None:
                features.setflags(write=False)
                previous_frame = (
                    None if predecessor is None else predecessor.feature.copy()
                )
                if previous_frame is not None:
                    previous_frame.setflags(write=False)
                inference_window = InferenceWindow(
                    features=features,
                    previous_frame=previous_frame,
                    previous_sample_index=(
                        None if predecessor is None else predecessor.sample_index
                    ),
                    first_sample_index=first_sample_index,
                    window_end_sample_index=window_end_sample_index,
                )
            elif not self._inference_lock.acquire(blocking=False):
                return None

        if inference_window is not None:
            assert window_callback is not None
            window_callback(inference_window)
            return None
        try:
            if predecessor is None:
                prediction = self.inference.predict(features)
            else:
                prediction = self.inference.predict(
                    features,
                    previous_frame=predecessor.feature.copy(),
                    previous_sample_index=predecessor.sample_index,
                    first_sample_index=first_sample_index,
                )
        except Exception:
            with self._state_lock:
                if generation == self._generation:
                    self._last_inference_timestamp = None
            raise
        finally:
            self._inference_lock.release()

        with self._state_lock:
            if generation != self._generation:
                return None
            newest = self._last_sample_index
            if newest is not None and newest > window_end_sample_index:
                return None
        coordinated_prediction = CoordinatedPrediction(
            prediction=prediction,
            window_end_sample_index=window_end_sample_index,
            generation=generation,
        )
        if self.prediction_callback is not None:
            with self._state_lock:
                if (
                    generation != self._generation
                    or (
                        self._last_sample_index is not None
                        and self._last_sample_index
                        > window_end_sample_index
                    )
                ):
                    return None
            self.prediction_callback(coordinated_prediction)
        return coordinated_prediction

    @property
    def buffered_sample_indices(self) -> tuple[int, ...]:
        """Return the current window's indices in order."""
        with self._state_lock:
            return tuple(sample.sample_index for sample in self._samples)

    @property
    def newest_processed_sample_index(self) -> int | None:
        """Return the latest accepted sample index for stale-result checks."""
        with self._state_lock:
            return self._last_sample_index

    @property
    def generation(self) -> int:
        """Return the current sample-generation token."""
        with self._state_lock:
            return self._generation

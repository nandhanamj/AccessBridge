"""Synthetic tests for the single-worker live ISL inference queue."""

from __future__ import annotations

import queue
import threading
import time
import unittest
from collections import deque
from unittest.mock import patch

import numpy as np

from preprocessing.features.live_isl_feature_extractor import LiveISLFeatureExtractor
from training.isl_lstm.live_async_inference import (
    ConcurrentFeatureSampleProducerError,
    DeferredSampleOverflowError,
    LiveAsyncInferenceWorker,
)
from training.isl_lstm.live_coordinator import LiveISLInferenceCoordinator
from training.isl_lstm.live_inference import LivePrediction


def feature_vector(index: int) -> np.ndarray:
    vector = np.zeros(356, dtype=np.float32)
    vector[0] = np.float32(index / 100.0)
    vector[182:185] = 1.0
    return vector


class FakeExtractor:
    def __init__(self):
        self.reset_count = 0
        self.state_lock = threading.RLock()

    def reset(self):
        with self.state_lock:
            self.reset_count += 1


class DeliveryGateProbe:
    def __init__(self, lock):
        self._lock = lock
        self._metadata_lock = threading.Lock()
        self._owner = None
        self._depth = 0
        self.contended = threading.Event()

    def acquire(self, blocking=True):
        current_thread_id = threading.get_ident()
        with self._metadata_lock:
            if self._owner is not None and self._owner != current_thread_id:
                self.contended.set()
        acquired = self._lock.acquire(blocking=blocking)
        if acquired:
            with self._metadata_lock:
                if self._depth == 0:
                    self._owner = current_thread_id
                self._depth += 1
        return acquired

    def release(self):
        with self._metadata_lock:
            self._depth -= 1
            if self._depth == 0:
                self._owner = None
        self._lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback):
        self.release()


class FakeInference:
    def __init__(self, *, block_first=False, fail_first=False):
        self.block_first = block_first
        self.fail_first = fail_first
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = []
        self.calls_started = queue.Queue()
        self.active_calls = 0
        self.max_active_calls = 0
        self._lock = threading.Lock()

    def predict(
        self,
        features,
        *,
        previous_frame=None,
        previous_sample_index=None,
        first_sample_index=None,
    ):
        with self._lock:
            self.active_calls += 1
            self.max_active_calls = max(self.max_active_calls, self.active_calls)
            call_index = len(self.calls)
            sample_index = int(round(float(features[-1, 0]) * 100))
            self.calls.append(
                {
                    "sample_index": sample_index,
                    "thread_id": threading.get_ident(),
                    "previous_frame": previous_frame,
                    "previous_sample_index": previous_sample_index,
                    "first_sample_index": first_sample_index,
                }
            )
            self.calls_started.put(sample_index)
        try:
            self.entered.set()
            if self.block_first and call_index == 0:
                if not self.release.wait(timeout=3):
                    raise TimeoutError("test inference was not released")
            if self.fail_first and call_index == 0:
                raise RuntimeError("synthetic inference failure")
            return LivePrediction(
                gloss=f"GLOSS_{sample_index}",
                confidence=0.75,
                class_index=0,
                probabilities=np.asarray([0.75, 0.25], dtype=np.float32),
            )
        finally:
            with self._lock:
                self.active_calls -= 1


def make_worker(
    inference: FakeInference,
    *,
    prediction_callback,
    error_callback=None,
    queue_capacity=4,
    deferred_sample_capacity=25,
):
    extractor = FakeExtractor()
    coordinator = LiveISLInferenceCoordinator(
        inference,
        feature_extractor=extractor,
        window_size=1,
        warmup_frames=1,
        inference_interval_seconds=0.001,
    )
    worker = LiveAsyncInferenceWorker(
        coordinator,
        prediction_callback=prediction_callback,
        error_callback=error_callback,
        queue_capacity=queue_capacity,
        deferred_sample_capacity=deferred_sample_capacity,
    )
    return worker, coordinator, extractor


def submit(worker, sample_index: int) -> None:
    worker.submit_sample(
        feature_vector(sample_index),
        sample_index,
        1.0 + sample_index * 0.2,
    )


def wait_for(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("condition was not met before timeout")


class LiveAsyncInferenceWorkerTests(unittest.TestCase):
    def test_worker_starts_stops_and_repeated_lifecycle_calls_are_defined(self):
        worker, _coordinator, _extractor = make_worker(
            FakeInference(),
            prediction_callback=lambda _prediction: None,
        )
        worker.start()
        worker.start()
        self.assertTrue(worker.is_alive)
        worker.stop()
        worker.stop()
        worker.join(timeout=1)
        self.assertFalse(worker.is_alive)
        with self.assertRaisesRegex(RuntimeError, "not accepting"):
            submit(worker, 0)
        with self.assertRaisesRegex(RuntimeError, "cannot be restarted"):
            worker.start()

    def test_inference_runs_off_submit_thread_and_preserves_sample_order(self):
        predictions = queue.Queue()
        inference = FakeInference()
        worker, _coordinator, _extractor = make_worker(
            inference,
            prediction_callback=predictions.put,
        )
        worker.start()
        submitting_thread = threading.get_ident()
        for index in range(3):
            submit(worker, index)
        delivered = [predictions.get(timeout=2)]
        worker.stop()

        self.assertEqual(
            [item.window_end_sample_index for item in delivered],
            [2],
        )
        self.assertEqual(
            [call["sample_index"] for call in inference.calls],
            [0, 1, 2],
        )
        self.assertTrue(
            all(call["thread_id"] != submitting_thread for call in inference.calls)
        )
        self.assertEqual(inference.max_active_calls, 1)

    def test_queue_capacity_drops_newest_window_without_dropping_samples(self):
        predictions = queue.Queue()
        inference = FakeInference(block_first=True)
        worker, coordinator, _extractor = make_worker(
            inference,
            prediction_callback=predictions.put,
            queue_capacity=1,
        )
        worker.start()
        submit(worker, 0)
        self.assertEqual(inference.calls_started.get(timeout=2), 0)
        submit(worker, 1)
        submit(worker, 2)

        self.assertEqual(worker.pending_window_count, 1)
        self.assertEqual(worker.dropped_window_count, 1)
        self.assertEqual(coordinator.newest_processed_sample_index, 2)

        inference.release.set()
        self.assertEqual(inference.calls_started.get(timeout=2), 1)
        submit(worker, 3)
        prediction = predictions.get(timeout=2)
        worker.stop()

        self.assertEqual(prediction.window_end_sample_index, 3)
        self.assertTrue(predictions.empty())
        self.assertEqual(
            [call["sample_index"] for call in inference.calls],
            [0, 1, 3],
        )
        self.assertEqual(
            [call["previous_sample_index"] for call in inference.calls],
            [None, 0, 2],
        )
        self.assertEqual(coordinator.newest_processed_sample_index, 3)
        self.assertEqual(coordinator.buffered_sample_indices, (3,))
        self.assertEqual(worker.dropped_window_count, 1)
        self.assertEqual(worker.pending_window_count, 0)
        self.assertEqual(inference.max_active_calls, 1)

    def test_submission_completion_reset_and_shutdown_do_not_invert_locks(self):
        inference = FakeInference(block_first=True)
        worker, coordinator, _extractor = make_worker(
            inference,
            prediction_callback=lambda _prediction: None,
            queue_capacity=1,
        )
        enqueue_entered = threading.Event()
        allow_enqueue = threading.Event()
        reset_started = threading.Event()
        reset_finished = threading.Event()
        stop_started = threading.Event()
        stop_finished = threading.Event()
        submit_finished = threading.Event()
        first_sample_submitted = threading.Event()
        allow_second_sample = threading.Event()
        submit_errors = []
        freshness_checked = threading.Event()
        original_enqueue = worker._enqueue_window
        original_preflight = coordinator.prediction_is_current

        def pause_enqueue(window):
            if window.window_end_sample_index == 1:
                enqueue_entered.set()
                if not allow_enqueue.wait(timeout=2):
                    raise TimeoutError("test did not release paused enqueue")
            original_enqueue(window)

        coordinator._inference_window_callback = pause_enqueue

        def signal_freshness_check(prediction):
            current = original_preflight(prediction)
            freshness_checked.set()
            return current

        coordinator.prediction_is_current = signal_freshness_check
        worker.start()

        def produce_consecutive_samples():
            try:
                submit(worker, 0)
                first_sample_submitted.set()
                if not allow_second_sample.wait(timeout=2):
                    raise TimeoutError("test did not release second sample")
                submit(worker, 1)
            except Exception as exc:
                submit_errors.append(exc)
            finally:
                submit_finished.set()

        submit_thread = threading.Thread(target=produce_consecutive_samples)
        submit_thread.start()
        self.assertTrue(first_sample_submitted.wait(timeout=2))
        self.assertEqual(inference.calls_started.get(timeout=2), 0)
        allow_second_sample.set()
        self.assertTrue(enqueue_entered.wait(timeout=2))

        inference.release.set()
        self.assertTrue(freshness_checked.wait(timeout=2))

        reset_errors = []

        def reset_worker():
            reset_started.set()
            try:
                worker.reset()
            except RuntimeError as exc:
                reset_errors.append(exc)
            finally:
                reset_finished.set()

        def stop_worker():
            stop_started.set()
            worker.stop()
            stop_finished.set()

        reset_thread = threading.Thread(target=reset_worker)
        stop_thread = threading.Thread(target=stop_worker)
        reset_thread.start()
        stop_thread.start()
        self.assertTrue(reset_started.wait(timeout=2))
        self.assertTrue(stop_started.wait(timeout=2))

        allow_enqueue.set()
        self.assertTrue(submit_finished.wait(timeout=2))
        self.assertTrue(reset_finished.wait(timeout=2))
        self.assertTrue(stop_finished.wait(timeout=2))

        for thread in (submit_thread, reset_thread, stop_thread):
            thread.join(timeout=1)
            self.assertFalse(thread.is_alive())
        self.assertEqual(submit_errors, [])
        self.assertFalse(worker.is_alive)
        if reset_errors:
            self.assertRegex(str(reset_errors[0]), "stopped")
            self.assertEqual(coordinator.buffered_sample_indices, (1,))
        else:
            self.assertEqual(coordinator.buffered_sample_indices, ())

    def test_new_sample_accepted_after_preflight_suppresses_old_prediction(self):
        delivered = queue.Queue()
        inference = FakeInference()
        worker, coordinator, _extractor = make_worker(
            inference,
            prediction_callback=delivered.put,
        )
        preflight_passed = threading.Event()
        allow_delivery_attempt = threading.Event()
        original_preflight = coordinator.prediction_is_current

        def pause_after_preflight(prediction):
            current = original_preflight(prediction)
            if prediction.window_end_sample_index == 0 and current:
                preflight_passed.set()
                if not allow_delivery_attempt.wait(timeout=2):
                    raise TimeoutError("test did not release preflight")
            return current

        coordinator.prediction_is_current = pause_after_preflight
        worker.start()
        submit(worker, 0)
        self.assertTrue(preflight_passed.wait(timeout=2))

        submit(worker, 1)
        self.assertEqual(coordinator.newest_processed_sample_index, 1)
        allow_delivery_attempt.set()

        current_prediction = delivered.get(timeout=2)
        worker.stop()

        self.assertEqual(current_prediction.window_end_sample_index, 1)
        self.assertTrue(delivered.empty())

    def test_delivery_reservation_serializes_callback_start_and_concurrent_samples(self):
        callback_entered = threading.Event()
        callback_release = threading.Event()
        current_prediction_delivered = threading.Event()
        sample_zero_submitted = threading.Event()
        submit_before_callback = threading.Event()
        before_callback_submitted = threading.Event()
        after_callback_submitted = threading.Event()
        producer_finished = threading.Event()
        callback_indices = []
        newest_at_callback_start = []
        coordinator_holder = {}
        producer_errors = []

        def prediction_callback(prediction):
            callback_indices.append(prediction.window_end_sample_index)
            newest_at_callback_start.append(
                coordinator_holder["coordinator"].newest_processed_sample_index
            )
            if prediction.window_end_sample_index == 0:
                callback_entered.set()
                if not callback_release.wait(timeout=2):
                    raise TimeoutError("test callback was not released")
            else:
                current_prediction_delivered.set()

        worker, coordinator, _extractor = make_worker(
            FakeInference(),
            prediction_callback=prediction_callback,
        )
        coordinator_holder["coordinator"] = coordinator
        reservation_passed = threading.Event()
        allow_callback_start = threading.Event()
        original_reserve = coordinator.try_reserve_prediction_delivery

        def pause_after_reservation(prediction):
            reserved = original_reserve(prediction)
            if prediction.window_end_sample_index == 0 and reserved:
                reservation_passed.set()
                if not allow_callback_start.wait(timeout=2):
                    raise TimeoutError("test did not release final reservation")
            return reserved

        coordinator.try_reserve_prediction_delivery = pause_after_reservation

        def produce_samples():
            try:
                submit(worker, 0)
                sample_zero_submitted.set()
                if not submit_before_callback.wait(timeout=2):
                    raise TimeoutError("test did not release pre-callback samples")
                submit(worker, 1)
                submit(worker, 2)
                before_callback_submitted.set()
                if not callback_entered.wait(timeout=2):
                    raise TimeoutError("prediction callback did not begin")
                submit(worker, 3)
                after_callback_submitted.set()
            except Exception as exc:
                producer_errors.append(exc)
            finally:
                producer_finished.set()

        worker.start()
        producer_thread = threading.Thread(target=produce_samples)
        producer_thread.start()
        self.assertTrue(sample_zero_submitted.wait(timeout=2))
        self.assertTrue(reservation_passed.wait(timeout=2))

        submit_before_callback.set()
        self.assertTrue(before_callback_submitted.wait(timeout=2))
        self.assertEqual(coordinator.newest_processed_sample_index, 0)

        allow_callback_start.set()
        self.assertTrue(callback_entered.wait(timeout=2))
        self.assertTrue(after_callback_submitted.wait(timeout=2))
        self.assertEqual(coordinator.newest_processed_sample_index, 0)

        callback_release.set()
        self.assertTrue(current_prediction_delivered.wait(timeout=2))
        worker.stop()
        self.assertTrue(producer_finished.wait(timeout=2))
        producer_thread.join(timeout=1)

        self.assertFalse(producer_thread.is_alive())
        self.assertEqual(producer_errors, [])
        self.assertEqual(callback_indices, [0, 3])
        self.assertEqual(newest_at_callback_start, [0, 3])
        self.assertEqual(coordinator.newest_processed_sample_index, 3)

    def test_reset_attempt_after_reservation_runs_after_callback_completion(self):
        callback_entered = threading.Event()
        callback_release = threading.Event()
        reservation_passed = threading.Event()
        allow_callback_start = threading.Event()
        reset_started = threading.Event()
        reset_finished = threading.Event()
        delivered = queue.Queue()

        def prediction_callback(prediction):
            callback_entered.set()
            if not callback_release.wait(timeout=2):
                raise TimeoutError("test callback was not released")
            delivered.put(prediction)

        worker, coordinator, _extractor = make_worker(
            FakeInference(),
            prediction_callback=prediction_callback,
        )
        gate_probe = DeliveryGateProbe(coordinator.delivery_gate)
        coordinator._delivery_gate = gate_probe
        original_reserve = coordinator.try_reserve_prediction_delivery

        def pause_after_reservation(prediction):
            reserved = original_reserve(prediction)
            if prediction.window_end_sample_index == 0 and reserved:
                reservation_passed.set()
                if not allow_callback_start.wait(timeout=2):
                    raise TimeoutError("test did not release final reservation")
            return reserved

        coordinator.try_reserve_prediction_delivery = pause_after_reservation
        worker.start()
        submit(worker, 0)
        self.assertTrue(reservation_passed.wait(timeout=2))

        def reset_worker():
            reset_started.set()
            worker.reset()
            reset_finished.set()

        reset_thread = threading.Thread(target=reset_worker)
        reset_thread.start()
        self.assertTrue(reset_started.wait(timeout=2))
        self.assertTrue(gate_probe.contended.wait(timeout=2))
        self.assertFalse(reset_finished.is_set())
        allow_callback_start.set()
        self.assertTrue(callback_entered.wait(timeout=2))
        self.assertFalse(reset_finished.is_set())
        callback_release.set()

        prediction = delivered.get(timeout=2)
        self.assertTrue(reset_finished.wait(timeout=2))
        reset_thread.join(timeout=1)
        worker.stop()
        self.assertFalse(reset_thread.is_alive())
        self.assertEqual(prediction.window_end_sample_index, 0)
        self.assertIsNone(coordinator.newest_processed_sample_index)

    def test_shutdown_attempt_after_reservation_waits_for_callback_completion(self):
        callback_entered = threading.Event()
        callback_release = threading.Event()
        reservation_passed = threading.Event()
        allow_callback_start = threading.Event()
        stop_started = threading.Event()
        stop_finished = threading.Event()
        delivered = queue.Queue()

        def prediction_callback(prediction):
            callback_entered.set()
            if not callback_release.wait(timeout=2):
                raise TimeoutError("test callback was not released")
            delivered.put(prediction)

        worker, coordinator, _extractor = make_worker(
            FakeInference(),
            prediction_callback=prediction_callback,
        )
        gate_probe = DeliveryGateProbe(coordinator.delivery_gate)
        coordinator._delivery_gate = gate_probe
        original_reserve = coordinator.try_reserve_prediction_delivery

        def pause_after_reservation(prediction):
            reserved = original_reserve(prediction)
            if prediction.window_end_sample_index == 0 and reserved:
                reservation_passed.set()
                if not allow_callback_start.wait(timeout=2):
                    raise TimeoutError("test did not release final reservation")
            return reserved

        coordinator.try_reserve_prediction_delivery = pause_after_reservation
        worker.start()
        submit(worker, 0)
        self.assertTrue(reservation_passed.wait(timeout=2))

        def stop_worker():
            stop_started.set()
            worker.stop()
            stop_finished.set()

        stop_thread = threading.Thread(target=stop_worker)
        stop_thread.start()
        self.assertTrue(stop_started.wait(timeout=2))
        self.assertTrue(gate_probe.contended.wait(timeout=2))
        self.assertFalse(stop_finished.is_set())
        allow_callback_start.set()
        self.assertTrue(callback_entered.wait(timeout=2))
        self.assertFalse(stop_finished.is_set())
        callback_release.set()

        prediction = delivered.get(timeout=2)
        self.assertTrue(stop_finished.wait(timeout=2))
        stop_thread.join(timeout=1)
        self.assertFalse(stop_thread.is_alive())
        self.assertEqual(prediction.window_end_sample_index, 0)
        self.assertFalse(worker.is_alive)

    def test_reset_between_preflight_and_delivery_invalidates_old_generation(self):
        delivered = queue.Queue()
        worker, coordinator, _extractor = make_worker(
            FakeInference(),
            prediction_callback=delivered.put,
        )
        preflight_passed = threading.Event()
        allow_delivery_attempt = threading.Event()
        original_preflight = coordinator.prediction_is_current

        def pause_after_preflight(prediction):
            current = original_preflight(prediction)
            if prediction.window_end_sample_index == 0 and current:
                preflight_passed.set()
                if not allow_delivery_attempt.wait(timeout=2):
                    raise TimeoutError("test did not release preflight")
            return current

        coordinator.prediction_is_current = pause_after_preflight
        worker.start()
        submit(worker, 0)
        self.assertTrue(preflight_passed.wait(timeout=2))

        worker.reset()
        submit(worker, 100)
        allow_delivery_attempt.set()

        current_prediction = delivered.get(timeout=2)
        worker.stop()

        self.assertEqual(current_prediction.window_end_sample_index, 100)
        self.assertTrue(delivered.empty())

    def test_shutdown_between_preflight_and_delivery_suppresses_callback(self):
        delivered = queue.Queue()
        worker, coordinator, _extractor = make_worker(
            FakeInference(),
            prediction_callback=delivered.put,
        )
        preflight_passed = threading.Event()
        allow_delivery_attempt = threading.Event()
        original_preflight = coordinator.prediction_is_current

        def pause_after_preflight(prediction):
            current = original_preflight(prediction)
            if prediction.window_end_sample_index == 0 and current:
                preflight_passed.set()
                if not allow_delivery_attempt.wait(timeout=2):
                    raise TimeoutError("test did not release preflight")
            return current

        coordinator.prediction_is_current = pause_after_preflight
        worker.start()
        submit(worker, 0)
        self.assertTrue(preflight_passed.wait(timeout=2))

        stop_finished = threading.Event()
        stop_thread = threading.Thread(
            target=lambda: (worker.stop(), stop_finished.set())
        )
        stop_thread.start()
        with worker._condition:
            self.assertTrue(
                worker._condition.wait_for(lambda: worker._stopping, timeout=2)
            )
        allow_delivery_attempt.set()

        self.assertTrue(stop_finished.wait(timeout=2))
        stop_thread.join(timeout=1)
        self.assertFalse(stop_thread.is_alive())
        self.assertTrue(delivered.empty())

    def test_prediction_callback_can_reentrantly_submit_without_deadlock(self):
        delivered_indices = []
        second_prediction_delivered = threading.Event()
        worker_holder = {}

        def prediction_callback(prediction):
            delivered_indices.append(prediction.window_end_sample_index)
            if prediction.window_end_sample_index == 0:
                submit(worker_holder["worker"], 1)
            else:
                second_prediction_delivered.set()

        worker, _coordinator, _extractor = make_worker(
            FakeInference(),
            prediction_callback=prediction_callback,
        )
        worker_holder["worker"] = worker
        worker.start()
        submit(worker, 0)

        self.assertTrue(second_prediction_delivered.wait(timeout=2))
        worker.stop()
        self.assertEqual(delivered_indices, [0, 1])

    def test_reset_discards_queued_and_inflight_old_sequence_predictions(self):
        predictions = queue.Queue()
        inference = FakeInference(block_first=True)
        worker, _coordinator, extractor = make_worker(
            inference,
            prediction_callback=predictions.put,
            queue_capacity=2,
        )
        worker.start()
        submit(worker, 0)
        self.assertTrue(inference.entered.wait(timeout=2))
        submit(worker, 1)

        worker.reset()
        self.assertEqual(extractor.reset_count, 1)
        submit(worker, 100)
        inference.release.set()
        prediction = predictions.get(timeout=2)
        worker.stop()

        self.assertEqual(prediction.window_end_sample_index, 100)
        self.assertEqual(
            [call["sample_index"] for call in inference.calls],
            [0, 100],
        )
        self.assertIsNone(inference.calls[0]["previous_frame"])
        self.assertIsNone(inference.calls[1]["previous_frame"])
        self.assertTrue(predictions.empty())

    def test_direct_coordinator_reset_invalidates_worker_queue_and_inflight_result(self):
        predictions = queue.Queue()
        inference = FakeInference(block_first=True)
        worker, coordinator, _extractor = make_worker(
            inference,
            prediction_callback=predictions.put,
            queue_capacity=2,
        )
        worker.start()
        submit(worker, 0)
        self.assertTrue(inference.entered.wait(timeout=2))
        submit(worker, 1)

        coordinator.reset()
        self.assertEqual(worker.pending_window_count, 0)
        submit(worker, 100)
        inference.release.set()
        prediction = predictions.get(timeout=2)
        worker.stop()

        self.assertEqual(prediction.window_end_sample_index, 100)
        self.assertEqual(
            [call["sample_index"] for call in inference.calls],
            [0, 100],
        )
        self.assertIsNone(inference.calls[-1]["previous_frame"])
        self.assertTrue(predictions.empty())

    def test_worker_reset_serializes_with_feature_extractor_state(self):
        extractor = LiveISLFeatureExtractor()
        extraction_entered = threading.Event()
        extraction_release = threading.Event()

        def blocked_extraction(
            _results,
            _timestamp,
            _sample_index,
            *,
            mirrored_input=None,
        ):
            extraction_entered.set()
            if not extraction_release.wait(timeout=2):
                raise TimeoutError("test extraction was not released")
            return np.zeros(356, dtype=np.float32)

        extractor._extract_frame = blocked_extraction
        coordinator = LiveISLInferenceCoordinator(
            FakeInference(),
            feature_extractor=extractor,
            window_size=1,
            warmup_frames=1,
        )
        worker = LiveAsyncInferenceWorker(
            coordinator,
            prediction_callback=lambda _prediction: None,
        )
        reset_started = threading.Event()
        reset_finished = threading.Event()

        extraction_thread = threading.Thread(
            target=lambda: extractor.extract_frame(None, 1.0, 0)
        )
        extraction_thread.start()
        self.assertTrue(extraction_entered.wait(timeout=1))

        def reset():
            reset_started.set()
            worker.reset()
            reset_finished.set()

        reset_thread = threading.Thread(target=reset)
        reset_thread.start()
        self.assertTrue(reset_started.wait(timeout=1))
        self.assertFalse(reset_finished.wait(timeout=0.05))
        extraction_release.set()

        self.assertTrue(reset_finished.wait(timeout=1))
        extraction_thread.join(timeout=1)
        reset_thread.join(timeout=1)
        worker.start()
        worker.stop()

    def test_reset_waits_for_active_callback_without_deadlocking_reentrant_submit(self):
        callback_entered = threading.Event()
        callback_release = threading.Event()
        callback_submit_finished = threading.Event()
        reset_finished = threading.Event()
        worker_holder = {}

        def prediction_callback(prediction):
            callback_entered.set()
            if not callback_release.wait(timeout=2):
                raise TimeoutError("test callback was not released")
            if prediction.window_end_sample_index == 0:
                submit(worker_holder["worker"], 1)
                callback_submit_finished.set()

        worker, coordinator, _extractor = make_worker(
            FakeInference(),
            prediction_callback=prediction_callback,
        )
        worker_holder["worker"] = worker
        worker.start()
        submit(worker, 0)
        self.assertTrue(callback_entered.wait(timeout=2))

        reset_started = threading.Event()

        def reset_coordinator():
            reset_started.set()
            coordinator.reset()
            reset_finished.set()

        reset_thread = threading.Thread(target=reset_coordinator)
        reset_thread.start()
        self.assertTrue(reset_started.wait(timeout=2))
        self.assertFalse(reset_finished.is_set())

        callback_release.set()
        self.assertTrue(callback_submit_finished.wait(timeout=2))
        self.assertTrue(reset_finished.wait(timeout=2))
        reset_thread.join(timeout=1)
        worker.stop()

        self.assertTrue(reset_started.is_set())
        self.assertFalse(worker.is_resetting)
        self.assertEqual(coordinator.buffered_sample_indices, ())

    def test_sample_gap_resets_feature_context_and_invalidates_pending_windows(self):
        predictions = queue.Queue()
        inference = FakeInference(block_first=True)
        worker, coordinator, extractor = make_worker(
            inference,
            prediction_callback=predictions.put,
            queue_capacity=2,
        )
        worker.start()
        submit(worker, 0)
        self.assertTrue(inference.entered.wait(timeout=2))
        submit(worker, 1)

        with self.assertRaisesRegex(ValueError, "gap detected"):
            submit(worker, 3)
        self.assertEqual(worker.pending_window_count, 0)
        self.assertGreaterEqual(extractor.reset_count, 2)
        self.assertEqual(coordinator.buffered_sample_indices, ())

        submit(worker, 10)
        inference.release.set()
        prediction = predictions.get(timeout=2)
        worker.stop()

        self.assertEqual(prediction.window_end_sample_index, 10)
        self.assertEqual(
            [call["sample_index"] for call in inference.calls],
            [0, 10],
        )
        self.assertIsNone(inference.calls[-1]["previous_frame"])
        self.assertTrue(predictions.empty())

    def test_worker_reports_inference_exceptions_and_continues(self):
        predictions = queue.Queue()
        errors = queue.Queue()
        worker, _coordinator, _extractor = make_worker(
            FakeInference(fail_first=True),
            prediction_callback=predictions.put,
            error_callback=errors.put,
        )
        worker.start()
        submit(worker, 0)
        error = errors.get(timeout=2)
        self.assertRegex(str(error), "synthetic inference failure")

        submit(worker, 1)
        prediction = predictions.get(timeout=2)
        worker.stop()
        self.assertEqual(prediction.window_end_sample_index, 1)
        self.assertFalse(worker.is_alive)

    def test_prediction_callback_exception_is_reported_without_killing_worker(self):
        errors = queue.Queue()
        delivered = queue.Queue()
        callback_count = 0

        def callback(prediction):
            nonlocal callback_count
            callback_count += 1
            if callback_count == 1:
                raise RuntimeError("synthetic callback failure")
            delivered.put(prediction)

        worker, _coordinator, _extractor = make_worker(
            FakeInference(),
            prediction_callback=callback,
            error_callback=errors.put,
        )
        worker.start()
        submit(worker, 0)
        self.assertRegex(str(errors.get(timeout=2)), "synthetic callback failure")
        submit(worker, 1)
        prediction = delivered.get(timeout=2)
        worker.stop()

        self.assertEqual(prediction.window_end_sample_index, 1)
        self.assertFalse(worker.is_alive)

    def test_second_external_sample_producer_is_rejected(self):
        worker, coordinator, _extractor = make_worker(
            FakeInference(),
            prediction_callback=lambda _prediction: None,
        )
        worker.start()
        submit(worker, 0)
        producer_finished = threading.Event()
        producer_errors = []

        def second_producer():
            try:
                submit(worker, 1)
            except Exception as exc:
                producer_errors.append(exc)
            finally:
                producer_finished.set()

        producer = threading.Thread(target=second_producer)
        producer.start()
        self.assertTrue(producer_finished.wait(timeout=2))
        producer.join(timeout=1)
        worker.stop()

        self.assertFalse(producer.is_alive())
        self.assertEqual(len(producer_errors), 1)
        self.assertIsInstance(
            producer_errors[0],
            ConcurrentFeatureSampleProducerError,
        )
        self.assertEqual(coordinator.newest_processed_sample_index, 0)

    def test_deferred_capacity_fails_closed_without_dropping_buffered_samples(self):
        callback_entered = threading.Event()
        callback_release = threading.Event()
        buffered_samples_processed = threading.Event()
        accepted = []

        def prediction_callback(_prediction):
            callback_entered.set()
            if not callback_release.wait(timeout=2):
                raise TimeoutError("test callback was not released")

        worker, coordinator, _extractor = make_worker(
            FakeInference(),
            prediction_callback=prediction_callback,
            deferred_sample_capacity=2,
        )
        original_accept = coordinator._on_async_sample

        def record_accept(vector, sample_index, timestamp):
            accepted.append((sample_index, timestamp))
            result = original_accept(vector, sample_index, timestamp)
            if sample_index == 2:
                buffered_samples_processed.set()
            return result

        coordinator._on_async_sample = record_accept
        worker.start()
        submit(worker, 0)
        self.assertTrue(callback_entered.wait(timeout=2))
        submit(worker, 1)
        submit(worker, 2)
        self.assertEqual(worker.pending_deferred_sample_count, 2)

        with self.assertRaises(DeferredSampleOverflowError):
            submit(worker, 3)
        self.assertFalse(worker.is_accepting)
        self.assertEqual(worker.pending_deferred_sample_count, 2)

        callback_release.set()
        self.assertTrue(buffered_samples_processed.wait(timeout=2))
        worker.stop()

        self.assertEqual(
            accepted,
            [(0, 1.0), (1, 1.2), (2, 1.4)],
        )
        self.assertEqual(coordinator.newest_processed_sample_index, 2)
        self.assertEqual(worker.pending_deferred_sample_count, 0)
        self.assertEqual(worker.processed_deferred_sample_count, 2)
        self.assertEqual(worker.invalidated_deferred_sample_count, 0)
        self.assertEqual(worker.rejected_deferred_sample_count, 1)
        self.assertEqual(worker.failed_deferred_sample_count, 0)

    def test_copy_failure_rejects_once_and_preserves_pending_samples(self):
        callback_entered = threading.Event()
        callback_release = threading.Event()
        deferred_processed = threading.Event()
        accepted = []

        def prediction_callback(_prediction):
            callback_entered.set()
            if not callback_release.wait(timeout=2):
                raise TimeoutError("test callback was not released")

        worker, coordinator, _extractor = make_worker(
            FakeInference(),
            prediction_callback=prediction_callback,
        )
        original_accept = coordinator._on_async_sample

        def record_accept(vector, sample_index, timestamp):
            accepted.append((sample_index, timestamp))
            result = original_accept(vector, sample_index, timestamp)
            if sample_index == 1:
                deferred_processed.set()
            return result

        coordinator._on_async_sample = record_accept
        worker.start()
        submit(worker, 0)
        self.assertTrue(callback_entered.wait(timeout=2))
        submit(worker, 1)
        live_queue_before_failure = worker._deferred_samples
        pending_before_failure = tuple(live_queue_before_failure)

        copy_error = RuntimeError("synthetic feature copy failure")

        class CopyFailureArray(np.ndarray):
            def copy(self, *args, **kwargs):
                raise copy_error

        failing_vector = feature_vector(2).view(CopyFailureArray)
        with self.assertRaises(RuntimeError) as raised:
            worker.submit_sample(failing_vector, 2, 1.4)

        self.assertIs(raised.exception, copy_error)
        self.assertIs(worker._deferred_samples, live_queue_before_failure)
        self.assertEqual(tuple(worker._deferred_samples), pending_before_failure)
        for actual, expected in zip(worker._deferred_samples, pending_before_failure):
            self.assertIs(actual, expected)
        self.assertEqual(worker.pending_deferred_sample_count, 1)
        self.assertEqual(worker.rejected_deferred_sample_count, 1)
        self.assertEqual(worker.processed_deferred_sample_count, 0)

        callback_release.set()
        self.assertTrue(deferred_processed.wait(timeout=2))
        worker.reset()
        self.assertEqual(accepted, [(0, 1.0), (1, 1.2)])
        self.assertEqual(worker.rejected_deferred_sample_count, 1)
        self.assertEqual(worker.processed_deferred_sample_count, 1)
        self.assertEqual(worker.invalidated_deferred_sample_count, 0)
        worker.stop()
        self.assertEqual(worker.rejected_deferred_sample_count, 1)

    def test_staging_failure_never_publishes_or_processes_candidate(self):
        callback_entered = threading.Event()
        callback_release = threading.Event()
        deferred_processed = threading.Event()
        accepted = []

        def prediction_callback(_prediction):
            callback_entered.set()
            if not callback_release.wait(timeout=2):
                raise TimeoutError("test callback was not released")

        worker, coordinator, _extractor = make_worker(
            FakeInference(),
            prediction_callback=prediction_callback,
        )
        original_accept = coordinator._on_async_sample

        def record_accept(vector, sample_index, timestamp):
            accepted.append((sample_index, timestamp))
            result = original_accept(vector, sample_index, timestamp)
            if sample_index == 2:
                deferred_processed.set()
            return result

        coordinator._on_async_sample = record_accept
        worker.start()
        submit(worker, 0)
        self.assertTrue(callback_entered.wait(timeout=2))
        submit(worker, 1)
        submit(worker, 2)
        live_queue_before_failure = worker._deferred_samples
        pending_before_failure = tuple(live_queue_before_failure)
        self.assertEqual(
            [sample.sample_index for sample in pending_before_failure],
            [1, 2],
        )
        append_error = RuntimeError("synthetic staged queue append failure")
        staged_queues = []

        class AppendAndRollbackFailDeque(deque):
            def append(self, item):
                super().append(item)
                raise append_error

            def pop(self):
                raise AssertionError("staged queues must never be rolled back")

        def make_staged_queue(items):
            staged = AppendAndRollbackFailDeque(items)
            staged_queues.append(staged)
            return staged

        with patch(
            "training.isl_lstm.live_async_inference.deque",
            side_effect=make_staged_queue,
        ):
            with self.assertRaises(RuntimeError) as raised:
                submit(worker, 3)

        self.assertIs(raised.exception, append_error)
        self.assertIs(worker._deferred_samples, live_queue_before_failure)
        self.assertEqual(tuple(worker._deferred_samples), pending_before_failure)
        self.assertEqual(
            [sample.sample_index for sample in worker._deferred_samples],
            [1, 2],
        )
        for actual, expected in zip(worker._deferred_samples, pending_before_failure):
            self.assertIs(actual, expected)
        self.assertEqual(len(staged_queues), 1)
        self.assertEqual(len(staged_queues[0]), 3)
        self.assertEqual(staged_queues[0][-1].sample_index, 3)
        self.assertEqual(worker.pending_deferred_sample_count, 2)
        self.assertEqual(worker.rejected_deferred_sample_count, 1)
        self.assertEqual(worker.processed_deferred_sample_count, 0)

        callback_release.set()
        self.assertTrue(deferred_processed.wait(timeout=2))
        self.assertEqual(accepted, [(0, 1.0), (1, 1.2), (2, 1.4)])
        self.assertNotIn((3, 1.6), accepted)
        self.assertEqual(worker.rejected_deferred_sample_count, 1)
        self.assertEqual(worker.processed_deferred_sample_count, 2)
        self.assertEqual(worker.invalidated_deferred_sample_count, 0)
        self.assertEqual(worker.pending_deferred_sample_count, 0)
        worker.reset()
        submit(worker, 0)
        worker.stop()
        self.assertEqual(accepted, [(0, 1.0), (1, 1.2), (2, 1.4), (0, 1.0)])
        self.assertEqual(worker.rejected_deferred_sample_count, 1)

    def test_rejected_accounting_failure_fails_worker_closed(self):
        callback_entered = threading.Event()
        callback_release = threading.Event()
        callback_finished = threading.Event()
        accepted = []

        def prediction_callback(_prediction):
            callback_entered.set()
            if not callback_release.wait(timeout=2):
                raise TimeoutError("test callback was not released")
            callback_finished.set()

        worker, coordinator, _extractor = make_worker(
            FakeInference(),
            prediction_callback=prediction_callback,
        )
        original_accept = coordinator._on_async_sample

        def record_accept(vector, sample_index, timestamp):
            accepted.append((sample_index, timestamp))
            return original_accept(vector, sample_index, timestamp)

        coordinator._on_async_sample = record_accept
        worker.start()
        submit(worker, 0)
        self.assertTrue(callback_entered.wait(timeout=2))
        submit(worker, 1)
        submit(worker, 2)
        live_queue_before_failure = worker._deferred_samples
        pending_before_failure = tuple(live_queue_before_failure)
        append_error = RuntimeError("synthetic staged queue append failure")
        accounting_error = RuntimeError("synthetic rejected-counter failure")
        staged_queues = []

        class AppendAndRollbackFailDeque(deque):
            def append(self, item):
                super().append(item)
                raise append_error

            def pop(self):
                raise AssertionError("staged queues must never be rolled back")

        class FailingCounter:
            def __add__(self, _other):
                raise accounting_error

        def make_staged_queue(items):
            staged = AppendAndRollbackFailDeque(items)
            staged_queues.append(staged)
            return staged

        worker._rejected_deferred_sample_count = FailingCounter()
        with patch(
            "training.isl_lstm.live_async_inference.deque",
            side_effect=make_staged_queue,
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "rejected-sample accounting failed",
            ) as raised:
                submit(worker, 3)

        self.assertIs(raised.exception.__cause__, append_error)
        self.assertIs(append_error.__cause__, accounting_error)
        self.assertIs(worker._deferred_samples, live_queue_before_failure)
        self.assertEqual(tuple(worker._deferred_samples), pending_before_failure)
        for actual, expected in zip(worker._deferred_samples, pending_before_failure):
            self.assertIs(actual, expected)
        self.assertEqual(len(staged_queues), 1)
        self.assertEqual(len(staged_queues[0]), 3)
        self.assertEqual(staged_queues[0][-1].sample_index, 3)
        self.assertIsNone(worker.rejected_deferred_sample_count)
        self.assertFalse(worker.is_accepting)

        callback_release.set()
        self.assertTrue(callback_finished.wait(timeout=2))
        wait_for(lambda: not worker._delivery_active)
        self.assertEqual(accepted, [(0, 1.0)])
        self.assertEqual(tuple(worker._deferred_samples), pending_before_failure)
        self.assertNotIn((3, 1.6), accepted)

        worker.reset()
        self.assertEqual(worker.pending_deferred_sample_count, 0)
        self.assertFalse(worker.is_accepting)
        with self.assertRaisesRegex(RuntimeError, "rejected-sample accounting failed"):
            submit(worker, 4)

        worker.stop()
        with self.assertRaisesRegex(RuntimeError, "rejected-sample accounting failed"):
            submit(worker, 5)

    def test_reset_explicitly_invalidates_pending_deferred_samples(self):
        callback_entered = threading.Event()
        allow_reset = threading.Event()
        reset_finished = threading.Event()
        accepted = []
        worker_holder = {}

        def prediction_callback(_prediction):
            callback_entered.set()
            if not allow_reset.wait(timeout=2):
                raise TimeoutError("test did not request callback reset")
            worker_holder["worker"].reset()
            reset_finished.set()

        worker, coordinator, _extractor = make_worker(
            FakeInference(),
            prediction_callback=prediction_callback,
        )
        worker_holder["worker"] = worker
        original_accept = coordinator._on_async_sample

        def record_accept(vector, sample_index, timestamp):
            accepted.append((sample_index, timestamp))
            return original_accept(vector, sample_index, timestamp)

        coordinator._on_async_sample = record_accept
        worker.start()
        submit(worker, 0)
        self.assertTrue(callback_entered.wait(timeout=2))
        submit(worker, 1)
        submit(worker, 2)
        self.assertEqual(worker.pending_deferred_sample_count, 2)
        allow_reset.set()
        self.assertTrue(reset_finished.wait(timeout=2))

        self.assertEqual(accepted, [(0, 1.0)])
        self.assertEqual(worker.discarded_deferred_sample_count, 2)
        self.assertEqual(worker.invalidated_deferred_sample_count, 2)
        self.assertEqual(worker.processed_deferred_sample_count, 0)
        self.assertEqual(worker.rejected_deferred_sample_count, 0)
        self.assertEqual(worker.failed_deferred_sample_count, 0)
        self.assertEqual(worker.pending_deferred_sample_count, 0)
        worker.reset()
        self.assertEqual(worker.invalidated_deferred_sample_count, 2)
        self.assertEqual(coordinator.buffered_sample_indices, ())
        worker.stop()
        worker.stop()
        self.assertEqual(worker.invalidated_deferred_sample_count, 2)

    def test_shutdown_drains_pending_deferred_samples_once_in_order(self):
        callback_entered = threading.Event()
        allow_shutdown = threading.Event()
        shutdown_returned = threading.Event()
        processed_all = threading.Event()
        accepted = []
        worker_holder = {}

        def prediction_callback(_prediction):
            callback_entered.set()
            if not allow_shutdown.wait(timeout=2):
                raise TimeoutError("test did not request callback shutdown")
            worker_holder["worker"].stop()
            shutdown_returned.set()

        worker, coordinator, _extractor = make_worker(
            FakeInference(),
            prediction_callback=prediction_callback,
        )
        worker_holder["worker"] = worker
        original_accept = coordinator._on_async_sample

        def record_accept(vector, sample_index, timestamp):
            accepted.append((sample_index, timestamp))
            result = original_accept(vector, sample_index, timestamp)
            if sample_index == 2:
                processed_all.set()
            return result

        coordinator._on_async_sample = record_accept
        worker.start()
        submit(worker, 0)
        self.assertTrue(callback_entered.wait(timeout=2))
        submit(worker, 1)
        submit(worker, 2)
        allow_shutdown.set()
        self.assertTrue(shutdown_returned.wait(timeout=2))
        self.assertTrue(processed_all.wait(timeout=2))
        worker.join(timeout=2)

        self.assertFalse(worker.is_alive)
        self.assertEqual(
            accepted,
            [(0, 1.0), (1, 1.2), (2, 1.4)],
        )
        self.assertEqual(worker.discarded_deferred_sample_count, 0)
        self.assertEqual(worker.processed_deferred_sample_count, 2)
        self.assertEqual(worker.invalidated_deferred_sample_count, 0)
        self.assertEqual(worker.rejected_deferred_sample_count, 0)
        self.assertEqual(worker.failed_deferred_sample_count, 0)
        self.assertEqual(worker.pending_deferred_sample_count, 0)
        worker.stop()
        self.assertEqual(worker.processed_deferred_sample_count, 2)

    def test_deferred_drain_failure_counts_failed_and_invalidates_remaining(self):
        callback_entered = threading.Event()
        callback_release = threading.Event()
        error_reported = threading.Event()
        errors = []

        def prediction_callback(_prediction):
            callback_entered.set()
            if not callback_release.wait(timeout=2):
                raise TimeoutError("test callback was not released")

        def report_error(error):
            errors.append(error)
            error_reported.set()

        worker, coordinator, _extractor = make_worker(
            FakeInference(),
            prediction_callback=prediction_callback,
            error_callback=report_error,
        )
        original_accept = coordinator._on_async_sample
        attempted = []

        def fail_second_sample(vector, sample_index, timestamp):
            attempted.append(sample_index)
            if sample_index == 1:
                raise RuntimeError("synthetic deferred sample failure")
            return original_accept(vector, sample_index, timestamp)

        coordinator._on_async_sample = fail_second_sample
        worker.start()
        submit(worker, 0)
        self.assertTrue(callback_entered.wait(timeout=2))
        submit(worker, 1)
        submit(worker, 2)
        submit(worker, 3)
        self.assertEqual(worker.pending_deferred_sample_count, 3)

        callback_release.set()
        self.assertTrue(error_reported.wait(timeout=2))
        worker.stop()

        self.assertEqual(attempted, [0, 1])
        self.assertRegex(str(errors[0]), "synthetic deferred sample failure")
        self.assertEqual(worker.processed_deferred_sample_count, 0)
        self.assertEqual(worker.failed_deferred_sample_count, 1)
        self.assertEqual(worker.invalidated_deferred_sample_count, 2)
        self.assertEqual(worker.rejected_deferred_sample_count, 0)
        self.assertEqual(worker.pending_deferred_sample_count, 0)

    def test_shutdown_discards_pending_results_and_rejects_submissions(self):
        predictions = queue.Queue()
        inference = FakeInference(block_first=True)
        worker, _coordinator, _extractor = make_worker(
            inference,
            prediction_callback=predictions.put,
            queue_capacity=2,
        )
        worker.start()
        submit(worker, 0)
        self.assertTrue(inference.entered.wait(timeout=2))
        submit(worker, 1)

        stopped = threading.Event()
        stop_thread = threading.Thread(target=lambda: (worker.stop(), stopped.set()))
        stop_thread.start()
        wait_for(lambda: not worker.is_accepting)
        with self.assertRaisesRegex(RuntimeError, "not accepting"):
            submit(worker, 2)
        inference.release.set()
        self.assertTrue(stopped.wait(timeout=2))
        stop_thread.join(timeout=1)
        worker.join(timeout=1)

        self.assertFalse(worker.is_alive)
        self.assertTrue(predictions.empty())
        self.assertEqual([call["sample_index"] for call in inference.calls], [0])

    def test_shutdown_waits_for_an_active_prediction_callback(self):
        callback_entered = threading.Event()
        callback_release = threading.Event()
        stopped = threading.Event()

        def prediction_callback(_prediction):
            callback_entered.set()
            callback_release.wait(timeout=2)

        worker, _coordinator, _extractor = make_worker(
            FakeInference(),
            prediction_callback=prediction_callback,
        )
        worker.start()
        submit(worker, 0)
        self.assertTrue(callback_entered.wait(timeout=2))

        stop_started = threading.Event()

        def stop_worker():
            stop_started.set()
            worker.stop()
            stopped.set()

        stop_thread = threading.Thread(
            target=stop_worker
        )
        stop_thread.start()
        self.assertTrue(stop_started.wait(timeout=2))
        self.assertFalse(stopped.is_set())

        callback_release.set()
        self.assertTrue(stopped.wait(timeout=2))
        stop_thread.join(timeout=1)
        self.assertFalse(worker.is_alive)


if __name__ == "__main__":
    unittest.main()

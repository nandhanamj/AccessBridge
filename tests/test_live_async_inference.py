"""Synthetic tests for the single-worker live ISL inference queue."""

from __future__ import annotations

import queue
import threading
import time
import unittest

import numpy as np

from preprocessing.features.live_isl_feature_extractor import LiveISLFeatureExtractor
from training.isl_lstm.live_async_inference import LiveAsyncInferenceWorker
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


class FakeInference:
    def __init__(self, *, block_first=False, fail_first=False):
        self.block_first = block_first
        self.fail_first = fail_first
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = []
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
        delivered = [predictions.get(timeout=2) for _ in range(3)]
        worker.stop()

        self.assertEqual(
            [item.window_end_sample_index for item in delivered],
            [0, 1, 2],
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
        self.assertTrue(inference.entered.wait(timeout=2))
        submit(worker, 1)
        submit(worker, 2)

        self.assertEqual(worker.pending_window_count, 1)
        self.assertEqual(worker.dropped_window_count, 1)
        self.assertEqual(coordinator.newest_processed_sample_index, 2)

        inference.release.set()
        delivered = [predictions.get(timeout=2) for _ in range(2)]
        submit(worker, 3)
        delivered.append(predictions.get(timeout=2))
        worker.stop()

        self.assertEqual(
            [item.window_end_sample_index for item in delivered],
            [0, 1, 3],
        )
        self.assertEqual(
            [call["previous_sample_index"] for call in inference.calls],
            [None, 0, 2],
        )
        self.assertEqual(inference.max_active_calls, 1)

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
        callback_errors = queue.Queue()
        reset_finished = threading.Event()
        worker_holder = {}

        def prediction_callback(_prediction):
            callback_entered.set()
            if not callback_release.wait(timeout=2):
                raise TimeoutError("test callback was not released")
            try:
                submit(worker_holder["worker"], 99)
            except RuntimeError as exc:
                callback_errors.put(exc)

        worker, coordinator, _extractor = make_worker(
            FakeInference(),
            prediction_callback=prediction_callback,
        )
        worker_holder["worker"] = worker
        worker.start()
        submit(worker, 0)
        self.assertTrue(callback_entered.wait(timeout=2))

        reset_thread = threading.Thread(
            target=lambda: (coordinator.reset(), reset_finished.set())
        )
        reset_thread.start()
        wait_for(lambda: worker.is_resetting)
        self.assertFalse(reset_finished.is_set())

        callback_release.set()
        self.assertTrue(reset_finished.wait(timeout=2))
        reset_thread.join(timeout=1)
        worker.stop()

        self.assertRegex(str(callback_errors.get(timeout=1)), "during reset")
        self.assertFalse(worker.is_resetting)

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

        stop_thread = threading.Thread(
            target=lambda: (worker.stop(), stopped.set())
        )
        stop_thread.start()
        wait_for(lambda: not worker.is_accepting)
        self.assertFalse(stopped.is_set())

        callback_release.set()
        self.assertTrue(stopped.wait(timeout=2))
        stop_thread.join(timeout=1)
        self.assertFalse(worker.is_alive)


if __name__ == "__main__":
    unittest.main()

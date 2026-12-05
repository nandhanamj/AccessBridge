"""Synthetic tests for webcam-to-LSTM live coordination."""

from __future__ import annotations

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from preprocessing.video.live_isl_webcam import LiveISLWebcamSession
from preprocessing.video.live_camera_capture import CapturedFrame
from training.isl_lstm.live_coordinator import (
    ConcurrentSampleProducerError,
    CoordinatorSubmissionBusyError,
    CoordinatedPrediction,
    LiveISLInferenceCoordinator,
)
from training.isl_lstm.live_inference import LivePrediction


def feature_vector(index: int, *, motion: bool = False) -> np.ndarray:
    vector = np.zeros(356, dtype=np.float32)
    vector[0] = np.float32(index / 100.0)
    vector[182:185] = 1.0
    if motion:
        vector[185:188] = 0.1
        vector[353] = 1.0
    return vector


class FakeInference:
    def __init__(self, on_predict=None):
        self.result = LivePrediction("GLOSS", 0.75, 0, np.asarray([0.75, 0.25], np.float32))
        self.calls = []
        self.on_predict = on_predict
        self.active_calls = 0
        self.max_active_calls = 0

    def predict(
        self,
        features,
        *,
        previous_frame=None,
        previous_sample_index=None,
        first_sample_index=None,
    ):
        self.active_calls += 1
        self.max_active_calls = max(self.max_active_calls, self.active_calls)
        self.calls.append(
            {
                "features": features.copy(),
                "previous_frame": (
                    None if previous_frame is None else previous_frame.copy()
                ),
                "previous_sample_index": previous_sample_index,
                "first_sample_index": first_sample_index,
            }
        )
        try:
            if self.on_predict is not None:
                self.on_predict()
            return self.result
        finally:
            self.active_calls -= 1


class FakeCamera:
    def __init__(self, frames):
        self.frames = list(frames)
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def release(self):
        self.released = True


class FakeHolistic:
    def __init__(self):
        self.closed = False

    def process(self, _rgb):
        return SimpleNamespace(
            pose_landmarks=None,
            left_hand_landmarks=None,
            right_hand_landmarks=None,
        )

    def close(self):
        self.closed = True


class FakeFeatureExtractor:
    def __init__(self):
        self.reset_count = 0
        self._has_previous = False
        self.mirrored_inputs = []
        self.state_lock = threading.RLock()

    def reset(self):
        with self.state_lock:
            self.reset_count += 1
            self._has_previous = False

    def extract_frame(self, _results, _timestamp, sample_index, *, mirrored_input):
        self.mirrored_inputs.append(mirrored_input)
        vector = feature_vector(sample_index, motion=self._has_previous)
        self._has_previous = True
        return vector


def make_coordinator(inference, **kwargs):
    extractor = FakeFeatureExtractor()
    coordinator = LiveISLInferenceCoordinator(
        inference,
        feature_extractor=extractor,
        **kwargs,
    )
    return coordinator, extractor


class LiveISLInferenceCoordinatorTests(unittest.TestCase):
    def test_synchronous_submission_fails_closed_in_reset_lock_inversion(self):
        coordinator, extractor = make_coordinator(
            FakeInference(),
            window_size=1,
            warmup_frames=1,
        )
        gate_owned = threading.Event()
        reset_finished = threading.Event()
        reset_errors = []

        def reset_while_gate_owned():
            coordinator.delivery_gate.acquire()
            gate_owned.set()
            try:
                coordinator.reset()
            except Exception as exc:
                reset_errors.append(exc)
            finally:
                coordinator.delivery_gate.release()
                reset_finished.set()

        extractor.state_lock.acquire()
        reset_thread = threading.Thread(target=reset_while_gate_owned)
        reset_thread.start()
        try:
            self.assertTrue(gate_owned.wait(timeout=2))
            with self.assertRaises(CoordinatorSubmissionBusyError):
                coordinator.on_sample(feature_vector(0), 0, 1.0)
        finally:
            extractor.state_lock.release()

        self.assertTrue(reset_finished.wait(timeout=2))
        reset_thread.join(timeout=1)
        self.assertFalse(reset_thread.is_alive())
        self.assertEqual(reset_errors, [])
        self.assertEqual(coordinator.buffered_sample_indices, ())

    def test_synchronous_coordinator_rejects_a_second_sample_producer(self):
        coordinator, _extractor = make_coordinator(
            FakeInference(),
            window_size=2,
            warmup_frames=2,
        )
        coordinator.on_sample(feature_vector(0), 0, 1.0)
        producer_finished = threading.Event()
        producer_errors = []

        def submit_from_second_producer():
            try:
                coordinator.on_sample(feature_vector(1), 1, 1.2)
            except Exception as exc:
                producer_errors.append(exc)
            finally:
                producer_finished.set()

        producer = threading.Thread(target=submit_from_second_producer)
        producer.start()
        self.assertTrue(producer_finished.wait(timeout=2))
        producer.join(timeout=1)

        self.assertFalse(producer.is_alive())
        self.assertEqual(len(producer_errors), 1)
        self.assertIsInstance(producer_errors[0], ConcurrentSampleProducerError)
        self.assertEqual(coordinator.newest_processed_sample_index, 0)

    def test_warmup_and_inference_interval_schedule_predictions(self):
        inference = FakeInference()
        delivered = []
        coordinator, _extractor = make_coordinator(
            inference,
            prediction_callback=delivered.append,
            window_size=4,
            warmup_frames=2,
            inference_interval_seconds=0.5,
        )
        self.assertIsNone(coordinator.on_sample(feature_vector(0), 0, 1.0))
        first_result = coordinator.on_sample(feature_vector(1), 1, 1.2)
        self.assertIsInstance(first_result, CoordinatedPrediction)
        self.assertIs(first_result.prediction, inference.result)
        self.assertEqual(first_result.window_end_sample_index, 1)
        self.assertEqual(delivered, [first_result])
        self.assertEqual(len(inference.calls), 1)

        self.assertIsNone(coordinator.on_sample(feature_vector(2), 2, 1.4))
        self.assertEqual(len(inference.calls), 1)
        self.assertEqual(len(delivered), 1)
        self.assertIsNone(coordinator.on_sample(feature_vector(3), 3, 1.6))
        second_result = coordinator.on_sample(feature_vector(4), 4, 1.8)
        self.assertIsInstance(second_result, CoordinatedPrediction)
        self.assertIs(second_result.prediction, inference.result)
        self.assertEqual(len(inference.calls), 2)
        self.assertEqual(delivered[-1], second_result)

    def test_prediction_sample_index_identifies_stale_results(self):
        coordinator, _extractor = make_coordinator(
            FakeInference(),
            window_size=1,
            warmup_frames=1,
            inference_interval_seconds=0.1,
        )
        prediction = coordinator.on_sample(feature_vector(4), 4, 1.0)
        self.assertIsNotNone(prediction)
        assert prediction is not None
        self.assertEqual(prediction.window_end_sample_index, 4)
        self.assertFalse(prediction.is_stale(4))
        self.assertTrue(prediction.is_stale(5))
        self.assertEqual(coordinator.newest_processed_sample_index, 4)

    def test_current_and_older_predictions_use_newest_same_generation_sample(self):
        coordinator, _extractor = make_coordinator(
            FakeInference(),
            window_size=1,
            warmup_frames=1,
            inference_interval_seconds=0.1,
        )
        older = coordinator.on_sample(feature_vector(4), 4, 1.0)
        assert older is not None
        coordinator.on_sample(feature_vector(5), 5, 1.21)

        self.assertTrue(older.is_stale(coordinator.newest_processed_sample_index))
        current = coordinator.on_sample(feature_vector(6), 6, 1.42)
        assert current is not None
        self.assertFalse(current.is_stale(coordinator.newest_processed_sample_index))

    def test_window_keeps_order_and_caps_at_configured_maximum(self):
        inference = FakeInference()
        coordinator, _extractor = make_coordinator(
            inference,
            window_size=3,
            warmup_frames=3,
            inference_interval_seconds=100.0,
        )
        for index in range(6):
            coordinator.on_sample(feature_vector(index), index, float(index + 1))

        self.assertEqual(coordinator.buffered_sample_indices, (3, 4, 5))
        np.testing.assert_array_equal(
            inference.calls[0]["features"][:, 0],
            np.asarray([0.0, 0.01, 0.02], dtype=np.float32),
        )

    def test_rolling_window_passes_exact_predecessor_and_indices(self):
        inference = FakeInference()
        coordinator, _extractor = make_coordinator(
            inference,
            window_size=2,
            warmup_frames=2,
            inference_interval_seconds=0.1,
        )
        for index in range(4):
            coordinator.on_sample(feature_vector(index), index, index * 0.2 + 1.0)

        self.assertEqual(coordinator.buffered_sample_indices, (2, 3))
        self.assertEqual(len(inference.calls), 3)
        rolling_call = inference.calls[-1]
        np.testing.assert_array_equal(
            rolling_call["features"][:, 0],
            np.asarray([0.02, 0.03], dtype=np.float32),
        )
        self.assertEqual(rolling_call["previous_frame"][0], np.float32(0.01))
        self.assertEqual(rolling_call["previous_sample_index"], 1)
        self.assertEqual(rolling_call["first_sample_index"], 2)

    def test_sample_index_gap_resets_and_rejects_instead_of_joining(self):
        inference = FakeInference()
        coordinator, extractor = make_coordinator(
            inference,
            window_size=2,
            warmup_frames=2,
        )
        coordinator.on_sample(feature_vector(0), 0, 1.0)
        with self.assertRaisesRegex(ValueError, "gap detected"):
            coordinator.on_sample(feature_vector(2), 2, 1.4)
        self.assertEqual(coordinator.buffered_sample_indices, ())
        self.assertEqual(inference.calls, [])
        self.assertGreaterEqual(extractor.reset_count, 1)

        self.assertIsNone(coordinator.on_sample(feature_vector(3), 3, 1.6))
        result = coordinator.on_sample(feature_vector(4), 4, 1.8)
        self.assertIs(result.prediction, inference.result)

    def test_reset_clears_buffer_predecessor_continuity_and_schedule(self):
        inference = FakeInference()
        coordinator, extractor = make_coordinator(
            inference,
            window_size=1,
            warmup_frames=1,
            inference_interval_seconds=10.0,
        )
        coordinator.on_sample(feature_vector(10), 10, 5.0)
        self.assertEqual(len(inference.calls), 1)
        coordinator.on_sample(feature_vector(11), 11, 6.0)

        coordinator.reset()
        self.assertEqual(coordinator.buffered_sample_indices, ())
        self.assertGreaterEqual(extractor.reset_count, 1)
        first_after_reset = extractor.extract_frame(
            None,
            6.1,
            20,
            mirrored_input=True,
        )
        np.testing.assert_array_equal(first_after_reset[185:], np.zeros(171, np.float32))
        result = coordinator.on_sample(first_after_reset, 20, 0.0)
        self.assertIs(result.prediction, inference.result)
        self.assertEqual(len(inference.calls), 2)
        self.assertIsNone(inference.calls[-1]["previous_frame"])
        self.assertIsNone(inference.calls[-1]["previous_sample_index"])

    def test_no_overlapping_inference_calls(self):
        coordinator = None

        def reenter():
            coordinator.on_sample(feature_vector(1), 1, 1.2)

        inference = FakeInference(on_predict=reenter)
        coordinator, _extractor = make_coordinator(
            inference,
            window_size=1,
            warmup_frames=1,
            inference_interval_seconds=0.1,
        )
        result = coordinator.on_sample(feature_vector(0), 0, 1.0)
        self.assertIsNone(result)
        self.assertEqual(len(inference.calls), 1)
        self.assertEqual(inference.max_active_calls, 1)
        self.assertEqual(coordinator.buffered_sample_indices, (1,))

    def test_invalid_or_incomplete_windows_do_not_infer(self):
        inference = FakeInference()
        coordinator, _extractor = make_coordinator(
            inference,
            window_size=3,
            warmup_frames=2,
        )
        with self.assertRaisesRegex(ValueError, "shape"):
            coordinator.on_sample(np.zeros((355,), dtype=np.float32), 0, 1.0)
        with self.assertRaisesRegex(ValueError, "start with zero motion"):
            coordinator.on_sample(feature_vector(0, motion=True), 0, 1.0)
        self.assertIsNone(coordinator.on_sample(feature_vector(0), 0, 1.0))
        self.assertEqual(inference.calls, [])

    def test_webcam_hands_actual_sample_metadata_to_coordinator(self):
        inference = FakeInference()
        delivered = []
        extractor = FakeFeatureExtractor()
        coordinator = LiveISLInferenceCoordinator(
            inference,
            feature_extractor=extractor,
            prediction_callback=delivered.append,
            window_size=2,
            warmup_frames=2,
            inference_interval_seconds=0.1,
        )
        frames = [np.zeros((4, 4, 3), dtype=np.uint8) for _ in range(3)]
        holistic = FakeHolistic()
        cv2 = SimpleNamespace(
            flip=lambda frame, _direction: frame,
            cvtColor=lambda frame, _conversion: frame,
            COLOR_BGR2RGB=1,
        )
        captured_frames = [
            CapturedFrame(frame, frame_id, timestamp, 0)
            for frame_id, (frame, timestamp) in enumerate(
                zip(frames, (1.0, 1.21, 1.42))
            )
        ]
        capture_state = {"stopped": False}

        class Frames:
            def get(self, timeout=None):
                del timeout
                return captured_frames.pop(0) if captured_frames else None

        class CaptureStub:
            frames = Frames()

            def start(self):
                return None

            def request_stop(self):
                capture_state["stopped"] = True

            def check_error(self):
                return (
                    "synthetic camera read failure"
                    if not captured_frames
                    else None
                )

            @property
            def is_alive(self):
                return bool(captured_frames)

        capture_stub = CaptureStub()
        session = LiveISLWebcamSession(
            holistic_factory=lambda **_config: holistic,
            feature_extractor_factory=lambda **_kwargs: extractor,
            preview=False,
            sample_callback=coordinator.on_sample,
            session_end_callback=coordinator.reset,
            cv2_module=cv2,
        )

        with patch(
            "preprocessing.video.live_isl_webcam.ProcessCameraCapture",
            return_value=capture_stub,
        ):
            self.assertEqual(session.run(), 1)
        self.assertTrue(capture_state["stopped"])
        self.assertTrue(holistic.closed)
        self.assertEqual(coordinator.buffered_sample_indices, ())
        rolling_call = inference.calls[-1]
        self.assertEqual(rolling_call["previous_sample_index"], 0)
        self.assertEqual(rolling_call["first_sample_index"], 1)
        self.assertEqual(delivered[-1].window_end_sample_index, 2)
        self.assertEqual(extractor.reset_count, 1)
        self.assertEqual(extractor.mirrored_inputs, [False, False, False])

    def test_prediction_callback_exception_resets_both_components(self):
        extractor = FakeFeatureExtractor()

        def fail_delivery(_prediction):
            raise RuntimeError("delivery failed")

        coordinator = LiveISLInferenceCoordinator(
            FakeInference(),
            feature_extractor=extractor,
            prediction_callback=fail_delivery,
            window_size=1,
            warmup_frames=1,
        )
        with self.assertRaisesRegex(RuntimeError, "delivery failed"):
            coordinator.on_sample(feature_vector(0), 0, 1.0)
        self.assertEqual(coordinator.buffered_sample_indices, ())
        self.assertEqual(extractor.reset_count, 1)


if __name__ == "__main__":
    unittest.main()

"""Synthetic integration tests for the application-level live ISL pipeline."""

from __future__ import annotations

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from preprocessing.features.live_isl_feature_extractor import (
    LiveISLFeatureExtractor,
)
from training.isl_lstm.live_async_inference import LiveAsyncInferenceWorker
from training.isl_lstm.live_inference import LivePrediction
from training.isl_lstm.live_pipeline import LiveISLPipeline


def pose_results(offset: float = 0.0):
    landmarks = [
        SimpleNamespace(
            index=index,
            x=0.1 + offset,
            y=0.2 + offset,
            z=-0.3 + offset,
            visibility=0.9,
        )
        for index in range(11, 25)
    ]
    return SimpleNamespace(
        pose_landmarks=SimpleNamespace(landmark=landmarks),
        left_hand_landmarks=None,
        right_hand_landmarks=None,
    )


class CountingExtractor(LiveISLFeatureExtractor):
    def __init__(self, **kwargs):
        self.extract_count = 0
        super().__init__(**kwargs)

    def extract_frame(self, *args, **kwargs):
        self.extract_count += 1
        return super().extract_frame(*args, **kwargs)


class FakeInference:
    def __init__(self, *, block=False):
        self.block = block
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = []
        self.result = LivePrediction(
            "SYNTHETIC_GLOSS",
            0.8,
            0,
            np.asarray([0.8, 0.2], dtype=np.float32),
        )

    def predict(
        self,
        features,
        *,
        previous_frame=None,
        previous_sample_index=None,
        first_sample_index=None,
    ):
        self.calls.append(
            (
                features.copy(),
                previous_sample_index,
                first_sample_index,
            )
        )
        self.entered.set()
        if self.block and not self.release.wait(timeout=5):
            raise TimeoutError("synthetic inference was not released")
        return self.result


class SyntheticWebcamSession:
    events: list[str] = []
    instances: list["SyntheticWebcamSession"] = []

    def __init__(
        self,
        *,
        feature_extractor_factory,
        sample_callback,
        session_end_callback,
        **kwargs,
    ):
        self.feature_extractor_factory = feature_extractor_factory
        self.sample_callback = sample_callback
        self.session_end_callback = session_end_callback
        self.kwargs = kwargs
        self.stop_requested = threading.Event()
        self.run_started = threading.Event()
        self.sample_submitted = threading.Event()
        self.run_finished = threading.Event()
        self.extractor = None
        self.sample_handoffs = 0
        self.instances.append(self)

    def run(self):
        self.events.append("webcam_run")
        self.run_started.set()
        try:
            self.extractor = self.feature_extractor_factory(mirrored_input=True)
            vector = self.extractor.extract_frame(
                pose_results(),
                1.0,
                0,
                mirrored_input=True,
            )
            self.sample_callback(vector.copy(), 0, 1.0)
            self.sample_handoffs += 1
            self.sample_submitted.set()
            self.stop_requested.wait(timeout=5)
            return 0
        finally:
            self.session_end_callback()
            self.events.append("webcam_finished")
            self.run_finished.set()

    def request_stop(self):
        self.events.append("webcam_request_stop")
        self.stop_requested.set()


def wait_for(event: threading.Event, message: str):
    if not event.wait(timeout=2):
        raise AssertionError(message)


class LiveISLPipelineTests(unittest.TestCase):
    def setUp(self):
        SyntheticWebcamSession.events = []
        SyntheticWebcamSession.instances = []
        self.extractors = []

    def make_pipeline(self, inference, *, callback=None, **kwargs):
        if callback is None:
            callback = lambda _prediction: None

        def make_extractor(**extractor_kwargs):
            extractor = CountingExtractor(**extractor_kwargs)
            self.extractors.append(extractor)
            return extractor

        inference_patch = patch(
            "training.isl_lstm.live_pipeline.LiveISLMotionInference",
            return_value=inference,
        )
        extractor_patch = patch(
            "training.isl_lstm.live_pipeline.LiveISLFeatureExtractor",
            side_effect=make_extractor,
        )
        webcam_patch = patch(
            "training.isl_lstm.live_pipeline.LiveISLWebcamSession",
            SyntheticWebcamSession,
        )
        return inference_patch, extractor_patch, webcam_patch, LiveISLPipeline(
            "synthetic-outer-fold.pt",
            acknowledge_experimental_checkpoint=True,
            warmup_frames=1,
            window_size=3,
            inference_interval_seconds=0.1,
            prediction_callback=callback,
            **kwargs,
        )

    def test_components_share_dependencies_and_callbacks_are_delivered_once(self):
        inference = FakeInference()
        predictions = []
        predicted = threading.Event()

        def on_prediction(result):
            predictions.append(result)
            predicted.set()

        inference_patch, extractor_patch, webcam_patch, pipeline = self.make_pipeline(
            inference,
            callback=on_prediction,
            camera_index=2,
            queue_capacity=1,
        )
        with inference_patch as inference_factory, extractor_patch, webcam_patch:
            self.assertEqual(inference_factory.call_count, 0)
            pipeline.start()
            session = SyntheticWebcamSession.instances[-1]
            wait_for(session.sample_submitted, "synthetic webcam did not submit a sample")
            wait_for(predicted, "application prediction callback was not invoked")

            self.assertIs(pipeline.coordinator.feature_extractor, pipeline.feature_extractor)
            self.assertIs(session.extractor, pipeline.feature_extractor)
            self.assertIs(pipeline.worker.coordinator, pipeline.coordinator)
            self.assertEqual(len(self.extractors), 1)
            self.assertEqual(session.extractor.extract_count, 1)
            self.assertEqual(session.sample_handoffs, 1)
            self.assertEqual(len(inference.calls), 1)
            self.assertEqual(predictions[0].prediction.gloss, "SYNTHETIC_GLOSS")
            self.assertEqual(predictions[0].window_end_sample_index, 0)
            self.assertEqual(session.kwargs["camera_index"], 2)

            with self.assertRaisesRegex(RuntimeError, "only be started once"):
                pipeline.start()
            pipeline.stop()

        self.assertFalse(pipeline.worker.is_alive)

    def test_worker_starts_before_capture_and_capture_stops_before_worker(self):
        inference = FakeInference()
        inference_patch, extractor_patch, webcam_patch, pipeline = self.make_pipeline(
            inference
        )
        original_start = LiveAsyncInferenceWorker.start
        original_stop = LiveAsyncInferenceWorker.stop

        def tracked_start(worker):
            SyntheticWebcamSession.events.append("worker_start")
            return original_start(worker)

        def tracked_stop(worker):
            SyntheticWebcamSession.events.append("worker_stop")
            return original_stop(worker)

        with inference_patch, extractor_patch, webcam_patch, patch.object(
            LiveAsyncInferenceWorker, "start", tracked_start
        ), patch.object(LiveAsyncInferenceWorker, "stop", tracked_stop):
            pipeline.start()
            session = SyntheticWebcamSession.instances[-1]
            wait_for(session.sample_submitted, "webcam did not start")
            pipeline.stop()

        events = SyntheticWebcamSession.events
        self.assertLess(events.index("worker_start"), events.index("webcam_run"))
        self.assertLess(events.index("webcam_finished"), events.index("worker_stop"))

    def test_partial_startup_failure_stops_started_worker(self):
        inference = FakeInference()
        inference_patch, extractor_patch, webcam_patch, pipeline = self.make_pipeline(
            inference
        )

        class FailingWorker:
            def __init__(self, *_args, **_kwargs):
                self.stop_called = False

            def start(self):
                raise RuntimeError("synthetic thread startup failure")

            def submit_sample(self, *_args):
                raise AssertionError("capture must not start after worker startup failure")

            def reset(self):
                raise AssertionError("capture must not run after worker startup failure")

            def stop(self):
                self.stop_called = True

        with inference_patch, extractor_patch, webcam_patch, patch(
            "training.isl_lstm.live_pipeline.LiveAsyncInferenceWorker",
            FailingWorker,
        ):
            with self.assertRaisesRegex(RuntimeError, "synthetic thread startup failure"):
                pipeline.start()

        self.assertTrue(pipeline.worker.stop_called)
        self.assertEqual(pipeline._state, "stopped")
        self.assertEqual(len(SyntheticWebcamSession.instances), 1)
        self.assertFalse(SyntheticWebcamSession.instances[0].run_started.is_set())

    def test_reset_clears_coordinator_and_extractor_motion_context(self):
        inference = FakeInference()
        inference_patch, extractor_patch, webcam_patch, pipeline = self.make_pipeline(
            inference
        )
        with inference_patch, extractor_patch, webcam_patch:
            pipeline.start()
            session = SyntheticWebcamSession.instances[-1]
            wait_for(session.sample_submitted, "webcam did not submit a sample")
            self.assertEqual(pipeline.coordinator.buffered_sample_indices, (0,))

            pipeline.reset()
            self.assertEqual(pipeline.coordinator.buffered_sample_indices, ())
            reset_first_frame = pipeline.feature_extractor.extract_frame(
                pose_results(0.5),
                1.2,
                1,
                mirrored_input=True,
            )
            np.testing.assert_array_equal(
                reset_first_frame[185:],
                np.zeros(171, dtype=np.float32),
            )
            pipeline.stop()

    def test_shutdown_invalidates_inflight_prediction_delivery(self):
        inference = FakeInference(block=True)
        predictions = []
        inference_patch, extractor_patch, webcam_patch, pipeline = self.make_pipeline(
            inference,
            callback=predictions.append,
        )
        with inference_patch, extractor_patch, webcam_patch:
            pipeline.start()
            session = SyntheticWebcamSession.instances[-1]
            wait_for(inference.entered, "synthetic inference did not start")

            stop_errors = []

            def stop_pipeline():
                try:
                    pipeline.stop()
                except Exception as exc:
                    stop_errors.append(exc)

            stop_thread = threading.Thread(target=stop_pipeline)
            stop_thread.start()
            wait_for(session.run_finished, "webcam session did not finish")
            inference.release.set()
            stop_thread.join(timeout=2)

            self.assertFalse(stop_thread.is_alive())
            self.assertEqual(stop_errors, [])
            self.assertEqual(predictions, [])
            self.assertFalse(pipeline.worker.is_alive)


if __name__ == "__main__":
    unittest.main()

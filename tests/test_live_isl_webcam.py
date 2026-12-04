"""Mock-only unit tests for the live ISL webcam session."""

from __future__ import annotations

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from preprocessing.video.live_isl_webcam import LiveISLWebcamSession, run_live_isl_webcam


class FakeCamera:
    def __init__(self, frames=(), *, opened=True, read_failure=False):
        self.frames = list(frames)
        self.opened = opened
        self.read_failure = read_failure
        self.released = False

    def isOpened(self):
        return self.opened

    def read(self):
        if self.read_failure:
            return False, None
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def release(self):
        self.released = True


class FakeHolistic:
    def __init__(self, results=None):
        self.results = results or SimpleNamespace(
            pose_landmarks=object(),
            left_hand_landmarks=object(),
            right_hand_landmarks=object(),
        )
        self.processed = []
        self.closed = False

    def process(self, rgb):
        self.processed.append(rgb)
        return self.results

    def close(self):
        self.closed = True


class FakeFeatureExtractor:
    def __init__(self):
        self.calls = []

    def extract_frame(self, results, timestamp, sample_index, *, mirrored_input):
        self.calls.append((results, timestamp, sample_index, mirrored_input))
        return np.zeros((356,), dtype=np.float32)


class LiveISLWebcamTests(unittest.TestCase):
    def make_cv2(self):
        cv2 = SimpleNamespace(
            VideoCapture=Mock(),
            WINDOW_NORMAL=0,
            COLOR_BGR2RGB=1,
            FONT_HERSHEY_SIMPLEX=2,
            LINE_AA=4,
            flip=Mock(side_effect=lambda frame, _: np.flip(frame, axis=1).copy()),
            cvtColor=Mock(side_effect=lambda frame, _: frame),
            namedWindow=Mock(),
            imshow=Mock(),
            waitKey=Mock(return_value=ord("q")),
            destroyAllWindows=Mock(),
            rectangle=Mock(),
            putText=Mock(),
        )
        return cv2

    def test_camera_open_failure_releases_no_holistic_and_returns_one(self):
        cv2 = self.make_cv2()
        camera = FakeCamera(opened=False)
        session = LiveISLWebcamSession(
            camera_index=3,
            camera_factory=Mock(return_value=camera),
            holistic_factory=Mock(),
            cv2_module=cv2,
        )
        self.assertEqual(session.run(), 1)
        self.assertTrue(camera.released)
        session.holistic_factory.assert_not_called()

    def test_normal_exit_releases_camera_closes_holistic_and_returns_zero(self):
        cv2 = self.make_cv2()
        camera = FakeCamera(frames=[np.zeros((8, 8, 3), dtype=np.uint8)])
        holistic = FakeHolistic()
        feature_extractor = FakeFeatureExtractor()
        session = LiveISLWebcamSession(
            camera_factory=Mock(return_value=camera),
            holistic_factory=Mock(return_value=holistic),
            feature_extractor_factory=Mock(return_value=feature_extractor),
            monotonic=Mock(side_effect=[0.0, 0.0]),
            cv2_module=cv2,
        )
        self.assertEqual(session.run(), 0)
        self.assertTrue(camera.released)
        self.assertTrue(holistic.closed)
        cv2.destroyAllWindows.assert_called_once()

    def test_session_reset_failure_returns_nonzero_after_normal_exit(self):
        cv2 = self.make_cv2()
        camera = FakeCamera(frames=[np.zeros((8, 8, 3), dtype=np.uint8)])
        holistic = FakeHolistic()
        session_end = Mock(side_effect=RuntimeError("reset failed"))
        session = LiveISLWebcamSession(
            camera_factory=Mock(return_value=camera),
            holistic_factory=Mock(return_value=holistic),
            session_end_callback=session_end,
            cv2_module=cv2,
        )

        self.assertEqual(session.run(), 1)
        self.assertTrue(camera.released)
        self.assertTrue(holistic.closed)
        session_end.assert_called_once()

    def test_read_failure_is_graceful_and_cleanup_runs(self):
        cv2 = self.make_cv2()
        camera = FakeCamera(read_failure=True)
        holistic = FakeHolistic()
        session = LiveISLWebcamSession(
            camera_factory=Mock(return_value=camera),
            holistic_factory=Mock(return_value=holistic),
            cv2_module=cv2,
        )
        self.assertEqual(session.run(), 1)
        self.assertTrue(camera.released)
        self.assertTrue(holistic.closed)
        cv2.destroyAllWindows.assert_called_once()

    def test_mediapipe_receives_unmirrored_frame_and_preview_stays_mirrored(self):
        cv2 = self.make_cv2()
        frame = np.arange(8 * 8 * 3, dtype=np.uint8).reshape((8, 8, 3))
        camera = FakeCamera(frames=[frame])
        holistic = FakeHolistic()
        feature_extractor = FakeFeatureExtractor()
        factory = Mock(return_value=holistic)
        session = LiveISLWebcamSession(
            camera_factory=Mock(return_value=camera),
            holistic_factory=factory,
            feature_extractor_factory=Mock(return_value=feature_extractor),
            monotonic=Mock(side_effect=[0.0, 0.0]),
            cv2_module=cv2,
        )
        self.assertEqual(session.run(), 0)
        cv2.flip.assert_called_once_with(frame, 1)
        cv2.cvtColor.assert_called_once_with(frame, cv2.COLOR_BGR2RGB)
        np.testing.assert_array_equal(holistic.processed[0], frame)
        np.testing.assert_array_equal(cv2.imshow.call_args.args[1], np.flip(frame, axis=1))
        factory.assert_called_once()
        self.assertEqual(factory.call_args.kwargs, {
            "static_image_mode": False,
            "model_complexity": 1,
            "smooth_landmarks": True,
            "enable_segmentation": False,
            "refine_face_landmarks": False,
            "min_detection_confidence": 0.5,
            "min_tracking_confidence": 0.5,
        })

    def test_unmirrored_handedness_and_feature_timestamps_are_forwarded(self):
        cv2 = self.make_cv2()
        camera = FakeCamera(frames=[np.zeros((8, 8, 3), dtype=np.uint8)])
        left = object()
        right = object()
        holistic = FakeHolistic(SimpleNamespace(
            pose_landmarks=object(),
            left_hand_landmarks=left,
            right_hand_landmarks=right,
        ))
        feature_extractor = FakeFeatureExtractor()
        session = LiveISLWebcamSession(
            camera_factory=Mock(return_value=camera),
            holistic_factory=Mock(return_value=holistic),
            feature_extractor_factory=Mock(return_value=feature_extractor),
            monotonic=Mock(side_effect=[10.0, 10.1]),
            cv2_module=cv2,
        )
        with patch("preprocessing.video.live_isl_webcam.normalize_holistic_hands") as normalize:
            normalize.return_value = SimpleNamespace(
                anatomical_left_hand=left,
                anatomical_right_hand=right,
            )
            session.run()
        normalize.assert_called_once_with(left, right, mirrored_input=False)
        session.feature_extractor_factory.assert_called_once_with(mirrored_input=False)
        self.assertEqual(feature_extractor.calls[0][1], 10.1)
        self.assertEqual(feature_extractor.calls[0][2], 0)
        self.assertFalse(feature_extractor.calls[0][3])

    def test_sample_callback_is_atomic_with_feature_extraction_state(self):
        cv2 = self.make_cv2()
        camera = FakeCamera(frames=[np.zeros((8, 8, 3), dtype=np.uint8)])
        extractor = FakeFeatureExtractor()
        extractor.state_lock = threading.RLock()
        lock_was_available = []

        def sample_callback(_vector, _index, _timestamp):
            def probe_lock():
                acquired = extractor.state_lock.acquire(blocking=False)
                lock_was_available.append(acquired)
                if acquired:
                    extractor.state_lock.release()

            probe = threading.Thread(target=probe_lock)
            probe.start()
            probe.join(timeout=1)
            self.assertFalse(probe.is_alive())

        session = LiveISLWebcamSession(
            camera_factory=Mock(return_value=camera),
            holistic_factory=Mock(return_value=FakeHolistic()),
            feature_extractor_factory=Mock(return_value=extractor),
            monotonic=Mock(side_effect=[0.0, 0.0]),
            sample_callback=sample_callback,
            cv2_module=cv2,
        )
        self.assertEqual(session.run(), 0)
        self.assertEqual(lock_was_available, [False])

    def test_request_stop_exits_capture_loop_cleanly(self):
        cv2 = self.make_cv2()
        camera = FakeCamera(frames=[
            np.zeros((8, 8, 3), dtype=np.uint8)
            for _ in range(3)
        ])
        extractor = FakeFeatureExtractor()
        session_holder = {}

        def stop_after_sample(_vector, _index, _timestamp):
            session_holder["session"].request_stop()

        session = LiveISLWebcamSession(
            camera_factory=Mock(return_value=camera),
            holistic_factory=Mock(return_value=FakeHolistic()),
            feature_extractor_factory=Mock(return_value=extractor),
            sample_callback=stop_after_sample,
            preview=False,
            monotonic=Mock(side_effect=[0.0, 0.0]),
            cv2_module=cv2,
        )
        session_holder["session"] = session

        self.assertEqual(session.run(), 0)
        self.assertEqual(len(extractor.calls), 1)
        self.assertTrue(camera.released)

    def test_sampling_is_not_duplicated_and_indices_are_consecutive(self):
        cv2 = self.make_cv2()
        cv2.waitKey.return_value = 0
        camera = FakeCamera(frames=[
            np.zeros((8, 8, 3), dtype=np.uint8)
            for _ in range(4)
        ])
        holistic = FakeHolistic()
        feature_extractor = FakeFeatureExtractor()
        session = LiveISLWebcamSession(
            camera_factory=Mock(return_value=camera),
            holistic_factory=Mock(return_value=holistic),
            feature_extractor_factory=Mock(return_value=feature_extractor),
            monotonic=Mock(side_effect=[100.0, 100.0, 100.05, 100.10, 100.30]),
            cv2_module=cv2,
        )
        session.run()
        timestamps = [call[1] for call in feature_extractor.calls]
        indices = [call[2] for call in feature_extractor.calls]
        self.assertEqual(indices, list(range(len(indices))))
        self.assertEqual(len(timestamps), len(set(timestamps)))
        self.assertGreaterEqual(len(timestamps), 2)

    def test_feature_output_is_shape_356_float32_and_exposed(self):
        cv2 = self.make_cv2()
        camera = FakeCamera(frames=[np.zeros((8, 8, 3), dtype=np.uint8)])
        holistic = FakeHolistic()
        feature_extractor = FakeFeatureExtractor()
        callback = Mock()
        session = LiveISLWebcamSession(
            camera_factory=Mock(return_value=camera),
            holistic_factory=Mock(return_value=holistic),
            feature_extractor_factory=Mock(return_value=feature_extractor),
            monotonic=Mock(side_effect=[0.0, 0.0]),
            feature_callback=callback,
            cv2_module=cv2,
        )
        session.run()
        vector = session.latest_feature_vector
        self.assertIsNotNone(vector)
        assert vector is not None
        self.assertEqual(vector.shape, (356,))
        self.assertEqual(vector.dtype, np.float32)
        callback.assert_called_once()
        np.testing.assert_array_equal(callback.call_args.args[0], vector)

    def test_exception_during_processing_still_cleans_up(self):
        cv2 = self.make_cv2()
        camera = FakeCamera(frames=[np.zeros((8, 8, 3), dtype=np.uint8)])
        holistic = FakeHolistic()
        session_end = Mock()
        holistic.process = Mock(side_effect=RuntimeError("synthetic failure"))
        session = LiveISLWebcamSession(
            camera_factory=Mock(return_value=camera),
            holistic_factory=Mock(return_value=holistic),
            session_end_callback=session_end,
            cv2_module=cv2,
        )
        self.assertEqual(session.run(), 1)
        self.assertTrue(camera.released)
        self.assertTrue(holistic.closed)
        session_end.assert_called_once()
        cv2.destroyAllWindows.assert_called_once()

    def test_holistic_close_exception_does_not_block_camera_cleanup(self):
        cv2 = self.make_cv2()
        camera = FakeCamera(frames=[np.zeros((8, 8, 3), dtype=np.uint8)])
        holistic = FakeHolistic()
        holistic.close = Mock(side_effect=RuntimeError("close failure"))
        session = LiveISLWebcamSession(
            camera_factory=Mock(return_value=camera),
            holistic_factory=Mock(return_value=holistic),
            cv2_module=cv2,
        )
        self.assertEqual(session.run(), 1)
        self.assertTrue(camera.released)
        cv2.destroyAllWindows.assert_called_once()

    def test_run_convenience_function(self):
        sample_callback = Mock()
        session_end_callback = Mock()
        with patch(
            "preprocessing.video.live_isl_webcam.LiveISLWebcamSession"
        ) as session_type:
            session_type.return_value.run.return_value = 0
            result = run_live_isl_webcam(
                camera_index=2,
                feature_sampling_fps=10.0,
                preview=False,
                sample_callback=sample_callback,
                session_end_callback=session_end_callback,
            )
        self.assertEqual(result, 0)
        session_type.assert_called_once()
        self.assertEqual(session_type.call_args.kwargs["camera_index"], 2)
        self.assertEqual(session_type.call_args.kwargs["feature_sampling_fps"], 10.0)
        self.assertFalse(session_type.call_args.kwargs["preview"])
        self.assertIs(session_type.call_args.kwargs["sample_callback"], sample_callback)
        self.assertIs(session_type.call_args.kwargs["session_end_callback"], session_end_callback)


if __name__ == "__main__":
    unittest.main()

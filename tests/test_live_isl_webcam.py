"""Mock-only unit tests for the live ISL webcam session."""

from __future__ import annotations

import threading
import unittest
from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from preprocessing.features.live_isl_feature_extractor import LiveISLFeatureExtractor
from preprocessing.video.live_camera_capture import CapturedFrame, CaptureStartupError
from preprocessing.video.extract_isl_frames import select_samples
from preprocessing.video.live_isl_webcam import LiveISLWebcamSession, run_live_isl_webcam
from training.isl_lstm.live_coordinator import (
    CoordinatorSubmissionBusyError,
    LiveISLInferenceCoordinator,
)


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


class ScriptedCapture:
    def __init__(self, frames=(), *, error=None, frame_ids=None):
        frame_list = list(frames)
        if frame_ids is None:
            frame_ids = range(len(frame_list))
        else:
            frame_ids = list(frame_ids)
            if len(frame_ids) != len(frame_list):
                raise ValueError("frame_ids must match the number of frames")
        self._frames = [
            CapturedFrame(frame, frame_id, timestamp, 0)
            for frame_id, (frame, timestamp) in zip(frame_ids, frame_list)
        ]
        self.frames = self._Frames(self)
        self.error = error
        self.started = False
        self.stopped = False
        self.shutdown_diagnostic = SimpleNamespace(
            camera_release_status="not_applicable",
            camera_release_error=None,
        )

    def start(self):
        self.started = True
        if self.error == "startup":
            self.stopped = True
            raise CaptureStartupError("synthetic camera startup failure")

    def request_stop(self):
        self.stopped = True

    def check_error(self):
        return "synthetic camera read failure" if self.error == "read" else None

    @property
    def is_alive(self):
        return bool(self._frames) and not self.stopped

    @property
    def is_stopped(self):
        return self.stopped

    def reset_generation(self):
        self._frames.clear()
        return 1

    class _Frames:
        def __init__(self, owner):
            self.owner = owner

        def get(self, timeout=None):
            del timeout
            return self.owner._frames.pop(0) if self.owner._frames else None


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


class FrameTrackingHolistic(FakeHolistic):
    def process(self, rgb):
        self.processed.append(rgb)
        return SimpleNamespace(
            pose_landmarks=None,
            left_hand_landmarks=None,
            right_hand_landmarks=None,
            frame_id=int(rgb[0, 0, 0]),
        )


class FakeFeatureExtractor:
    def __init__(self):
        self.calls = []
        self.state_lock = threading.RLock()
        self.reset_count = 0

    def reset(self):
        self.reset_count += 1

    def extract_frame(self, results, timestamp, sample_index, *, mirrored_input):
        self.calls.append((results, timestamp, sample_index, mirrored_input))
        return np.zeros((356,), dtype=np.float32)


class LiveISLWebcamTests(unittest.TestCase):
    def make_cv2(self):
        drawing_utils = SimpleNamespace(
            DrawingSpec=lambda **kwargs: SimpleNamespace(**kwargs),
            draw_landmarks=Mock(),
        )
        fake_mp = SimpleNamespace(
            solutions=SimpleNamespace(
                drawing_utils=drawing_utils,
                hands=SimpleNamespace(HAND_CONNECTIONS=object()),
            )
        )
        mp_patcher = patch("preprocessing.video.live_isl_webcam.mp", fake_mp)
        mp_patcher.start()
        self.addCleanup(mp_patcher.stop)
        self.drawing_utils = drawing_utils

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

    def run_session(
        self,
        session,
        frames=(),
        *,
        timestamps=None,
        frame_ids=None,
        error=None,
    ):
        frame_list = list(frames)
        if timestamps is None:
            timestamps = [float(index) for index in range(len(frame_list))]
        capture = ScriptedCapture(
            zip(frame_list, timestamps),
            error=error,
            frame_ids=frame_ids,
        )
        with patch(
            "preprocessing.video.live_isl_webcam.ProcessCameraCapture",
            return_value=capture,
        ):
            result = session.run()
        return result, capture

    def make_timestamped_session(
        self,
        frame_timestamps,
        *,
        sample_callback=None,
        feature_history_capacity=25,
        frame_ids=None,
        feature_sampling_fps=5.0,
    ):
        cv2 = self.make_cv2()
        cv2.waitKey.side_effect = [0] * (len(frame_timestamps) - 1) + [ord("q")]
        if frame_ids is None:
            frame_ids = list(range(len(frame_timestamps)))
        else:
            frame_ids = list(frame_ids)
            if len(frame_ids) != len(frame_timestamps):
                raise ValueError("frame_ids must match the number of timestamps")
        frames = [
            np.full((8, 8, 3), frame_id, dtype=np.uint8)
            for frame_id in frame_ids
        ]
        camera = FakeCamera(frames=frames)
        holistic = FrameTrackingHolistic()
        extractor = FakeFeatureExtractor()
        monotonic = Mock(side_effect=[frame_timestamps[0], *frame_timestamps])
        session = LiveISLWebcamSession(
            feature_sampling_fps=feature_sampling_fps,
            holistic_factory=Mock(return_value=holistic),
            feature_extractor_factory=Mock(return_value=extractor),
            sample_callback=sample_callback,
            monotonic=monotonic,
            cv2_module=cv2,
            feature_history_capacity=feature_history_capacity,
        )
        return session, camera, holistic, extractor

    def test_camera_open_failure_is_reported_before_holistic_creation(self):
        cv2 = self.make_cv2()
        holistic_factory = Mock()
        session = LiveISLWebcamSession(
            camera_index=3,
            holistic_factory=holistic_factory,
            cv2_module=cv2,
        )
        result, capture = self.run_session(session, error="startup")
        self.assertEqual(result, 1)
        self.assertTrue(capture.stopped)
        holistic_factory.assert_not_called()

    def test_missing_holistic_factory_fails_before_capture_starts(self):
        output = StringIO()
        with patch("preprocessing.video.live_isl_webcam.mp", None), patch(
            "preprocessing.video.live_isl_webcam.ProcessCameraCapture"
        ) as capture_factory:
            session = LiveISLWebcamSession(preview=False)
            with redirect_stderr(output):
                result = session.run()

        self.assertEqual(result, 1)
        self.assertIn("MediaPipe Holistic is unavailable", output.getvalue())
        capture_factory.assert_not_called()

    def test_run_retains_capture_when_stop_fails_and_allows_retry(self):
        class RetainedCapture:
            def __init__(self):
                self.is_alive = True
                self.is_stopped = False
                self.stop_failures = 1

            def start(self):
                raise RuntimeError("synthetic capture startup failure")

            def request_stop(self):
                if self.stop_failures:
                    self.stop_failures -= 1
                    raise RuntimeError("synthetic capture stop failure")
                self.is_alive = False
                self.is_stopped = True

        capture = RetainedCapture()
        session = LiveISLWebcamSession(
            preview=False,
            holistic_factory=Mock(return_value=FakeHolistic()),
            cv2_module=self.make_cv2(),
        )
        with patch(
            "preprocessing.video.live_isl_webcam.ProcessCameraCapture",
            return_value=capture,
        ):
            self.assertEqual(session.run(), 1)

        self.assertIs(session._capture, capture)
        self.assertTrue(capture.is_alive)
        session.request_stop()
        self.assertTrue(capture.is_stopped)
        self.assertIsNone(session._capture)

    def test_request_stop_handles_closed_legacy_process_without_clearing_reference(self):
        class ClosedProcessCapture:
            def __init__(self):
                self.closed = False

            def request_stop(self):
                self.closed = True

            @property
            def is_alive(self):
                if self.closed:
                    raise ValueError("process object is closed")
                return True

        capture = ClosedProcessCapture()
        session = LiveISLWebcamSession(preview=False)
        session._capture = capture

        session.request_stop()

        self.assertTrue(capture.closed)
        self.assertIs(session._capture, capture)

    def test_request_stop_uses_explicit_stopped_state(self):
        class ExplicitlyStoppedCapture:
            is_stopped = True

            def request_stop(self):
                pass

            @property
            def is_alive(self):
                raise AssertionError("is_alive must not be queried")

        session = LiveISLWebcamSession(preview=False)
        session._capture = ExplicitlyStoppedCapture()

        session.request_stop()

        self.assertIsNone(session._capture)

    def test_request_stop_retains_capture_when_stopped_state_is_unknown(self):
        class UnknownCapture:
            def request_stop(self):
                pass

            @property
            def is_alive(self):
                raise AttributeError("process state unavailable")

        capture = UnknownCapture()
        session = LiveISLWebcamSession(preview=False)
        session._capture = capture

        session.request_stop()

        self.assertIs(session._capture, capture)

    def test_capture_stopped_requires_positive_capture_confirmation(self):
        class CaptureState:
            is_stopped = False

        session = LiveISLWebcamSession(preview=False)
        self.assertTrue(session.capture_stopped)

        session._capture = CaptureState()
        self.assertFalse(session.capture_stopped)

        session._capture.is_stopped = True
        self.assertTrue(session.capture_stopped)

    def test_normal_exit_closes_holistic_and_returns_zero(self):
        cv2 = self.make_cv2()
        camera = FakeCamera(frames=[np.zeros((8, 8, 3), dtype=np.uint8)])
        holistic = FakeHolistic()
        feature_extractor = FakeFeatureExtractor()
        session = LiveISLWebcamSession(
            holistic_factory=Mock(return_value=holistic),
            feature_extractor_factory=Mock(return_value=feature_extractor),
            cv2_module=cv2,
        )
        result, _capture = self.run_session(
            session,
            camera.frames,
            timestamps=[0.0],
        )
        self.assertEqual(result, 0)
        self.assertTrue(holistic.closed)
        cv2.destroyAllWindows.assert_called_once()

    def test_session_reset_failure_returns_nonzero_after_normal_exit(self):
        cv2 = self.make_cv2()
        camera = FakeCamera(frames=[np.zeros((8, 8, 3), dtype=np.uint8)])
        holistic = FakeHolistic()
        session_end = Mock(side_effect=RuntimeError("reset failed"))
        session = LiveISLWebcamSession(
            holistic_factory=Mock(return_value=holistic),
            session_end_callback=session_end,
            cv2_module=cv2,
        )

        result, _capture = self.run_session(session, camera.frames, timestamps=[0.0])
        self.assertEqual(result, 1)
        self.assertTrue(holistic.closed)
        session_end.assert_called_once()

    def test_child_read_failure_is_reported_and_parent_cleanup_runs(self):
        cv2 = self.make_cv2()
        holistic_factory = Mock(return_value=FakeHolistic())
        session = LiveISLWebcamSession(
            holistic_factory=holistic_factory,
            cv2_module=cv2,
        )
        result, _capture = self.run_session(session, error="read")
        self.assertEqual(result, 1)
        self.assertTrue(holistic_factory.return_value.closed)
        cv2.destroyAllWindows.assert_called_once()

    def test_mediapipe_receives_unmirrored_frame_and_preview_stays_mirrored(self):
        cv2 = self.make_cv2()
        frame = np.arange(8 * 8 * 3, dtype=np.uint8).reshape((8, 8, 3))
        camera = FakeCamera(frames=[frame])
        holistic = FakeHolistic()
        feature_extractor = FakeFeatureExtractor()
        factory = Mock(return_value=holistic)
        session = LiveISLWebcamSession(
            holistic_factory=factory,
            feature_extractor_factory=Mock(return_value=feature_extractor),
            cv2_module=cv2,
        )
        self.assertEqual(self.run_session(session, [frame], timestamps=[0.0])[0], 0)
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

    def test_anatomical_hand_overlay_is_color_coded_and_does_not_change_features(self):
        cv2 = self.make_cv2()
        frame = np.zeros((300, 800, 3), dtype=np.uint8)
        left = SimpleNamespace(
            landmark=[
                SimpleNamespace(x=0.2, y=0.3, z=-0.1)
                for _ in range(21)
            ]
        )
        right = SimpleNamespace(
            landmark=[
                SimpleNamespace(x=0.7, y=0.6, z=0.1)
                for _ in range(21)
            ]
        )
        original_coordinates = [
            (landmark.x, landmark.y, landmark.z)
            for hand_landmarks in (left, right)
            for landmark in hand_landmarks.landmark
        ]
        results = SimpleNamespace(
            pose_landmarks=None,
            left_hand_landmarks=left,
            right_hand_landmarks=right,
            multi_handedness=[
                SimpleNamespace(
                    classification=[SimpleNamespace(label="Left", score=0.91)]
                ),
                SimpleNamespace(
                    classification=[SimpleNamespace(label="Right", score=0.84)]
                ),
            ],
        )
        camera = FakeCamera(frames=[frame])
        holistic = FakeHolistic(results)
        feature_callback_vectors = []
        extractor = LiveISLFeatureExtractor()
        drawn_hand_count = 0

        def draw_on_preview(
            image,
            landmarks,
            _connections,
            *,
            landmark_drawing_spec,
            connection_drawing_spec,
        ):
            nonlocal drawn_hand_count
            del connection_drawing_spec
            image[250, drawn_hand_count, :] = landmark_drawing_spec.color
            drawn_hand_count += 1

        self.drawing_utils.draw_landmarks.side_effect = draw_on_preview
        session = LiveISLWebcamSession(
            holistic_factory=Mock(return_value=holistic),
            feature_extractor_factory=Mock(return_value=extractor),
            feature_callback=lambda vector: feature_callback_vectors.append(vector.copy()),
            cv2_module=cv2,
        )

        self.assertEqual(self.run_session(session, [frame], timestamps=[0.0])[0], 0)

        draw_calls = self.drawing_utils.draw_landmarks.call_args_list
        self.assertEqual(len(draw_calls), 2)
        self.assertIs(draw_calls[0].args[1], left)
        self.assertIs(draw_calls[1].args[1], right)
        self.assertEqual(
            [
                call.kwargs["landmark_drawing_spec"].color
                for call in draw_calls
            ],
            [(0, 220, 80), (255, 100, 220)],
        )
        self.assertEqual(
            [
                (landmark.x, landmark.y, landmark.z)
                for hand_landmarks in (left, right)
                for landmark in hand_landmarks.landmark
            ],
            original_coordinates,
        )
        self.assertEqual(len(feature_callback_vectors), 1)
        np.testing.assert_array_equal(
            session.latest_feature_vector,
            feature_callback_vectors[0],
        )
        np.testing.assert_allclose(feature_callback_vectors[0][42:45], [0.2, 0.3, -0.1])
        np.testing.assert_allclose(feature_callback_vectors[0][105:108], [0.7, 0.6, 0.1])
        np.testing.assert_array_equal(feature_callback_vectors[0][183:185], [1.0, 1.0])

        displayed_frame = cv2.imshow.call_args.args[1]
        np.testing.assert_array_equal(displayed_frame[250, -1], [0, 220, 80])
        np.testing.assert_array_equal(displayed_frame[250, -2], [255, 100, 220])
        self.assertIn(
            "Raw MP labels/scores: Left 0.91 | Right 0.84",
            [call.args[1] for call in cv2.putText.call_args_list],
        )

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
            holistic_factory=Mock(return_value=holistic),
            feature_extractor_factory=Mock(return_value=feature_extractor),
            cv2_module=cv2,
        )
        with patch("preprocessing.video.live_isl_webcam.normalize_holistic_hands") as normalize:
            normalize.return_value = SimpleNamespace(
                anatomical_left_hand=left,
                anatomical_right_hand=right,
            )
            self.run_session(session, camera.frames, timestamps=[10.1])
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
            holistic_factory=Mock(return_value=FakeHolistic()),
            feature_extractor_factory=Mock(return_value=extractor),
            sample_callback=sample_callback,
            cv2_module=cv2,
        )
        self.assertEqual(
            self.run_session(session, camera.frames, timestamps=[0.0])[0],
            0,
        )
        self.assertEqual(lock_was_available, [False])

    def test_synchronous_reset_contention_fails_webcam_closed_without_deadlock(self):
        cv2 = self.make_cv2()
        extractor = FakeFeatureExtractor()
        coordinator = LiveISLInferenceCoordinator(
            object(),
            feature_extractor=extractor,
            window_size=1,
            warmup_frames=1,
        )
        sample_entered = threading.Event()
        gate_owned = threading.Event()
        reset_finished = threading.Event()
        reset_errors = []
        submission_errors = []

        def reset_while_gate_owned():
            self.assertTrue(sample_entered.wait(timeout=2))
            coordinator.delivery_gate.acquire()
            gate_owned.set()
            try:
                coordinator.reset()
            except Exception as exc:
                reset_errors.append(exc)
            finally:
                coordinator.delivery_gate.release()
                reset_finished.set()

        def submit_sample(vector, sample_index, timestamp):
            sample_entered.set()
            self.assertTrue(gate_owned.wait(timeout=2))
            try:
                coordinator.on_sample(vector, sample_index, timestamp)
            except CoordinatorSubmissionBusyError as exc:
                submission_errors.append(exc)
                raise

        session = LiveISLWebcamSession(
            holistic_factory=Mock(return_value=FakeHolistic()),
            feature_extractor_factory=lambda **_kwargs: extractor,
            sample_callback=submit_sample,
            preview=False,
            cv2_module=cv2,
        )
        reset_thread = threading.Thread(target=reset_while_gate_owned)
        reset_thread.start()

        result, capture = self.run_session(
            session,
            [np.zeros((8, 8, 3), dtype=np.uint8)],
            timestamps=[1.0],
        )

        self.assertEqual(result, 1)
        self.assertTrue(capture.stopped)
        self.assertTrue(reset_finished.wait(timeout=2))
        reset_thread.join(timeout=1)
        self.assertFalse(reset_thread.is_alive())
        self.assertEqual(reset_errors, [])
        self.assertEqual(len(submission_errors), 1)
        self.assertEqual(extractor.reset_count, 1)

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
            holistic_factory=Mock(return_value=FakeHolistic()),
            feature_extractor_factory=Mock(return_value=extractor),
            sample_callback=stop_after_sample,
            preview=False,
            cv2_module=cv2,
        )
        session_holder["session"] = session

        self.assertEqual(
            self.run_session(
                session,
                camera.frames,
                timestamps=[0.0, 0.05, 0.1],
            )[0],
            0,
        )
        self.assertEqual(len(extractor.calls), 1)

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
            holistic_factory=Mock(return_value=holistic),
            feature_extractor_factory=Mock(return_value=feature_extractor),
            cv2_module=cv2,
        )
        self.run_session(
            session,
            camera.frames,
            timestamps=[100.0, 100.05, 100.10, 100.30],
        )
        timestamps = [call[1] for call in feature_extractor.calls]
        indices = [call[2] for call in feature_extractor.calls]
        self.assertEqual(indices, list(range(len(indices))))
        self.assertEqual(len(timestamps), len(set(timestamps)))
        self.assertGreaterEqual(len(timestamps), 2)

    def test_frame_before_target_wins(self):
        timestamps = [0.0, 0.17, 0.27]
        session, _camera, _holistic, extractor = self.make_timestamped_session(
            timestamps,
        )

        result, _capture = self.run_session(
            session,
            _camera.frames,
            timestamps=timestamps,
        )

        self.assertEqual(result, 0)
        self.assertEqual(
            [call[0].frame_id for call in extractor.calls],
            [0, 1],
        )
        self.assertEqual(
            [call[1] for call in extractor.calls],
            [0.0, 0.17],
        )

    def test_frame_after_target_wins(self):
        timestamps = [0.0, 0.15, 0.22]
        session, _camera, _holistic, extractor = self.make_timestamped_session(
            timestamps,
        )

        result, _capture = self.run_session(
            session,
            _camera.frames,
            timestamps=timestamps,
        )

        self.assertEqual(result, 0)
        self.assertEqual(
            [call[0].frame_id for call in extractor.calls],
            [0, 2],
        )
        self.assertEqual(
            [call[1] for call in extractor.calls],
            [0.0, 0.22],
        )

    def test_exact_tie_chooses_lower_frame_id(self):
        timestamps = [0.05, 0.125, 0.375]
        session, _camera, _holistic, extractor = self.make_timestamped_session(
            timestamps,
        )

        result, _capture = self.run_session(
            session,
            _camera.frames,
            timestamps=timestamps,
        )

        self.assertEqual(result, 0)
        self.assertEqual(
            [call[0].frame_id for call in extractor.calls],
            [0, 1],
        )
        self.assertEqual(extractor.calls[1][1], 0.125)

    def test_retained_lookahead_is_used_for_the_next_target(self):
        timestamps = [0.0, 0.19, 0.45]
        session, _camera, _holistic, extractor = self.make_timestamped_session(
            timestamps,
        )

        result, _capture = self.run_session(
            session,
            _camera.frames,
            timestamps=timestamps,
        )

        self.assertEqual(result, 0)
        self.assertEqual(
            [call[0].frame_id for call in extractor.calls],
            [0, 1, 2],
        )
        self.assertEqual(extractor.calls[2][1], 0.45)

    def test_selected_frames_are_never_reused(self):
        timestamps = [0.0, 0.45, 0.46, 0.67]
        source_ids = [3, 10, 14, 21]
        session, _camera, _holistic, extractor = self.make_timestamped_session(
            timestamps,
            frame_ids=source_ids,
        )

        result, _capture = self.run_session(
            session,
            _camera.frames,
            timestamps=timestamps,
            frame_ids=source_ids,
        )

        selected_ids = [call[0].frame_id for call in extractor.calls]
        self.assertEqual(result, 0)
        self.assertEqual(selected_ids, [3, 10, 14, 21])
        self.assertEqual(len(selected_ids), len(set(selected_ids)))

    def test_frame_id_gaps_are_allowed_and_source_order_is_preserved(self):
        timestamps = [0.0, 0.19, 0.45, 0.46]
        source_ids = [2, 5, 11, 30]
        session, _camera, _holistic, extractor = self.make_timestamped_session(
            timestamps,
            frame_ids=source_ids,
        )

        result, _capture = self.run_session(
            session,
            _camera.frames,
            timestamps=timestamps,
            frame_ids=source_ids,
        )

        selected_ids = [call[0].frame_id for call in extractor.calls]
        self.assertEqual(result, 0)
        self.assertEqual(selected_ids, [2, 5, 11])
        self.assertTrue(
            all(left < right for left, right in zip(selected_ids, selected_ids[1:]))
        )

    def test_live_selection_matches_offline_select_samples(self):
        timestamps = [0.0, 0.125, 0.375, 0.55, 0.70, 0.90]
        source_ids = [10, 11, 15, 20, 25, 40]
        # Live input ends at the final timestamp; offline receives that duration.
        duration = timestamps[-1]
        sampling_fps = 4.0
        offline_frames = [
            {
                "original_frame_index": frame_id,
                "relative_timestamp": timestamp,
            }
            for frame_id, timestamp in zip(source_ids, timestamps)
        ]
        offline_selected, _ = select_samples(
            offline_frames,
            duration,
            sampling_fps,
        )
        session, _camera, _holistic, extractor = self.make_timestamped_session(
            timestamps,
            frame_ids=source_ids,
            feature_sampling_fps=sampling_fps,
        )

        result, _capture = self.run_session(
            session,
            _camera.frames,
            timestamps=timestamps,
            frame_ids=source_ids,
        )

        live_selected_ids = [call[0].frame_id for call in extractor.calls]
        offline_selected_ids = [
            frame["original_frame_index"] for frame in offline_selected
        ]
        self.assertEqual(result, 0)
        self.assertEqual(live_selected_ids, offline_selected_ids)
        self.assertEqual(live_selected_ids, [10, 11, 20, 25])
        self.assertEqual(len(live_selected_ids), len(set(live_selected_ids)))
        self.assertTrue(
            all(
                left < right
                for left, right in zip(live_selected_ids, live_selected_ids[1:])
            )
        )

    def test_actual_capture_timestamps_reach_the_extractor(self):
        timestamps = [10.0, 10.17, 10.22]
        session, _camera, _holistic, extractor = self.make_timestamped_session(
            timestamps,
        )

        result, _capture = self.run_session(
            session,
            _camera.frames,
            timestamps=timestamps,
        )

        self.assertEqual(result, 0)
        self.assertEqual(
            [call[1] for call in extractor.calls],
            [10.0, 10.22],
        )

    def test_targets_remain_anchored_when_selected_frames_are_delayed(self):
        timestamps = [10.0, 10.31, 10.41]
        session, _camera, _holistic, extractor = self.make_timestamped_session(
            timestamps,
        )

        result, _capture = self.run_session(
            session,
            _camera.frames,
            timestamps=timestamps,
        )

        self.assertEqual(result, 0)
        self.assertEqual(
            [call[1] for call in extractor.calls],
            [10.0, 10.31, 10.41],
        )

    def test_generation_reset_discards_buffered_candidate(self):
        cv2 = self.make_cv2()
        cv2.waitKey.side_effect = [0, 0, 0]
        frames = [
            np.full((8, 8, 3), index, dtype=np.uint8)
            for index in range(3)
        ]
        extractor = FakeFeatureExtractor()
        session_holder = {}

        def reset_after_second_sample(_vector, sample_index, _timestamp):
            if sample_index == 1:
                session_holder["session"].reset_generation()

        session = LiveISLWebcamSession(
            holistic_factory=Mock(return_value=FrameTrackingHolistic()),
            feature_extractor_factory=Mock(return_value=extractor),
            sample_callback=reset_after_second_sample,
            monotonic=Mock(return_value=0.0),
            cv2_module=cv2,
        )
        session_holder["session"] = session

        result, _capture = self.run_session(
            session,
            frames,
            timestamps=[0.0, 0.19, 0.45],
        )

        self.assertEqual(result, 0)
        self.assertEqual(
            [call[0].frame_id for call in extractor.calls],
            [0, 1],
        )

    def test_invalid_timestamps_fail_and_clean_up(self):
        cases = (
            ([0.0, float("nan")], "finite"),
            ([0.0, float("inf")], "finite"),
            ([0.0, float("-inf")], "finite"),
            ([0.0, 0.0], "strictly increasing"),
            ([0.2, 0.1], "strictly increasing"),
        )

        for timestamps, expected_error in cases:
            with self.subTest(timestamps=timestamps):
                session, _camera, holistic, _extractor = (
                    self.make_timestamped_session(timestamps)
                )
                stderr = StringIO()
                with redirect_stderr(stderr):
                    result, capture = self.run_session(
                        session,
                        _camera.frames,
                        timestamps=timestamps,
                    )

                self.assertEqual(result, 1)
                self.assertTrue(capture.stopped)
                self.assertTrue(holistic.closed)
                self.assertIn(expected_error, stderr.getvalue())

    def test_large_timestamp_gap_does_not_fabricate_frames(self):
        timestamps = [0.0, 1.05]
        session, _camera, _holistic, extractor = self.make_timestamped_session(
            timestamps,
        )

        result, _capture = self.run_session(
            session,
            _camera.frames,
            timestamps=timestamps,
        )

        self.assertEqual(result, 0)
        self.assertEqual(
            [call[0].frame_id for call in extractor.calls],
            [0, 1],
        )
        self.assertEqual(
            [call[1] for call in extractor.calls],
            [0.0, 1.05],
        )

    def test_intentional_shutdown_discards_unresolved_candidate(self):
        timestamps = [0.0, 0.1]
        session, _camera, _holistic, extractor = self.make_timestamped_session(
            timestamps,
        )

        result, _capture = self.run_session(
            session,
            _camera.frames,
            timestamps=timestamps,
        )

        self.assertEqual(result, 0)
        self.assertEqual(
            [call[1] for call in extractor.calls],
            [0.0],
        )

    def test_camera_read_failure_keeps_existing_error_and_cleanup_behavior(self):
        session, _camera, holistic, _extractor = self.make_timestamped_session([0.0])
        stderr = StringIO()

        with redirect_stderr(stderr):
            result, capture = self.run_session(session, error="read")

        self.assertEqual(result, 1)
        self.assertTrue(capture.stopped)
        self.assertTrue(holistic.closed)
        self.assertIn("Webcam capture failed: synthetic camera read failure", stderr.getvalue())

    def test_delayed_sample_sets_next_deadline_after_actual_acceptance(self):
        session, _camera, _holistic, extractor = self.make_timestamped_session(
            [10.0, 10.21, 10.35, 10.41, 10.61],
        )

        self.assertEqual(
            self.run_session(
                session,
                _camera.frames,
                timestamps=[10.0, 10.21, 10.35, 10.41, 10.61],
            )[0],
            0,
        )
        accepted = [call[1] for call in extractor.calls]
        self.assertEqual(accepted, [10.0, 10.21, 10.41, 10.61])
        for earlier, later in zip(accepted, accepted[1:]):
            self.assertGreaterEqual(later - earlier, 0.20 - 1e-9)

    def test_regular_200ms_frames_follow_the_deadline_schedule(self):
        callback = Mock()
        session, _camera, _holistic, extractor = self.make_timestamped_session(
            [10.0, 10.05, 10.10, 10.15, 10.20, 10.25, 10.30, 10.35, 10.40],
            sample_callback=callback,
        )

        self.assertEqual(
            self.run_session(
                session,
                _camera.frames,
                timestamps=[10.0, 10.05, 10.10, 10.15, 10.20, 10.25, 10.30, 10.35, 10.40],
            )[0],
            0,
        )
        self.assertEqual([call[1] for call in extractor.calls], [10.0, 10.20, 10.40])
        self.assertEqual([call[2] for call in extractor.calls], [0, 1, 2])
        self.assertEqual(
            [call.args[2] for call in callback.call_args_list],
            [10.0, 10.20, 10.40],
        )

    def test_repeated_processing_delays_do_not_shift_deadline_phase(self):
        session, _camera, _holistic, extractor = self.make_timestamped_session(
            [
                10.0, 10.05, 10.10, 10.15, 10.23,
                10.30, 10.35, 10.40, 10.45, 10.50, 10.55,
                10.63, 10.70, 10.75, 10.80,
            ]
        )

        self.assertEqual(
            self.run_session(
                session,
                _camera.frames,
                timestamps=[
                    10.0, 10.05, 10.10, 10.15, 10.23,
                    10.30, 10.35, 10.40, 10.45, 10.50, 10.55,
                    10.63, 10.70, 10.75, 10.80,
                ],
            )[0],
            0,
        )
        self.assertEqual(
            [call[1] for call in extractor.calls],
            [10.0, 10.23, 10.40, 10.63, 10.80],
        )

    def test_long_cycle_uses_each_available_frame_once(self):
        callback = Mock()
        session, _camera, holistic, extractor = self.make_timestamped_session(
            [20.0, 21.05, 21.06, 21.19, 21.21, 21.25],
            sample_callback=callback,
        )

        self.assertEqual(
            self.run_session(
                session,
                _camera.frames,
                timestamps=[20.0, 21.05, 21.06, 21.19, 21.21, 21.25],
            )[0],
            0,
        )
        self.assertEqual(
            [call[1] for call in extractor.calls],
            [20.0, 21.05, 21.06, 21.19, 21.21, 21.25],
        )
        self.assertEqual([call[2] for call in extractor.calls], list(range(6)))
        self.assertEqual(
            [call[0].frame_id for call in extractor.calls],
            list(range(6)),
        )
        self.assertEqual(len({call[0].frame_id for call in extractor.calls}), 6)
        self.assertEqual(
            [call.args[2] for call in callback.call_args_list],
            [20.0, 21.05, 21.06, 21.19, 21.21, 21.25],
        )
        self.assertEqual(len(holistic.processed), 6)
        self.assertEqual(
            [int(frame[0, 0, 0]) for frame in holistic.processed],
            list(range(6)),
        )

    def test_each_run_starts_a_fresh_deadline_and_sample_index_sequence(self):
        cv2 = self.make_cv2()
        cv2.waitKey.side_effect = [0, 0, ord("q"), 0, 0, ord("q")]
        cameras = [
            FakeCamera(frames=[
                np.full((8, 8, 3), frame_index, dtype=np.uint8)
                for frame_index in range(3)
            ]),
            FakeCamera(frames=[
                np.full((8, 8, 3), frame_index + 10, dtype=np.uint8)
                for frame_index in range(3)
            ]),
        ]
        holistics = [FrameTrackingHolistic(), FrameTrackingHolistic()]
        extractors = [FakeFeatureExtractor(), FakeFeatureExtractor()]
        callback = Mock()
        session_end = Mock()
        session = LiveISLWebcamSession(
            holistic_factory=Mock(side_effect=holistics),
            feature_extractor_factory=Mock(side_effect=extractors),
            sample_callback=callback,
            session_end_callback=session_end,
            cv2_module=cv2,
        )

        self.assertEqual(
            self.run_session(
                session,
                cameras[0].frames,
                timestamps=[100.0, 100.2, 100.3],
            )[0],
            0,
        )
        self.assertEqual(
            self.run_session(
                session,
                cameras[1].frames,
                timestamps=[100.3, 100.5, 100.6],
            )[0],
            0,
        )
        self.assertEqual(
            [[call[2] for call in extractor.calls] for extractor in extractors],
            [[0, 1], [0, 1]],
        )
        self.assertEqual(
            [call.args[2] for call in callback.call_args_list],
            [100.0, 100.2, 100.3, 100.5],
        )
        self.assertEqual(session_end.call_count, 2)

    def test_feature_output_is_shape_356_float32_and_exposed(self):
        cv2 = self.make_cv2()
        camera = FakeCamera(frames=[np.zeros((8, 8, 3), dtype=np.uint8)])
        holistic = FakeHolistic()
        feature_extractor = FakeFeatureExtractor()
        callback = Mock()
        session = LiveISLWebcamSession(
            holistic_factory=Mock(return_value=holistic),
            feature_extractor_factory=Mock(return_value=feature_extractor),
            feature_callback=callback,
            cv2_module=cv2,
        )
        self.run_session(session, camera.frames, timestamps=[0.0])
        vector = session.latest_feature_vector
        self.assertIsNotNone(vector)
        assert vector is not None
        self.assertEqual(vector.shape, (356,))
        self.assertEqual(vector.dtype, np.float32)
        callback.assert_called_once()
        np.testing.assert_array_equal(callback.call_args.args[0], vector)

    def test_feature_history_is_bounded_and_lifetime_count_is_exact(self):
        timestamps = [index * 0.21 for index in range(27)]
        session, camera, _holistic, extractor = self.make_timestamped_session(
            timestamps,
            feature_history_capacity=25,
        )

        result, _capture = self.run_session(
            session,
            camera.frames,
            timestamps=timestamps,
        )

        self.assertEqual(result, 0)
        self.assertEqual(session.feature_sample_count, 27)
        self.assertEqual(len(session.feature_vectors), 25)
        self.assertEqual([call[2] for call in extractor.calls], list(range(27)))

    def test_exception_during_processing_still_cleans_up(self):
        cv2 = self.make_cv2()
        camera = FakeCamera(frames=[np.zeros((8, 8, 3), dtype=np.uint8)])
        holistic = FakeHolistic()
        session_end = Mock()
        holistic.process = Mock(side_effect=RuntimeError("synthetic failure"))
        session = LiveISLWebcamSession(
            holistic_factory=Mock(return_value=holistic),
            session_end_callback=session_end,
            cv2_module=cv2,
        )
        self.assertEqual(
            self.run_session(session, camera.frames, timestamps=[0.0])[0],
            1,
        )
        self.assertTrue(holistic.closed)
        session_end.assert_called_once()
        cv2.destroyAllWindows.assert_called_once()

    def test_holistic_close_exception_does_not_block_camera_cleanup(self):
        cv2 = self.make_cv2()
        camera = FakeCamera(frames=[np.zeros((8, 8, 3), dtype=np.uint8)])
        holistic = FakeHolistic()
        holistic.close = Mock(side_effect=RuntimeError("close failure"))
        session = LiveISLWebcamSession(
            holistic_factory=Mock(return_value=holistic),
            cv2_module=cv2,
        )
        self.assertEqual(
            self.run_session(session, camera.frames, timestamps=[0.0])[0],
            1,
        )
        cv2.destroyAllWindows.assert_called_once()

    def test_camera_release_failure_marks_webcam_session_failed(self):
        release_error = "RuntimeError: synthetic camera release failure"

        class ReleaseFailureCapture:
            def __init__(self):
                self.frames = SimpleNamespace(get=lambda timeout=None: None)
                self.shutdown_diagnostic = SimpleNamespace(
                    camera_release_error=release_error
                )
                self.stopped = False

            def start(self):
                pass

            def request_stop(self):
                self.stopped = True

            def check_error(self):
                return None

            @property
            def is_alive(self):
                return False

            @property
            def is_stopped(self):
                return self.stopped

        capture = ReleaseFailureCapture()
        session = LiveISLWebcamSession(
            preview=False,
            holistic_factory=Mock(return_value=FakeHolistic()),
            feature_extractor_factory=Mock(return_value=FakeFeatureExtractor()),
            cv2_module=self.make_cv2(),
        )
        with patch(
            "preprocessing.video.live_isl_webcam.ProcessCameraCapture",
            return_value=capture,
        ):
            result = session.run()

        self.assertEqual(result, 1)
        self.assertTrue(capture.stopped)
        self.assertEqual(
            session.cleanup_failures,
            [f"Camera release failed: {release_error}"],
        )

    def test_forced_termination_without_release_confirmation_fails_webcam_session(self):
        class ForcedCapture:
            def __init__(self):
                self.frames = SimpleNamespace(get=lambda timeout=None: None)
                self.shutdown_diagnostic = SimpleNamespace(
                    termination_outcome="forced",
                    camera_release_status="unknown",
                    camera_release_error=None,
                )
                self.stopped = False

            def start(self):
                pass

            def request_stop(self):
                self.stopped = True

            def check_error(self):
                return None

            @property
            def is_alive(self):
                return False

            @property
            def is_stopped(self):
                return self.stopped

        capture = ForcedCapture()
        session = LiveISLWebcamSession(
            preview=False,
            holistic_factory=Mock(return_value=FakeHolistic()),
            feature_extractor_factory=lambda **_kwargs: FakeFeatureExtractor(),
            cv2_module=self.make_cv2(),
        )
        with patch(
            "preprocessing.video.live_isl_webcam.ProcessCameraCapture",
            return_value=capture,
        ):
            result = session.run()

        self.assertEqual(result, 1)
        self.assertTrue(capture.stopped)
        self.assertEqual(
            session.cleanup_failures,
            [
                "Capture process required forced termination",
                "Camera release was not confirmed by the capture child "
                "(status=unknown)"
            ],
        )

    def test_forced_termination_with_confirmed_release_fails_webcam_session(self):
        class ForcedCapture:
            def __init__(self):
                self.frames = SimpleNamespace(get=lambda timeout=None: None)
                self.shutdown_diagnostic = SimpleNamespace(
                    termination_outcome="forced",
                    camera_release_status="confirmed",
                    camera_release_error=None,
                )
                self.stopped = False

            def start(self):
                pass

            def request_stop(self):
                self.stopped = True

            def check_error(self):
                return None

            @property
            def is_alive(self):
                return False

            @property
            def is_stopped(self):
                return self.stopped

        capture = ForcedCapture()
        session = LiveISLWebcamSession(
            preview=False,
            holistic_factory=Mock(return_value=FakeHolistic()),
            feature_extractor_factory=lambda **_kwargs: FakeFeatureExtractor(),
            cv2_module=self.make_cv2(),
        )
        with patch(
            "preprocessing.video.live_isl_webcam.ProcessCameraCapture",
            return_value=capture,
        ):
            result = session.run()

        self.assertEqual(result, 1)
        self.assertTrue(capture.stopped)
        self.assertIn(
            "Capture process required forced termination",
            session.cleanup_failures,
        )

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

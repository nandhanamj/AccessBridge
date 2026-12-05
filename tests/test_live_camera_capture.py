"""Synthetic tests for the process camera boundary and bounded frame IPC."""

from __future__ import annotations

import multiprocessing
import queue
import threading
import time
import unittest
from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from preprocessing.video import live_camera_capture as capture


_EOF = object()


class FakeReceiveConnection:
    def __init__(self, messages):
        self.messages = messages
        self.closed = False

    def poll(self, timeout=0.0):
        if timeout and self.messages.empty():
            with self.messages.not_empty:
                self.messages.not_empty.wait(timeout)
        return not self.messages.empty()

    def recv(self):
        if self.closed:
            raise OSError("connection is closed")
        message = self.messages.get_nowait()
        if message is _EOF:
            self.messages.put(_EOF)
            raise EOFError
        return message

    def close(self):
        self.closed = True

    def duplicate(self):
        return FakeReceiveConnection(self.messages)


class FakeSendConnection:
    def __init__(self, messages):
        self.messages = messages
        self.closed = False
        if not hasattr(messages, "_fake_writer_count"):
            messages._fake_writer_count = 0
        messages._fake_writer_count += 1

    def send(self, message):
        if self.closed:
            raise BrokenPipeError
        self.messages.put(message)

    def close(self):
        if not self.closed:
            self.closed = True
            self.messages._fake_writer_count -= 1
            if self.messages._fake_writer_count == 0:
                self.messages.put(_EOF)

    def duplicate(self):
        return FakeSendConnection(self.messages)


class BlockingSendConnection(FakeSendConnection):
    def __init__(self, messages, entered, release):
        super().__init__(messages)
        self.entered = entered
        self.release = release

    def send(self, message):
        if message and message[0] == "frame":
            self.entered.set()
            self.release.wait()
        super().send(message)

    def duplicate(self):
        return BlockingSendConnection(self.messages, self.entered, self.release)


class FakeConnectionContext:
    def __init__(self, *, child_behavior=None):
        self.connections = []
        self.processes = []
        self.child_behavior = child_behavior

    def Pipe(self, *, duplex):
        if duplex:
            raise AssertionError("Only one-way pipes are expected")
        messages = queue.Queue()
        receiver = FakeReceiveConnection(messages)
        sender = FakeSendConnection(messages)
        self.connections.extend((receiver, sender))
        return receiver, sender

    def Process(self, *, target, args, name):
        process = FakeProcess(target, args, name, self.child_behavior)
        self.processes.append(process)
        return process


class StatusReceiveFailureConnection(FakeReceiveConnection):
    def __init__(self, messages, error):
        super().__init__(messages)
        self.error = error

    def poll(self, timeout=0.0):
        del timeout
        return True

    def recv(self):
        raise self.error


class StatusReceiveFailureContext(FakeConnectionContext):
    def __init__(self, error):
        super().__init__(child_behavior=lambda _args: None)
        self.error = error

    def Pipe(self, *, duplex):
        if len(self.connections) != 2:
            return super().Pipe(duplex=duplex)
        if duplex:
            raise AssertionError("Only one-way pipes are expected")
        messages = queue.Queue()
        receiver = StatusReceiveFailureConnection(messages, self.error)
        sender = FakeSendConnection(messages)
        self.connections.extend((receiver, sender))
        return receiver, sender


class FakeProcess:
    def __init__(self, target, args, name, behavior):
        self.target = target
        self.args = args
        self.name = name
        self.behavior = behavior
        self.control_receiver = args[3].duplicate()
        self.alive = False
        self.terminated = False
        self.closed = False
        self.terminate_failures = 0
        self.pid = 12345
        self.exitcode = None
        self.child_args = None

    def start(self):
        self.alive = True
        self.exitcode = None
        self.child_args = (
            self.args[0],
            self.args[1].duplicate(),
            self.args[2].duplicate(),
            self.control_receiver,
            self.args[4],
        )
        if self.behavior is not None:
            self.behavior(self.child_args)

    def _close_child_endpoints(self):
        if self.child_args is not None:
            for connection in self.child_args[1:4]:
                connection.close()

    def is_alive(self):
        return self.alive

    def join(self, _timeout=None):
        control_receiver = self.control_receiver
        if control_receiver.poll() and not getattr(self, "ignore_stop", False):
            control_receiver.recv()
            status_connection = self.child_args[2]
            with status_connection.messages.mutex:
                status_messages = tuple(status_connection.messages.queue)
            has_release_status = any(
                isinstance(message, tuple)
                and message
                and message[0]
                in ("camera_release_status", "camera_release_error")
                for message in status_messages
            )
            if not has_release_status:
                status_connection.send(
                    ("camera_release_status", "not_applicable")
                )
            self.alive = False
            self.exitcode = 0
            self._close_child_endpoints()

    def terminate(self):
        if self.terminate_failures:
            self.terminate_failures -= 1
            raise OSError("synthetic termination failure")
        self.terminated = True
        self.alive = False
        self.exitcode = -15
        self._close_child_endpoints()

    def close(self):
        self.closed = True
        self.control_receiver.close()


class StalledTransportProcess(FakeProcess):
    def __init__(self, target, args, name, behavior, release):
        super().__init__(target, args, name, behavior)
        self.release = release
        self.thread = None

    def start(self):
        self.alive = True
        self.exitcode = None
        child_args = (
            self.args[0],
            self.args[1].duplicate(),
            self.args[2].duplicate(),
            self.control_receiver,
            self.args[4],
        )

        def run_child():
            try:
                self.behavior(child_args)
            finally:
                for connection in child_args[1:4]:
                    connection.close()
                self.alive = False
                self.exitcode = 0

        self.thread = threading.Thread(target=run_child, daemon=True)
        self.thread.start()

    def join(self, timeout=None):
        if self.thread is not None:
            self.thread.join(timeout)

    def terminate(self):
        self.terminated = True
        self.release.set()

    def close(self):
        self.closed = True
        self.control_receiver.close()


class StalledTransportContext(FakeConnectionContext):
    def __init__(self, *, child_behavior):
        super().__init__(child_behavior=child_behavior)
        self.frame_send_entered = threading.Event()
        self.release_frame_send = threading.Event()
        self._pipe_count = 0

    def Pipe(self, *, duplex):
        if duplex:
            raise AssertionError("Only one-way pipes are expected")
        messages = queue.Queue()
        receiver = FakeReceiveConnection(messages)
        if self._pipe_count == 0:
            sender = BlockingSendConnection(
                messages,
                self.frame_send_entered,
                self.release_frame_send,
            )
        else:
            sender = FakeSendConnection(messages)
        self._pipe_count += 1
        self.connections.extend((receiver, sender))
        return receiver, sender

    def Process(self, *, target, args, name):
        process = StalledTransportProcess(
            target,
            args,
            name,
            self.child_behavior,
            self.release_frame_send,
        )
        self.processes.append(process)
        return process


class FakeCamera:
    def __init__(self, frames=(), *, opened=True):
        self.frames = list(frames)
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened

    def read(self):
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def release(self):
        self.released = True


class SpawnFakeCamera:
    def isOpened(self):
        return True

    def read(self):
        return False, None

    def release(self):
        pass


def _spawn_synthetic_capture_target(
    camera_index,
    frame_sender,
    status_sender,
    control_receiver,
    measure_camera_reads,
):
    capture.cv2 = SimpleNamespace(
        VideoCapture=lambda _camera_index: SpawnFakeCamera()
    )
    capture.camera_capture_process(
        camera_index,
        frame_sender,
        status_sender,
        control_receiver,
        measure_camera_reads,
    )


class SpawnSyntheticCaptureContext:
    def __init__(self):
        self._context = multiprocessing.get_context("spawn")

    def Pipe(self, *, duplex):
        return self._context.Pipe(duplex=duplex)

    def Process(self, *, target, args, name):
        if target is not capture.camera_capture_process:
            raise AssertionError("ProcessCameraCapture used an unexpected child target")
        return self._context.Process(
            target=_spawn_synthetic_capture_target,
            args=args,
            name=name,
        )


def target_connections():
    frame_receiver, frame_sender = FakeConnectionContext().Pipe(duplex=False)
    status_receiver, status_sender = FakeConnectionContext().Pipe(duplex=False)
    control_receiver, _control_sender = FakeConnectionContext().Pipe(duplex=False)
    return (
        frame_receiver,
        frame_sender,
        status_receiver,
        status_sender,
        control_receiver,
    )


def receive_startup_messages(connection):
    messages = []
    while True:
        if not connection.poll(1.0):
            raise AssertionError("child did not complete its startup handshake")
        message = connection.recv()
        messages.append(message)
        if message[0] in ("ready", "error"):
            return messages


class LiveCameraCaptureTests(unittest.TestCase):
    def test_windows_spawn_handshake_with_synthetic_camera_target(self):
        timings = []
        controller = capture.ProcessCameraCapture(
            4,
            startup_timeout=10.0,
            context=SpawnSyntheticCaptureContext(),
            camera_read_timing_callback=timings.append,
        )
        try:
            controller.start()
            self.assertIn(
                "child_target_entered",
                [timing.phase for timing in controller._startup_phase_timings],
            )
            self.assertIn(
                "opencv_import_completed",
                [timing.phase for timing in controller._startup_phase_timings],
            )
            self.assertIn(
                "ready_message_received",
                [timing.phase for timing in controller._startup_phase_timings],
            )
            with controller._status_condition:
                reported_status = controller._status_condition.wait_for(
                    lambda: controller._error is not None,
                    timeout=5.0,
                )
            self.assertTrue(
                reported_status,
                "spawned child did not report a post-ready status",
            )
            self.assertEqual(controller.check_error(), "camera_read_failed")
            self.assertEqual(len(timings), 1)
            self.assertFalse(timings[0].success)
            self.assertIsNone(timings[0].frame_id)
        finally:
            controller.request_stop()
        self.assertEqual(controller.shutdown_diagnostic.camera_release_status, "confirmed")
        self.assertTrue(controller.shutdown_diagnostic.process_cleanup_confirmed)
        self.assertTrue(controller.shutdown_diagnostic.cleanup_confirmed)
        self.assertIsNone(controller.shutdown_diagnostic.camera_release_error)
        self.assertTrue(
            controller.shutdown_diagnostic.camera_read_timing_summary_received
        )
        self.assertEqual(controller.shutdown_diagnostic.camera_read_timing_errors, [])

    def test_child_reports_ready_frames_and_monotonic_paired_metadata(self):
        frames = [
            np.full((2, 3, 3), 7, dtype=np.uint8),
            np.full((2, 3, 3), 9, dtype=np.uint8),
        ]
        camera = FakeCamera(frames)
        cv2 = SimpleNamespace(VideoCapture=Mock(return_value=camera))
        endpoints = target_connections()
        frame_receiver, frame_sender, status_receiver, status_sender, control = endpoints
        with patch.object(capture, "cv2", cv2), patch.object(
            capture.time,
            "monotonic",
            side_effect=[10.125, 10.325],
        ):
            capture.camera_capture_process(2, frame_sender, status_sender, control)

        startup_messages = receive_startup_messages(status_receiver)
        self.assertEqual(
            [message[1] for message in startup_messages if message[0] == "phase"],
            [
                "child_target_entered",
                "opencv_import_started",
                "opencv_import_completed",
                "video_capture_construction_started",
                "video_capture_constructed",
                "camera_open_check_started",
                "camera_open_check_completed",
            ],
        )
        self.assertEqual(startup_messages[-1][0], "ready")
        self.assertEqual(len(startup_messages[-1]), 3)
        self.assertGreaterEqual(startup_messages[-1][2], 0)
        self.assertEqual(status_receiver.recv(), ("error", "camera_read_failed"))
        first = frame_receiver.recv()
        second = frame_receiver.recv()
        self.assertEqual((first[1], first[2], first[3]), (0, 0, 10.125))
        self.assertEqual((second[1], second[2], second[3]), (0, 1, 10.325))
        np.testing.assert_array_equal(first[4], frames[0])
        np.testing.assert_array_equal(second[4], frames[1])
        self.assertTrue(camera.released)
        self.assertEqual(cv2.VideoCapture.call_args.args, (2,))
        self.assertEqual(status_receiver.recv(), ("camera_release_status", "confirmed"))
        self.assertEqual(status_receiver.recv(), ("stopped",))

    def test_child_reports_camera_read_timings_when_requested(self):
        camera = FakeCamera([np.full((2, 3, 3), 7, dtype=np.uint8)])
        frame_receiver, frame_sender, status_receiver, status_sender, control = (
            target_connections()
        )
        with patch.object(
            capture,
            "cv2",
            SimpleNamespace(VideoCapture=Mock(return_value=camera)),
        ):
            capture.camera_capture_process(
                2,
                frame_sender,
                status_sender,
                control,
                measure_camera_reads=True,
            )

        messages = receive_startup_messages(status_receiver)
        while True:
            try:
                messages.append(status_receiver.recv())
            except EOFError:
                break
        timings = [
            message for message in messages
            if message[0] == "camera_read_timing"
        ]
        self.assertEqual(len(timings), 2)
        self.assertEqual(timings[0][1:3], (0, 0))
        self.assertTrue(timings[0][-1])
        self.assertIsNone(timings[1][2])
        self.assertFalse(timings[1][-1])
        for timing in timings:
            self.assertGreaterEqual(timing[6], 0.0)
            self.assertGreaterEqual(timing[5], timing[3])
        self.assertIn(("camera_read_timing_complete", 2), messages)
        self.assertTrue(camera.released)

    @staticmethod
    def successful_timing_message(attempt_id):
        started = 10.0 + attempt_id
        returned = started + 0.1
        return (
            "camera_read_timing",
            attempt_id,
            attempt_id,
            started,
            returned,
            returned,
            0.1,
            True,
        )

    def test_valid_camera_read_timing_passes_through_parent_status_handler(self):
        received = []
        controller = capture.ProcessCameraCapture(
            0,
            context=FakeConnectionContext(),
            camera_read_timing_callback=received.append,
        )

        controller._handle_status(self.successful_timing_message(0))
        controller._handle_status(("camera_read_timing_complete", 1))

        self.assertEqual(len(received), 1)
        self.assertEqual(received[0].read_attempt_id, 0)
        self.assertEqual(received[0].frame_id, 0)
        self.assertAlmostEqual(received[0].duration, 0.1)
        self.assertTrue(controller.camera_read_timing_summary_received)
        self.assertEqual(controller.camera_read_timing_errors, ())

    def test_camera_read_timing_detects_missing_duplicate_and_out_of_order_ids(self):
        cases = (
            (
                "missing",
                (0,),
                2,
                ("Missing camera read timing attempt IDs 1..1",),
                (0,),
            ),
            (
                "duplicate",
                (0, 0),
                1,
                ("Duplicate camera read timing attempt ID 0",),
                (0,),
            ),
            (
                "out_of_order",
                (0, 2, 1),
                3,
                (
                    "Missing camera read timing attempt IDs 1..1",
                    "Out-of-order camera read timing attempt ID 1",
                ),
                (0, 2),
            ),
        )
        for name, attempt_ids, attempt_count, expected_errors, expected_received in cases:
            with self.subTest(case=name):
                received = []
                controller = capture.ProcessCameraCapture(
                    0,
                    context=FakeConnectionContext(),
                    camera_read_timing_callback=received.append,
                )
                for attempt_id in attempt_ids:
                    controller._handle_status(
                        self.successful_timing_message(attempt_id)
                    )
                controller._handle_status(
                    ("camera_read_timing_complete", attempt_count)
                )

                self.assertEqual(
                    tuple(item.read_attempt_id for item in received),
                    expected_received,
                )
                for expected_error in expected_errors:
                    self.assertIn(
                        expected_error,
                        controller.camera_read_timing_errors,
                    )
                self.assertTrue(controller.camera_read_timing_summary_received)

    def test_malformed_timing_during_shutdown_does_not_interrupt_cleanup(self):
        def publish_statuses(args):
            status_sender = args[2]
            status_sender.send(("ready",))
            status_sender.send(("error", "synthetic original capture failure"))
            status_sender.send(("camera_read_timing", 0))
            status_sender.send(("camera_release_status", "invalid"))
            status_sender.send(("camera_release_status", "confirmed"))

        context = FakeConnectionContext(child_behavior=publish_statuses)
        controller = capture.ProcessCameraCapture(
            0,
            context=context,
            camera_read_timing_callback=lambda _timing: None,
        )
        with patch.object(capture.ProcessCameraCapture, "_receive", lambda _self: None):
            controller.start()
            controller.request_stop()

        diagnostic = controller.shutdown_diagnostic
        self.assertEqual(
            controller.check_error(),
            "synthetic original capture failure",
        )
        self.assertIn(
            "Malformed camera read timing message",
            controller.camera_read_timing_errors,
        )
        self.assertIn(
            "Camera read timing completion marker was not received",
            controller.camera_read_timing_errors,
        )
        self.assertEqual(len(controller.status_handler_errors), 1)
        self.assertEqual(diagnostic.camera_release_status, "confirmed")
        self.assertTrue(diagnostic.process_cleanup_confirmed)
        self.assertTrue(diagnostic.cleanup_confirmed)
        self.assertTrue(context.processes[0].closed)
        self.assertTrue(all(connection.closed for connection in context.connections))

    def test_child_camera_release_failure_reaches_parent_shutdown_diagnostic(self):
        class ReleaseFailureCamera(SpawnFakeCamera):
            def release(self):
                raise RuntimeError("synthetic camera release failure")

        context = FakeConnectionContext()

        def run_synthetic_child(args):
            with patch.object(
                capture,
                "cv2",
                SimpleNamespace(VideoCapture=lambda _index: ReleaseFailureCamera()),
            ):
                capture.camera_capture_process(*args)

        context.child_behavior = run_synthetic_child
        process_factory = context.Process

        def make_process(**kwargs):
            process = process_factory(**kwargs)

            def child_has_exited(_timeout=None):
                process.alive = False
                process.exitcode = 0

            process.join = child_has_exited
            return process

        context.Process = make_process
        controller = capture.ProcessCameraCapture(0, context=context)

        controller.start()
        controller.request_stop()

        diagnostic = controller.shutdown_diagnostic
        self.assertEqual(
            diagnostic.camera_release_error,
            "RuntimeError: synthetic camera release failure",
        )
        self.assertEqual(diagnostic.camera_release_status, "failed")
        self.assertTrue(diagnostic.process_cleanup_confirmed)
        self.assertFalse(diagnostic.cleanup_confirmed)
        self.assertTrue(diagnostic.receiver_thread_stopped)
        self.assertFalse(diagnostic.child_alive)

    def test_reset_during_blocked_read_discards_old_generation_frame(self):
        read_started = threading.Event()
        release_read = threading.Event()
        old_frame = np.full((1, 1, 3), 1, dtype=np.uint8)
        new_frame = np.full((1, 1, 3), 2, dtype=np.uint8)

        class ResetDuringReadCamera(FakeCamera):
            def __init__(self):
                super().__init__()
                self.read_count = 0

            def read(self):
                self.read_count += 1
                if self.read_count == 1:
                    read_started.set()
                    release_read.wait()
                    return True, old_frame
                if self.read_count == 2:
                    return True, new_frame
                return False, None

        camera = ResetDuringReadCamera()
        context = FakeConnectionContext()
        frame_receiver, frame_sender = context.Pipe(duplex=False)
        status_receiver, status_sender = context.Pipe(duplex=False)
        control_receiver, control_sender = context.Pipe(duplex=False)
        child = threading.Thread(
            target=capture.camera_capture_process,
            args=(0, frame_sender, status_sender, control_receiver),
        )
        with patch.object(
            capture,
            "cv2",
            SimpleNamespace(VideoCapture=Mock(return_value=camera)),
        ), patch.object(
            capture.time,
            "monotonic",
            side_effect=(3.0, 3.2),
        ):
            child.start()
            startup_messages = receive_startup_messages(status_receiver)
            self.assertEqual(startup_messages[-1][0], "ready")
            self.assertTrue(read_started.wait(1.0))
            control_sender.send(("reset", 1))
            release_read.set()
            child.join(1.0)

        self.assertFalse(child.is_alive())
        self.assertEqual(camera.read_count, 3)
        self.assertTrue(frame_receiver.poll())
        message = frame_receiver.recv()
        self.assertEqual((message[1], message[2], message[3]), (1, 1, 3.2))
        np.testing.assert_array_equal(message[4], new_frame)
        with self.assertRaises(EOFError):
            frame_receiver.recv()
        self.assertTrue(camera.released)
        control_sender.close()

    def test_camera_open_failure_reports_error_and_releases_in_child(self):
        camera = FakeCamera(opened=False)
        endpoints = target_connections()
        frame_receiver, frame_sender, status_receiver, status_sender, control = endpoints
        with patch.object(
            capture,
            "cv2",
            SimpleNamespace(VideoCapture=Mock(return_value=camera)),
        ):
            capture.camera_capture_process(8, frame_sender, status_sender, control)
        startup_messages = receive_startup_messages(status_receiver)
        status = startup_messages[-1]
        self.assertEqual(status[0], "error")
        self.assertIn("camera_unavailable", status[1])
        self.assertIn("isOpened() returned false", status[1])
        self.assertTrue(camera.released)
        self.assertTrue(frame_receiver.poll())
        with self.assertRaises(EOFError):
            frame_receiver.recv()

    def test_child_reports_opencv_import_failure(self):
        frame_receiver, frame_sender, status_receiver, status_sender, control = (
            target_connections()
        )
        with patch.object(capture, "cv2", capture._CV2_NOT_IMPORTED), patch.object(
            capture.importlib,
            "import_module",
            side_effect=ImportError("synthetic OpenCV import failure"),
        ), patch.object(capture, "_CV2_IMPORT_ERROR", None):
            capture.camera_capture_process(0, frame_sender, status_sender, control)

        startup_messages = receive_startup_messages(status_receiver)
        self.assertEqual(
            [message[1] for message in startup_messages if message[0] == "phase"],
            ["child_target_entered", "opencv_import_started"],
        )
        status = startup_messages[-1]
        self.assertEqual(status[0], "error")
        self.assertIn("OpenCV import failure", status[1])
        self.assertIn("synthetic OpenCV import failure", status[1])
        with self.assertRaises(EOFError):
            frame_receiver.recv()

    def test_child_status_pipe_send_failure_does_not_open_camera(self):
        frame_receiver, frame_sender, _status_receiver, _status_sender, control = (
            target_connections()
        )

        class FailingStatusSender:
            def send(self, _message):
                raise BrokenPipeError("synthetic status pipe send failure")

            def close(self):
                pass

        cv2 = SimpleNamespace(VideoCapture=Mock())
        with patch.object(capture, "cv2", cv2):
            capture.camera_capture_process(
                0,
                frame_sender,
                FailingStatusSender(),
                control,
            )

        cv2.VideoCapture.assert_not_called()
        with self.assertRaises(EOFError):
            frame_receiver.recv()

    def test_child_reports_video_capture_construction_failure(self):
        frame_receiver, frame_sender, status_receiver, status_sender, control = (
            target_connections()
        )
        cv2 = SimpleNamespace(
            VideoCapture=Mock(side_effect=RuntimeError("synthetic constructor error"))
        )
        with patch.object(capture, "cv2", cv2):
            capture.camera_capture_process(0, frame_sender, status_sender, control)

        startup_messages = receive_startup_messages(status_receiver)
        status = startup_messages[-1]
        self.assertEqual(status[0], "error")
        self.assertIn("VideoCapture construction", status[1])
        self.assertIn("RuntimeError: synthetic constructor error", status[1])
        with self.assertRaises(EOFError):
            frame_receiver.recv()

    def test_child_reports_exception_during_is_opened(self):
        class FailingOpenCamera(FakeCamera):
            def isOpened(self):
                raise RuntimeError("synthetic isOpened error")

        camera = FailingOpenCamera()
        frame_receiver, frame_sender, status_receiver, status_sender, control = (
            target_connections()
        )
        with patch.object(
            capture,
            "cv2",
            SimpleNamespace(VideoCapture=Mock(return_value=camera)),
        ):
            capture.camera_capture_process(0, frame_sender, status_sender, control)

        startup_messages = receive_startup_messages(status_receiver)
        status = startup_messages[-1]
        self.assertEqual(status[0], "error")
        self.assertIn("isOpened()", status[1])
        self.assertIn("RuntimeError: synthetic isOpened error", status[1])
        self.assertTrue(camera.released)
        with self.assertRaises(EOFError):
            frame_receiver.recv()

    def test_latest_frame_slot_replaces_waiting_frames_without_duplicates(self):
        slot = capture.LatestFrameBuffer()
        first = capture.CapturedFrame(np.asarray([1]), 0, 1.0, 0)
        second = capture.CapturedFrame(np.asarray([2]), 1, 1.2, 0)
        third = capture.CapturedFrame(np.asarray([3]), 2, 1.4, 0)
        self.assertTrue(slot.put(first))
        self.assertTrue(slot.put(second))
        self.assertTrue(slot.put(third))
        self.assertEqual(slot.dropped_frame_count, 2)
        self.assertIs(slot.get(), third)
        self.assertIsNone(slot.get(timeout=0))

    def test_generation_reset_discards_waiting_old_frames(self):
        slot = capture.LatestFrameBuffer()
        old = capture.CapturedFrame(np.asarray([1]), 0, 1.0, 0)
        current = capture.CapturedFrame(np.asarray([2]), 0, 2.0, 1)
        slot.put(old)
        slot.set_generation(1)
        self.assertFalse(slot.put(old))
        self.assertTrue(slot.put(current))
        self.assertIs(slot.get(), current)

    def test_process_reset_control_advances_generation_and_clears_waiting_frame(self):
        context = FakeConnectionContext(
            child_behavior=lambda args: args[2].send(("ready",))
        )
        controller = capture.ProcessCameraCapture(0, context=context)
        controller.start()
        old = capture.CapturedFrame(np.asarray([1]), 0, 1.0, 0)
        controller.frames.put(old)
        self.assertEqual(controller.reset_generation(), 1)
        self.assertEqual(controller._process.control_receiver.recv(), ("reset", 1))
        self.assertIsNone(controller.frames.get(timeout=0))
        self.assertFalse(controller.frames.put(old))
        controller.request_stop()

    def test_parent_process_handshake_receives_real_frame_payload_and_cleans_ipc(self):
        frames = [
            np.full((2, 2, 3), value, dtype=np.uint8)
            for value in (11, 12, 13)
        ]

        def publish(args):
            (
                _camera_index,
                frame_sender,
                status_sender,
                _control_receiver,
                _measure_camera_reads,
            ) = args
            status_sender.send(("ready",))
            for frame_id, frame in enumerate(frames):
                frame_sender.send(("frame", 0, frame_id, 4.25 + frame_id * 0.2, frame))

        context = FakeConnectionContext(child_behavior=publish)
        controller = capture.ProcessCameraCapture(0, context=context)
        controller.start()
        with controller.frames._condition:
            self.assertTrue(
                controller.frames._condition.wait_for(
                    lambda: controller.frames.dropped_frame_count == 2,
                    timeout=1.0,
                )
            )
        received = controller.frames.get(timeout=1.0)
        self.assertIsNotNone(received)
        self.assertEqual((received.frame_id, received.timestamp, received.generation), (2, 4.65, 0))
        np.testing.assert_array_equal(received.frame, frames[-1])
        controller.request_stop()
        self.assertTrue(all(connection.closed for connection in context.connections))

    def test_delayed_ready_is_received_with_phase_timings(self):
        child_entered = threading.Event()
        allow_ready = threading.Event()

        def delayed_ready(args):
            status_sender = args[2]
            started_at_ns = time.monotonic_ns()
            status_sender.send(
                ("phase", "child_target_entered", started_at_ns, 0.0)
            )
            child_entered.set()
            if not allow_ready.wait(timeout=2.0):
                raise TimeoutError("test did not release delayed ready status")
            ready_at_ns = time.monotonic_ns()
            status_sender.send(
                ("ready", ready_at_ns, (ready_at_ns - started_at_ns) / 1_000_000_000)
            )

        context = StalledTransportContext(child_behavior=delayed_ready)
        controller = capture.ProcessCameraCapture(
            0,
            startup_timeout=2.0,
            context=context,
        )
        startup_errors = []

        def start_capture():
            try:
                controller.start()
            except BaseException as exc:
                startup_errors.append(exc)

        starter = threading.Thread(target=start_capture)
        starter.start()
        self.assertTrue(child_entered.wait(timeout=1.0))
        allow_ready.set()
        starter.join(timeout=2.0)

        self.assertFalse(starter.is_alive())
        self.assertEqual(startup_errors, [])
        self.assertIn(
            "child_target_entered",
            [timing.phase for timing in controller._startup_phase_timings],
        )
        self.assertIn(
            "ready_message_sent",
            [timing.phase for timing in controller._startup_phase_timings],
        )
        self.assertIn(
            "ready_message_received",
            [timing.phase for timing in controller._startup_phase_timings],
        )
        controller.request_stop()

    def test_default_context_uses_windows_spawn_and_module_level_target(self):
        context = FakeConnectionContext(
            child_behavior=lambda args: args[2].send(("ready",))
        )
        with patch.object(
            capture.multiprocessing,
            "get_context",
            return_value=context,
        ) as get_context:
            controller = capture.ProcessCameraCapture(0)
            controller.start()
            get_context.assert_called_once_with("spawn")
            self.assertIs(controller._process.target, capture.camera_capture_process)
            self.assertEqual(controller._process.target.__module__, capture.__name__)
            controller.request_stop()

    def test_receiver_thread_start_failure_cleans_up_started_child(self):
        context = FakeConnectionContext(
            child_behavior=lambda args: args[2].send(("ready",))
        )
        controller = capture.ProcessCameraCapture(0, context=context)
        with patch.object(
            threading.Thread,
            "start",
            side_effect=RuntimeError("synthetic receiver startup failure"),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "synthetic receiver startup failure",
            ):
                controller.start()

        self.assertFalse(controller.is_alive)
        self.assertTrue(controller.is_stopped)
        self.assertTrue(context.processes[0].closed)
        self.assertTrue(all(connection.closed for connection in context.connections))

    def test_receiver_startup_and_cleanup_failures_preserve_retryable_child(self):
        context = FakeConnectionContext(
            child_behavior=lambda args: args[2].send(("ready",))
        )
        original_factory = context.Process

        def process_that_resists_stop(**kwargs):
            process = original_factory(**kwargs)
            process.ignore_stop = True
            process.terminate_failures = 1
            return process

        context.Process = process_that_resists_stop
        controller = capture.ProcessCameraCapture(0, context=context)
        with patch.object(
            threading.Thread,
            "start",
            side_effect=RuntimeError("synthetic receiver startup failure"),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "synthetic receiver startup failure",
            ) as raised:
                controller.start()

        process = context.processes[0]
        self.assertIsInstance(raised.exception.__cause__, RuntimeError)
        self.assertTrue(controller.is_alive)
        self.assertFalse(controller.is_stopped)
        self.assertFalse(process.closed)
        self.assertTrue(any(not connection.closed for connection in context.connections))

        controller.request_stop()
        self.assertFalse(controller.is_alive)
        self.assertTrue(controller.is_stopped)
        self.assertTrue(process.closed)
        self.assertTrue(all(connection.closed for connection in context.connections))

    def test_process_start_and_cleanup_failures_preserve_primary_exception(self):
        context = FakeConnectionContext(child_behavior=lambda _args: None)
        process_factory = context.Process

        def make_failing_process(**kwargs):
            process = process_factory(**kwargs)

            def fail_after_child_started():
                FakeProcess.start(process)
                process.ignore_stop = True
                process.terminate_failures = 1
                raise RuntimeError("synthetic process start error")

            process.start = fail_after_child_started
            return process

        context.Process = make_failing_process
        controller = capture.ProcessCameraCapture(0, context=context)

        with self.assertLogs(capture._LOGGER, level="ERROR"):
            with self.assertRaisesRegex(
                RuntimeError,
                "synthetic process start error",
            ) as raised:
                controller.start()

        diagnostic = controller.startup_diagnostic
        process = context.processes[0]
        self.assertEqual(diagnostic.phase, "starting_child")
        self.assertEqual(diagnostic.outcome, "startup_exception")
        self.assertEqual(
            diagnostic.startup_exception,
            "RuntimeError: synthetic process start error",
        )
        self.assertIsInstance(raised.exception.__cause__, RuntimeError)
        self.assertIn("Could not terminate capture process", str(raised.exception.__cause__))
        self.assertTrue(controller.is_alive)
        self.assertFalse(controller.is_stopped)
        self.assertFalse(process.closed)

        process.ignore_stop = False
        controller.request_stop()
        self.assertTrue(controller.is_stopped)
        self.assertTrue(all(connection.closed for connection in context.connections))

    def test_child_startup_failure_is_reported(self):
        def fail_to_open(args):
            args[2].send(("error", "camera_unavailable"))

        context = FakeConnectionContext(child_behavior=fail_to_open)
        controller = capture.ProcessCameraCapture(0, context=context)
        with self.assertRaisesRegex(capture.CaptureStartupError, "camera_unavailable"):
            controller.start()
        self.assertTrue(all(connection.closed for connection in context.connections))

    def test_non_ready_status_is_recorded_before_successful_cleanup(self):
        def report_initialization_failure(args):
            now_ns = time.monotonic_ns()
            args[2].send(("phase", "child_target_entered", now_ns, 0.0))
            args[2].send(("error", "camera initialization failed"))

        context = FakeConnectionContext(child_behavior=report_initialization_failure)
        controller = capture.ProcessCameraCapture(0, context=context)

        with self.assertLogs(capture._LOGGER, level="ERROR") as logs:
            with self.assertRaisesRegex(
                capture.CaptureStartupError,
                "camera initialization failed",
            ):
                controller.start()

        diagnostic = controller.startup_diagnostic
        self.assertIsNotNone(diagnostic)
        self.assertEqual(diagnostic.phase, "waiting_for_ready")
        self.assertEqual(diagnostic.camera_index, 0)
        self.assertEqual(diagnostic.child_pid, 12345)
        self.assertEqual(diagnostic.outcome, "child_error")
        self.assertEqual(
            diagnostic.received_status,
            ("error", "camera initialization failed"),
        )
        self.assertEqual(diagnostic.child_error, "camera initialization failed")
        self.assertIsNone(diagnostic.cleanup_exception)
        self.assertEqual(diagnostic.cleanup_outcome, "graceful")
        self.assertEqual(diagnostic.child_exitcode, 0)
        self.assertIn(
            "child_target_entered",
            [timing.phase for timing in diagnostic.phase_timings],
        )
        self.assertTrue(
            any("camera initialization failed" in message for message in logs.output)
        )
        self.assertTrue(controller.is_stopped)
        self.assertTrue(all(connection.closed for connection in context.connections))

    def _context_with_failed_first_termination(self, child_behavior):
        context = FakeConnectionContext(child_behavior=child_behavior)
        process_factory = context.Process

        def make_resistant_process(**kwargs):
            process = process_factory(**kwargs)
            process.ignore_stop = True
            process.terminate_failures = 1
            return process

        context.Process = make_resistant_process
        return context

    def test_non_ready_status_and_cleanup_failure_preserve_startup_error(self):
        context = self._context_with_failed_first_termination(
            lambda args: args[2].send(("error", "synthetic camera init error"))
        )
        controller = capture.ProcessCameraCapture(0, context=context)

        with self.assertLogs(capture._LOGGER, level="ERROR"):
            with self.assertRaisesRegex(
                capture.CaptureStartupError,
                "synthetic camera init error",
            ) as raised:
                controller.start()

        diagnostic = controller.startup_diagnostic
        process = context.processes[0]
        self.assertIsInstance(raised.exception.__cause__, RuntimeError)
        self.assertIn("Could not terminate capture process", str(raised.exception.__cause__))
        self.assertEqual(diagnostic.outcome, "child_error")
        self.assertEqual(
            diagnostic.cleanup_exception,
            "RuntimeError: Could not terminate capture process",
        )
        self.assertTrue(controller.is_alive)
        self.assertFalse(controller.is_stopped)
        self.assertFalse(process.closed)
        self.assertTrue(any(not connection.closed for connection in context.connections))

        process.ignore_stop = False
        controller.request_stop()
        self.assertTrue(controller.is_stopped)
        self.assertEqual(diagnostic.cleanup_outcome, "graceful")
        self.assertEqual(diagnostic.child_exitcode, 0)
        self.assertTrue(all(connection.closed for connection in context.connections))

    def test_startup_timeout_and_cleanup_failure_preserve_startup_error(self):
        context = self._context_with_failed_first_termination(lambda _args: None)
        clock = iter((0.0, 0.1, 0.2, 0.3, 0.4))
        controller = capture.ProcessCameraCapture(
            0,
            startup_timeout=0.15,
            context=context,
            monotonic=lambda: next(clock),
        )

        with self.assertLogs(capture._LOGGER, level="ERROR"):
            with self.assertRaisesRegex(
                capture.CaptureStartupError,
                "timed out",
            ) as raised:
                controller.start()

        diagnostic = controller.startup_diagnostic
        self.assertIsInstance(raised.exception.__cause__, RuntimeError)
        self.assertEqual(diagnostic.outcome, "timeout")
        self.assertEqual(
            diagnostic.cleanup_exception,
            "RuntimeError: Could not terminate capture process",
        )
        self.assertTrue(controller.is_alive)
        self.assertFalse(controller.is_stopped)
        context.processes[0].ignore_stop = False
        controller.request_stop()
        self.assertTrue(controller.is_stopped)
        self.assertEqual(diagnostic.cleanup_outcome, "graceful")
        self.assertEqual(diagnostic.child_exitcode, 0)

    def test_startup_eof_and_receive_exception_are_recorded(self):
        for error, expected_outcome in (
            (EOFError("synthetic status EOF"), "eof"),
            (OSError("synthetic status receive error"), "receive_exception"),
        ):
            with self.subTest(outcome=expected_outcome):
                context = StatusReceiveFailureContext(error)
                controller = capture.ProcessCameraCapture(0, context=context)
                with self.assertLogs(capture._LOGGER, level="ERROR"):
                    with self.assertRaises(capture.CaptureStartupError):
                        controller.start()
                diagnostic = controller.startup_diagnostic
                self.assertEqual(diagnostic.outcome, expected_outcome)
                self.assertEqual(
                    diagnostic.receive_exception,
                    f"{type(error).__name__}: {error}",
                )
                self.assertTrue(controller.is_stopped)

    def test_logging_failure_does_not_replace_startup_exception(self):
        context = FakeConnectionContext(
            child_behavior=lambda args: args[2].send(("error", "camera unavailable"))
        )
        controller = capture.ProcessCameraCapture(0, context=context)

        with patch.object(
            capture._LOGGER,
            "error",
            side_effect=RuntimeError("synthetic logger failure"),
        ), redirect_stderr(StringIO()):
            with self.assertRaisesRegex(
                capture.CaptureStartupError,
                "camera unavailable",
            ):
                controller.start()

        diagnostic = controller.startup_diagnostic
        self.assertIn("synthetic logger failure", diagnostic.logging_exception)

    def test_pid_and_exitcode_inspection_failures_are_recorded_independently(self):
        context = FakeConnectionContext(
            child_behavior=lambda args: args[2].send(
                ("error", "synthetic camera initialization failure")
            )
        )
        process_factory = context.Process

        class MetadataFailureProcess:
            def __init__(self, process):
                self._process = process

            @property
            def pid(self):
                raise RuntimeError("synthetic PID inspection failure")

            @property
            def exitcode(self):
                raise RuntimeError("synthetic exit-code inspection failure")

            def __getattr__(self, name):
                return getattr(self._process, name)

        def make_process(**kwargs):
            return MetadataFailureProcess(process_factory(**kwargs))

        context.Process = make_process
        controller = capture.ProcessCameraCapture(0, context=context)

        with self.assertLogs(capture._LOGGER, level="ERROR"):
            with self.assertRaisesRegex(
                capture.CaptureStartupError,
                "synthetic camera initialization failure",
            ):
                controller.start()

        diagnostic = controller.startup_diagnostic
        self.assertIsNone(diagnostic.child_pid)
        self.assertIsNone(diagnostic.child_exitcode)
        self.assertEqual(
            diagnostic.pid_error,
            "RuntimeError: synthetic PID inspection failure",
        )
        self.assertEqual(
            diagnostic.exitcode_error,
            "RuntimeError: synthetic exit-code inspection failure",
        )

    def test_diagnostic_formatting_failure_does_not_replace_startup_exception(self):
        class UnrepresentableStatus:
            def __repr__(self):
                raise RuntimeError("synthetic status repr failure")

            def __str__(self):
                raise RuntimeError("synthetic status string failure")

        context = FakeConnectionContext(
            child_behavior=lambda args: args[2].send(
                ("error", UnrepresentableStatus())
            )
        )
        controller = capture.ProcessCameraCapture(0, context=context)

        with redirect_stderr(StringIO()) as stderr:
            with self.assertRaisesRegex(
                capture.CaptureStartupError,
                "text unavailable",
            ):
                controller.start()

        diagnostic = controller.startup_diagnostic
        self.assertIn("synthetic status repr failure", diagnostic.logging_exception)
        self.assertIn("synthetic status repr failure", stderr.getvalue())

    def test_startup_timeout_is_bounded_and_cleans_process_resources(self):
        clock = iter((0.0, 0.1, 0.2, 0.3, 0.4))
        context = FakeConnectionContext(child_behavior=lambda _args: None)
        controller = capture.ProcessCameraCapture(
            0,
            startup_timeout=0.15,
            context=context,
            monotonic=lambda: next(clock),
        )
        with self.assertRaisesRegex(capture.CaptureStartupError, "timed out"):
            controller.start()
        phases = [
            timing.phase for timing in controller.startup_diagnostic.phase_timings
        ]
        self.assertIn("waiting_for_ready_started", phases)
        self.assertIn("startup_timeout", phases)
        self.assertNotIn("child_target_entered", phases)
        self.assertTrue(all(connection.closed for connection in context.connections))

    def test_timeout_records_forced_cleanup_and_exit_code_before_close(self):
        context = FakeConnectionContext(child_behavior=lambda _args: None)
        process_factory = context.Process

        def make_unresponsive_process(**kwargs):
            process = process_factory(**kwargs)
            process.ignore_stop = True
            return process

        context.Process = make_unresponsive_process
        controller = capture.ProcessCameraCapture(
            0,
            startup_timeout=0.01,
            shutdown_grace_period=0,
            context=context,
        )

        with self.assertRaisesRegex(capture.CaptureStartupError, "timed out"):
            controller.start()

        diagnostic = controller.startup_diagnostic
        process = context.processes[0]
        self.assertTrue(process.closed)
        self.assertEqual(diagnostic.cleanup_outcome, "forced")
        self.assertEqual(diagnostic.child_exitcode, -15)

    def test_child_crash_before_handshake_is_detected(self):
        def crash(_args):
            return None

        context = FakeConnectionContext(child_behavior=crash)
        controller = capture.ProcessCameraCapture(0, context=context)
        original_process = context.Process

        def crashed_process(**kwargs):
            process = original_process(**kwargs)

            def exit_before_handshake():
                FakeProcess.start(process)
                process.alive = False
                process.exitcode = 7
                process._close_child_endpoints()

            process.start = exit_before_handshake
            return process

        context.Process = crashed_process
        with self.assertRaisesRegex(capture.CaptureStartupError, "EOF"):
            controller.start()
        self.assertEqual(controller.startup_diagnostic.outcome, "eof")
        self.assertEqual(controller.startup_diagnostic.child_exitcode, 7)
        self.assertEqual(controller.startup_diagnostic.cleanup_outcome, "already_exited")

    def test_child_crash_after_handshake_is_reported_to_parent(self):
        context = FakeConnectionContext(
            child_behavior=lambda args: args[2].send(("ready",))
        )
        controller = capture.ProcessCameraCapture(0, context=context)
        controller.start()
        controller._process.alive = False
        with controller._status_condition:
            self.assertTrue(
                controller._status_condition.wait_for(
                    lambda: controller._error is not None,
                    timeout=1.0,
                )
            )
        self.assertEqual(controller.check_error(), "Capture process exited unexpectedly")
        controller.request_stop()
        diagnostic = controller.shutdown_diagnostic
        self.assertEqual(diagnostic.camera_release_status, "unknown")
        self.assertTrue(diagnostic.process_cleanup_confirmed)
        self.assertFalse(diagnostic.cleanup_confirmed)

    def test_forced_termination_path_is_used_after_grace_period(self):
        context = FakeConnectionContext(
            child_behavior=lambda args: args[2].send(("ready",))
        )
        controller = capture.ProcessCameraCapture(
            0,
            shutdown_grace_period=0,
            join_timeout=1,
            context=context,
        )
        controller.start()
        controller._process.ignore_stop = True
        controller.request_stop()
        self.assertTrue(controller._process.terminated)
        self.assertTrue(controller._process.closed)
        diagnostic = controller.shutdown_diagnostic
        self.assertEqual(diagnostic.termination_outcome, "forced")
        self.assertEqual(diagnostic.child_exitcode, -15)
        self.assertFalse(diagnostic.child_alive)
        self.assertEqual(diagnostic.camera_release_status, "unknown")
        self.assertTrue(diagnostic.process_cleanup_confirmed)
        self.assertFalse(diagnostic.cleanup_confirmed)

    def test_forced_termination_with_confirmed_release_is_not_clean(self):
        def child_reports_release_then_waits(args):
            args[2].send(("ready",))
            args[2].send(("camera_release_status", "confirmed"))

        context = FakeConnectionContext(
            child_behavior=child_reports_release_then_waits
        )
        controller = capture.ProcessCameraCapture(
            0,
            shutdown_grace_period=0,
            join_timeout=1,
            context=context,
        )
        controller.start()
        controller._process.ignore_stop = True

        controller.request_stop()

        diagnostic = controller.shutdown_diagnostic
        self.assertEqual(diagnostic.termination_outcome, "forced")
        self.assertEqual(diagnostic.camera_release_status, "confirmed")
        self.assertTrue(diagnostic.process_cleanup_confirmed)
        self.assertFalse(diagnostic.cleanup_confirmed)
        self.assertTrue(
            any("forced termination" in item for item in diagnostic.cleanup_failures)
        )

    def test_shutdown_snapshots_process_metadata_before_closing_handle(self):
        context = FakeConnectionContext(
            child_behavior=lambda args: args[2].send(("ready",))
        )
        process_factory = context.Process
        handles = []

        class ClosedHandleProcess:
            def __init__(self, process):
                self._process = process
                self.closed = False

            def __getattr__(self, name):
                if self.closed and name in {"pid", "exitcode", "is_alive"}:
                    raise AssertionError(
                        f"Process property {name} was accessed after close"
                    )
                return getattr(self._process, name)

            def close(self):
                self._process.close()
                self.closed = True

        def make_process(**kwargs):
            handle = ClosedHandleProcess(process_factory(**kwargs))
            handles.append(handle)
            return handle

        context.Process = make_process
        controller = capture.ProcessCameraCapture(0, context=context)
        controller.start()

        controller.request_stop()

        diagnostic = controller.shutdown_diagnostic
        self.assertTrue(handles[0].closed)
        self.assertEqual(diagnostic.child_pid, 12345)
        self.assertEqual(diagnostic.child_exitcode, 0)
        self.assertEqual(diagnostic.termination_outcome, "graceful")
        self.assertFalse(diagnostic.child_alive)
        self.assertTrue(diagnostic.process_handle_closed)
        self.assertTrue(diagnostic.receiver_thread_stopped)
        self.assertEqual(diagnostic.camera_release_status, "not_applicable")
        self.assertTrue(diagnostic.process_cleanup_confirmed)
        self.assertTrue(diagnostic.cleanup_confirmed)
        self.assertFalse(controller.is_alive)

    def test_closed_handle_close_failure_is_reported_without_reinspection(self):
        context = FakeConnectionContext(
            child_behavior=lambda args: args[2].send(("ready",))
        )
        process_factory = context.Process
        handles = []

        class ClosedHandleProcess:
            def __init__(self, process):
                self._process = process
                self.closed = False

            def __getattr__(self, name):
                if self.closed and name in {"pid", "exitcode", "is_alive"}:
                    raise AssertionError(
                        f"Process property {name} was accessed after close"
                    )
                return getattr(self._process, name)

            def close(self):
                self._process.close()
                self.closed = True
                raise OSError("synthetic close failure")

        def make_process(**kwargs):
            handle = ClosedHandleProcess(process_factory(**kwargs))
            handles.append(handle)
            return handle

        context.Process = make_process
        controller = capture.ProcessCameraCapture(0, context=context)
        controller.start()

        with self.assertRaisesRegex(RuntimeError, "Could not close capture process"):
            controller.request_stop()

        diagnostic = controller.shutdown_diagnostic
        self.assertTrue(handles[0].closed)
        self.assertEqual(diagnostic.child_pid, 12345)
        self.assertEqual(diagnostic.child_exitcode, 0)
        self.assertEqual(diagnostic.termination_outcome, "graceful")
        self.assertFalse(diagnostic.cleanup_confirmed)
        self.assertFalse(diagnostic.process_handle_closed)
        self.assertEqual(
            diagnostic.cleanup_exception,
            "RuntimeError: Could not close capture process",
        )
        self.assertFalse(controller.is_alive)

    def test_startup_error_survives_retryable_process_close_failure(self):
        context = FakeConnectionContext(child_behavior=lambda _args: None)
        process_factory = context.Process
        handles = []

        class FailingStartProcess:
            def __init__(self, process):
                self._process = process
                self.close_failures = 1

            def start(self):
                raise RuntimeError("original synthetic child startup failure")

            def is_alive(self):
                raise AssertionError("synthetic child never started")

            def close(self):
                if self.close_failures:
                    self.close_failures -= 1
                    raise OSError("synthetic process handle close failure")
                self._process.close()

            def __getattr__(self, name):
                return getattr(self._process, name)

        def make_process(**kwargs):
            handle = FailingStartProcess(process_factory(**kwargs))
            handles.append(handle)
            return handle

        context.Process = make_process
        controller = capture.ProcessCameraCapture(0, context=context)

        with self.assertLogs(capture._LOGGER, level="ERROR"):
            with self.assertRaisesRegex(
                RuntimeError,
                "original synthetic child startup failure",
            ) as raised:
                controller.start()

        diagnostic = controller.startup_diagnostic
        process = handles[0]
        self.assertEqual(
            diagnostic.startup_exception,
            "RuntimeError: original synthetic child startup failure",
        )
        self.assertEqual(
            diagnostic.cleanup_exception,
            "RuntimeError: Could not close capture process",
        )
        self.assertIsInstance(raised.exception.__cause__, RuntimeError)
        self.assertEqual(
            str(raised.exception.__cause__),
            "Could not close capture process",
        )
        self.assertIsNone(controller.shutdown_diagnostic.child_alive)
        self.assertFalse(controller.shutdown_diagnostic.cleanup_confirmed)
        self.assertFalse(controller.is_stopped)
        self.assertIs(controller._process, process)

        controller.request_stop()

        self.assertTrue(controller.is_stopped)
        self.assertTrue(controller.shutdown_diagnostic.cleanup_confirmed)

    def test_stalled_frame_send_is_terminated_with_bounded_shutdown(self):
        frame = np.ones((1, 1, 3), dtype=np.uint8)

        def block_sending_frame(args):
            (
                _camera_index,
                frame_sender,
                status_sender,
                _control_receiver,
                _measure_camera_reads,
            ) = args
            status_sender.send(("ready",))
            frame_sender.send(("frame", 0, 0, 1.0, frame))

        context = StalledTransportContext(child_behavior=block_sending_frame)
        controller = capture.ProcessCameraCapture(
            0,
            shutdown_grace_period=0,
            join_timeout=1.0,
            context=context,
        )
        controller.start()
        self.assertTrue(context.frame_send_entered.wait(1.0))

        controller.request_stop()

        self.assertTrue(context.processes[0].terminated)
        self.assertFalse(controller.is_alive)
        self.assertTrue(controller.is_stopped)
        self.assertTrue(all(connection.closed for connection in context.connections))

    def test_failed_termination_preserves_ownership_for_successful_retry(self):
        context = FakeConnectionContext(
            child_behavior=lambda args: args[2].send(("ready",))
        )
        controller = capture.ProcessCameraCapture(
            0,
            shutdown_grace_period=0,
            context=context,
        )
        controller.start()
        process = context.processes[0]
        process.ignore_stop = True
        process.terminate_failures = 1

        with self.assertRaisesRegex(RuntimeError, "Could not terminate"):
            controller.request_stop()

        diagnostic = controller.shutdown_diagnostic
        self.assertFalse(diagnostic.cleanup_confirmed)
        self.assertEqual(
            diagnostic.cleanup_exception,
            "RuntimeError: Could not terminate capture process",
        )
        self.assertEqual(
            diagnostic.cleanup_failures,
            ["RuntimeError: Could not terminate capture process"],
        )
        self.assertTrue(controller.is_alive)
        self.assertFalse(controller.is_stopped)
        self.assertFalse(process.closed)
        self.assertTrue(any(not connection.closed for connection in context.connections))

        controller.request_stop()
        controller.request_stop()

        self.assertFalse(controller.is_alive)
        self.assertTrue(controller.is_stopped)
        self.assertTrue(process.closed)
        self.assertTrue(all(connection.closed for connection in context.connections))
        self.assertTrue(diagnostic.process_cleanup_confirmed)
        self.assertEqual(diagnostic.camera_release_status, "unknown")
        self.assertFalse(diagnostic.cleanup_confirmed)
        self.assertEqual(diagnostic.termination_outcome, "forced")
        self.assertEqual(diagnostic.child_exitcode, -15)
        self.assertEqual(
            diagnostic.cleanup_failures,
            [
                "RuntimeError: Could not terminate capture process",
                "Camera release was not confirmed by the capture child",
                "Capture process required forced termination; "
                "camera release confirmation does not make shutdown graceful",
            ],
        )

    def test_malformed_frame_message_is_rejected(self):
        controller = capture.ProcessCameraCapture(0, context=FakeConnectionContext())
        with self.assertRaisesRegex(ValueError, "Malformed frame"):
            controller._handle_frame(("frame", 0))


if __name__ == "__main__":
    unittest.main()

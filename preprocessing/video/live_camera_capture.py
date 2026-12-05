"""Process-isolated OpenCV camera capture and bounded parent-side delivery."""

from __future__ import annotations

import importlib
import logging
import math
import multiprocessing
import sys
import threading
import time
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from typing import TYPE_CHECKING, Any, Callable, NoReturn

if TYPE_CHECKING:
    from numpy.typing import NDArray

_POLL_INTERVAL_SECONDS = 0.05
_LOGGER = logging.getLogger(__name__)
_CV2_NOT_IMPORTED = object()
_NUMPY_NOT_IMPORTED = object()
cv2: Any = _CV2_NOT_IMPORTED
np: Any = _NUMPY_NOT_IMPORTED
_CV2_IMPORT_ERROR: str | None = None


def _safe_text(value: Any) -> str:
    try:
        return str(value)
    except BaseException as exc:
        return f"<{type(value).__name__} text unavailable: {type(exc).__name__}>"


def _safe_exception_text(error: BaseException) -> str:
    return f"{type(error).__name__}: {_safe_text(error)}"


def _safe_repr(value: Any) -> str:
    try:
        return repr(value)
    except BaseException as exc:
        return f"<{type(value).__name__} repr failed: {_safe_exception_text(exc)}>"


@dataclass(frozen=True)
class CapturedFrame:
    frame: NDArray[Any]
    frame_id: int
    timestamp: float
    generation: int


@dataclass(frozen=True)
class CameraReadTiming:
    read_attempt_id: int
    frame_id: int | None
    read_start_time: float
    read_return_time: float | None
    read_completion_time: float
    duration: float
    success: bool


@dataclass
class CaptureStartupDiagnostic:
    phase: str
    camera_index: int
    child_pid: int | None
    outcome: str
    received_status: Any | None = None
    child_exitcode: int | None = None
    child_error: str | None = None
    receive_exception: str | None = None
    startup_exception: str | None = None
    pid_error: str | None = None
    exitcode_error: str | None = None
    cleanup_exception: str | None = None
    logging_exception: str | None = None
    phase_timings: tuple["CaptureStartupPhaseTiming", ...] = ()
    cleanup_outcome: str | None = None


@dataclass
class CaptureShutdownDiagnostic:
    termination_outcome: str = "not_started"
    child_pid: int | None = None
    child_exitcode: int | None = None
    child_alive: bool | None = None
    process_handle_closed: bool | None = None
    receiver_thread_stopped: bool | None = None
    process_cleanup_confirmed: bool = False
    cleanup_confirmed: bool = False
    pid_error: str | None = None
    exitcode_error: str | None = None
    cleanup_exception: str | None = None
    cleanup_failures: list[str] = field(default_factory=list)
    camera_release_status: str = "unknown"
    camera_release_error: str | None = None
    camera_read_timing_errors: list[str] = field(default_factory=list)
    status_handler_errors: list[str] = field(default_factory=list)
    camera_read_timing_summary_received: bool = False


@dataclass(frozen=True)
class CaptureStartupPhaseTiming:
    phase: str
    timestamp_monotonic_ns: int
    elapsed_seconds: float
    observed_elapsed_seconds: float


def _load_cv2() -> Any:
    global cv2, _CV2_IMPORT_ERROR
    if cv2 is _CV2_NOT_IMPORTED:
        try:
            cv2 = importlib.import_module("cv2")
        except Exception as exc:
            _CV2_IMPORT_ERROR = _safe_exception_text(exc)
            raise
    return cv2


def _load_numpy() -> Any:
    global np
    if np is _NUMPY_NOT_IMPORTED:
        try:
            np = importlib.import_module("numpy")
        except Exception as exc:
            raise RuntimeError(
                f"NumPy import failure while validating captured frames: "
                f"{_safe_exception_text(exc)}"
            ) from exc
    return np


def _report_startup_phase(
    status_sender: Connection,
    phase: str,
    started_at_ns: int,
) -> None:
    timestamp_ns = time.monotonic_ns()
    elapsed_seconds = max(0, timestamp_ns - started_at_ns) / 1_000_000_000
    status_sender.send(("phase", phase, timestamp_ns, elapsed_seconds))


class LatestFrameBuffer:
    """Keep only the newest unprocessed frame and count replacements."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._frame: CapturedFrame | None = None
        self._generation = 0
        self._last_frame_id = -1
        self._dropped_frame_count = 0
        self._closed = False

    def put(self, frame: CapturedFrame) -> bool:
        with self._condition:
            if self._closed or frame.generation != self._generation:
                return False
            if frame.frame_id <= self._last_frame_id:
                raise ValueError("Capture frame IDs must increase monotonically")
            self._last_frame_id = frame.frame_id
            if self._frame is not None:
                self._dropped_frame_count += 1
            self._frame = frame
            self._condition.notify_all()
            return True

    def get(self, timeout: float | None = None) -> CapturedFrame | None:
        with self._condition:
            if self._frame is None and not self._closed:
                self._condition.wait_for(
                    lambda: self._frame is not None or self._closed,
                    timeout=timeout,
                )
            frame = self._frame
            self._frame = None
            return frame

    def set_generation(self, generation: int) -> None:
        with self._condition:
            if generation <= self._generation:
                raise ValueError("Capture generations must increase monotonically")
            self._generation = generation
            self._last_frame_id = -1
            self._frame = None
            self._condition.notify_all()

    def close(self, *, clear_pending: bool = True) -> None:
        with self._condition:
            self._closed = True
            if clear_pending:
                self._frame = None
            self._condition.notify_all()

    @property
    def dropped_frame_count(self) -> int:
        with self._condition:
            return self._dropped_frame_count


def camera_capture_process(
    camera_index: int,
    frame_sender: Connection,
    status_sender: Connection,
    control_receiver: Connection,
    measure_camera_reads: bool = False,
) -> None:
    """Open, read, and release the camera only within the spawned child."""
    camera: Any | None = None
    camera_release_error: str | None = None
    frame_id = 0
    read_attempt_id = 0
    generation = 0
    try:
        started_at_ns = time.monotonic_ns()
        _report_startup_phase(status_sender, "child_target_entered", started_at_ns)
        _report_startup_phase(status_sender, "opencv_import_started", started_at_ns)
        try:
            cv2_module = _load_cv2()
        except Exception as exc:
            status_sender.send(
                ("error", f"OpenCV import failure: {_safe_exception_text(exc)}")
            )
            return
        if cv2_module is None:
            import_error = _CV2_IMPORT_ERROR or "OpenCV is unavailable in the capture process"
            status_sender.send(("error", f"OpenCV import failure: {import_error}"))
            return
        _report_startup_phase(status_sender, "opencv_import_completed", started_at_ns)
        _report_startup_phase(
            status_sender,
            "video_capture_construction_started",
            started_at_ns,
        )
        try:
            camera = cv2_module.VideoCapture(camera_index)
        except Exception as exc:
            status_sender.send(
                (
                    "error",
                    "Camera initialization failed during VideoCapture construction: "
                    f"{type(exc).__name__}: {exc}",
                )
            )
            return
        _report_startup_phase(
            status_sender,
            "video_capture_constructed",
            started_at_ns,
        )
        _report_startup_phase(
            status_sender,
            "camera_open_check_started",
            started_at_ns,
        )
        try:
            camera_opened = camera.isOpened()
        except Exception as exc:
            status_sender.send(
                (
                    "error",
                    "Camera initialization failed during isOpened(): "
                    f"{type(exc).__name__}: {exc}",
                )
            )
            return
        _report_startup_phase(
            status_sender,
            "camera_open_check_completed",
            started_at_ns,
        )
        if not camera_opened:
            status_sender.send(
                (
                    "error",
                    "camera_unavailable: VideoCapture.isOpened() returned false",
                )
            )
            return
        ready_timestamp_ns = time.monotonic_ns()
        ready_elapsed_seconds = max(
            0,
            ready_timestamp_ns - started_at_ns,
        ) / 1_000_000_000
        status_sender.send(("ready", ready_timestamp_ns, ready_elapsed_seconds))

        while True:
            generation, stopping = _read_control(control_receiver, generation)
            if stopping:
                break
            read_generation = generation
            read_started = time.monotonic() if measure_camera_reads else 0.0
            current_read_attempt_id = read_attempt_id
            read_attempt_id += 1
            try:
                success, frame = camera.read()
            except Exception:
                if measure_camera_reads:
                    read_completed = time.monotonic()
                    try:
                        status_sender.send((
                            "camera_read_timing",
                            current_read_attempt_id,
                            None,
                            read_started,
                            None,
                            read_completed,
                            read_completed - read_started,
                            False,
                        ))
                    except (BrokenPipeError, EOFError, OSError):
                        pass
                raise
            read_returned = time.monotonic() if measure_camera_reads else None
            if measure_camera_reads:
                assert read_returned is not None
                read_success = bool(success and frame is not None)
                try:
                    status_sender.send((
                        "camera_read_timing",
                        current_read_attempt_id,
                        frame_id if read_success else None,
                        read_started,
                        read_returned,
                        read_returned,
                        read_returned - read_started,
                        read_success,
                    ))
                except (BrokenPipeError, EOFError, OSError):
                    pass
            if not success or frame is None:
                generation, stopping = _read_control(control_receiver, generation)
                if stopping:
                    break
                status_sender.send(("error", "camera_read_failed"))
                break
            timestamp = time.monotonic()
            current_frame_id = frame_id
            frame_id += 1
            generation, stopping = _read_control(control_receiver, generation)
            if stopping or generation != read_generation:
                if stopping:
                    break
                continue
            frame_sender.send(
                ("frame", read_generation, current_frame_id, timestamp, frame)
            )
    except (BrokenPipeError, EOFError, OSError):
        # The parent may have closed IPC after a forced stop.
        pass
    except Exception as exc:
        try:
            status_sender.send(("error", f"{type(exc).__name__}: {exc}"))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        if measure_camera_reads:
            try:
                status_sender.send(
                    ("camera_read_timing_complete", read_attempt_id)
                )
            except (BrokenPipeError, EOFError, OSError):
                pass
        camera_release_status = "not_applicable"
        if camera is not None:
            try:
                camera.release()
                camera_release_status = "confirmed"
            except Exception as exc:
                camera_release_status = "failed"
                camera_release_error = _safe_exception_text(exc)
                try:
                    status_sender.send(
                        ("camera_release_error", camera_release_error)
                    )
                except (BrokenPipeError, EOFError, OSError):
                    pass
                print(
                    f"Capture-process camera release failed: {camera_release_error}",
                    file=sys.stderr,
                )
        try:
            status_sender.send(
                ("camera_release_status", camera_release_status)
            )
        except (BrokenPipeError, EOFError, OSError):
            pass
        try:
            status_sender.send(("stopped",))
        except (BrokenPipeError, EOFError, OSError):
            pass
        for connection in (frame_sender, status_sender, control_receiver):
            try:
                connection.close()
            except OSError:
                pass


def _read_control(connection: Connection, generation: int) -> tuple[int, bool]:
    stopping = False
    while connection.poll():
        message = connection.recv()
        if (
            not isinstance(message, tuple)
            or not message
            or message[0] not in ("stop", "reset")
        ):
            raise ValueError("Malformed capture control message")
        if message[0] == "stop":
            stopping = True
        elif (
            len(message) != 2
            or isinstance(message[1], bool)
            or not isinstance(message[1], int)
            or message[1] <= generation
        ):
            raise ValueError("Malformed capture reset generation")
        else:
            generation = message[1]
    return generation, stopping


class CaptureStartupError(RuntimeError):
    """Raised when the child cannot report successful camera startup."""


class ProcessCameraCapture:
    """Own the spawned camera process and continuously drain its frame pipe.

    ``start`` waits for a bounded camera-ready handshake. ``request_stop`` sends
    a graceful control message, waits for the configured grace period, then
    terminates and joins a stuck child before stopping the receiver and closing
    IPC endpoints. A script that starts this pipeline on Windows must guard its
    application entry point with ``if __name__ == "__main__"``.

    Startup diagnostics retain child and parent phase timings plus the child
    exit code and cleanup outcome before the process handle is closed.

    Frame transport uses a pipe. If its receiver stalls, a child send can block
    once the finite OS pipe buffer fills; shutdown waits for a bounded grace
    period and then terminates the child. The parent receiver is independent of
    MediaPipe processing and stores only one waiting frame.

    Terminating a blocked driver call bounds application shutdown but cannot
    guarantee immediate physical device release on every driver or OS.
    """

    def __init__(
        self,
        camera_index: int,
        *,
        startup_timeout: float = 5.0,
        shutdown_grace_period: float = 1.0,
        join_timeout: float = 1.0,
        context: Any | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        camera_read_timing_callback: Callable[[CameraReadTiming], None] | None = None,
    ) -> None:
        for name, value in (
            ("startup_timeout", startup_timeout),
            ("shutdown_grace_period", shutdown_grace_period),
            ("join_timeout", join_timeout),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a finite non-negative number")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite non-negative number")
        if startup_timeout == 0:
            raise ValueError("startup_timeout must be positive")
        if (
            camera_read_timing_callback is not None
            and not callable(camera_read_timing_callback)
        ):
            raise TypeError("camera_read_timing_callback must be callable")
        self.camera_index = camera_index
        self.startup_timeout = startup_timeout
        self.shutdown_grace_period = shutdown_grace_period
        self.join_timeout = join_timeout
        self._monotonic = monotonic
        self._camera_read_timing_callback = camera_read_timing_callback
        self._context = (
            context if context is not None else multiprocessing.get_context("spawn")
        )
        self.frames = LatestFrameBuffer()
        self._status_condition = threading.Condition()
        self._status: tuple[Any, ...] | None = None
        self._error: str | None = None
        self._camera_read_timing_errors: list[str] = []
        self._status_handler_errors: list[str] = []
        self._seen_camera_read_attempt_ids: set[int] = set()
        self._next_camera_read_attempt_id = 0
        self._camera_read_timing_summary_received = False
        self._camera_release_status = "not_applicable"
        self._camera_release_error: str | None = None
        self._process: Any | None = None
        self._frame_receiver: Connection | None = None
        self._status_receiver: Connection | None = None
        self._control_sender: Connection | None = None
        self._pending_connections: list[Connection] = []
        self._receiver_thread: threading.Thread | None = None
        self._receiver_stop = threading.Event()
        self._lock = threading.RLock()
        self._stop_lock = threading.Lock()
        self._started = False
        self._process_started = False
        self._stopping = False
        self._stopped = False
        self._generation = 0
        self._saw_stopped_status = False
        self._startup_diagnostic: CaptureStartupDiagnostic | None = None
        self._shutdown_diagnostic: CaptureShutdownDiagnostic | None = None
        self._startup_phase_timings: list[CaptureStartupPhaseTiming] = []
        self._startup_parent_started_ns: int | None = None
        self._process_close_attempted = False

    def start(self) -> None:
        """Start the child and require a bounded successful startup handshake."""
        with self._lock:
            if self._stopped:
                raise RuntimeError("Capture process has already been stopped")
            if self._started:
                return
            if self._process_started:
                raise RuntimeError("Capture process startup is already in progress")
            allocated: list[Connection] = []
            process = None
            phase = "creating_ipc"
            process_start_attempted = False
            try:
                frame_receiver, frame_sender = self._context.Pipe(duplex=False)
                allocated.extend((frame_receiver, frame_sender))
                status_receiver, status_sender = self._context.Pipe(duplex=False)
                allocated.extend((status_receiver, status_sender))
                control_receiver, control_sender = self._context.Pipe(duplex=False)
                allocated.extend((control_receiver, control_sender))
                self._frame_receiver = frame_receiver
                self._status_receiver = status_receiver
                self._control_sender = control_sender
                process = self._context.Process(
                    target=camera_capture_process,
                    args=(
                        self.camera_index,
                        frame_sender,
                        status_sender,
                        control_receiver,
                        self._camera_read_timing_callback is not None,
                    ),
                    name="live-isl-camera-capture",
                )
                self._process = process
                phase = "starting_child"
                process_start_attempted = True
                process.start()
                self._process_started = True
                self._camera_release_status = "unknown"
                self._startup_parent_started_ns = time.monotonic_ns()
                self._record_parent_startup_phase("child_process_started")
            except BaseException as startup_error:
                diagnostic = self._create_startup_diagnostic(
                    phase=phase,
                    outcome="startup_exception",
                    startup_exception=startup_error,
                )
                self._startup_diagnostic = diagnostic

                if process is not None and process_start_attempted:
                    try:
                        self._process_started = process.is_alive()
                    except AssertionError:
                        self._process_started = False
                    except Exception as state_error:
                        self._process_started = True
                        self._camera_release_status = "unknown"
                        diagnostic.receive_exception = _safe_exception_text(state_error)
                    if self._process_started:
                        self._camera_release_status = "unknown"

                parent_connections = (
                    self._frame_receiver,
                    self._status_receiver,
                    self._control_sender,
                )
                self._pending_connections.extend(
                    connection
                    for connection in allocated
                    if all(connection is not parent for parent in parent_connections)
                    and all(connection is not pending for pending in self._pending_connections)
                )
                self._log_startup_diagnostic(diagnostic)
                try:
                    self.request_stop()
                except BaseException as cleanup_error:
                    diagnostic.cleanup_exception = _safe_exception_text(cleanup_error)
                    self._log_startup_cleanup_failure(diagnostic, cleanup_error)
                    raise startup_error from cleanup_error
                raise
            frame_sender.close()
            status_sender.close()
            control_receiver.close()

        deadline = self._monotonic() + self.startup_timeout
        self._record_parent_startup_phase("waiting_for_ready_started")
        startup: Any | None = None
        outcome: str | None = None
        receive_exception: BaseException | None = None
        while self._monotonic() < deadline:
            remaining = max(0.0, deadline - self._monotonic())
            try:
                has_status = status_receiver.poll(
                    min(_POLL_INTERVAL_SECONDS, remaining)
                )
            except Exception as exc:
                outcome = "receive_exception"
                receive_exception = exc
                break
            if has_status:
                try:
                    startup = status_receiver.recv()
                except EOFError as exc:
                    outcome = "eof"
                    receive_exception = exc
                except Exception as exc:
                    outcome = "receive_exception"
                    receive_exception = exc
                else:
                    if self._is_child_phase_message(startup):
                        try:
                            self._record_child_startup_phase(startup)
                        except (TypeError, ValueError) as exc:
                            outcome = "receive_exception"
                            receive_exception = exc
                            break
                        continue
                    outcome = "status_received"
                    if self._is_ready_message(startup):
                        self._record_ready_startup_message(startup)
                break
            try:
                if not process.is_alive():
                    outcome = "child_exit"
                    break
            except Exception as exc:
                outcome = "process_state_exception"
                receive_exception = exc
                break

        if outcome is None:
            try:
                outcome = "timeout" if process.is_alive() else "child_exit"
            except Exception as exc:
                outcome = "process_state_exception"
                receive_exception = exc

        if outcome != "status_received" or not self._is_ready_message(startup):
            self._raise_startup_failure(
                outcome=outcome,
                received_status=startup,
                receive_exception=receive_exception,
            )

        with self._lock:
            self._receiver_thread = threading.Thread(
                target=self._receive,
                name="live-isl-frame-receiver",
                daemon=True,
            )
            receiver_thread = self._receiver_thread
        try:
            receiver_thread.start()
            self._record_parent_startup_phase("frame_receiver_thread_started")
        except BaseException as startup_error:
            diagnostic = self._create_startup_diagnostic(
                phase="starting_receiver_thread",
                outcome="receiver_thread_start_exception",
                received_status=("ready",),
                startup_exception=startup_error,
            )
            self._startup_diagnostic = diagnostic
            self._log_startup_diagnostic(diagnostic)
            try:
                self.request_stop()
            except BaseException as cleanup_error:
                diagnostic.cleanup_exception = _safe_exception_text(cleanup_error)
                self._log_startup_cleanup_failure(diagnostic, cleanup_error)
                raise startup_error from cleanup_error
            raise
        with self._lock:
            self._started = True
            self._record_parent_startup_phase("capture_start_completed")

    def _raise_startup_failure(
        self,
        *,
        outcome: str,
        received_status: Any | None,
        receive_exception: BaseException | None,
    ) -> NoReturn:
        self._record_parent_startup_phase(f"startup_{outcome}")
        diagnostic = self._create_startup_diagnostic(
            phase="waiting_for_ready",
            outcome=outcome,
            received_status=received_status,
            receive_exception=receive_exception,
        )
        child_error = diagnostic.child_error
        outcome = diagnostic.outcome
        self._startup_diagnostic = diagnostic
        self._log_startup_diagnostic(diagnostic)

        receive_error_text = diagnostic.receive_exception
        if outcome == "timeout":
            startup_error = CaptureStartupError(
                "Camera capture process startup timed out"
            )
        elif outcome == "child_exit":
            startup_error = CaptureStartupError(
                "Camera capture process child exited before startup handshake"
            )
        elif outcome == "eof":
            startup_error = CaptureStartupError(
                "Camera capture process startup ended with EOF before handshake"
            )
        elif outcome == "receive_exception":
            startup_error = CaptureStartupError(
                f"Camera capture process startup receive failed: {receive_error_text}"
            )
        elif outcome == "process_state_exception":
            startup_error = CaptureStartupError(
                f"Camera capture process startup state check failed: {receive_error_text}"
            )
        elif child_error is not None:
            startup_error = CaptureStartupError(
                f"Camera capture process failed to start: {child_error}"
            )
        else:
            startup_error = CaptureStartupError(
                "Camera capture process failed to start: invalid startup response"
            )

        try:
            self.request_stop()
        except BaseException as cleanup_error:
            diagnostic.cleanup_exception = _safe_exception_text(cleanup_error)
            self._log_startup_cleanup_failure(diagnostic, cleanup_error)
            raise startup_error from cleanup_error
        raise startup_error

    def _create_startup_diagnostic(
        self,
        *,
        phase: str,
        outcome: str,
        received_status: Any | None = None,
        receive_exception: BaseException | None = None,
        startup_exception: BaseException | None = None,
    ) -> CaptureStartupDiagnostic:
        child_error = None
        is_child_error = False
        if isinstance(received_status, tuple) and len(received_status) > 1:
            try:
                is_child_error = received_status[0] == "error"
            except BaseException:
                pass
        if is_child_error:
            child_error = _safe_text(received_status[1])
            outcome = "child_error"
        process = self._process
        pid_error = None
        try:
            child_pid = None if process is None else process.pid
        except BaseException as exc:
            child_pid = None
            pid_error = _safe_exception_text(exc)
        exitcode_error = None
        try:
            child_exitcode = None if process is None else process.exitcode
        except BaseException as exc:
            child_exitcode = None
            exitcode_error = _safe_exception_text(exc)

        receive_error_text = (
            None
            if receive_exception is None
            else _safe_exception_text(receive_exception)
        )
        startup_error_text = (
            None
            if startup_exception is None
            else _safe_exception_text(startup_exception)
        )
        return CaptureStartupDiagnostic(
            phase=phase,
            camera_index=self.camera_index,
            child_pid=child_pid,
            outcome=outcome,
            received_status=received_status,
            child_exitcode=child_exitcode,
            child_error=child_error,
            receive_exception=receive_error_text,
            startup_exception=startup_error_text,
            pid_error=pid_error,
            exitcode_error=exitcode_error,
            phase_timings=tuple(self._startup_phase_timings),
        )

    @staticmethod
    def _is_child_phase_message(message: Any) -> bool:
        return isinstance(message, tuple) and bool(message) and message[0] == "phase"

    @staticmethod
    def _is_ready_message(message: Any) -> bool:
        if not isinstance(message, tuple) or not message or message[0] != "ready":
            return False
        if len(message) == 1:
            return True
        return (
            len(message) == 3
            and isinstance(message[1], int)
            and not isinstance(message[1], bool)
            and message[1] >= 0
            and isinstance(message[2], (int, float))
            and not isinstance(message[2], bool)
            and math.isfinite(message[2])
            and message[2] >= 0
        )

    def _record_parent_startup_phase(self, phase: str) -> None:
        timestamp_ns = time.monotonic_ns()
        started_at_ns = self._startup_parent_started_ns
        elapsed_seconds = (
            0.0
            if started_at_ns is None
            else max(0, timestamp_ns - started_at_ns) / 1_000_000_000
        )
        self._startup_phase_timings.append(
            CaptureStartupPhaseTiming(
                phase=phase,
                timestamp_monotonic_ns=timestamp_ns,
                elapsed_seconds=elapsed_seconds,
                observed_elapsed_seconds=elapsed_seconds,
            )
        )

    def _record_child_startup_phase(self, message: tuple[Any, ...]) -> None:
        if (
            len(message) != 4
            or not isinstance(message[1], str)
            or not isinstance(message[2], int)
            or isinstance(message[2], bool)
            or message[2] < 0
            or not isinstance(message[3], (int, float))
            or isinstance(message[3], bool)
            or not math.isfinite(message[3])
            or message[3] < 0
        ):
            raise ValueError("Malformed child startup phase message")
        observed_at_ns = time.monotonic_ns()
        started_at_ns = self._startup_parent_started_ns
        observed_elapsed = (
            0.0
            if started_at_ns is None
            else max(0, observed_at_ns - started_at_ns) / 1_000_000_000
        )
        self._startup_phase_timings.append(
            CaptureStartupPhaseTiming(
                phase=message[1],
                timestamp_monotonic_ns=message[2],
                elapsed_seconds=float(message[3]),
                observed_elapsed_seconds=observed_elapsed,
            )
        )

    def _record_ready_startup_message(self, message: tuple[Any, ...]) -> None:
        if len(message) == 3:
            self._record_child_startup_phase(
                ("phase", "ready_message_sent", message[1], message[2])
            )
        self._record_parent_startup_phase("ready_message_received")

    def _log_startup_diagnostic(
        self,
        diagnostic: CaptureStartupDiagnostic,
    ) -> None:
        try:
            message = f"Camera capture startup diagnostic: {diagnostic!r}"
            _LOGGER.error("%s", message)
        except BaseException as logging_error:
            diagnostic.logging_exception = _safe_exception_text(logging_error)
            try:
                print(
                    self._startup_diagnostic_fallback(diagnostic),
                    file=sys.stderr,
                )
            except BaseException as fallback_error:
                diagnostic.logging_exception += (
                    f"; stderr reporting failed: {_safe_exception_text(fallback_error)}"
                )

    def _log_startup_cleanup_failure(
        self,
        diagnostic: CaptureStartupDiagnostic,
        cleanup_error: BaseException,
    ) -> None:
        try:
            message = (
                "Camera capture startup cleanup failed "
                f"({_safe_exception_text(cleanup_error)}); "
                f"startup diagnostic: {_safe_repr(diagnostic)}"
            )
            _LOGGER.error("%s", message)
        except BaseException as logging_error:
            diagnostic.logging_exception = _safe_exception_text(logging_error)
            try:
                print(
                    "Camera capture startup cleanup failed "
                    f"({_safe_exception_text(cleanup_error)}); "
                    f"{self._startup_diagnostic_fallback(diagnostic)}",
                    file=sys.stderr,
                )
            except BaseException as fallback_error:
                diagnostic.logging_exception += (
                    f"; stderr reporting failed: {_safe_exception_text(fallback_error)}"
                )

    @staticmethod
    def _startup_diagnostic_fallback(
        diagnostic: CaptureStartupDiagnostic,
    ) -> str:
        return (
            "Camera capture startup diagnostic "
            f"phase={_safe_repr(diagnostic.phase)} "
            f"camera_index={_safe_repr(diagnostic.camera_index)} "
            f"child_pid={_safe_repr(diagnostic.child_pid)} "
            f"outcome={_safe_repr(diagnostic.outcome)} "
            f"status={_safe_repr(diagnostic.received_status)} "
            f"child_exitcode={_safe_repr(diagnostic.child_exitcode)} "
            f"child_error={_safe_repr(diagnostic.child_error)} "
            f"pid_error={_safe_repr(diagnostic.pid_error)} "
            f"exitcode_error={_safe_repr(diagnostic.exitcode_error)}"
        )

    def _receive(self) -> None:
        frame_receiver = self._frame_receiver
        status_receiver = self._status_receiver
        process = self._process
        assert frame_receiver is not None
        assert status_receiver is not None
        assert process is not None
        try:
            while True:
                if self._receiver_stop.is_set():
                    if not process.is_alive():
                        self._drain_remaining(status_receiver, self._handle_status)
                        self._drain_remaining(frame_receiver, self._handle_frame)
                    break
                received = False
                if status_receiver.poll():
                    received = True
                    try:
                        message = status_receiver.recv()
                    except (EOFError, OSError):
                        message = None
                    if message is not None:
                        self._handle_status(message)
                if frame_receiver.poll():
                    received = True
                    try:
                        message = frame_receiver.recv()
                    except (EOFError, OSError):
                        message = None
                    if message is not None:
                        self._handle_frame(message)
                if not process.is_alive():
                    self._drain_remaining(status_receiver, self._handle_status)
                    self._drain_remaining(frame_receiver, self._handle_frame)
                    break
                if not received:
                    self._receiver_stop.wait(_POLL_INTERVAL_SECONDS)
        except (EOFError, OSError) as exc:
            if not self._receiver_stop.is_set():
                try:
                    process.join(_POLL_INTERVAL_SECONDS)
                    process_exited = not process.is_alive()
                except Exception:
                    process_exited = False
                if self._receiver_stop.is_set():
                    pass
                elif process_exited:
                    self._drain_remaining(status_receiver, self._handle_status)
                    self._drain_remaining(frame_receiver, self._handle_frame)
                else:
                    self._set_error(f"Capture IPC failed: {exc}")
        except Exception as exc:
            self._set_error(f"Malformed capture IPC message: {exc}")
        finally:
            if (
                not self._receiver_stop.is_set()
                and not self._saw_stopped_status
                and self.check_error() is None
                and not process.is_alive()
            ):
                self._set_error("Capture process exited unexpectedly")
            self.frames.close(clear_pending=False)
            with self._status_condition:
                self._status_condition.notify_all()

    @staticmethod
    def _drain_remaining(
        connection: Connection,
        handler: Callable[[Any], None],
        *,
        on_handler_error: Callable[[Exception], None] | None = None,
    ) -> None:
        while True:
            try:
                if not connection.poll():
                    return
                message = connection.recv()
            except (EOFError, OSError):
                return
            try:
                handler(message)
            except Exception as exc:
                if on_handler_error is None:
                    raise
                on_handler_error(exc)

    def _handle_status(self, message: Any) -> None:
        if not isinstance(message, tuple) or not message:
            raise ValueError("Malformed status message")
        if message[0] == "error":
            self._set_error(str(message[1] if len(message) > 1 else "capture error"))
        elif message[0] == "camera_release_error":
            with self._status_condition:
                self._camera_release_error = str(
                    message[1] if len(message) > 1 else "camera release failed"
                )
                self._camera_release_status = "failed"
                self._status_condition.notify_all()
        elif message[0] == "camera_release_status":
            if (
                len(message) != 2
                or message[1]
                not in ("confirmed", "failed", "not_applicable", "unknown")
            ):
                raise ValueError("Malformed camera release status")
            with self._status_condition:
                self._camera_release_status = message[1]
                self._status_condition.notify_all()
        elif message[0] == "camera_read_timing":
            self._handle_camera_read_timing(message)
        elif message[0] == "camera_read_timing_complete":
            self._handle_camera_read_timing_complete(message)
        elif message[0] == "stopped":
            self._saw_stopped_status = True
        elif message[0] != "ready":
            raise ValueError("Unknown capture status message")
        with self._status_condition:
            self._status = message
            self._status_condition.notify_all()

    def _handle_camera_read_timing(self, message: tuple[Any, ...]) -> None:
        if self._camera_read_timing_callback is None:
            self._record_camera_read_timing_error(
                "Unexpected camera read timing record while telemetry is disabled"
            )
            return
        if self._camera_read_timing_summary_received:
            self._record_camera_read_timing_error(
                "Camera read timing record arrived after the completion marker"
            )
            return
        if len(message) != 8:
            self._record_camera_read_timing_error(
                "Malformed camera read timing message"
            )
            return

        (
            _kind,
            read_attempt_id,
            frame_id,
            read_start_time,
            read_return_time,
            read_completion_time,
            duration,
            success,
        ) = message

        def finite_number(value: Any) -> bool:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return False
            try:
                return math.isfinite(value)
            except (OverflowError, TypeError, ValueError):
                return False

        if (
            type(read_attempt_id) is not int
            or read_attempt_id < 0
            or (
                frame_id is not None
                and (type(frame_id) is not int or frame_id < 0)
            )
            or not finite_number(read_start_time)
            or not finite_number(read_completion_time)
            or not finite_number(duration)
            or (
                read_return_time is not None
                and not finite_number(read_return_time)
            )
            or type(success) is not bool
            or (success and (frame_id is None or read_return_time is None))
            or (not success and frame_id is not None)
        ):
            self._record_camera_read_timing_error(
                "Invalid camera read timing data"
            )
            return

        start_time = float(read_start_time)
        completion_time = float(read_completion_time)
        return_time = (
            None if read_return_time is None else float(read_return_time)
        )
        reported_duration = float(duration)
        measured_end = completion_time if return_time is None else return_time
        if (
            completion_time < start_time
            or (return_time is not None and return_time < start_time)
            or (return_time is not None and return_time > completion_time)
            or not math.isclose(
                reported_duration,
                measured_end - start_time,
                rel_tol=1e-6,
                abs_tol=1e-9,
            )
        ):
            self._record_camera_read_timing_error(
                "Inconsistent camera read timing timestamps or duration"
            )
            return

        if read_attempt_id in self._seen_camera_read_attempt_ids:
            self._record_camera_read_timing_error(
                f"Duplicate camera read timing attempt ID {read_attempt_id}"
            )
            return
        if read_attempt_id < self._next_camera_read_attempt_id:
            self._seen_camera_read_attempt_ids.add(read_attempt_id)
            self._record_camera_read_timing_error(
                f"Out-of-order camera read timing attempt ID {read_attempt_id}"
            )
            return
        if read_attempt_id > self._next_camera_read_attempt_id:
            missing_end = read_attempt_id - 1
            self._record_camera_read_timing_error(
                "Missing camera read timing attempt IDs "
                f"{self._next_camera_read_attempt_id}..{missing_end}"
            )

        self._seen_camera_read_attempt_ids.add(read_attempt_id)
        self._next_camera_read_attempt_id = read_attempt_id + 1
        try:
            self._camera_read_timing_callback(
                CameraReadTiming(
                    read_attempt_id=read_attempt_id,
                    frame_id=frame_id,
                    read_start_time=start_time,
                    read_return_time=return_time,
                    read_completion_time=completion_time,
                    duration=reported_duration,
                    success=success,
                )
            )
        except Exception as exc:
            self._record_camera_read_timing_error(
                "Camera read timing callback failed: "
                f"{_safe_exception_text(exc)}"
            )

    def _handle_camera_read_timing_complete(self, message: tuple[Any, ...]) -> None:
        if self._camera_read_timing_callback is None:
            self._record_camera_read_timing_error(
                "Unexpected camera read timing completion marker while telemetry is disabled"
            )
            return
        if self._camera_read_timing_summary_received:
            self._record_camera_read_timing_error(
                "Duplicate camera read timing completion marker"
            )
            return
        if (
            len(message) != 2
            or type(message[1]) is not int
            or message[1] < 0
        ):
            self._record_camera_read_timing_error(
                "Malformed camera read timing completion marker"
            )
            return

        attempt_count = message[1]
        self._camera_read_timing_summary_received = True
        if attempt_count < self._next_camera_read_attempt_id:
            self._record_camera_read_timing_error(
                "Camera read timing completion count is smaller than the "
                "observed attempt IDs"
            )
        elif attempt_count > self._next_camera_read_attempt_id:
            self._record_camera_read_timing_error(
                "Missing camera read timing attempt IDs "
                f"{self._next_camera_read_attempt_id}..{attempt_count - 1}"
            )

    def _record_camera_read_timing_error(self, error: str) -> None:
        with self._status_condition:
            self._camera_read_timing_errors.append(error)
            self._status_condition.notify_all()

    def _record_status_handler_error(self, error: Exception) -> None:
        message = _safe_exception_text(error)
        with self._status_condition:
            self._status_handler_errors.append(message)
            self._status_condition.notify_all()

    def _handle_frame(self, message: Any) -> None:
        numpy = _load_numpy()
        if (
            not isinstance(message, tuple)
            or len(message) != 5
            or message[0] != "frame"
        ):
            raise ValueError("Malformed frame message")
        _, generation, frame_id, timestamp, frame = message
        if (
            isinstance(generation, bool)
            or not isinstance(generation, int)
            or isinstance(frame_id, bool)
            or not isinstance(frame_id, int)
            or frame_id < 0
            or isinstance(timestamp, bool)
            or not isinstance(timestamp, (int, float))
            or not math.isfinite(timestamp)
            or not isinstance(frame, numpy.ndarray)
        ):
            raise ValueError("Invalid frame metadata or data")
        self.frames.put(
            CapturedFrame(
                frame=frame,
                frame_id=frame_id,
                timestamp=float(timestamp),
                generation=generation,
            )
        )

    def _set_error(self, error: str) -> None:
        with self._status_condition:
            self._error = error
            self._status_condition.notify_all()

    def reset_generation(self) -> int:
        with self._lock:
            if not self._started or self._stopping or self._stopped:
                raise RuntimeError("Capture process is not running")
            self._generation += 1
            generation = self._generation
            self.frames.set_generation(generation)
            control_sender = self._control_sender
            if control_sender is None:
                raise RuntimeError("Capture control channel is unavailable")
            control_sender.send(("reset", generation))
            return generation

    def request_stop(self) -> None:
        """Request graceful child exit, then force-stop it within bounded waits."""
        with self._stop_lock:
            with self._lock:
                if self._stopped:
                    return
                self._stopping = True
                process = self._process
                control_sender = self._control_sender
                process_started = self._process_started

            diagnostic = self._shutdown_diagnostic
            if diagnostic is None:
                diagnostic = CaptureShutdownDiagnostic()
                diagnostic.camera_release_status = (
                    "unknown" if self._process_started else "not_applicable"
                )
                self._shutdown_diagnostic = diagnostic
            diagnostic.process_cleanup_confirmed = False
            diagnostic.cleanup_confirmed = False
            diagnostic.cleanup_exception = None

            cleanup_outcome = "not_started" if not process_started else "already_exited"
            try:
                close_was_attempted = self._process_close_attempted
                if process is not None and not close_was_attempted:
                    try:
                        diagnostic.child_pid = process.pid
                    except BaseException as exc:
                        diagnostic.pid_error = _safe_exception_text(exc)

                if (
                    process is not None
                    and process_started
                    and close_was_attempted
                ):
                    if diagnostic.child_alive is not False:
                        raise RuntimeError(
                            "Capture process state was not confirmed before handle close"
                        )
                    cleanup_outcome = diagnostic.termination_outcome
                elif process is not None and process_started:
                    child_alive = process.is_alive()
                    diagnostic.child_alive = child_alive
                    if child_alive:
                        diagnostic.termination_outcome = "graceful_pending"
                        if control_sender is not None:
                            try:
                                control_sender.send(("stop",))
                            except (BrokenPipeError, EOFError, OSError):
                                pass
                        process.join(self.shutdown_grace_period)
                        child_alive = process.is_alive()
                        diagnostic.child_alive = child_alive
                        if child_alive:
                            cleanup_outcome = "forced"
                            diagnostic.termination_outcome = cleanup_outcome
                            try:
                                process.terminate()
                            except BaseException as exc:
                                raise RuntimeError(
                                    "Could not terminate capture process"
                                ) from exc
                            process.join(self.join_timeout)
                            child_alive = process.is_alive()
                            diagnostic.child_alive = child_alive
                        else:
                            cleanup_outcome = "graceful"
                            diagnostic.termination_outcome = cleanup_outcome
                        if child_alive:
                            raise RuntimeError(
                                "Capture process remained alive after termination"
                            )
                    else:
                        process.join(self.join_timeout)
                    if process.is_alive():
                        diagnostic.child_alive = True
                        raise RuntimeError("Capture process is still alive")
                    diagnostic.child_alive = False

                    if not close_was_attempted:
                        try:
                            diagnostic.child_exitcode = process.exitcode
                            diagnostic.exitcode_error = None
                        except BaseException as exc:
                            diagnostic.child_exitcode = None
                            diagnostic.exitcode_error = _safe_exception_text(exc)

                diagnostic.termination_outcome = cleanup_outcome
                startup_diagnostic = self._startup_diagnostic
                if startup_diagnostic is not None:
                    startup_diagnostic.cleanup_outcome = cleanup_outcome
                    startup_diagnostic.child_exitcode = diagnostic.child_exitcode
                    startup_diagnostic.exitcode_error = diagnostic.exitcode_error

                self._receiver_stop.set()
                receiver_thread = self._receiver_thread
                if receiver_thread is not None and receiver_thread.ident is not None:
                    receiver_thread.join(self.join_timeout)
                    receiver_stopped = not receiver_thread.is_alive()
                    diagnostic.receiver_thread_stopped = receiver_stopped
                    if not receiver_stopped:
                        raise RuntimeError("Capture frame receiver did not stop")
                else:
                    diagnostic.receiver_thread_stopped = True

                if (
                    self._receiver_thread is None
                    or not self._receiver_thread.is_alive()
                ):
                    status_receiver = self._status_receiver
                    if status_receiver is not None:
                        self._drain_remaining(
                            status_receiver,
                            self._handle_status,
                            on_handler_error=self._record_status_handler_error,
                        )

                if (
                    self._camera_read_timing_callback is not None
                    and process_started
                    and not self._camera_read_timing_summary_received
                    and "Camera read timing completion marker was not received"
                    not in self._camera_read_timing_errors
                ):
                    self._record_camera_read_timing_error(
                        "Camera read timing completion marker was not received"
                    )

                with self._status_condition:
                    diagnostic.camera_release_status = (
                        self._camera_release_status
                    )
                    diagnostic.camera_release_error = self._camera_release_error
                    diagnostic.camera_read_timing_errors = list(
                        self._camera_read_timing_errors
                    )
                    diagnostic.status_handler_errors = list(
                        self._status_handler_errors
                    )
                    diagnostic.camera_read_timing_summary_received = (
                        self._camera_read_timing_summary_received
                    )
                if diagnostic.camera_release_error is not None:
                    diagnostic.camera_release_status = "failed"
                    release_failure = (
                        "Camera release failed: "
                        f"{diagnostic.camera_release_error}"
                    )
                    if release_failure not in diagnostic.cleanup_failures:
                        diagnostic.cleanup_failures.append(release_failure)
                elif diagnostic.camera_release_status == "unknown":
                    release_unknown = (
                        "Camera release was not confirmed by the capture child"
                    )
                    if release_unknown not in diagnostic.cleanup_failures:
                        diagnostic.cleanup_failures.append(release_unknown)

                self.frames.close()
                self._close_connections()
                if process is not None:
                    self._process_close_attempted = True
                    diagnostic.process_handle_closed = False
                    try:
                        process.close()
                    except (AttributeError, OSError, ValueError) as exc:
                        raise RuntimeError("Could not close capture process") from exc
                    else:
                        diagnostic.process_handle_closed = True
                with self._lock:
                    self._stopped = True
                diagnostic.process_cleanup_confirmed = (
                    (
                        diagnostic.child_alive is False
                        or diagnostic.termination_outcome == "not_started"
                    )
                    and diagnostic.receiver_thread_stopped is True
                    and (
                        process is None
                        or diagnostic.process_handle_closed is True
                    )
                )
                diagnostic.cleanup_confirmed = (
                    diagnostic.process_cleanup_confirmed
                    and diagnostic.termination_outcome != "forced"
                    and diagnostic.camera_release_status
                    in ("confirmed", "not_applicable")
                    and diagnostic.camera_release_error is None
                )
                if diagnostic.termination_outcome == "forced":
                    forced_failure = (
                        "Capture process required forced termination; "
                        "camera release confirmation does not make shutdown graceful"
                    )
                    if forced_failure not in diagnostic.cleanup_failures:
                        diagnostic.cleanup_failures.append(forced_failure)
                if startup_diagnostic is not None:
                    self._log_startup_diagnostic(startup_diagnostic)
            except BaseException as exc:
                diagnostic.process_cleanup_confirmed = False
                diagnostic.cleanup_confirmed = False
                diagnostic.cleanup_exception = _safe_exception_text(exc)
                diagnostic.cleanup_failures.append(diagnostic.cleanup_exception)
                if self._startup_diagnostic is not None:
                    self._startup_diagnostic.cleanup_exception = (
                        diagnostic.cleanup_exception
                    )
                raise

    stop = request_stop

    def check_error(self) -> str | None:
        with self._status_condition:
            return self._error

    @property
    def camera_read_timing_errors(self) -> tuple[str, ...]:
        with self._status_condition:
            return tuple(self._camera_read_timing_errors)

    @property
    def status_handler_errors(self) -> tuple[str, ...]:
        with self._status_condition:
            return tuple(self._status_handler_errors)

    @property
    def camera_read_timing_summary_received(self) -> bool:
        with self._status_condition:
            return self._camera_read_timing_summary_received

    @property
    def startup_diagnostic(self) -> CaptureStartupDiagnostic | None:
        return self._startup_diagnostic

    @property
    def shutdown_diagnostic(self) -> CaptureShutdownDiagnostic | None:
        return self._shutdown_diagnostic

    @property
    def is_alive(self) -> bool:
        with self._lock:
            process = self._process
            stopped = self._stopped
            close_attempted = self._process_close_attempted
            diagnostic = self._shutdown_diagnostic
        if stopped or close_attempted:
            if diagnostic is not None and diagnostic.child_alive is not None:
                return diagnostic.child_alive
            if stopped:
                return False
            raise RuntimeError(
                "Capture process state is unavailable after closing its handle"
            )
        return process is not None and process.is_alive()

    @property
    def is_stopped(self) -> bool:
        with self._lock:
            return self._stopped

    def _close_connections(self) -> None:
        connections = (
            self._frame_receiver,
            self._status_receiver,
            self._control_sender,
            *self._pending_connections,
        )
        first_error: Exception | None = None
        for connection in connections:
            if connection is not None:
                try:
                    connection.close()
                except Exception as exc:
                    if first_error is None:
                        first_error = exc
        if first_error is not None:
            raise RuntimeError("Could not close capture IPC connections") from first_error
        self._pending_connections.clear()

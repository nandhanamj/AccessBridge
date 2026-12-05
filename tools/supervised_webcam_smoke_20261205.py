from __future__ import annotations

import multiprocessing
import sys
import threading
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.video.live_camera_capture import (
    CaptureStartupDiagnostic,
    CaptureStartupPhaseTiming,
    ProcessCameraCapture,
)
from training.isl_lstm.live_pipeline import LiveISLPipeline


CHECKPOINT = (
    PROJECT_ROOT
    / "outputs"
    / "experiments"
    / "isl_lstm"
    / "run_20261203T200815Z_af5ecfb1a8"
    / "outer_fold_1_final.pt"
)

CHILD_STARTUP_PHASES = frozenset(
    {
        "child_target_entered",
        "opencv_import_started",
        "opencv_import_completed",
        "video_capture_construction_started",
        "video_capture_constructed",
        "camera_open_check_started",
        "camera_open_check_completed",
        "ready_message_sent",
    }
)

_RUN_STARTED_NS = time.monotonic_ns()
_WALL_ANCHOR = datetime.now(timezone.utc)
_CAPTURE: ProcessCameraCapture | None = None
_CHILD_PID: int | None = None
_PREDICTIONS: list[tuple[str, float]] = []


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
        return f"<{type(value).__name__} repr unavailable: {type(exc).__name__}>"


def format_event_timestamp(
    timestamp_ns: object | None,
    monotonic_anchor_ns: object,
    wall_anchor: object,
) -> str:
    if timestamp_ns is None:
        return "timestamp=unavailable"
    if (
        type(timestamp_ns) is not int
        or timestamp_ns < 0
        or type(monotonic_anchor_ns) is not int
        or monotonic_anchor_ns < 0
        or not isinstance(wall_anchor, datetime)
    ):
        return "timestamp=invalid"

    seconds, remainder_ns = divmod(
        timestamp_ns - monotonic_anchor_ns,
        1_000_000_000,
    )
    microseconds, remaining_nanoseconds = divmod(remainder_ns, 1_000)
    try:
        if wall_anchor.tzinfo is None or wall_anchor.utcoffset() is None:
            utc_anchor = wall_anchor.replace(tzinfo=timezone.utc)
        else:
            utc_anchor = wall_anchor.astimezone(timezone.utc)
        timestamp = utc_anchor + timedelta(
            seconds=seconds,
            microseconds=microseconds,
        )
    except (OverflowError, OSError, TypeError, ValueError):
        return "timestamp=invalid"

    formatted = timestamp.isoformat(timespec="microseconds")
    if formatted.endswith("+00:00"):
        return f"{formatted[:-6]}{remaining_nanoseconds:03d}+00:00"
    return f"{formatted}{remaining_nanoseconds:03d}"


def event(
    label: str,
    *,
    timestamp_ns: object | None = None,
    elapsed: float | None = None,
) -> None:
    if elapsed is None:
        elapsed = max(0, time.monotonic_ns() - _RUN_STARTED_NS) / 1_000_000_000
    timestamp = format_event_timestamp(
        timestamp_ns,
        _RUN_STARTED_NS,
        _WALL_ANCHOR,
    )
    print(f"EVENT {timestamp} elapsed={elapsed:.6f}s {label}", flush=True)


def report_startup_phases(
    phase_timings: Sequence[CaptureStartupPhaseTiming],
    *,
    child_pid: int | None,
) -> None:
    print(f"CHILD_PID {child_pid}", flush=True)
    for timing in phase_timings:
        detail = f"phase={timing.phase}"
        if timing.phase in CHILD_STARTUP_PHASES:
            detail += (
                f" child_elapsed={timing.elapsed_seconds:.6f}s"
                f" observed_elapsed={timing.observed_elapsed_seconds:.6f}s"
            )
        else:
            detail += f" elapsed={timing.elapsed_seconds:.6f}s"
        event(
            detail,
            timestamp_ns=timing.timestamp_monotonic_ns,
            elapsed=timing.elapsed_seconds,
        )


def feature_sample_count(pipeline: Any) -> int:
    webcam = pipeline.webcam_session
    if webcam is None:
        return 0
    count = getattr(webcam, "feature_sample_count", None)
    if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
        return count
    return len(webcam.feature_vectors)


def prediction_count(pipeline: Any) -> int:
    del pipeline
    return len(_PREDICTIONS)


def _thread_stopped(thread: threading.Thread | None) -> bool:
    return thread is None or not thread.is_alive()


def _capture_resources_stopped(
    capture_stopped: bool,
    receiver_stopped: bool,
    capture_thread_stopped: bool,
) -> bool:
    return (
        capture_stopped is True
        and receiver_stopped is True
        and capture_thread_stopped is True
    )


def build_shutdown_report(
    pipeline: Any,
    capture: ProcessCameraCapture | None,
) -> dict[str, Any]:
    shutdown = None if capture is None else capture.shutdown_diagnostic
    webcam = pipeline.webcam_session
    worker = pipeline.worker
    receiver = None if capture is None else capture._receiver_thread
    capture_thread = pipeline._capture_thread
    pipeline_stop_error = pipeline._stop_error
    webcam_cleanup_failures = (
        () if webcam is None else tuple(webcam.cleanup_failures)
    )
    capture_cleanup_failures = (
        () if shutdown is None else tuple(shutdown.cleanup_failures)
    )
    camera_release_error = (
        None if shutdown is None else shutdown.camera_release_error
    )
    camera_release_status = (
        "not_applicable"
        if shutdown is None
        else getattr(shutdown, "camera_release_status", "unknown")
    )
    termination_outcome = (
        None if shutdown is None else getattr(shutdown, "termination_outcome", None)
    )
    if camera_release_error is not None:
        release_failure = f"Camera release failed: {camera_release_error}"
        if release_failure not in capture_cleanup_failures:
            capture_cleanup_failures += (release_failure,)
    elif camera_release_status == "unknown":
        release_unknown = "Camera release was not confirmed by the capture child"
        if release_unknown not in capture_cleanup_failures:
            capture_cleanup_failures += (release_unknown,)
    elif camera_release_status == "failed":
        release_failure = "Camera release failed without diagnostic details"
        if release_failure not in capture_cleanup_failures:
            capture_cleanup_failures += (release_failure,)
    if termination_outcome == "forced":
        forced_failure = "Capture process required forced termination"
        if forced_failure not in capture_cleanup_failures:
            capture_cleanup_failures += (forced_failure,)
    cleanup_failures = capture_cleanup_failures + webcam_cleanup_failures
    if pipeline_stop_error is not None:
        cleanup_failures += (_safe_exception_text(pipeline_stop_error),)

    capture_stopped = (
        pipeline._webcam_shutdown_confirmed is True
        and (webcam is None or webcam.capture_stopped is True)
    )
    receiver_stopped = (
        (shutdown is None or shutdown.receiver_thread_stopped is True)
        and _thread_stopped(receiver)
    )
    capture_thread_stopped = (
        pipeline._capture_thread_joined is True
        and _thread_stopped(capture_thread)
    )
    capture_resources_stopped = _capture_resources_stopped(
        capture_stopped,
        receiver_stopped,
        capture_thread_stopped,
    )
    worker_stopped = (
        pipeline._worker_shutdown_confirmed is True
        and (worker is None or worker.is_alive is False)
    )
    child_stopped = capture is None or (
        shutdown is not None
        and (
            shutdown.child_alive is False
            or shutdown.termination_outcome == "not_started"
        )
    )
    shutdown_confirmed = (
        pipeline._state == "stopped"
        and capture_stopped
        and receiver_stopped
        and capture_thread_stopped
        and worker_stopped
        and child_stopped
        and pipeline_stop_error is None
        and not webcam_cleanup_failures
        and termination_outcome != "forced"
        and camera_release_error is None
        and camera_release_status in ("confirmed", "not_applicable")
        and not capture_cleanup_failures
        and (
            capture is None
            or (
                shutdown is not None
                and getattr(shutdown, "process_cleanup_confirmed", False)
            )
        )
        and (
            capture is None
            or (shutdown is not None and shutdown.cleanup_confirmed)
        )
    )

    return {
        "pipeline_state": pipeline._state,
        "child_pid": None if shutdown is None else shutdown.child_pid,
        "child_exitcode": None if shutdown is None else shutdown.child_exitcode,
        "termination_outcome": termination_outcome,
        "process_cleanup_confirmed": (
            True
            if shutdown is None
            else getattr(shutdown, "process_cleanup_confirmed", False)
        ),
        "child_alive": None if shutdown is None else shutdown.child_alive,
        "process_handle_closed": (
            None if shutdown is None else shutdown.process_handle_closed
        ),
        "capture_stopped": capture_stopped,
        "receiver_thread_stopped": receiver_stopped,
        "capture_thread_stopped": capture_thread_stopped,
        "capture_resources_stopped": capture_resources_stopped,
        "inference_worker_stopped": worker_stopped,
        "counts_final": (
            capture_resources_stopped
            and worker_stopped
            and pipeline._state == "stopped"
            and pipeline_stop_error is None
        ),
        "cleanup_confirmed": shutdown_confirmed,
        "cleanup_exception": (
            None if shutdown is None else shutdown.cleanup_exception
        ),
        "cleanup_failures": cleanup_failures,
        "capture_cleanup_failures": capture_cleanup_failures,
        "webcam_cleanup_failures": webcam_cleanup_failures,
        "pipeline_cleanup_exception": (
            None
            if pipeline_stop_error is None
            else _safe_exception_text(pipeline_stop_error)
        ),
        "webcam_exit_code": pipeline.webcam_exit_code,
        "capture_error": (
            None
            if pipeline._capture_error is None
            else _safe_repr(pipeline._capture_error)
        ),
        "pid_error": None if shutdown is None else shutdown.pid_error,
        "exitcode_error": None if shutdown is None else shutdown.exitcode_error,
        "camera_release_error": camera_release_error,
        "camera_release_status": camera_release_status,
        "feature_sample_count": feature_sample_count(pipeline),
        "prediction_count": prediction_count(pipeline),
    }


def report_shutdown(
    pipeline: Any,
    capture: ProcessCameraCapture | None,
) -> dict[str, Any]:
    report = build_shutdown_report(pipeline, capture)
    try:
        print(f"SHUTDOWN {report!r}", flush=True)
    except BaseException as exc:
        print(
            "SHUTDOWN "
            f"<report formatting unavailable: {_safe_exception_text(exc)}>",
            flush=True,
        )
    return report


def smoke_run_successful(
    pipeline: Any,
    shutdown: dict[str, Any],
    *,
    stop_error: BaseException | None = None,
) -> bool:
    return (
        stop_error is None
        and shutdown.get("cleanup_confirmed") is True
        and shutdown.get("process_cleanup_confirmed") is True
        and shutdown.get("termination_outcome") == "graceful"
        and shutdown.get("receiver_thread_stopped") is True
        and shutdown.get("camera_release_status")
        in ("confirmed", "not_applicable")
        and "camera_release_error" in shutdown
        and shutdown.get("camera_release_error") is None
        and pipeline._capture_error is None
        and type(pipeline.webcam_exit_code) is int
        and pipeline.webcam_exit_code == 0
    )


def _install_capture_observer() -> None:
    original_start = ProcessCameraCapture.start
    original_log_diagnostic = ProcessCameraCapture._log_startup_diagnostic

    def observe_start(self: ProcessCameraCapture) -> None:
        global _CAPTURE, _CHILD_PID
        _CAPTURE = self
        event("parent_capture_process_creation_started", timestamp_ns=time.monotonic_ns())
        original_start(self)
        process = self._process
        _CHILD_PID = None if process is None else process.pid

    def observe_startup_diagnostic(
        self: ProcessCameraCapture,
        diagnostic: CaptureStartupDiagnostic,
    ) -> None:
        if diagnostic.outcome == "timeout":
            last_child_phase = next(
                (
                    timing.phase
                    for timing in reversed(diagnostic.phase_timings)
                    if timing.phase in CHILD_STARTUP_PHASES
                ),
                "none",
            )
            report_startup_phases(
                diagnostic.phase_timings,
                child_pid=diagnostic.child_pid,
            )
            print(
                "STARTUP_TIMEOUT "
                f"last_child_phase={last_child_phase} "
                f"child_pid={diagnostic.child_pid} "
                f"child_exitcode={diagnostic.child_exitcode} "
                f"child_alive_at_timeout=True "
                f"pipe_outcome={diagnostic.outcome} "
                f"received_status={diagnostic.received_status!r} "
                f"receive_exception={diagnostic.receive_exception!r}",
                flush=True,
            )
        original_log_diagnostic(self, diagnostic)

    ProcessCameraCapture.start = observe_start
    ProcessCameraCapture._log_startup_diagnostic = observe_startup_diagnostic


def on_prediction(coordinated: Any) -> None:
    prediction = coordinated.prediction
    _PREDICTIONS.append((prediction.gloss, float(prediction.confidence)))
    if len(_PREDICTIONS) <= 8:
        print(
            f"PREDICTION count={len(_PREDICTIONS)} "
            f"gloss={prediction.gloss!r} confidence={prediction.confidence:.6f}",
            flush=True,
        )


def main() -> int:
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {CHECKPOINT}")

    _install_capture_observer()
    pipeline = LiveISLPipeline(
        CHECKPOINT,
        acknowledge_experimental_checkpoint=True,
        camera_index=0,
        inference_interval_seconds=1.0,
        warmup_frames=20,
        window_size=39,
        queue_capacity=1,
        prediction_callback=on_prediction,
    )

    try:
        pipeline.start()
    except BaseException as startup_error:
        print(
            f"STARTUP_EXCEPTION {_safe_exception_text(startup_error)}",
            flush=True,
        )
        try:
            traceback.print_exception(
                type(startup_error), startup_error, startup_error.__traceback__
            )
        except BaseException as formatting_error:
            print(
                "TRACEBACK_FORMATTING_EXCEPTION "
                f"{_safe_exception_text(formatting_error)}",
                file=sys.stderr,
                flush=True,
            )
        capture = _CAPTURE
        if capture is not None:
            diagnostic = capture.startup_diagnostic
            if diagnostic is not None:
                report_startup_phases(
                    diagnostic.phase_timings,
                    child_pid=diagnostic.child_pid,
                )
                try:
                    print(f"STARTUP_DIAGNOSTIC {diagnostic!r}", flush=True)
                except BaseException as formatting_error:
                    print(
                        "STARTUP_DIAGNOSTIC "
                        f"<formatting unavailable: {_safe_exception_text(formatting_error)}>",
                        flush=True,
                    )
            shutdown = report_shutdown(pipeline, capture)
        else:
            print(f"PIPELINE_STATE {pipeline._state}; no capture process was created")
            shutdown = build_shutdown_report(pipeline, None)
        print(
            "COUNTS "
            f"feature_samples={feature_sample_count(pipeline)} "
            f"predictions={prediction_count(pipeline)} "
            f"{'FINAL' if shutdown.get('counts_final') is True else 'PARTIAL'}",
            flush=True,
        )
        return 2

    event("pipeline_transitioned_to_running", timestamp_ns=time.monotonic_ns())
    capture = _CAPTURE
    if capture is None:
        raise RuntimeError("Capture process reference was not recorded")
    report_startup_phases(
        capture._startup_phase_timings,
        child_pid=_CHILD_PID,
    )
    print(
        "PREVIEW_PENDING Confirm the preview, demonstrate briefly, then press q.",
        flush=True,
    )

    capture_thread = pipeline._capture_thread
    if capture_thread is None:
        raise RuntimeError("Capture thread was not created")
    deadline = time.monotonic() + 120.0
    while capture_thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.25)
    if capture_thread.is_alive():
        print("SUPERVISION_DEADLINE reached; stopping the pipeline.", flush=True)

    stop_error: BaseException | None = None
    try:
        pipeline.stop()
    except BaseException as exc:
        stop_error = exc
        print(f"SHUTDOWN_EXCEPTION {_safe_exception_text(exc)}", flush=True)
        try:
            traceback.print_exception(type(exc), exc, exc.__traceback__)
        except BaseException as formatting_error:
            print(
                "SHUTDOWN_TRACEBACK_FORMATTING_EXCEPTION "
                f"{_safe_exception_text(formatting_error)}",
                file=sys.stderr,
                flush=True,
            )

    shutdown = report_shutdown(pipeline, capture)
    count_label = "FINAL" if shutdown["counts_final"] is True else "PARTIAL"
    print(
        f"COUNTS {count_label} "
        f"feature_samples={feature_sample_count(pipeline)} "
        f"predictions={prediction_count(pipeline)}",
        flush=True,
    )
    print(
        f"FINAL webcam_exit_code={pipeline.webcam_exit_code} "
        f"capture_error={None if pipeline._capture_error is None else _safe_repr(pipeline._capture_error)}",
        flush=True,
    )
    return 0 if smoke_run_successful(
        pipeline,
        shutdown,
        stop_error=stop_error,
    ) else 3


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())

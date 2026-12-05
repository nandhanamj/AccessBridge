from __future__ import annotations

import threading
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace

from preprocessing.video.live_camera_capture import CaptureShutdownDiagnostic
from tools.supervised_webcam_smoke_20261205 import (
    build_shutdown_report,
    feature_sample_count,
    report_shutdown,
    smoke_run_successful,
)


class ClosedProcessHandle:
    @property
    def pid(self):
        raise AssertionError("Closed process PID must not be accessed")

    @property
    def exitcode(self):
        raise AssertionError("Closed process exit code must not be accessed")

    def is_alive(self):
        raise AssertionError("Closed process state must not be accessed")


def stopped_pipeline():
    return SimpleNamespace(
        _state="stopped",
        _stop_error=None,
        _capture_error=None,
        _webcam_shutdown_confirmed=True,
        _capture_thread=None,
        _capture_thread_joined=True,
        _worker_shutdown_confirmed=True,
        webcam_session=SimpleNamespace(
            capture_stopped=True,
            cleanup_failures=[],
            feature_vectors=[],
            feature_sample_count=0,
        ),
        worker=None,
        webcam_exit_code=0,
    )


class ShutdownReportingTests(unittest.TestCase):
    def test_smoke_success_requires_cleanup_zero_exit_and_no_capture_error(self):
        pipeline = stopped_pipeline()
        shutdown = build_shutdown_report(
            pipeline,
            SimpleNamespace(
                _receiver_thread=None,
                shutdown_diagnostic=CaptureShutdownDiagnostic(
                    termination_outcome="graceful",
                    child_alive=False,
                    process_handle_closed=True,
                    receiver_thread_stopped=True,
                    process_cleanup_confirmed=True,
                    camera_release_status="confirmed",
                    cleanup_confirmed=True,
                ),
            ),
        )
        self.assertTrue(smoke_run_successful(pipeline, shutdown))
        self.assertTrue(shutdown["capture_resources_stopped"])
        self.assertTrue(shutdown["counts_final"])

    def test_smoke_success_rejects_nonzero_webcam_exit(self):
        pipeline = stopped_pipeline()
        pipeline.webcam_exit_code = 7
        shutdown = {"cleanup_confirmed": True}
        pipeline._capture_error = None
        self.assertFalse(smoke_run_successful(pipeline, shutdown))

    def test_smoke_success_rejects_missing_webcam_exit_code(self):
        pipeline = stopped_pipeline()
        pipeline.webcam_exit_code = None
        shutdown = {"cleanup_confirmed": True}
        self.assertFalse(smoke_run_successful(pipeline, shutdown))

    def test_smoke_success_rejects_capture_error(self):
        pipeline = stopped_pipeline()
        pipeline._capture_error = RuntimeError("synthetic capture error")
        shutdown = {"cleanup_confirmed": True}
        self.assertFalse(smoke_run_successful(pipeline, shutdown))

    def test_smoke_success_rejects_forced_termination_even_with_clean_flags(self):
        pipeline = stopped_pipeline()
        shutdown = {
            "cleanup_confirmed": True,
            "process_cleanup_confirmed": True,
            "termination_outcome": "forced",
            "receiver_thread_stopped": True,
            "camera_release_status": "confirmed",
            "camera_release_error": None,
        }

        self.assertFalse(smoke_run_successful(pipeline, shutdown))

    def test_smoke_success_rejects_missing_termination_outcome(self):
        pipeline = stopped_pipeline()
        shutdown = {
            "cleanup_confirmed": True,
            "process_cleanup_confirmed": True,
            "receiver_thread_stopped": True,
            "camera_release_status": "confirmed",
            "camera_release_error": None,
        }

        self.assertFalse(smoke_run_successful(pipeline, shutdown))

    def test_smoke_success_rejects_none_termination_outcome(self):
        pipeline = stopped_pipeline()
        shutdown = {
            "cleanup_confirmed": True,
            "process_cleanup_confirmed": True,
            "termination_outcome": None,
            "receiver_thread_stopped": True,
            "camera_release_status": "confirmed",
            "camera_release_error": None,
        }

        self.assertFalse(smoke_run_successful(pipeline, shutdown))

    def test_smoke_success_rejects_unknown_termination_outcome(self):
        pipeline = stopped_pipeline()
        shutdown = {
            "cleanup_confirmed": True,
            "process_cleanup_confirmed": True,
            "termination_outcome": "unexpected",
            "receiver_thread_stopped": True,
            "camera_release_status": "confirmed",
            "camera_release_error": None,
        }

        self.assertFalse(smoke_run_successful(pipeline, shutdown))

    def test_smoke_success_rejects_unconfirmed_receiver_cleanup(self):
        pipeline = stopped_pipeline()
        shutdown = {
            "cleanup_confirmed": True,
            "process_cleanup_confirmed": True,
            "termination_outcome": "graceful",
            "receiver_thread_stopped": False,
            "camera_release_status": "confirmed",
            "camera_release_error": None,
        }

        self.assertFalse(smoke_run_successful(pipeline, shutdown))

    def test_smoke_success_rejects_missing_receiver_confirmation(self):
        pipeline = stopped_pipeline()
        shutdown = {
            "cleanup_confirmed": True,
            "process_cleanup_confirmed": True,
            "termination_outcome": "graceful",
            "camera_release_status": "confirmed",
            "camera_release_error": None,
        }

        self.assertFalse(smoke_run_successful(pipeline, shutdown))

    def test_smoke_success_rejects_missing_camera_release_error(self):
        pipeline = stopped_pipeline()
        shutdown = {
            "cleanup_confirmed": True,
            "process_cleanup_confirmed": True,
            "termination_outcome": "graceful",
            "receiver_thread_stopped": True,
            "camera_release_status": "confirmed",
        }

        self.assertFalse(smoke_run_successful(pipeline, shutdown))

    def test_smoke_success_rejects_camera_release_error(self):
        pipeline = stopped_pipeline()
        shutdown = {
            "cleanup_confirmed": True,
            "process_cleanup_confirmed": True,
            "termination_outcome": "graceful",
            "receiver_thread_stopped": True,
            "camera_release_status": "confirmed",
            "camera_release_error": "synthetic release failure",
        }

        self.assertFalse(smoke_run_successful(pipeline, shutdown))

    def test_smoke_success_rejects_unconfirmed_process_cleanup(self):
        pipeline = stopped_pipeline()
        shutdown = {
            "cleanup_confirmed": True,
            "process_cleanup_confirmed": False,
            "termination_outcome": "graceful",
            "receiver_thread_stopped": True,
            "camera_release_status": "confirmed",
            "camera_release_error": None,
        }

        self.assertFalse(smoke_run_successful(pipeline, shutdown))

    def test_graceful_confirmed_release_and_complete_cleanup_succeeds(self):
        pipeline = stopped_pipeline()
        shutdown = {
            "cleanup_confirmed": True,
            "process_cleanup_confirmed": True,
            "termination_outcome": "graceful",
            "receiver_thread_stopped": True,
            "camera_release_status": "confirmed",
            "camera_release_error": None,
        }

        self.assertTrue(smoke_run_successful(pipeline, shutdown))

    def test_reports_saved_process_metadata_without_reading_closed_handle(self) -> None:
        for outcome, exitcode in (("graceful", 0), ("forced", -15)):
            with self.subTest(outcome=outcome):
                capture = SimpleNamespace(
                    _process=ClosedProcessHandle(),
                    _receiver_thread=None,
                    shutdown_diagnostic=CaptureShutdownDiagnostic(
                        termination_outcome=outcome,
                        child_pid=31415,
                        child_exitcode=exitcode,
                        child_alive=False,
                        process_handle_closed=True,
                        receiver_thread_stopped=True,
                        process_cleanup_confirmed=True,
                        camera_release_status=(
                            "not_applicable" if outcome == "graceful" else "unknown"
                        ),
                        cleanup_confirmed=outcome == "graceful",
                    ),
                )
                output = StringIO()
                with redirect_stdout(output):
                    report = report_shutdown(stopped_pipeline(), capture)

                self.assertEqual(report["child_pid"], 31415)
                self.assertEqual(report["child_exitcode"], exitcode)
                self.assertEqual(report["termination_outcome"], outcome)
                self.assertTrue(report["process_cleanup_confirmed"])
                self.assertEqual(
                    report["camera_release_status"],
                    "not_applicable" if outcome == "graceful" else "unknown",
                )
                self.assertEqual(report["cleanup_confirmed"], outcome == "graceful")
                if outcome == "forced":
                    self.assertFalse(smoke_run_successful(stopped_pipeline(), report))
                self.assertIn(f"'termination_outcome': '{outcome}'", output.getvalue())

    def test_clean_success_requires_graceful_release_confirmation(self) -> None:
        cases = (
            ("forced", "confirmed", None, False),
            ("forced", "unknown", None, False),
            ("graceful", "confirmed", None, True),
            ("graceful", "failed", "RuntimeError: release failure", False),
            ("graceful", "unknown", None, False),
        )
        for termination, release_status, release_error, expected_success in cases:
            with self.subTest(
                termination=termination,
                release_status=release_status,
            ):
                pipeline = stopped_pipeline()
                diagnostic = CaptureShutdownDiagnostic(
                    termination_outcome=termination,
                    child_pid=31415,
                    child_exitcode=-15 if termination == "forced" else 0,
                    child_alive=False,
                    process_handle_closed=True,
                    receiver_thread_stopped=True,
                    process_cleanup_confirmed=True,
                    camera_release_status=release_status,
                    camera_release_error=release_error,
                    cleanup_confirmed=(
                        termination != "forced" and release_status == "confirmed"
                    ),
                )
                capture = SimpleNamespace(
                    _receiver_thread=None,
                    shutdown_diagnostic=diagnostic,
                )

                report = build_shutdown_report(pipeline, capture)

                self.assertTrue(report["process_cleanup_confirmed"])
                self.assertEqual(report["termination_outcome"], termination)
                self.assertEqual(report["camera_release_status"], release_status)
                self.assertEqual(report["cleanup_confirmed"], expected_success)
                self.assertEqual(
                    smoke_run_successful(pipeline, report),
                    expected_success,
                )

    def test_cleanup_failure_is_reported_as_unconfirmed(self) -> None:
        cleanup_error = "RuntimeError: Capture frame receiver did not stop"
        capture = SimpleNamespace(
            _process=ClosedProcessHandle(),
            _receiver_thread=None,
            shutdown_diagnostic=CaptureShutdownDiagnostic(
                termination_outcome="graceful",
                child_pid=31415,
                child_exitcode=0,
                child_alive=False,
                process_handle_closed=True,
                receiver_thread_stopped=False,
                cleanup_confirmed=False,
                cleanup_exception=cleanup_error,
                cleanup_failures=[cleanup_error],
            ),
        )
        pipeline = stopped_pipeline()
        pipeline._state = "cleanup_pending"

        report = build_shutdown_report(pipeline, capture)

        self.assertFalse(report["cleanup_confirmed"])
        self.assertFalse(report["receiver_thread_stopped"])
        self.assertEqual(report["cleanup_exception"], cleanup_error)
        self.assertEqual(
            report["cleanup_failures"],
            (
                cleanup_error,
                "Camera release was not confirmed by the capture child",
            ),
        )

    def test_webcam_cleanup_failure_is_not_reported_as_clean_shutdown(self) -> None:
        pipeline = stopped_pipeline()
        pipeline.webcam_session.cleanup_failures.append(
            "Holistic close failed: RuntimeError: synthetic close failure"
        )
        capture = SimpleNamespace(
            _receiver_thread=None,
            shutdown_diagnostic=CaptureShutdownDiagnostic(
                termination_outcome="graceful",
                child_pid=31415,
                child_exitcode=0,
                child_alive=False,
                process_handle_closed=True,
                receiver_thread_stopped=True,
                process_cleanup_confirmed=True,
                camera_release_status="not_applicable",
                cleanup_confirmed=True,
            ),
        )

        report = build_shutdown_report(pipeline, capture)

        self.assertFalse(report["cleanup_confirmed"])
        self.assertEqual(len(report["cleanup_failures"]), 1)
        self.assertIn("Holistic close failed", report["cleanup_failures"][0])

    def test_camera_release_failure_is_included_in_parent_report(self) -> None:
        pipeline = stopped_pipeline()
        capture = SimpleNamespace(
            _receiver_thread=None,
            shutdown_diagnostic=CaptureShutdownDiagnostic(
                termination_outcome="graceful",
                child_pid=31415,
                child_exitcode=0,
                child_alive=False,
                process_handle_closed=True,
                receiver_thread_stopped=True,
                process_cleanup_confirmed=True,
                camera_release_status="failed",
                cleanup_confirmed=False,
                camera_release_error="RuntimeError: synthetic release failure",
            ),
        )

        report = build_shutdown_report(pipeline, capture)

        self.assertFalse(report["cleanup_confirmed"])
        self.assertEqual(
            report["camera_release_error"],
            "RuntimeError: synthetic release failure",
        )
        self.assertTrue(
            any("camera release" in failure.lower() for failure in report["cleanup_failures"])
        )
        self.assertFalse(smoke_run_successful(pipeline, report))

    def test_child_exit_without_release_confirmation_is_not_clean(self) -> None:
        pipeline = stopped_pipeline()
        capture = SimpleNamespace(
            _receiver_thread=None,
            shutdown_diagnostic=CaptureShutdownDiagnostic(
                termination_outcome="graceful",
                child_pid=31415,
                child_exitcode=0,
                child_alive=False,
                process_handle_closed=True,
                receiver_thread_stopped=True,
                process_cleanup_confirmed=True,
                camera_release_status="unknown",
                cleanup_confirmed=False,
            ),
        )

        report = build_shutdown_report(pipeline, capture)

        self.assertTrue(report["process_cleanup_confirmed"])
        self.assertEqual(report["camera_release_status"], "unknown")
        self.assertFalse(report["cleanup_confirmed"])
        self.assertFalse(smoke_run_successful(pipeline, report))

    def test_counts_are_partial_while_capture_receiver_thread_is_running(self) -> None:
        release_receiver = threading.Event()
        receiver = threading.Thread(target=release_receiver.wait)
        receiver.start()
        capture = SimpleNamespace(
            _receiver_thread=receiver,
            shutdown_diagnostic=CaptureShutdownDiagnostic(
                child_alive=False,
                receiver_thread_stopped=False,
                camera_release_status="unknown",
                cleanup_confirmed=False,
            ),
        )

        try:
            report = build_shutdown_report(stopped_pipeline(), capture)

            self.assertTrue(report["capture_stopped"])
            self.assertFalse(report["receiver_thread_stopped"])
            self.assertFalse(report["capture_resources_stopped"])
            self.assertFalse(report["counts_final"])
        finally:
            release_receiver.set()
            receiver.join(timeout=1)

    def test_counts_are_partial_while_webcam_capture_thread_is_running(self) -> None:
        release_capture = threading.Event()
        capture_thread = threading.Thread(target=release_capture.wait)
        capture_thread.start()
        pipeline = stopped_pipeline()
        pipeline._capture_thread = capture_thread
        pipeline._capture_thread_joined = False
        capture = SimpleNamespace(
            _receiver_thread=None,
            shutdown_diagnostic=CaptureShutdownDiagnostic(
                child_alive=False,
                receiver_thread_stopped=True,
                process_cleanup_confirmed=True,
                camera_release_status="not_applicable",
                cleanup_confirmed=True,
            ),
        )

        try:
            report = build_shutdown_report(pipeline, capture)

            self.assertTrue(report["capture_stopped"])
            self.assertTrue(report["receiver_thread_stopped"])
            self.assertFalse(report["capture_thread_stopped"])
            self.assertFalse(report["capture_resources_stopped"])
            self.assertFalse(report["counts_final"])
        finally:
            release_capture.set()
            capture_thread.join(timeout=1)

    def test_counts_are_final_only_after_all_resources_and_worker_stop(self) -> None:
        pipeline = stopped_pipeline()
        pipeline.worker = SimpleNamespace(is_alive=True)
        capture = SimpleNamespace(
            _receiver_thread=None,
            shutdown_diagnostic=CaptureShutdownDiagnostic(
                child_alive=False,
                receiver_thread_stopped=True,
                process_cleanup_confirmed=True,
                camera_release_status="not_applicable",
                cleanup_confirmed=True,
            ),
        )

        report = build_shutdown_report(pipeline, capture)

        self.assertTrue(report["capture_resources_stopped"])
        self.assertFalse(report["inference_worker_stopped"])
        self.assertFalse(report["counts_final"])

        pipeline.worker.is_alive = False
        report = build_shutdown_report(pipeline, capture)
        self.assertTrue(report["counts_final"])

    def test_incomplete_cleanup_exception_keeps_counts_partial(self) -> None:
        pipeline = stopped_pipeline()
        pipeline._state = "cleanup_pending"
        pipeline._stop_error = RuntimeError("synthetic incomplete cleanup")
        capture = SimpleNamespace(
            _receiver_thread=None,
            shutdown_diagnostic=CaptureShutdownDiagnostic(
                child_alive=False,
                receiver_thread_stopped=True,
                cleanup_confirmed=False,
            ),
        )

        report = build_shutdown_report(pipeline, capture)

        self.assertTrue(report["capture_resources_stopped"])
        self.assertFalse(report["cleanup_confirmed"])
        self.assertFalse(report["counts_final"])

    def test_pipeline_cleanup_exception_is_included_in_report(self) -> None:
        pipeline = stopped_pipeline()
        pipeline._stop_error = RuntimeError("synthetic pipeline cleanup failure")
        capture = SimpleNamespace(
            _receiver_thread=None,
            shutdown_diagnostic=CaptureShutdownDiagnostic(
                termination_outcome="graceful",
                child_pid=31415,
                child_exitcode=0,
                child_alive=False,
                process_handle_closed=True,
                receiver_thread_stopped=True,
                process_cleanup_confirmed=True,
                camera_release_status="not_applicable",
                cleanup_confirmed=True,
            ),
        )

        report = build_shutdown_report(pipeline, capture)

        self.assertFalse(report["cleanup_confirmed"])
        self.assertEqual(
            report["cleanup_failures"],
            ("RuntimeError: synthetic pipeline cleanup failure",),
        )

    def test_feature_sample_count_uses_collected_vectors_not_inference_work(self) -> None:
        pipeline = SimpleNamespace(
            webcam_session=SimpleNamespace(
                feature_vectors=[object() for _ in range(25)],
                feature_sample_count=597,
            ),
            worker=SimpleNamespace(prediction_count=999),
        )

        self.assertEqual(feature_sample_count(pipeline), 597)

    def test_feature_sample_count_is_zero_without_a_webcam_session(self) -> None:
        self.assertEqual(
            feature_sample_count(SimpleNamespace(webcam_session=None)),
            0,
        )


if __name__ == "__main__":
    unittest.main()

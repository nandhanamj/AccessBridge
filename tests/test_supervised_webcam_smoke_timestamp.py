from __future__ import annotations

import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO

from preprocessing.video.live_camera_capture import CaptureStartupPhaseTiming
from tools.supervised_webcam_smoke_20261205 import (
    CHILD_STARTUP_PHASES,
    event,
    format_event_timestamp,
    report_startup_phases,
)


class EventTimestampTests(unittest.TestCase):
    def setUp(self) -> None:
        self.wall_anchor = datetime(2026, 12, 4, tzinfo=timezone.utc)
        self.monotonic_anchor_ns = 1_000_000_000

    def test_formats_actual_event_timestamp_type(self) -> None:
        timing = CaptureStartupPhaseTiming(
            phase="opencv_import_started",
            timestamp_monotonic_ns=1_123_456_789,
            elapsed_seconds=0.123456789,
            observed_elapsed_seconds=0.123456790,
        )

        self.assertIs(type(timing.timestamp_monotonic_ns), int)
        formatted = format_event_timestamp(
            timing.timestamp_monotonic_ns,
            self.monotonic_anchor_ns,
            self.wall_anchor,
        )

        self.assertEqual(formatted, "2026-12-04T00:00:00.123456789+00:00")
        self.assertEqual(timing.timestamp_monotonic_ns, 1_123_456_789)

    def test_preserves_nanosecond_subsecond_precision(self) -> None:
        formatted = format_event_timestamp(
            1_987_654_321,
            self.monotonic_anchor_ns,
            self.wall_anchor,
        )

        self.assertEqual(formatted, "2026-12-04T00:00:00.987654321+00:00")

    def test_handles_missing_timestamp(self) -> None:
        self.assertEqual(
            format_event_timestamp(
                None,
                self.monotonic_anchor_ns,
                self.wall_anchor,
            ),
            "timestamp=unavailable",
        )

        output = StringIO()
        with redirect_stdout(output):
            event("phase=missing_timestamp", timestamp_ns=None)
        self.assertIn("timestamp=unavailable", output.getvalue())

    def test_handles_invalid_timestamps_without_raising(self) -> None:
        for invalid_timestamp in (True, -1, 1.5, "not-a-timestamp", 10**30):
            with self.subTest(timestamp=invalid_timestamp):
                self.assertEqual(
                    format_event_timestamp(
                        invalid_timestamp,
                        self.monotonic_anchor_ns,
                        self.wall_anchor,
                    ),
                    "timestamp=invalid",
                )


class StartupDiagnosticEventTests(unittest.TestCase):
    def test_reports_every_startup_diagnostic_phase(self) -> None:
        phases = (
            "child_process_started",
            "waiting_for_ready_started",
            "child_target_entered",
            "opencv_import_started",
            "opencv_import_completed",
            "video_capture_construction_started",
            "video_capture_constructed",
            "camera_open_check_started",
            "camera_open_check_completed",
            "ready_message_sent",
            "ready_message_received",
            "frame_receiver_thread_started",
            "capture_start_completed",
            "startup_timeout",
            "startup_child_exit",
            "startup_eof",
            "startup_receive_exception",
            "startup_process_state_exception",
            "startup_child_error",
            "startup_status_received",
        )
        timings = tuple(
            CaptureStartupPhaseTiming(
                phase=phase,
                timestamp_monotonic_ns=1_123_456_789,
                elapsed_seconds=0.123456789,
                observed_elapsed_seconds=0.123456790,
            )
            for phase in phases
        )

        output = StringIO()
        with redirect_stdout(output):
            report_startup_phases(timings, child_pid=31415)
            event(
                "parent_capture_process_creation_started",
                timestamp_ns=1_123_456_789,
            )
            event(
                "pipeline_transitioned_to_running",
                timestamp_ns=1_123_456_789,
            )
        rendered = output.getvalue()

        self.assertIn("CHILD_PID 31415", rendered)
        for phase in phases:
            with self.subTest(phase=phase):
                self.assertIn(f"phase={phase}", rendered)
        for label in (
            "parent_capture_process_creation_started",
            "pipeline_transitioned_to_running",
        ):
            with self.subTest(label=label):
                self.assertIn(label, rendered)
        for phase in CHILD_STARTUP_PHASES:
            with self.subTest(child_phase=phase):
                self.assertIn(f"phase={phase}", rendered)
        self.assertEqual(rendered.count("EVENT "), len(phases) + 2)


if __name__ == "__main__":
    unittest.main()

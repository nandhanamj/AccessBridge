"""Tests for the process-isolated live webcam timing diagnostic."""

from __future__ import annotations

import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from preprocessing.video import live_camera_capture
from preprocessing.video import live_isl_webcam as webcam_module
from tools import diagnose_live_isl_timing as diagnostic


class DiagnoseLiveIslTimingTests(unittest.TestCase):
    def test_main_wires_child_timings_and_processed_frame_callbacks(self):
        frame = live_camera_capture.CapturedFrame(
            frame=np.zeros((1, 1, 3), dtype=np.uint8),
            frame_id=17,
            timestamp=10.0,
            generation=0,
        )
        timing = live_camera_capture.CameraReadTiming(
            read_attempt_id=23,
            frame_id=17,
            read_start_time=9.9,
            read_return_time=9.95,
            read_completion_time=9.95,
            duration=0.05,
            success=True,
        )
        summaries = []
        constructor = Mock()

        class FakeSession:
            camera_read_timing_errors = ()
            camera_read_timing_summary_received = True

            def run(self):
                kwargs = constructor.call_args.kwargs
                kwargs["frame_callback"](frame)
                kwargs["camera_read_timing_callback"](timing)
                kwargs["sample_callback"]([0.0] * 356, 0, 10.0)
                return 0

        constructor.return_value = FakeSession()
        mediapipe_stub = SimpleNamespace(
            solutions=SimpleNamespace(
                holistic=SimpleNamespace(Holistic=Mock())
            )
        )
        with (
            patch.object(webcam_module, "cv2", object()),
            patch.object(webcam_module, "mp", mediapipe_stub),
            patch.object(webcam_module, "LiveISLWebcamSession", constructor),
            patch.object(
                diagnostic,
                "print_summary",
                side_effect=summaries.append,
            ),
            redirect_stdout(StringIO()),
        ):
            result = diagnostic.main()

        self.assertEqual(result, 0)
        self.assertNotIn("camera_factory", constructor.call_args.kwargs)
        self.assertTrue(
            callable(constructor.call_args.kwargs["camera_read_timing_callback"])
        )
        self.assertTrue(callable(constructor.call_args.kwargs["frame_callback"]))
        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0].camera_read_records[0]["frame_id"], 17)
        self.assertEqual(summaries[0].samples[0]["frame_id"], 17)
        self.assertTrue(summaries[0].camera_read_timing_summary_received)
        self.assertEqual(summaries[0].camera_read_timing_errors, [])

    def test_summary_does_not_claim_incomplete_timing_telemetry_as_complete(self):
        measurements = diagnostic.Measurements()
        measurements.camera_read_timing_errors.append(
            "Missing camera read timing attempt IDs 4..4"
        )
        output = StringIO()

        with redirect_stdout(output):
            diagnostic.print_summary(measurements)

        self.assertIn(
            "Camera-read timing telemetry: incomplete or unavailable",
            output.getvalue(),
        )
        self.assertIn(
            "Missing camera read timing attempt IDs 4..4",
            output.getvalue(),
        )


if __name__ == "__main__":
    unittest.main()

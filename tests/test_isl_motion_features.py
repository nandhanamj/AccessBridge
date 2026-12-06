"""Synthetic tests for the separate ISL displacement feature version."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from preprocessing.features.live_isl_feature_extractor import LiveISLFeatureExtractor
from preprocessing.features.prepare_isl_cslrt_features import frame_vector
from preprocessing.features.prepare_isl_cslrt_motion_features import (
    MOTION_DIMENSION,
    MotionFeatureError,
    build_video_motion_features,
    classify_modeling_roles,
    prepare,
    validate_modeling_input_ids,
)
from preprocessing.video.extract_isl_frames import frame_records, select_samples


def make_frame(
    video_id: str,
    frame_index: int,
    timestamp: float,
    offset: float,
    *,
    left_present: bool = True,
    right_present: bool = True,
    visibility: list[float] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], np.ndarray]:
    visibilities = visibility or [0.9] * 14
    pose = [
        {
            "index": index,
            "x": offset + index * 0.01,
            "y": offset + index * 0.02,
            "z": offset + index * 0.03,
            "visibility": visibilities[index - 11],
            "presence": None,
        }
        for index in range(11, 25)
    ]

    def hand_points(present: bool) -> list[dict[str, float]] | None:
        if not present:
            return None
        return [
            {"x": offset + point * 0.01, "y": offset + point * 0.02, "z": offset + point * 0.03}
            for point in range(21)
        ]

    label = "synthetic sign"
    record = {
        "video_id": video_id,
        "sentence_label_exact": label,
        "frame_sample_index": frame_index,
        "original_decoded_frame_index": frame_index * 5,
        "video_relative_timestamp_seconds": timestamp,
        "frame_status": "SUCCESS",
        "upper_body_pose_detected": True,
        "upper_body_pose_landmarks": pose,
        "left_hand_detected": left_present,
        "left_hand_landmarks": hand_points(left_present),
        "right_hand_detected": right_present,
        "right_hand_landmarks": hand_points(right_present),
    }
    metadata = {
        "video_id": video_id,
        "sentence_label_exact": label,
        "frame_sample_index": frame_index,
        "video_relative_timestamp_seconds": timestamp,
    }
    frame_manifest = {
        "Video ID": video_id,
        "Frame sample index": str(frame_index),
        "Original decoded frame index": str(frame_index * 5),
        "Sentence label (exact source value)": label,
        "Video-relative source timestamp (seconds)": f"{timestamp:.9f}",
        "Frame processing status": "SUCCESS",
    }
    return record, metadata, frame_manifest, frame_vector(record)


def make_video(
    video_id: str = "v1",
    times: list[float] | None = None,
    offsets: list[float] | None = None,
    *,
    left_presence: list[bool] | None = None,
    right_presence: list[bool] | None = None,
    visibility_by_frame: list[list[float]] | None = None,
):
    times = times or [0.0, 0.2]
    offsets = offsets or [0.0, 0.1]
    left_presence = left_presence or [True] * len(times)
    right_presence = right_presence or [True] * len(times)
    visibility_by_frame = visibility_by_frame or [[0.9] * 14 for _ in times]
    records, metadata, frame_rows, features = [], [], [], []
    for index, timestamp in enumerate(times):
        record, meta, frame, feature = make_frame(
            video_id,
            index,
            timestamp,
            offsets[index],
            left_present=left_presence[index],
            right_present=right_presence[index],
            visibility=visibility_by_frame[index],
        )
        records.append(record)
        metadata.append(meta)
        frame_rows.append(frame)
        features.append(feature)
    return np.stack(features), records, metadata, frame_rows


def bounded_nearest_samples(
    frames: list[dict[str, Any]],
    duration: float | None,
    sampling_fps: float,
) -> tuple[list[dict[str, Any]], int]:
    """Test-only bounded reference; does not validate the production live sampler."""
    if not math.isfinite(sampling_fps) or sampling_fps <= 0:
        raise ValueError("sampling_fps must be finite and positive")
    if duration is None or duration <= 0:
        return [], 0

    interval = 1.0 / sampling_fps
    cutoff = duration - 1e-9

    def unresolved_count(start_target_index: int) -> int:
        count = 0
        while (start_target_index + count) * interval < cutoff:
            count += 1
        return count

    def eligible_frames():
        previous_index: int | None = None
        previous_timestamp: float | None = None
        for frame in frames:
            timestamp = frame["relative_timestamp"]
            if (
                timestamp is None
                or timestamp < -1e-6
                or timestamp > duration + 1e-6
            ):
                continue
            source_index = frame["original_frame_index"]
            if previous_index is not None and source_index <= previous_index:
                raise ValueError("source indices must be strictly increasing")
            if previous_timestamp is not None and timestamp < previous_timestamp:
                raise ValueError("source timestamps must be nondecreasing")
            previous_index = source_index
            previous_timestamp = timestamp
            yield frame

    candidates = iter(eligible_frames())
    lookahead = next(candidates, None)
    selected: list[dict[str, Any]] = []
    last_index = -1
    target_index = 0

    while target_index * interval < cutoff:
        target = target_index * interval
        previous = None
        while lookahead is not None and lookahead["original_frame_index"] <= last_index:
            lookahead = next(candidates, None)
        while (
            lookahead is not None
            and lookahead["relative_timestamp"] < target
        ):
            previous = lookahead
            lookahead = next(candidates, None)

        options = [frame for frame in (previous, lookahead) if frame is not None]
        if not options:
            return selected, unresolved_count(target_index)
        chosen = min(
            options,
            key=lambda frame: (
                abs(frame["relative_timestamp"] - target),
                frame["original_frame_index"],
            ),
        )
        selected.append({
            **chosen,
            "sample_index": len(selected),
            "target_timestamp": target,
        })
        last_index = chosen["original_frame_index"]
        if chosen is lookahead:
            lookahead = next(candidates, None)
        target_index += 1

    return selected, 0


class OfflineNearestFrameSelectionTests(unittest.TestCase):
    @staticmethod
    def frames(timestamps: list[float | None]) -> list[dict[str, Any]]:
        return [
            {
                "original_frame_index": index,
                "relative_timestamp": timestamp,
            }
            for index, timestamp in enumerate(timestamps)
        ]

    def assert_matches_offline_selection(
        self,
        frames: list[dict[str, Any]],
        duration: float,
        sampling_fps: float,
    ) -> tuple[list[dict[str, Any]], int]:
        offline, _ = select_samples(frames, duration, sampling_fps)
        bounded, unresolved = bounded_nearest_samples(
            frames, duration, sampling_fps
        )
        selected_fields = (
            "original_frame_index",
            "sample_index",
            "target_timestamp",
            "relative_timestamp",
        )
        self.assertEqual(
            [tuple(frame[field] for field in selected_fields) for frame in bounded],
            [tuple(frame[field] for field in selected_fields) for frame in offline],
        )
        indices = [frame["original_frame_index"] for frame in bounded]
        self.assertEqual(len(indices), len(set(indices)))
        self.assertTrue(all(left < right for left, right in zip(indices, indices[1:])))
        return bounded, unresolved

    def test_selects_nearest_frame_before_or_after_target(self) -> None:
        before, _ = select_samples(
            self.frames([0.0, 0.17, 0.27, 0.4]), 0.6, 5.0
        )
        after, _ = select_samples(
            self.frames([0.0, 0.15, 0.22, 0.4]), 0.6, 5.0
        )

        self.assertEqual(before[1]["original_frame_index"], 1)
        self.assertEqual(before[1]["target_timestamp"], 0.2)
        self.assertEqual(after[1]["original_frame_index"], 2)
        self.assertEqual(after[1]["target_timestamp"], 0.2)

    def test_equal_distance_tie_chooses_earlier_original_frame_index(self) -> None:
        selected, _ = select_samples(
            self.frames([0.0, 0.75, 1.25, 2.0]), 2.0, 1.0
        )

        self.assertEqual(selected[1]["original_frame_index"], 1)

    def test_selected_source_indices_are_unique_and_increasing(self) -> None:
        selected, _ = select_samples(
            self.frames([0.0, 0.17, 0.24, 0.39, 0.45, 0.6, 0.81]),
            1.0,
            5.0,
        )
        indices = [frame["original_frame_index"] for frame in selected]

        self.assertEqual(indices, sorted(set(indices)))

    def test_far_candidate_is_selected_without_a_distance_cutoff(self) -> None:
        selected, _ = select_samples(
            self.frames([0.0, 0.95]), 1.0, 5.0
        )

        self.assertEqual(
            [frame["original_frame_index"] for frame in selected],
            [0, 1],
        )
        self.assertEqual(selected[1]["target_timestamp"], 0.2)
        self.assertEqual(selected[1]["relative_timestamp"], 0.95)

    def test_empty_or_exhausted_candidates_stop_selection(self) -> None:
        self.assertEqual(select_samples([], 1.0, 5.0), ([], 0))
        selected, _ = select_samples(self.frames([0.0]), 1.0, 5.0)
        self.assertEqual([frame["original_frame_index"] for frame in selected], [0])

    def test_duplicate_timestamps_can_select_distinct_frames(self) -> None:
        selected, _ = select_samples(
            self.frames([0.0, 0.2, 0.2]), 0.6, 5.0
        )

        self.assertEqual(
            [frame["original_frame_index"] for frame in selected],
            [0, 1, 2],
        )
        self.assertEqual(
            [frame["relative_timestamp"] for frame in selected],
            [0.0, 0.2, 0.2],
        )

    def test_nonmonotonic_selected_timestamps_are_rejected_downstream(self) -> None:
        selected, _ = select_samples(
            self.frames([0.0, 0.3, 0.0, 0.9]), 1.0, 5.0
        )
        selected_times = [frame["relative_timestamp"] for frame in selected]
        self.assertEqual(selected_times, [0.0, 0.3, 0.0, 0.9])

        base, records, metadata, frame_manifest = make_video(
            times=selected_times,
            offsets=[0.0, 0.1, 0.2, 0.3],
        )
        with self.assertRaisesRegex(MotionFeatureError, "strictly increasing"):
            build_video_motion_features(base, records, metadata, frame_manifest)

    def test_bounded_selector_rejects_nonmonotonic_source_timestamps(self) -> None:
        with self.assertRaisesRegex(ValueError, "nondecreasing"):
            bounded_nearest_samples(
                self.frames([0.0, 0.3, 0.0, 0.9]), 1.0, 5.0
            )

    def test_missing_timestamps_use_fps_fallback_when_available(self) -> None:
        records, _ = frame_records(
            {
                "streams": [{"avg_frame_rate": "5/1"}],
                "format": {"duration": "0.6"},
                "frames": [{}, {}, {}],
            },
            None,
        )

        self.assertEqual(
            [frame["relative_timestamp"] for frame in records],
            [0.0, 0.2, 0.4],
        )
        self.assertTrue(all(
            frame["timestamp_source"] == "estimated from frame index and source FPS"
            for frame in records
        ))

    def test_missing_timestamps_without_fps_are_excluded(self) -> None:
        records, _ = frame_records(
            {
                "streams": [{}],
                "format": {},
                "frames": [{}, {}, {}],
            },
            0.6,
        )

        self.assertEqual(
            [frame["relative_timestamp"] for frame in records],
            [None, None, None],
        )
        self.assertEqual(select_samples(records, 0.6, 5.0), ([], 0))

    def test_target_at_duration_boundary_is_excluded(self) -> None:
        selected, _ = select_samples(
            self.frames([0.0, 0.2, 0.4]), 0.4, 5.0
        )

        self.assertEqual(
            [frame["target_timestamp"] for frame in selected],
            [0.0, 0.2],
        )

    def test_bounded_lookahead_matches_offline_for_monotonic_timestamps(self) -> None:
        cases = (
            (
                "irregular cadence",
                [0.0, 0.17, 0.24, 0.39, 0.45, 0.6, 0.81, 1.0],
                1.0,
                5.0,
                0,
            ),
            ("exact tie", [0.0, 0.75, 1.25, 2.0], 2.0, 1.0, 0),
            ("large timestamp gap", [0.0, 5.0], 6.0, 5.0, 28),
            ("consumed previous candidate", [0.0, 0.25, 0.75], 1.0, 5.0, 2),
        )

        for name, timestamps, duration, sampling_fps, expected_unresolved in cases:
            with self.subTest(name=name):
                frames = self.frames(timestamps)
                bounded, unresolved = self.assert_matches_offline_selection(
                    frames, duration, sampling_fps
                )
                self.assertEqual(unresolved, expected_unresolved)
                if name == "exact tie":
                    self.assertEqual(
                        bounded[1]["original_frame_index"], 1
                    )
                if name == "large timestamp gap":
                    self.assertEqual(
                        [frame["original_frame_index"] for frame in bounded],
                        [0, 1],
                    )

    def test_end_of_stream_reports_unresolved_targets_in_reference(self) -> None:
        frames = self.frames([0.0])
        bounded, unresolved = self.assert_matches_offline_selection(
            frames, 1.0, 5.0
        )

        self.assertEqual(len(bounded), 1)
        self.assertEqual(unresolved, 4)

    def test_current_offline_skipped_target_count_does_not_count_unresolved_targets(self) -> None:
        selected, reported_skips = select_samples(
            self.frames([0.0]), 1.0, 5.0
        )

        self.assertEqual(len(selected), 1)
        # Current select_samples returns zero here; this test documents, not fixes, it.
        self.assertEqual(reported_skips, 0)
        self.assertEqual(
            bounded_nearest_samples(self.frames([0.0]), 1.0, 5.0)[1],
            4,
        )


def live_results_from_record(record: dict[str, Any]) -> SimpleNamespace:
    def container(points):
        if points is None:
            return None
        return SimpleNamespace(landmark=[SimpleNamespace(**point) for point in points])

    return SimpleNamespace(
        pose_landmarks=(
            container(record["upper_body_pose_landmarks"])
            if record["upper_body_pose_detected"]
            else None
        ),
        left_hand_landmarks=container(record["left_hand_landmarks"]),
        right_hand_landmarks=container(record["right_hand_landmarks"]),
    )


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ModelingRoleTests(unittest.TestCase):
    def test_exact_492_video_partition_and_role_classification(self) -> None:
        retained_ids = [f"retained-{index:03d}" for index in range(483)]
        held_ids = [f"held-{index:03d}" for index in range(9)]
        inventory_rows = [
            {"video_id": video_id, "selection_status": "retained_unique_video"}
            for video_id in retained_ids
        ]
        held_rows = [{"video_id": video_id} for video_id in held_ids]
        split_rows = [{"video_id": video_id} for video_id in retained_ids]
        roles = classify_modeling_roles(
            retained_ids + held_ids,
            inventory_rows,
            held_rows,
            split_rows,
        )
        self.assertEqual(len(roles), 492)
        self.assertEqual(
            sum(role == "RETAINED_APPROVED_SPLIT" for role in roles.values()),
            483,
        )
        self.assertEqual(
            sum(role == "HELD_EXCLUDED_FROM_MODELING" for role in roles.values()),
            9,
        )
        feature_entries = [
            {"video_id": video_id, "modeling_status": roles[video_id]}
            for video_id in retained_ids + held_ids
        ]
        self.assertEqual(
            set(
                validate_modeling_input_ids(
                    retained_ids,
                    feature_entries,
                    retained_ids,
                    held_ids,
                )
            ),
            set(retained_ids),
        )

    def test_held_ids_are_rejected_as_modeling_inputs(self) -> None:
        with self.assertRaisesRegex(MotionFeatureError, "Held video IDs"):
            validate_modeling_input_ids(
                ["retained-1", "held-1"],
                [
                    {"video_id": "retained-1", "modeling_status": "RETAINED_APPROVED_SPLIT"},
                    {"video_id": "held-1", "modeling_status": "HELD_EXCLUDED_FROM_MODELING"},
                ],
                ["retained-1"],
                ["held-1"],
            )
        with self.assertRaisesRegex(MotionFeatureError, "not retained"):
            validate_modeling_input_ids(
                ["held-1"],
                [{"video_id": "held-1", "modeling_status": "HELD_EXCLUDED_FROM_MODELING"}],
                ["held-1"],
                [],
            )

    def test_role_classification_rejects_inventory_gaps_and_overlap(self) -> None:
        with self.assertRaisesRegex(MotionFeatureError, "partition exactly"):
            classify_modeling_roles(
                ["r1", "h1"],
                [{"video_id": "r1", "selection_status": "retained_unique_video"}],
                [{"video_id": "h2"}],
                [{"video_id": "r1"}],
                expected_source_count=2,
                expected_retained_count=1,
                expected_held_count=1,
            )
        with self.assertRaisesRegex(MotionFeatureError, "both retained and held"):
            classify_modeling_roles(
                ["r1"],
                [{"video_id": "r1", "selection_status": "retained_unique_video"}],
                [{"video_id": "r1"}],
                [{"video_id": "r1"}],
                expected_source_count=1,
                expected_retained_count=1,
                expected_held_count=1,
            )


class MotionFeatureBuilderTests(unittest.TestCase):
    def build(self, **kwargs):
        features, records, metadata, frame_rows = make_video(**kwargs)
        return build_video_motion_features(features, records, metadata, frame_rows)

    def test_builds_356_channels_and_preserves_base_features_exactly(self) -> None:
        base, records, metadata, frame_rows = make_video(
            times=[0.0, 0.2, 0.4],
            offsets=[0.0, 0.1, 0.3],
        )
        result, _ = build_video_motion_features(base, records, metadata, frame_rows)
        self.assertEqual(result.shape, (3, MOTION_DIMENSION))
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result[:, :185], base)
        self.assertAlmostEqual(float(result[1, 185]), 0.1, places=6)
        self.assertAlmostEqual(float(result[2, 185]), 0.2, places=6)
        self.assertAlmostEqual(float(result[1, 227]), 0.1, places=6)
        self.assertAlmostEqual(float(result[1, 290]), 0.1, places=6)
        np.testing.assert_array_equal(result[1, 353:356], np.ones(3, dtype=np.float32))

    def test_live_and_offline_features_match_for_identical_sampled_landmarks(self) -> None:
        base, records, metadata, frame_rows = make_video(
            times=[0.0, 0.2, 0.4, 0.6],
            offsets=[0.0, 0.1, 0.2, 0.3],
            left_presence=[True, False, True, True],
            right_presence=[True, True, False, True],
            visibility_by_frame=[
                [0.9] * 14,
                [0.9] * 14,
                [0.49] + [0.9] * 13,
                [0.9] * 14,
            ],
        )
        records[1]["upper_body_pose_detected"] = False
        records[1]["upper_body_pose_landmarks"] = [
            {
                "index": index,
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "visibility": 0.0,
                "presence": None,
            }
            for index in range(11, 25)
        ]
        base[1] = frame_vector(records[1])

        offline, _ = build_video_motion_features(base, records, metadata, frame_rows)
        extractor = LiveISLFeatureExtractor()
        live_rows = []
        for record, timestamp in zip(records, (0.0, 0.2, 0.4, 0.6)):
            live_rows.append(
                extractor.extract_frame(
                    live_results_from_record(record),
                    timestamp,
                    record["frame_sample_index"],
                )
            )

        live = np.stack(live_rows)
        self.assertEqual(live.shape, (4, MOTION_DIMENSION))
        self.assertEqual(live.dtype, np.float32)
        np.testing.assert_array_equal(live, offline)
        np.testing.assert_array_equal(live[1, 353:356], [0.0, 0.0, 1.0])
        np.testing.assert_array_equal(live[2, 353:356], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(live[3, 353:356], [1.0, 1.0, 0.0])

    def test_pose_visibility_uses_raw_values_at_the_threshold(self) -> None:
        visibility = [0.49999999, 0.5] + [0.9] * 12
        base, records, metadata, frame_rows = make_video(
            times=[0.0, 0.2],
            offsets=[0.0, 0.1],
            visibility_by_frame=[[0.9] * 14, visibility],
        )
        self.assertEqual(float(base[1, 168]), 0.5)

        offline, _ = build_video_motion_features(base, records, metadata, frame_rows)
        extractor = LiveISLFeatureExtractor()
        live = np.stack(
            [
                extractor.extract_frame(
                    live_results_from_record(record),
                    record["video_relative_timestamp_seconds"],
                    record["frame_sample_index"],
                )
                for record in records
            ]
        )

        np.testing.assert_array_equal(live, offline)
        np.testing.assert_array_equal(live[1, 185:188], np.zeros(3, dtype=np.float32))
        np.testing.assert_allclose(live[1, 188:191], [0.1, 0.1, 0.1], rtol=1e-6, atol=1e-7)
        self.assertEqual(live[1, 353], 1.0)

    def test_live_and_offline_apply_the_same_interval_tolerance(self) -> None:
        expected_interval = 0.2
        tolerance = 1e-6
        lower_boundary = expected_interval - tolerance
        upper_boundary = expected_interval + tolerance
        # The canonical float comparison rejects the decimal endpoints when their
        # computed difference is slightly greater than the configured tolerance.
        cases = (
            (lower_boundary, False),
            (np.nextafter(lower_boundary, np.inf), True),
            (np.nextafter(lower_boundary, -np.inf), False),
            (upper_boundary, False),
            (np.nextafter(upper_boundary, -np.inf), True),
            (np.nextafter(upper_boundary, np.inf), False),
        )
        for timestamp, expected_valid in cases:
            with self.subTest(timestamp=float(timestamp)):
                base, records, metadata, frame_rows = make_video(
                    times=[0.0, timestamp],
                    offsets=[0.0, 0.1],
                )
                offline, _ = build_video_motion_features(
                    base, records, metadata, frame_rows
                )
                extractor = LiveISLFeatureExtractor()
                live = np.stack(
                    [
                        extractor.extract_frame(
                            live_results_from_record(record),
                            record["video_relative_timestamp_seconds"],
                            record["frame_sample_index"],
                        )
                        for record in records
                    ]
                )
                np.testing.assert_array_equal(live, offline)
                self.assertEqual(bool(live[1, 353]), expected_valid)

    def test_first_frame_has_zero_displacement_and_invalid_flags(self) -> None:
        result, _ = self.build()
        np.testing.assert_array_equal(result[0, 185:356], np.zeros(171, dtype=np.float32))

    def test_builder_rejects_mixed_video_records(self) -> None:
        base, records, metadata, frame_rows = make_video(left_presence=[True, False])
        second, second_meta, second_frame, second_base = make_frame("v2", 1, 0.2, 0.1)
        with self.assertRaisesRegex(MotionFeatureError, "multiple videos"):
            build_video_motion_features(
                np.vstack((base[:1], second_base)),
                [records[0], second],
                [metadata[0], second_meta],
                [frame_rows[0], second_frame],
            )

    def test_missing_hand_detections_do_not_create_motion_across_gaps(self) -> None:
        base, records, metadata, frame_rows = make_video(
            times=[0.0, 0.2, 0.4, 0.6],
            offsets=[0.0, 0.1, 0.2, 0.3],
            left_presence=[True, False, True, True],
        )
        result, _ = build_video_motion_features(base, records, metadata, frame_rows)
        np.testing.assert_array_equal(result[1, 227:290], np.zeros(63, dtype=np.float32))
        np.testing.assert_array_equal(result[2, 227:290], np.zeros(63, dtype=np.float32))
        self.assertEqual(result[1, 354], 0.0)
        self.assertEqual(result[2, 354], 0.0)
        self.assertEqual(result[3, 354], 1.0)
        self.assertAlmostEqual(float(result[3, 227]), 0.1, places=6)

    def test_pose_visibility_is_checked_per_landmark_at_both_endpoints(self) -> None:
        visibility = [0.9] * 14
        visibility[0] = 0.49
        visibility[1] = 0.5
        base, records, metadata, frame_rows = make_video(
            times=[0.0, 0.2],
            offsets=[0.0, 0.1],
            visibility_by_frame=[[0.9] * 14, visibility],
        )
        result, _ = build_video_motion_features(base, records, metadata, frame_rows)
        np.testing.assert_array_equal(result[1, 185:188], np.zeros(3, dtype=np.float32))
        self.assertAlmostEqual(float(result[1, 188]), 0.1, places=6)
        self.assertEqual(result[1, 353], 1.0)

    def test_pose_validity_is_false_when_all_landmarks_are_below_threshold(self) -> None:
        low_visibility = [0.49] * 14
        base, records, metadata, frame_rows = make_video(
            times=[0.0, 0.2],
            offsets=[0.0, 0.1],
            visibility_by_frame=[[0.9] * 14, low_visibility],
        )
        result, _ = build_video_motion_features(base, records, metadata, frame_rows)
        np.testing.assert_array_equal(result[1, 185:227], np.zeros(42, dtype=np.float32))
        self.assertEqual(result[1, 353], 0.0)

    def test_out_of_cadence_interval_is_zeroed_and_later_valid_interval_resumes(self) -> None:
        base, records, metadata, frame_rows = make_video(
            times=[0.0, 0.25, 0.45],
            offsets=[0.0, 0.1, 0.2],
        )
        result, _ = build_video_motion_features(base, records, metadata, frame_rows)
        np.testing.assert_array_equal(result[1, 185:356], np.zeros(171, dtype=np.float32))
        _, metadata_out = build_video_motion_features(base, records, metadata, frame_rows)
        self.assertEqual(metadata_out[1]["motion_interval_status"], "out_of_cadence")
        self.assertEqual(result[2, 353], 1.0)
        self.assertAlmostEqual(float(result[2, 185]), 0.1, places=6)

    def test_timestamp_order_and_presence_are_validated(self) -> None:
        for bad_times, expected_message in (
            ([0.0, 0.0], "strictly increasing"),
            ([0.2, 0.1], "strictly increasing"),
            ([0.0, float("nan")], "Non-finite timestamp"),
        ):
            base, records, metadata, frame_rows = make_video(
                times=bad_times,
                offsets=[0.0, 0.1],
            )
            with self.subTest(times=bad_times):
                with self.assertRaisesRegex(MotionFeatureError, expected_message):
                    build_video_motion_features(base, records, metadata, frame_rows)

        base, records, metadata, frame_rows = make_video(
            left_presence=[True, False]
        )
        records[1]["video_relative_timestamp_seconds"] = None
        metadata[1]["video_relative_timestamp_seconds"] = None
        frame_rows[1]["Video-relative source timestamp (seconds)"] = ""
        with self.assertRaisesRegex(MotionFeatureError, "Missing or invalid timestamp"):
            build_video_motion_features(base, records, metadata, frame_rows)

    def test_sample_index_gap_invalidates_interval_without_bridging(self) -> None:
        base, records, metadata, frame_rows = make_video(
            times=[0.0, 0.2],
            offsets=[0.0, 0.1],
        )
        records[1]["frame_sample_index"] = 2
        metadata[1]["frame_sample_index"] = 2
        frame_rows[1]["Frame sample index"] = "2"
        result, _ = build_video_motion_features(base, records, metadata, frame_rows)
        np.testing.assert_array_equal(result[1, 185:356], np.zeros(171, dtype=np.float32))
        _, metadata_out = build_video_motion_features(base, records, metadata, frame_rows)
        self.assertEqual(metadata_out[1]["motion_interval_status"], "sample_index_gap")

    def test_output_is_deterministic(self) -> None:
        base, records, metadata, frame_rows = make_video(
            times=[0.0, 0.2, 0.4],
            offsets=[0.0, 0.1, 0.2],
        )
        first, first_meta = build_video_motion_features(base, records, metadata, frame_rows)
        second, second_meta = build_video_motion_features(base, records, metadata, frame_rows)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first_meta, second_meta)
        np.testing.assert_array_equal(base, np.stack([frame_vector(row) for row in records]))


class MotionFeaturePreparationTests(unittest.TestCase):
    def test_preparation_writes_only_separate_version_and_preserves_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            landmark_dir = root / "landmarks"
            base_dir = root / "features_v1"
            output_dir = root / "features_motion_v1"
            landmark_dir.mkdir()
            sequence_dir = base_dir / "sequences"
            sequence_dir.mkdir(parents=True)

            base, records, metadata, frame_rows = make_video(left_presence=[True, False])
            held_base, held_records, held_metadata, held_frame_rows = make_video(
                video_id="v-held"
            )
            all_records = records + held_records
            all_metadata = metadata + held_metadata
            all_frame_rows = frame_rows + held_frame_rows
            landmark_path = landmark_dir / "per_frame_landmarks.jsonl"
            landmark_path.write_text(
                "".join(json.dumps(row) + "\n" for row in all_records), encoding="utf-8"
            )
            (landmark_dir / "video_summary.csv").write_text(
                "Video ID,Expected frames\nv1,2\nv-held,2\n", encoding="utf-8"
            )
            metadata_path = base_dir / "frame_metadata.jsonl"
            metadata_path.write_text(
                "".join(json.dumps(row) + "\n" for row in all_metadata), encoding="utf-8"
            )
            base_sequence_path = sequence_dir / "v1.npz"
            np.savez_compressed(base_sequence_path, features=base)
            held_sequence_path = sequence_dir / "v-held.npz"
            np.savez_compressed(held_sequence_path, features=held_base)
            base_manifest_path = base_dir / "feature_manifest.json"
            base_manifest_path.write_text(
                json.dumps(
                    {
                        "videos": [
                            {
                                "video_id": "v1",
                                "sentence_label_exact": "synthetic sign",
                                "sequence_file": "sequences/v1.npz",
                            },
                            {
                                "video_id": "v-held",
                                "sentence_label_exact": "synthetic sign",
                                "sequence_file": "sequences/v-held.npz",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            frame_manifest_path = root / "frame_manifest.csv"
            with frame_manifest_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(all_frame_rows[0]))
                writer.writeheader()
                writer.writerows(all_frame_rows)
            inventory_path = root / "modeling_inventory.csv"
            with inventory_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=("video_id", "sentence_label_exact", "selection_status"),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "video_id": "v1",
                        "sentence_label_exact": "synthetic sign",
                        "selection_status": "retained_unique_video",
                    }
                )
            held_path = root / "held_records.csv"
            with held_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=("video_id", "sentence_label_exact")
                )
                writer.writeheader()
                writer.writerow(
                    {"video_id": "v-held", "sentence_label_exact": "synthetic sign"}
                )
            approved_manifest_path = root / "proposed_nested_5fold_manifest.csv"
            approved_manifest_path.write_text(
                "video_id,sentence_label_exact\nv1,synthetic sign\n", encoding="utf-8"
            )
            approval_record_path = root / "split_approval_record.md"
            approval_record_path.write_text(
                "- **Approval status:** `HUMAN_APPROVED`\n"
                f"- **Manifest SHA-256:** `{file_hash(approved_manifest_path)}`\n",
                encoding="utf-8",
            )

            protected = [
                landmark_path,
                landmark_dir / "video_summary.csv",
                metadata_path,
                base_sequence_path,
                held_sequence_path,
                base_manifest_path,
                frame_manifest_path,
                inventory_path,
                held_path,
                approved_manifest_path,
                approval_record_path,
            ]
            hashes_before = {path: file_hash(path) for path in protected}
            prepare(
                landmark_dir,
                base_dir,
                frame_manifest_path,
                output_dir,
                modeling_inventory_path=inventory_path,
                held_records_path=held_path,
                approved_split_path=approved_manifest_path,
                split_approval_record_path=approval_record_path,
                expected_source_count=2,
                expected_retained_count=1,
                expected_held_count=1,
            )
            hashes_after = {path: file_hash(path) for path in protected}

            self.assertEqual(hashes_before, hashes_after)
            self.assertTrue(output_dir.is_dir())
            with np.load(output_dir / "sequences" / "v1.npz", allow_pickle=False) as archive:
                result = archive["features"]
            self.assertEqual(result.shape, (2, MOTION_DIMENSION))
            np.testing.assert_array_equal(result[:, :185], base)
            out_manifest = json.loads(
                (output_dir / "feature_manifest.json").read_text(encoding="utf-8")
            )
            output_entries = {
                entry["video_id"]: entry for entry in out_manifest["videos"]
            }
            self.assertEqual(
                output_entries["v1"]["modeling_status"], "RETAINED_APPROVED_SPLIT"
            )
            self.assertEqual(
                output_entries["v-held"]["modeling_status"],
                "HELD_EXCLUDED_FROM_MODELING",
            )
            self.assertEqual(
                output_entries["v1"]["baseline_npz_source_sha256"],
                file_hash(base_sequence_path),
            )
            self.assertEqual(
                out_manifest["config"]["sources"]["baseline_npz_sha256_by_video"]["v1"],
                file_hash(base_sequence_path),
            )
            self.assertEqual(
                out_manifest["config"]["sources"]["baseline_npz_sha256_by_video"]["v-held"],
                file_hash(held_sequence_path),
            )
            self.assertEqual(
                out_manifest["config"]["channel_schema"],
                {
                    "feature_dimension": 356,
                    "groups": [
                        {
                            "name": "baseline_features",
                            "start_index": 0,
                            "end_index": 184,
                            "channel_count": 185,
                            "description": "Original baseline features, copied unchanged.",
                        },
                        {
                            "name": "pose_displacement",
                            "start_index": 185,
                            "end_index": 226,
                            "channel_count": 42,
                            "description": "Frame-to-frame XYZ displacement for 14 upper-body pose landmarks.",
                        },
                        {
                            "name": "anatomical_left_hand_displacement",
                            "start_index": 227,
                            "end_index": 289,
                            "channel_count": 63,
                            "description": "Frame-to-frame XYZ displacement for 21 anatomical left-hand landmarks.",
                        },
                        {
                            "name": "anatomical_right_hand_displacement",
                            "start_index": 290,
                            "end_index": 352,
                            "channel_count": 63,
                            "description": "Frame-to-frame XYZ displacement for 21 anatomical right-hand landmarks.",
                        },
                    ],
                    "validity_flags": [
                        {
                            "name": "pose_motion_valid",
                            "index": 353,
                            "meaning": "At least one pose landmark has valid displacement at this frame.",
                        },
                        {
                            "name": "left_hand_motion_valid",
                            "index": 354,
                            "meaning": "Anatomical left-hand displacement is valid at this frame.",
                        },
                        {
                            "name": "right_hand_motion_valid",
                            "index": 355,
                            "meaning": "Anatomical right-hand displacement is valid at this frame.",
                        },
                    ],
                },
            )
            self.assertEqual(out_manifest["config"]["feature_dimension"], 356)
            self.assertEqual(
                out_manifest["config"]["aggregate_motion_interval_counts"],
                {
                    "first_frames_excluded_from_interval_counts": 2,
                    "temporal_intervals": 2,
                    "cadence_invalid_intervals": 0,
                    "pose_motion_valid": 2,
                    "pose_motion_invalid": 0,
                    "left_hand_motion_valid": 1,
                    "left_hand_motion_invalid": 1,
                    "right_hand_motion_valid": 2,
                    "right_hand_motion_invalid": 0,
                },
            )
            for protected_destination, message in (
                (base_dir, "separate from all source directories"),
                (approved_manifest_path, "Refusing to overwrite"),
                (inventory_path, "Refusing to overwrite"),
            ):
                with self.subTest(destination=protected_destination):
                    with self.assertRaisesRegex(MotionFeatureError, message):
                        prepare(
                            landmark_dir,
                            base_dir,
                            frame_manifest_path,
                            protected_destination,
                            modeling_inventory_path=inventory_path,
                            held_records_path=held_path,
                            approved_split_path=approved_manifest_path,
                            split_approval_record_path=approval_record_path,
                            expected_source_count=2,
                            expected_retained_count=1,
                            expected_held_count=1,
                        )
            approval_record_path.write_text(
                "- **Approval status:** `HUMAN_APPROVED`\n"
                "- **Manifest SHA-256:** `incorrect-hash`\n",
                encoding="utf-8",
            )
            bad_output = root / "bad-output"
            with self.assertRaisesRegex(MotionFeatureError, "hash does not match"):
                prepare(
                    landmark_dir,
                    base_dir,
                    frame_manifest_path,
                    bad_output,
                    modeling_inventory_path=inventory_path,
                    held_records_path=held_path,
                    approved_split_path=approved_manifest_path,
                    split_approval_record_path=approval_record_path,
                    expected_source_count=2,
                    expected_retained_count=1,
                    expected_held_count=1,
                )
            self.assertFalse(bad_output.exists())
            with self.assertRaisesRegex(MotionFeatureError, "Refusing to overwrite"):
                prepare(
                    landmark_dir,
                    base_dir,
                    frame_manifest_path,
                    output_dir,
                    modeling_inventory_path=inventory_path,
                    held_records_path=held_path,
                    approved_split_path=approved_manifest_path,
                    split_approval_record_path=approval_record_path,
                    expected_source_count=2,
                    expected_retained_count=1,
                    expected_held_count=1,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)

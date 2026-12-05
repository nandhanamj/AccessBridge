"""Summarize live ISL webcam timing and motion-validity measurements."""

from __future__ import annotations

import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.video import live_isl_webcam as webcam_module
from preprocessing.video.handedness import normalize_holistic_hands
from preprocessing.video.live_camera_capture import CameraReadTiming, CapturedFrame


CADENCE_MIN_SECONDS = 0.18
CADENCE_MAX_SECONDS = 0.22
LEFT_HAND_PRESENCE_INDEX = 183
RIGHT_HAND_PRESENCE_INDEX = 184
LEFT_HAND_MOTION_VALID_INDEX = 354
RIGHT_HAND_MOTION_VALID_INDEX = 355


class Measurements:
    def __init__(self) -> None:
        self.camera_read_durations: list[float] = []
        self.successful_read_return_times: list[float] = []
        self.failed_camera_reads = 0
        self.camera_read_records: list[dict[str, Any]] = []
        self.camera_read_timing_errors: list[str] = []
        self.camera_read_timing_summary_received = False
        self.current_frame_id: int | None = None
        self.process_durations: list[float] = []
        self.process_start_times: list[float] = []
        self.process_completion_times: list[float] = []
        self.process_failures = 0
        self.process_records: list[dict[str, Any]] = []
        self.samples: list[dict[str, Any]] = []
        self.continuity_results: dict[str, Any] = {}
        self.movement_records: dict[str, list[dict[str, Any]]] = {}
        self.initialization_events: list[tuple[int, float]] = []
        self.sequence_discontinuities: list[tuple[int, float]] = []


def record_camera_read(
    measurements: Measurements,
    timing: CameraReadTiming,
) -> None:
    measurements.camera_read_durations.append(timing.duration)
    if timing.success:
        if timing.frame_id is None or timing.read_return_time is None:
            raise ValueError("Successful camera read timing is missing frame metadata")
        measurements.successful_read_return_times.append(timing.read_return_time)
    else:
        measurements.failed_camera_reads += 1
    measurements.camera_read_records.append({
        "read_attempt_id": timing.read_attempt_id,
        "frame_id": timing.frame_id,
        "read_start_time": timing.read_start_time,
        "read_return_time": timing.read_return_time,
        "read_return_time_kind": "software delivery; not sensor capture",
        "read_completion_time": timing.read_completion_time,
        "duration": timing.duration,
        "success": timing.success,
    })


def landmark_count(container: Any) -> int | None:
    if container is None:
        return None
    points = getattr(container, "landmark", None)
    if points is None:
        return None
    try:
        return len(points)
    except TypeError:
        return None


def normalized_hand_coordinates(
    container: Any,
) -> tuple[tuple[float, float], ...] | None:
    if container is None:
        return None
    points = getattr(container, "landmark", None)
    if points is None:
        return None
    try:
        if len(points) != 21:
            return None
    except TypeError:
        return None

    coordinates = []
    for point in points:
        try:
            x = float(point.x)
            y = float(point.y)
        except (AttributeError, TypeError, ValueError):
            return None
        if not math.isfinite(x) or not math.isfinite(y):
            return None
        coordinates.append((x, y))
    return tuple(coordinates)


def handedness_classification_groups(results: Any) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    for group_index, group in enumerate(
        getattr(results, "multi_handedness", None) or []
    ):
        classifications = []
        for classification_index, item in enumerate(
            getattr(group, "classification", None) or []
        ):
            classifications.append({
                "classification_index": classification_index,
                "label": getattr(item, "label", None),
                "score": getattr(item, "score", None),
            })
        groups.append({
            "group_index": group_index,
            "classifications": classifications,
        })
    return groups


def normalized_source(hand: Any, raw_left: Any, raw_right: Any) -> str:
    if hand is None:
        return "absent"
    if hand is raw_left and hand is raw_right:
        return "same object in both raw fields"
    if hand is raw_left:
        return "raw left_hand_landmarks"
    if hand is raw_right:
        return "raw right_hand_landmarks"
    return "other"


class TimedHolistic:
    def __init__(self, holistic: Any, measurements: Measurements, clock: Any) -> None:
        self._holistic = holistic
        self._measurements = measurements
        self._clock = clock

    def process(self, image: Any) -> Any:
        frame_id = self._measurements.current_frame_id
        started = self._clock()
        self._measurements.process_start_times.append(started)
        try:
            result = self._holistic.process(image)
        except Exception:
            completed = self._clock()
            self._measurements.process_durations.append(completed - started)
            self._measurements.process_completion_times.append(completed)
            self._measurements.process_failures += 1
            self._measurements.process_records.append({
                "frame_id": frame_id,
                "process_start_time": started,
                "process_completion_time": completed,
                "duration": completed - started,
                "failed": True,
                "raw_left_present": None,
                "raw_left_landmark_count": None,
                "raw_right_present": None,
                "raw_right_landmark_count": None,
                "handedness_classifications": None,
                "normalized_left_present": None,
                "normalized_left_source": None,
                "normalized_right_present": None,
                "normalized_right_source": None,
            })
            raise

        completed = self._clock()
        self._measurements.process_durations.append(completed - started)
        self._measurements.process_completion_times.append(completed)
        raw_left = getattr(result, "left_hand_landmarks", None)
        raw_right = getattr(result, "right_hand_landmarks", None)
        anatomical_hands = normalize_holistic_hands(
            raw_left,
            raw_right,
            mirrored_input=False,
        )
        self._measurements.process_records.append({
            "frame_id": frame_id,
            "process_start_time": started,
            "process_completion_time": completed,
            "monotonic_timestamp": completed,
            "timestamp_kind": "software process completion; not sensor capture",
            "duration": completed - started,
            "failed": False,
            "raw_left_present": raw_left is not None,
            "raw_left_landmark_count": landmark_count(raw_left),
            "raw_right_present": raw_right is not None,
            "raw_right_landmark_count": landmark_count(raw_right),
            "handedness_classifications": handedness_classification_groups(result),
            "normalized_left_present": (
                anatomical_hands.anatomical_left_hand is not None
            ),
            "normalized_left_source": normalized_source(
                anatomical_hands.anatomical_left_hand, raw_left, raw_right
            ),
            "normalized_right_present": (
                anatomical_hands.anatomical_right_hand is not None
            ),
            "normalized_right_source": normalized_source(
                anatomical_hands.anatomical_right_hand, raw_left, raw_right
            ),
            "normalized_left_coordinates": normalized_hand_coordinates(
                anatomical_hands.anatomical_left_hand
            ),
            "normalized_right_coordinates": normalized_hand_coordinates(
                anatomical_hands.anatomical_right_hand
            ),
        })
        return result

    def close(self) -> Any:
        close = getattr(self._holistic, "close", None)
        if callable(close):
            return close()
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._holistic, name)


def record_sample(
    measurements: Measurements,
    feature_vector: Any,
    sample_index: int,
    timestamp: float,
) -> None:
    record = {
        "frame_id": measurements.current_frame_id,
        "sample_index": sample_index,
        "timestamp": float(timestamp),
        "left_hand_present": bool(
            float(feature_vector[LEFT_HAND_PRESENCE_INDEX]) >= 0.5
        ),
        "right_hand_present": bool(
            float(feature_vector[RIGHT_HAND_PRESENCE_INDEX]) >= 0.5
        ),
        "left_hand_motion_valid": bool(
            float(feature_vector[LEFT_HAND_MOTION_VALID_INDEX]) >= 0.5
        ),
        "right_hand_motion_valid": bool(
            float(feature_vector[RIGHT_HAND_MOTION_VALID_INDEX]) >= 0.5
        ),
    }
    if not measurements.samples:
        measurements.initialization_events.append((sample_index, float(timestamp)))
    elif sample_index != measurements.samples[-1]["sample_index"] + 1:
        measurements.sequence_discontinuities.append(
            (sample_index, float(timestamp))
        )
    measurements.samples.append(record)


def interval_deltas(timestamps: list[float]) -> list[float]:
    return [
        current - previous
        for previous, current in zip(timestamps, timestamps[1:])
    ]


def print_statistics(label: str, values: list[float], *, milliseconds: bool) -> None:
    unit_scale = 1000.0 if milliseconds else 1.0
    unit = "ms" if milliseconds else "s"
    if not values:
        print(f"  {label}: n=0 (no data)")
        return

    ordered = sorted(values)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    print(
        f"  {label}: n={len(values)}, "
        f"mean={statistics.mean(values) * unit_scale:.3f}{unit}, "
        f"median={statistics.median(values) * unit_scale:.3f}{unit}, "
        f"min={ordered[0] * unit_scale:.3f}{unit}, "
        f"max={ordered[-1] * unit_scale:.3f}{unit}, "
        f"p95={ordered[p95_index] * unit_scale:.3f}{unit}"
    )


def print_interval_comparison(
    read_intervals: list[float], process_intervals: list[float]
) -> None:
    if not read_intervals or not process_intervals:
        return
    difference = statistics.mean(process_intervals) - statistics.mean(read_intervals)
    print(
        "Mean process-completion minus read-return interval: "
        f"{difference * 1000.0:+.3f}ms "
        "(descriptive comparison; not a sensor-capture measurement)"
    )


def percentage(count: int, total: int) -> str:
    return f"{100.0 * count / total:.1f}%" if total else "n/a"


def consecutive_segments(
    records: list[dict[str, Any]],
    sequence_key: str,
    *,
    failure_key: str | None = None,
) -> list[list[dict[str, Any]]]:
    segments: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    previous_sequence: int | None = None

    for record in records:
        sequence = record.get(sequence_key)
        if (failure_key is not None and record.get(failure_key)) or sequence is None:
            if current:
                segments.append(current)
                current = []
            previous_sequence = None
            continue
        if current and sequence != previous_sequence + 1:
            segments.append(current)
            current = []
        current.append(record)
        previous_sequence = sequence

    if current:
        segments.append(current)
    return segments


def analyze_detection_continuity(
    records: list[dict[str, Any]],
    *,
    sequence_key: str,
    timestamp_key: str,
    presence_key: str,
    failure_key: str | None = None,
) -> dict[str, Any]:
    segments = consecutive_segments(
        records,
        sequence_key,
        failure_key=failure_key,
    )
    observed_records = [record for segment in segments for record in segment]
    detected_count = sum(
        record[presence_key] is True for record in observed_records
    )
    missing_count = len(observed_records) - detected_count
    missing_streak_lengths: list[int] = []
    detected_streak_lengths: list[int] = []
    loss_events: list[dict[str, Any]] = []
    initial_missing_streaks = 0

    for segment in segments:
        runs: list[tuple[bool, list[dict[str, Any]]]] = []
        for record in segment:
            detected = record[presence_key] is True
            if runs and runs[-1][0] == detected:
                runs[-1][1].append(record)
            else:
                runs.append((detected, [record]))

        for run_index, (detected, run) in enumerate(runs):
            if detected:
                detected_streak_lengths.append(len(run))
                continue

            missing_streak_lengths.append(len(run))
            previous_detected = (
                runs[run_index - 1][1][-1]
                if run_index > 0 and runs[run_index - 1][0]
                else None
            )
            if previous_detected is None:
                initial_missing_streaks += 1
                continue

            next_detected = (
                runs[run_index + 1][1][0]
                if run_index + 1 < len(runs) and runs[run_index + 1][0]
                else None
            )
            recovery_time = None
            if next_detected is not None:
                elapsed = (
                    float(next_detected[timestamp_key])
                    - float(previous_detected[timestamp_key])
                )
                if math.isfinite(elapsed) and elapsed >= 0.0:
                    recovery_time = elapsed

            loss_events.append({
                "loss_start_sequence": run[0][sequence_key],
                "last_detected_sequence": previous_detected[sequence_key],
                "last_detected_timestamp": previous_detected[timestamp_key],
                "recovery_sequence": (
                    next_detected[sequence_key]
                    if next_detected is not None
                    else None
                ),
                "recovery_time_seconds": recovery_time,
                "recovered": next_detected is not None,
            })

    recovery_times = [
        event["recovery_time_seconds"]
        for event in loss_events
        if event["recovery_time_seconds"] is not None
    ]
    return {
        "observation_count": len(observed_records),
        "detected_count": detected_count,
        "missing_count": missing_count,
        "detection_percentage": percentage(detected_count, len(observed_records)),
        "missing_streak_lengths": missing_streak_lengths,
        "detected_streak_lengths": detected_streak_lengths,
        "loss_events": loss_events,
        "initial_missing_streaks": initial_missing_streaks,
        "recovery_times": recovery_times,
    }


def mean_landmark_displacement(
    previous: tuple[tuple[float, float], ...] | None,
    current: tuple[tuple[float, float], ...] | None,
) -> float | None:
    if previous is None or current is None or len(previous) != len(current):
        return None
    if not previous:
        return None
    displacements = [
        math.hypot(current_x - previous_x, current_y - previous_y)
        for (previous_x, previous_y), (current_x, current_y)
        in zip(previous, current)
    ]
    return statistics.mean(displacements)


def calculate_movement_records(
    process_records: list[dict[str, Any]],
    side: str,
) -> list[dict[str, Any]]:
    presence_key = f"normalized_{side}_present"
    coordinates_key = f"normalized_{side}_coordinates"
    measurements: list[dict[str, Any]] = []

    for segment in consecutive_segments(
        process_records,
        "frame_id",
        failure_key="failed",
    ):
        for previous, current in zip(segment, segment[1:]):
            if (
                previous[presence_key] is not True
                or current[presence_key] is not True
            ):
                continue
            displacement = mean_landmark_displacement(
                previous[coordinates_key],
                current[coordinates_key],
            )
            if displacement is None:
                continue
            measurements.append({
                "previous_frame_id": previous["frame_id"],
                "frame_id": current["frame_id"],
                "timestamp": current["monotonic_timestamp"],
                "interval_seconds": (
                    current["monotonic_timestamp"]
                    - previous["monotonic_timestamp"]
                ),
                "mean_landmark_displacement": displacement,
            })
    return measurements


def correlate_loss_events_with_movement(
    continuity: dict[str, Any],
    movement_records: list[dict[str, Any]],
) -> None:
    movement_by_frame = {
        record["frame_id"]: record for record in movement_records
    }
    for event in continuity["loss_events"]:
        movement = movement_by_frame.get(event["last_detected_sequence"])
        event["last_movement_measurement_available"] = movement is not None
        event["last_movement_measurement"] = (
            movement.copy() if movement is not None else None
        )


def describe_lengths(values: list[int]) -> str:
    if not values:
        return "n/a"
    return f"average={statistics.mean(values):.2f}, maximum={max(values)}"


def print_movement_statistics(
    side: str,
    movement_records: list[dict[str, Any]],
) -> None:
    values = [
        record["mean_landmark_displacement"]
        for record in movement_records
    ]
    label = (
        f"{side} hand mean landmark displacement per processed-frame pair "
        "(normalized x/y coordinate units)"
    )
    if not values:
        print(f"  {label}: n=0 (no reliable measurements available)")
        return

    ordered = sorted(values)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    print(
        f"  {label}: n={len(values)}, mean={statistics.mean(values):.6f}, "
        f"median={statistics.median(values):.6f}, min={ordered[0]:.6f}, "
        f"max={ordered[-1]:.6f}, p95={ordered[p95_index]:.6f}"
    )


def print_continuity_summary(
    label: str,
    continuity: dict[str, Any],
    *,
    observation_unit: str,
) -> None:
    missing_streaks = continuity["missing_streak_lengths"]
    detected_streaks = continuity["detected_streak_lengths"]
    loss_events = continuity["loss_events"]
    recovery_times = continuity["recovery_times"]
    unrecovered_events = sum(not event["recovered"] for event in loss_events)
    print(
        f"  {label}: detected={continuity['detected_count']}/"
        f"{continuity['observation_count']} "
        f"({continuity['detection_percentage']}); "
        f"loss events={len(loss_events)}; "
        f"missing {observation_unit}={continuity['missing_count']}"
    )
    print(
        f"    missing streaks n={len(missing_streaks)} "
        f"({describe_lengths(missing_streaks)}); "
        f"detected streaks n={len(detected_streaks)} "
        f"({describe_lengths(detected_streaks)}); "
        f"missing streaks without prior detection in segment="
        f"{continuity['initial_missing_streaks']}"
    )
    if recovery_times:
        print(
            f"    recovery time (last detected timestamp to first recovered "
            f"timestamp): measurements={len(recovery_times)}/"
            f"{len(loss_events)} loss events, "
            f"average={statistics.mean(recovery_times):.3f}s, "
            f"maximum={max(recovery_times):.3f}s; "
            f"unrecovered loss events={unrecovered_events}"
        )
    else:
        print(
            f"    recovery time: n=0 (no recovered loss events with valid "
            f"timestamps); unrecovered loss events={unrecovered_events}"
        )


def print_summary(measurements: Measurements) -> None:
    read_intervals = interval_deltas(measurements.successful_read_return_times)
    process_intervals = interval_deltas(measurements.process_completion_times)
    sample_times = [sample["timestamp"] for sample in measurements.samples]
    sample_intervals = interval_deltas(sample_times)
    successful_reads = [
        record for record in measurements.camera_read_records if record["success"]
    ]
    successful_processes = [
        record for record in measurements.process_records if not record["failed"]
    ]

    print("\nLive ISL timing diagnostic summary")
    print(
        "Camera reads: "
        f"{len(successful_reads)} successful, "
        f"{measurements.failed_camera_reads} failed"
    )
    if (
        measurements.camera_read_timing_summary_received
        and not measurements.camera_read_timing_errors
    ):
        print("Camera-read timing telemetry: complete")
    else:
        print("Camera-read timing telemetry: incomplete or unavailable")
        for error in measurements.camera_read_timing_errors:
            print(f"  telemetry issue: {error}")
    print("Read-return timestamps are software delivery times, not sensor capture times.")
    print_statistics(
        "camera.read() duration (all calls)",
        measurements.camera_read_durations,
        milliseconds=True,
    )
    print_statistics("read-return intervals", read_intervals, milliseconds=True)
    print_interval_comparison(read_intervals, process_intervals)
    print(
        f"MediaPipe process calls: {len(successful_processes)} successful, "
        f"{measurements.process_failures} failed"
    )
    print_statistics(
        "holistic.process() duration",
        measurements.process_durations,
        milliseconds=True,
    )
    print_statistics(
        "process-completion intervals", process_intervals, milliseconds=True
    )

    sample_count = len(measurements.samples)
    if sample_count > 1:
        sample_span = sample_times[-1] - sample_times[0]
        sample_fps = (sample_count - 1) / sample_span if sample_span > 0 else None
        fps_text = f"{sample_fps:.3f}" if sample_fps is not None else "n/a"
        print(
            f"All received feature samples: {sample_count}; span={sample_span:.3f}s; "
            f"sample-span FPS={fps_text}"
        )
    else:
        print(f"All received feature samples: {sample_count}; sample-span FPS=n/a")
    print_statistics(
        "feature-sample intervals (all received samples, including index gaps)",
        sample_intervals,
        milliseconds=True,
    )

    print("Hand detections and feature presence:")
    for label, key in (
        ("raw left_hand_landmarks", "raw_left_present"),
        ("raw right_hand_landmarks", "raw_right_present"),
        ("normalized anatomical left", "normalized_left_present"),
        ("normalized anatomical right", "normalized_right_present"),
    ):
        count = sum(record[key] is True for record in successful_processes)
        print(
            f"  {label}: {count}/{len(successful_processes)} processed frames "
            f"({percentage(count, len(successful_processes))})"
        )

    sample_count = len(measurements.samples)
    for side in ("left", "right"):
        present_count = sum(
            sample[f"{side}_hand_present"] for sample in measurements.samples
        )
        motion_count = sum(
            sample[f"{side}_hand_motion_valid"] for sample in measurements.samples
        )
        print(
            f"  emitted-sample {side} presence: {present_count}/{sample_count} "
            f"({percentage(present_count, sample_count)}); motion-validity flags: "
            f"{motion_count}/{sample_count} "
            f"({percentage(motion_count, sample_count)}, includes initialization)"
        )

    normalization_sources: dict[str, dict[str, int]] = {
        "left": {},
        "right": {},
    }
    for record in successful_processes:
        for side in ("left", "right"):
            source = record[f"normalized_{side}_source"]
            normalization_sources[side][source] = (
                normalization_sources[side].get(source, 0) + 1
            )
    for side in ("left", "right"):
        sources = ", ".join(
            f"{source}={count}"
            for source, count in sorted(normalization_sources[side].items())
        )
        print(f"  anatomical {side} source by raw field: {sources or 'n=0'}")

    process_frame_ids = {
        record["frame_id"] for record in measurements.process_records
        if record["frame_id"] is not None
    }
    samples_without_process = sum(
        sample["frame_id"] not in process_frame_ids
        for sample in measurements.samples
    )
    print(
        "Frame-ID correlation: "
        f"{len(successful_reads)} successful reads, "
        f"{len(successful_processes)} successful process calls, "
        f"{samples_without_process} emitted samples without a matching process record"
    )

    print(
        "Processed-frame raw detection continuity "
        "(timestamps are MediaPipe process-completion times, not sensor capture):"
    )
    for side in ("left", "right"):
        continuity = analyze_detection_continuity(
            measurements.process_records,
            sequence_key="frame_id",
            timestamp_key="monotonic_timestamp",
            presence_key=f"raw_{side}_present",
            failure_key="failed",
        )
        movement_records = calculate_movement_records(
            measurements.process_records,
            side,
        )
        correlate_loss_events_with_movement(continuity, movement_records)
        measurements.continuity_results[f"processed_{side}"] = continuity
        measurements.movement_records[side] = movement_records
        print_continuity_summary(
            f"{side} hand",
            continuity,
            observation_unit="processed frames",
        )
        print_movement_statistics(side, movement_records)
        loss_events = continuity["loss_events"]
        movement_before_loss = [
            event["last_movement_measurement"]["mean_landmark_displacement"]
            for event in loss_events
            if event["last_movement_measurement_available"]
        ]
        print(
            f"    last valid movement before loss: available for "
            f"{len(movement_before_loss)}/{len(loss_events)} loss events; "
            f"unavailable for "
            f"{len(loss_events) - len(movement_before_loss)} "
            f"(association only; not evidence of causation)"
        )
        if movement_before_loss:
            print(
                f"    displacement before loss events: mean="
                f"{statistics.mean(movement_before_loss):.6f} "
                f"normalized x/y units"
            )

    print("Emitted-feature-sample presence continuity:")
    for side in ("left", "right"):
        continuity = analyze_detection_continuity(
            measurements.samples,
            sequence_key="sample_index",
            timestamp_key="timestamp",
            presence_key=f"{side}_hand_present",
        )
        measurements.continuity_results[f"sampled_{side}"] = continuity
        print_continuity_summary(
            f"{side} hand",
            continuity,
            observation_unit="emitted samples",
        )

    motion_intervals = [
        (previous, current, current["timestamp"] - previous["timestamp"])
        for previous, current in zip(measurements.samples, measurements.samples[1:])
        if current["sample_index"] == previous["sample_index"] + 1
    ]
    cadence_valid_count = sum(
        CADENCE_MIN_SECONDS <= interval[2] <= CADENCE_MAX_SECONDS
        for interval in motion_intervals
    )
    cadence_invalid_count = len(motion_intervals) - cadence_valid_count
    print(
        "Intervals excluded from cadence and motion-validity denominators: "
        f"{len(measurements.initialization_events)} initialization sample(s), "
        f"{len(measurements.sequence_discontinuities)} sample-index discontinuity interval(s)."
    )
    print(
        f"Cadence (consecutive-index intervals only; initialization and "
        f"discontinuities excluded, n={len(motion_intervals)}): "
        f"{cadence_valid_count} inside [{CADENCE_MIN_SECONDS:.2f}, "
        f"{CADENCE_MAX_SECONDS:.2f}]s "
        f"({percentage(cadence_valid_count, len(motion_intervals))}); "
        f"{cadence_invalid_count} outside "
        f"({percentage(cadence_invalid_count, len(motion_intervals))})"
    )
    print("Hand interval analysis (consecutive sample indices only):")
    for side in ("left", "right"):
        groups: dict[str, dict[str, Any]] = {
            "cadence_valid": {
                "count": 0,
                "both_present": 0,
                "first_only": 0,
                "second_only": 0,
                "both_missing": 0,
                "motion_valid": 0,
            },
            "cadence_invalid": {
                "count": 0,
                "both_present": 0,
                "first_only": 0,
                "second_only": 0,
                "both_missing": 0,
                "motion_valid": 0,
            },
        }
        solely_cadence_invalid = 0
        cadence_valid_missing_endpoints = 0
        cadence_invalid_missing_endpoints = 0
        unexpected_both_present_invalid = 0
        unexpected_missing_but_valid = 0
        unexpected_cadence_but_valid = 0

        for previous, current, interval in motion_intervals:
            cadence_valid = (
                CADENCE_MIN_SECONDS <= interval <= CADENCE_MAX_SECONDS
            )
            group = groups["cadence_valid" if cadence_valid else "cadence_invalid"]
            group["count"] += 1

            first_present = previous[f"{side}_hand_present"]
            second_present = current[f"{side}_hand_present"]
            if first_present and second_present:
                endpoint_state = "both_present"
            elif first_present:
                endpoint_state = "first_only"
            elif second_present:
                endpoint_state = "second_only"
            else:
                endpoint_state = "both_missing"
            group[endpoint_state] += 1

            motion_valid = current[f"{side}_hand_motion_valid"]
            if motion_valid:
                group["motion_valid"] += 1

            both_present = first_present and second_present
            if not cadence_valid and both_present and not motion_valid:
                solely_cadence_invalid += 1
            elif not cadence_valid and not both_present:
                cadence_invalid_missing_endpoints += 1
            elif cadence_valid and not both_present and not motion_valid:
                cadence_valid_missing_endpoints += 1

            if cadence_valid and both_present and not motion_valid:
                unexpected_both_present_invalid += 1
            if cadence_valid and not both_present and motion_valid:
                unexpected_missing_but_valid += 1
            if not cadence_valid and motion_valid:
                unexpected_cadence_but_valid += 1

        valid_group = groups["cadence_valid"]
        invalid_group = groups["cadence_invalid"]
        print(
            f"  {side} hand: motion-valid samples "
            f"{sum(sample[f'{side}_hand_motion_valid'] for sample in measurements.samples)}"
            f"/{sample_count}; intervals cadence-valid "
            f"{valid_group['count']}, cadence-invalid {invalid_group['count']}"
        )
        for cadence_name, group in (
            ("cadence-valid", valid_group),
            ("cadence-invalid", invalid_group),
        ):
            print(
                f"    {cadence_name} n={group['count']}: endpoint presence "
                f"both={group['both_present']}, first-only={group['first_only']}, "
                f"second-only={group['second_only']}, both-missing={group['both_missing']}; "
                f"motion-valid={group['motion_valid']}"
            )
        print(
            f"    motion-valid among cadence-valid="
            f"{valid_group['motion_valid']}/{valid_group['count']} "
            f"({percentage(valid_group['motion_valid'], valid_group['count'])}); "
            f"invalid solely by cadence={solely_cadence_invalid}; "
            f"invalid with missing endpoint(s) and valid cadence="
            f"{cadence_valid_missing_endpoints}; "
            f"cadence-invalid plus missing endpoint(s)="
            f"{cadence_invalid_missing_endpoints}"
        )
        print(
            f"    unexpected: cadence-valid + both endpoints present + "
            f"motion-invalid={unexpected_both_present_invalid}; "
            f"cadence-valid + missing endpoint(s) + motion-valid="
            f"{unexpected_missing_but_valid}; cadence-invalid + motion-valid="
            f"{unexpected_cadence_but_valid}"
        )

    if measurements.initialization_events:
        print(
            "Initialization samples excluded from interval percentages: "
            f"{len(measurements.initialization_events)}"
        )
    else:
        print("Initialization samples excluded from interval percentages: 0 (no samples received)")


def main() -> int:
    if webcam_module.cv2 is None:
        print("OpenCV is unavailable; webcam diagnostic cannot start.", file=sys.stderr)
        return 1
    if webcam_module.mp is None:
        print("MediaPipe is unavailable; webcam diagnostic cannot start.", file=sys.stderr)
        return 1

    measurements = Measurements()
    clock = time.monotonic

    def holistic_factory(**kwargs: Any) -> TimedHolistic:
        holistic = webcam_module.mp.solutions.holistic.Holistic(**kwargs)
        return TimedHolistic(holistic, measurements, clock)

    def record_processed_frame(frame: CapturedFrame) -> None:
        measurements.current_frame_id = frame.frame_id

    session = webcam_module.LiveISLWebcamSession(
        preview=True,
        holistic_factory=holistic_factory,
        sample_callback=lambda vector, index, timestamp: record_sample(
            measurements, vector, index, timestamp
        ),
        camera_read_timing_callback=lambda timing: record_camera_read(
            measurements, timing
        ),
        frame_callback=record_processed_frame,
        monotonic=clock,
    )

    print("Live ISL timing diagnostic: press Q or Esc in the preview to stop.")
    try:
        return_code = session.run()
    finally:
        measurements.camera_read_timing_errors.extend(
            getattr(session, "camera_read_timing_errors", ())
        )
        measurements.camera_read_timing_summary_received = bool(
            getattr(session, "camera_read_timing_summary_received", False)
        )
        print_summary(measurements)
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())

"""Extract temporally sampled frames from the 492 workbook-mapped ISL videos."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import struct
import subprocess
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO / "outputs" / "processed" / "isl_cslrt" / "preprocessing_config.json"
EXPECTED_INPUT_COUNT = 492


def read_inventory(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"Full video path", "Workbook sentence label (original)", "Video workbook path match status"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Inventory is empty or missing required columns: {sorted(required)}")
    return rows


def write_header(path: Path, columns: list[str]) -> tuple[Any, csv.DictWriter]:
    stream = path.open("w", encoding="utf-8-sig", newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    stream.flush()
    return stream, writer


def path_key(path: str | Path) -> str:
    return str(path).replace("/", "\\").casefold().rstrip("\\")


def parse_number(value: Any) -> float | None:
    if value in (None, "", "N/A"):
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def parse_rate(value: str | None) -> float | None:
    if not value or value in {"N/A", "0/0"}:
        return None
    try:
        rate = float(Fraction(value))
        return rate if math.isfinite(rate) and rate > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


def run_process(command: list[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def probe_video(path: Path, ffprobe: str) -> tuple[dict[str, Any] | None, str, int | None]:
    entries = (
        "format=duration,start_time:"
        "stream=index,codec_name,width,height,avg_frame_rate,r_frame_rate,time_base,start_time,duration,nb_frames:"
        "frame=best_effort_timestamp,best_effort_timestamp_time,pts,pts_time,pkt_duration_time,key_frame,pict_type"
    )
    command = [
        ffprobe, "-v", "warning", "-select_streams", "v:0", "-show_streams", "-show_format", "-show_frames",
        "-show_entries", entries, "-of", "json", str(path),
    ]
    try:
        result = run_process(command)
    except subprocess.TimeoutExpired as exc:
        stderr = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else str(exc.stderr or "")
        return None, f"FFprobe timed out after 120 seconds. {stderr}".strip(), None
    except OSError as exc:
        return None, str(exc), None
    diagnostics = result.stderr.strip()
    if result.returncode != 0:
        return None, diagnostics or f"FFprobe exit code {result.returncode}", result.returncode
    try:
        return json.loads(result.stdout), diagnostics, result.returncode
    except json.JSONDecodeError as exc:
        return None, f"Invalid FFprobe JSON: {exc}; {diagnostics}".strip(), result.returncode


def frame_records(probe: dict[str, Any], fallback_duration: float | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    streams = probe.get("streams", [])
    stream = streams[0] if streams else {}
    fmt = probe.get("format", {})
    fps = parse_rate(stream.get("avg_frame_rate")) or parse_rate(stream.get("r_frame_rate"))
    duration = parse_number(fmt.get("duration")) or parse_number(stream.get("duration")) or fallback_duration
    start_time = parse_number(stream.get("start_time"))
    raw_frames = probe.get("frames", [])
    absolute: list[float | None] = []
    timestamp_sources: list[str] = []
    for index, frame in enumerate(raw_frames):
        timestamp = parse_number(frame.get("best_effort_timestamp_time"))
        source = "best_effort_timestamp_time"
        if timestamp is None:
            timestamp = parse_number(frame.get("pts_time"))
            source = "pts_time"
        if timestamp is None and fps:
            timestamp = index / fps
            source = "estimated from frame index and source FPS"
        absolute.append(timestamp)
        timestamp_sources.append(source if timestamp is not None else "unavailable")

    if start_time is None:
        start_time = next((timestamp for timestamp in absolute if timestamp is not None), 0.0)
    if duration is None and absolute:
        valid = [timestamp - start_time for timestamp in absolute if timestamp is not None]
        duration = (max(valid) + (1 / fps if fps else 0.0)) if valid else None

    records: list[dict[str, Any]] = []
    for index, (frame, timestamp) in enumerate(zip(raw_frames, absolute)):
        relative = timestamp - start_time if timestamp is not None else (index / fps if fps else None)
        records.append({
            "original_frame_index": index,
            "pts": frame.get("best_effort_timestamp", frame.get("pts", "")),
            "absolute_timestamp": timestamp,
            "relative_timestamp": relative,
            "timestamp_source": timestamp_sources[index],
            "packet_duration": parse_number(frame.get("pkt_duration_time")),
            "key_frame": frame.get("key_frame", ""),
            "picture_type": frame.get("pict_type", ""),
            "width": int(frame.get("width", stream.get("width", 0)) or 0),
            "height": int(frame.get("height", stream.get("height", 0)) or 0),
        })
    return records, {
        "duration": duration,
        "source_fps": fps,
        "source_fps_text": stream.get("avg_frame_rate") or stream.get("r_frame_rate", ""),
        "width": int(stream.get("width", 0) or 0),
        "height": int(stream.get("height", 0) or 0),
        "codec": stream.get("codec_name", ""),
        "time_base": stream.get("time_base", ""),
        "start_time": start_time,
        "reported_frame_count": stream.get("nb_frames", ""),
        "decoded_frame_count": len(records),
    }


def select_samples(frames: list[dict[str, Any]], duration: float | None, sampling_fps: float) -> tuple[list[dict[str, Any]], int]:
    if not frames:
        return [], 0
    if duration is None or duration <= 0:
        return [], 0
    candidates = [
        frame for frame in frames
        if frame["relative_timestamp"] is not None
        and frame["relative_timestamp"] >= -1e-6
        and frame["relative_timestamp"] <= duration + 1e-6
    ]
    interval = 1.0 / sampling_fps
    selected: list[dict[str, Any]] = []
    last_index = -1
    target_index = 0
    while True:
        target = target_index * interval
        if target >= duration - 1e-9:
            break
        remaining = [frame for frame in candidates if frame["original_frame_index"] > last_index]
        if not remaining:
            break
        closest = min(
            remaining,
            key=lambda frame: (abs(frame["relative_timestamp"] - target), frame["original_frame_index"]),
        )
        selected.append({**closest, "sample_index": len(selected), "target_timestamp": target})
        last_index = closest["original_frame_index"]
        target_index += 1
    skipped_targets = max(0, target_index - len(selected))
    return selected, skipped_targets


def safe_video_id(path: Path, dataset_root: Path) -> str:
    relative = path.relative_to(dataset_root).as_posix().casefold()
    digest = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:16]
    return f"isl_{digest}"


def jpeg_dimensions(path: Path) -> tuple[int, int] | None:
    """Read JPEG SOF dimensions and basic start/end markers without extra packages."""
    try:
        with path.open("rb") as stream:
            if stream.read(2) != b"\xff\xd8":
                return None
            stream.seek(-2, 2)
            if stream.read(2) != b"\xff\xd9":
                return None
            stream.seek(2)
            while True:
                byte = stream.read(1)
                if not byte:
                    return None
                if byte != b"\xff":
                    continue
                marker = stream.read(1)
                while marker == b"\xff":
                    marker = stream.read(1)
                if not marker:
                    return None
                code = marker[0]
                if code in {0xD8, 0xD9, 0x01} or 0xD0 <= code <= 0xD7:
                    continue
                length_bytes = stream.read(2)
                if len(length_bytes) != 2:
                    return None
                length = struct.unpack(">H", length_bytes)[0]
                if length < 2:
                    return None
                if code in {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}:
                    payload = stream.read(5)
                    if len(payload) != 5:
                        return None
                    height, width = struct.unpack(">HH", payload[1:5])
                    return width, height
                stream.seek(length - 2, 1)
    except (OSError, ValueError, struct.error):
        return None


def validate_jpeg_sequence(directory: Path, expected_count: int, ffmpeg: str) -> tuple[bool, list[tuple[int, int]], str]:
    paths = sorted(directory.glob("frame_*.jpg"))
    if len(paths) != expected_count:
        return False, [], f"Expected {expected_count} JPEGs, found {len(paths)}"
    dimensions: list[tuple[int, int]] = []
    for expected_index, path in enumerate(paths):
        if path.name != f"frame_{expected_index:06d}.jpg":
            return False, dimensions, f"Unexpected/missing sequential frame name at index {expected_index}: {path.name}"
        shape = jpeg_dimensions(path)
        if shape is None:
            return False, dimensions, f"JPEG start/end/dimensions validation failed: {path.name}"
        dimensions.append(shape)
    command = [
        ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-framerate", "1", "-start_number", "0",
        "-i", str(directory / "frame_%06d.jpg"), "-f", "null", "-",
    ]
    try:
        result = run_process(command)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, dimensions, f"FFmpeg image-open verification failed: {exc}"
    if result.returncode:
        return False, dimensions, result.stderr.strip() or f"FFmpeg image-open verification exit code {result.returncode}"
    return True, dimensions, result.stderr.strip()


def compact_error(*messages: str) -> str:
    return "\n".join(message for message in messages if message.strip())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="JSON preprocessing configuration")
    parser.add_argument("--sampling-fps", type=float, help="Override sampling.sampling_fps for this run")
    args = parser.parse_args()
    config_path = args.config.resolve()
    if not config_path.is_file():
        parser.error(f"Configuration file not found: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    dataset_root = Path(config["dataset_root"])
    inventory_path = Path(config["video_inventory_csv"])
    output_root = Path(config["output_root"])
    for value_name, path in [("dataset_root", dataset_root), ("video_inventory_csv", inventory_path), ("output_root", output_root)]:
        if not path.is_absolute():
            resolved = (REPO / path).resolve()
            if value_name == "dataset_root":
                dataset_root = resolved
            elif value_name == "video_inventory_csv":
                inventory_path = resolved
            else:
                output_root = resolved
    dataset_root = dataset_root.resolve()
    inventory_path = inventory_path.resolve()
    output_root = output_root.resolve()
    if output_root == dataset_root or dataset_root in output_root.parents:
        parser.error("Output directory must not be inside the original dataset directory")
    if REPO.resolve() not in output_root.parents:
        parser.error("Output directory must remain inside the repository")
    sampling_fps = args.sampling_fps if args.sampling_fps is not None else float(config["sampling"]["sampling_fps"])
    if not math.isfinite(sampling_fps) or sampling_fps <= 0:
        parser.error("Sampling FPS must be a positive finite number")
    image_format = str(config["output"]["image_format"]).lower().lstrip(".")
    if image_format != "jpg":
        parser.error("This implementation currently supports the configured image_format 'jpg' only")
    jpeg_quality = int(config["output"]["jpeg_quality"])
    if not 1 <= jpeg_quality <= 31:
        parser.error("FFmpeg JPEG quality must be between 1 and 31")

    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        parser.error("Both ffmpeg and ffprobe must be available on PATH")
    rows = read_inventory(inventory_path)
    if len(rows) != EXPECTED_INPUT_COUNT:
        parser.error(f"Expected exactly {EXPECTED_INPUT_COUNT} audited mapped videos; inventory contains {len(rows)}")
    entries: list[tuple[Path, str, dict[str, str]]] = []
    for row in rows:
        if row["Video workbook path match status"] != "EXACT relative path match":
            parser.error(f"Inventory contains a non-exact or invalid mapping: {row['Full video path']}")
        path = Path(row["Full video path"]).resolve()
        if dataset_root not in path.parents or not path.is_file() or path.suffix.casefold() != ".mp4":
            parser.error(f"Mapped input is missing, outside the corpus, or not MP4: {path}")
        entries.append((path, row["Workbook sentence label (original)"], row))
    entries.sort(key=lambda item: str(item[0]).casefold())
    if len({path_key(path) for path, _, _ in entries}) != EXPECTED_INPUT_COUNT:
        parser.error("Mapped inventory contains duplicate normalized full paths")

    output_root.mkdir(parents=True, exist_ok=True)
    existing_run_artifacts = [
        output_root / name for name in ["frame_manifest.csv", "video_processing_summary.csv", "quality_check_report.txt", "sequences", "failed_sequences", "_staging"]
        if (output_root / name).exists()
    ]
    if existing_run_artifacts:
        parser.error("Refusing to overwrite prior outputs; use a new output_root. Existing: " + "; ".join(map(str, existing_run_artifacts)))
    if config_path.resolve() != (output_root / "preprocessing_config.json").resolve():
        shutil.copy2(config_path, output_root / "preprocessing_config.json")
    readme_path = config_path.parent / "README.md"
    if readme_path.is_file() and readme_path.resolve() != (output_root / "README.md").resolve():
        shutil.copy2(readme_path, output_root / "README.md")

    frame_columns = [
        "Video ID", "Full source video path", "Sentence label (exact source value)",
        "Frame sample index", "Original decoded frame index", "Sampling target timestamp (seconds)",
        "Video-relative source timestamp (seconds)", "Absolute source timestamp (seconds)", "Original source PTS",
        "Timestamp source", "Source packet duration (seconds)", "Source key-frame flag", "Source picture type",
        "Source frame width", "Source frame height", "Extracted frame width", "Extracted frame height",
        "Frame output path", "Frame processing status",
    ]
    summary_columns = [
        "Video ID", "Full source video path", "Sentence label (exact source value)", "Workbook path (original)",
        "Resolution (audited)", "Codec (audited)", "Source codec (FFprobe)", "Video duration (seconds)",
        "Source FPS (FFprobe)", "Stream time base", "Source width", "Source height", "Decoded source frame count",
        "Sampling FPS configured", "Planned sampled frame count", "Extracted sampled frame count",
        "Sampling targets skipped (no unique source frame)", "Decode/extraction status", "Frame validation status",
        "Output sequence directory", "FFprobe diagnostics", "FFmpeg diagnostics", "Validation diagnostics",
    ]
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "sequences").mkdir()
    (output_root / "failed_sequences").mkdir()
    staging_root = output_root / "_staging"
    staging_root.mkdir()
    frame_stream, frame_writer = write_header(output_root / "frame_manifest.csv", frame_columns)
    summary_stream, summary_writer = write_header(output_root / "video_processing_summary.csv", summary_columns)
    all_summary: list[dict[str, Any]] = []
    all_frame_rows: list[dict[str, Any]] = []

    try:
        for video_number, (video_path, label, source_row) in enumerate(entries, 1):
            video_id = safe_video_id(video_path, dataset_root)
            probe, probe_diagnostics, probe_code = probe_video(video_path, ffprobe)
            fallback_duration = parse_number(source_row.get("Duration (seconds)", ""))
            probe_info: dict[str, Any] = {}
            selected: list[dict[str, Any]] = []
            skipped_targets = 0
            ffmpeg_diagnostics = ""
            validation_diagnostics = ""
            frame_validation = "NOT_RUN"
            extracted_count = 0
            final_directory = ""
            video_status = "FAILED_PROBE"
            if probe is not None:
                frames, probe_info = frame_records(probe, fallback_duration)
                selected, skipped_targets = select_samples(frames, probe_info["duration"], sampling_fps)
                if not selected:
                    video_status = "EMPTY_SEQUENCE"
                else:
                    staging_directory = staging_root / video_id
                    staging_directory.mkdir()
                    select_expression = "+".join(f"eq(n\\,{frame['original_frame_index']})" for frame in selected)
                    ffmpeg_command = [
                        ffmpeg, "-hide_banner", "-nostdin", "-v", "warning",
                        "-xerror", "-err_detect", "explode", "-noautorotate", "-i", str(video_path),
                        "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", f"select={select_expression}",
                        "-fps_mode", "passthrough", "-c:v", "mjpeg", "-q:v", str(jpeg_quality),
                        "-start_number", "0", str(staging_directory / "frame_%06d.jpg"),
                    ]
                    try:
                        ffmpeg_result = run_process(ffmpeg_command)
                        ffmpeg_diagnostics = ffmpeg_result.stderr.strip()
                        staged_files = sorted(staging_directory.glob("frame_*.jpg"))
                        extracted_count = len(staged_files)
                        if ffmpeg_result.returncode == 0 and extracted_count == len(selected):
                            frame_validation_ok, dimensions, validation_diagnostics = validate_jpeg_sequence(staging_directory, len(selected), ffmpeg)
                            if frame_validation_ok:
                                video_status = "SUCCESS_WITH_WARNINGS" if (probe_diagnostics or ffmpeg_diagnostics) else "SUCCESS"
                                frame_validation = "PASS"
                                final_directory = str(output_root / "sequences" / video_id)
                                shutil.move(str(staging_directory), final_directory)
                            else:
                                video_status = "FAILED_FRAME_VALIDATION"
                                frame_validation = "FAIL"
                                final_directory = str(output_root / "failed_sequences" / video_id)
                                shutil.move(str(staging_directory), final_directory)
                        else:
                            video_status = "FAILED_EXTRACTION" if ffmpeg_result.returncode != 0 else "FAILED_FRAME_COUNT_MISMATCH"
                            frame_validation = "NOT_RUN"
                            validation_diagnostics = f"Expected {len(selected)} sampled frames; FFmpeg wrote {extracted_count}"
                            final_directory = str(output_root / "failed_sequences" / video_id)
                            shutil.move(str(staging_directory), final_directory)
                    except Exception as exc:
                        video_status = "FAILED_EXTRACTION"
                        frame_validation = "NOT_RUN"
                        ffmpeg_diagnostics = compact_error(ffmpeg_diagnostics, str(exc))
                        if staging_directory.exists():
                            final_directory = str(output_root / "failed_sequences" / video_id)
                            if not Path(final_directory).exists():
                                shutil.move(str(staging_directory), final_directory)

            success = video_status in {"SUCCESS", "SUCCESS_WITH_WARNINGS"}
            if selected:
                failed_files = sorted(Path(final_directory).glob("frame_*.jpg")) if final_directory else []
                output_files = {int(path.stem.split("_")[-1]): path for path in failed_files}
                for sample in selected:
                    frame_path = output_files.get(sample["sample_index"])
                    width_height = jpeg_dimensions(frame_path) if frame_path else None
                    frame_status = "SUCCESS" if success and width_height else "FAILED_OR_NOT_WRITTEN"
                    frame_row = {
                        "Video ID": video_id,
                        "Full source video path": str(video_path),
                        "Sentence label (exact source value)": label,
                        "Frame sample index": sample["sample_index"],
                        "Original decoded frame index": sample["original_frame_index"],
                        "Sampling target timestamp (seconds)": f"{sample['target_timestamp']:.6f}",
                        "Video-relative source timestamp (seconds)": f"{sample['relative_timestamp']:.9f}",
                        "Absolute source timestamp (seconds)": "" if sample["absolute_timestamp"] is None else f"{sample['absolute_timestamp']:.9f}",
                        "Original source PTS": sample["pts"],
                        "Timestamp source": sample["timestamp_source"],
                        "Source packet duration (seconds)": "" if sample["packet_duration"] is None else f"{sample['packet_duration']:.9f}",
                        "Source key-frame flag": sample["key_frame"],
                        "Source picture type": sample["picture_type"],
                        "Source frame width": sample["width"],
                        "Source frame height": sample["height"],
                        "Extracted frame width": width_height[0] if width_height else "",
                        "Extracted frame height": width_height[1] if width_height else "",
                        "Frame output path": str(frame_path) if frame_path else "",
                        "Frame processing status": frame_status,
                    }
                    frame_writer.writerow(frame_row)
                    all_frame_rows.append(frame_row)
            times = [sample["relative_timestamp"] for sample in selected]
            times_ordered = all(a <= b for a, b in zip(times, times[1:]))
            times_in_bounds = bool(probe_info.get("duration") is not None) and all(
                -1e-6 <= time <= probe_info["duration"] + 1e-6 for time in times
            )
            summary_row = {
                "Video ID": video_id,
                "Full source video path": str(video_path),
                "Sentence label (exact source value)": label,
                "Workbook path (original)": source_row.get("Workbook file path (original)", ""),
                "Resolution (audited)": source_row.get("Resolution", ""),
                "Codec (audited)": source_row.get("Codec", ""),
                "Source codec (FFprobe)": probe_info.get("codec", ""),
                "Video duration (seconds)": "" if probe_info.get("duration") is None else f"{probe_info['duration']:.9f}",
                "Source FPS (FFprobe)": probe_info.get("source_fps_text", ""),
                "Stream time base": probe_info.get("time_base", ""),
                "Source width": probe_info.get("width", ""),
                "Source height": probe_info.get("height", ""),
                "Decoded source frame count": probe_info.get("decoded_frame_count", 0),
                "Sampling FPS configured": sampling_fps,
                "Planned sampled frame count": len(selected),
                "Extracted sampled frame count": extracted_count,
                "Sampling targets skipped (no unique source frame)": skipped_targets,
                "Decode/extraction status": video_status,
                "Frame validation status": frame_validation,
                "Output sequence directory": final_directory,
                "FFprobe diagnostics": probe_diagnostics,
                "FFmpeg diagnostics": ffmpeg_diagnostics,
                "Validation diagnostics": compact_error(validation_diagnostics, f"sample_timestamps_ordered={times_ordered}; sample_timestamps_within_duration={times_in_bounds}"),
            }
            summary_writer.writerow(summary_row)
            all_summary.append(summary_row)
            frame_stream.flush()
            summary_stream.flush()
            if video_number == 1 or video_number % 25 == 0 or video_number == len(entries):
                print(f"[{video_number}/{len(entries)}] {video_status}: {video_path.name}; sampled={len(selected)} extracted={extracted_count}", flush=True)
    finally:
        frame_stream.close()
        summary_stream.close()

    expected_paths = {path_key(path) for path, _, _ in entries}
    processed_paths = {path_key(row["Full source video path"]) for row in all_summary}
    label_matches = all(
        row["Sentence label (exact source value)"] == original_label
        for row, (_, original_label, _) in zip(all_summary, entries)
    )
    successful_videos = [row for row in all_summary if row["Decode/extraction status"] in {"SUCCESS", "SUCCESS_WITH_WARNINGS"}]
    failed_videos = [row for row in all_summary if row["Decode/extraction status"] not in {"SUCCESS", "SUCCESS_WITH_WARNINGS"}]
    frame_status_counts = Counter(row["Frame processing status"] for row in all_frame_rows)
    qc = {
        "expected mapped input count": EXPECTED_INPUT_COUNT,
        "video summary row count": len(all_summary),
        "all input paths accounted for": len(all_summary) == EXPECTED_INPUT_COUNT and processed_paths == expected_paths,
        "exact sentence labels preserved": label_matches,
        "successful sequences": len(successful_videos),
        "failed/empty sequences (explicitly reported)": len(failed_videos),
        "frame manifest rows": len(all_frame_rows),
        "frame row status counts": dict(frame_status_counts),
        "all successful frames opened by FFmpeg and JPEG structure checks": all(row["Frame validation status"] == "PASS" for row in successful_videos),
        "all planned timestamps ordered and within duration": all(
            "sample_timestamps_ordered=True" in str(row["Validation diagnostics"])
            and "sample_timestamps_within_duration=True" in str(row["Validation diagnostics"])
            for row in all_summary if row["Planned sampled frame count"]
        ),
        "output remains outside original corpus": dataset_root not in output_root.parents,
        "195 unmapped videos included": False,
        "model training or split creation performed": False,
    }
    qc_path = output_root / "quality_check_report.txt"
    qc_lines = ["ISL-CSLRT frame extraction quality checks", f"Output: {output_root}", ""]
    qc_lines.extend(f"- {key}: {value}" for key, value in qc.items())
    qc_lines.extend(["", f"Sampling FPS: {sampling_fps}", f"Frame output format: {image_format}; FFmpeg q:v={jpeg_quality}"])
    qc_path.write_text("\n".join(qc_lines) + "\n", encoding="utf-8-sig")
    print("\nQuality checks")
    for key, value in qc.items():
        print(f"- {key}: {value}")
    print(f"Summary CSV: {output_root / 'video_processing_summary.csv'}")
    print(f"Frame manifest: {output_root / 'frame_manifest.csv'}")
    print(f"QC report: {qc_path}")
    return 0 if qc["all input paths accounted for"] and qc["exact sentence labels preserved"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

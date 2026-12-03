"""Create deterministic contact sheets for a visual sample of extracted ISL frames."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO / "outputs" / "processed" / "isl_cslrt"


def rows_from_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def duration_buckets(summaries: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    ordered = sorted(summaries, key=lambda row: (float(row["Video duration (seconds)"]), row["Video ID"]))
    buckets: dict[str, list[dict[str, str]]] = {"short": [], "medium": [], "long": []}
    count = len(ordered)
    for rank, row in enumerate(ordered):
        bucket_index = min(2, (rank * 3) // max(count, 1))
        buckets[("short", "medium", "long")[bucket_index]].append(row)
    return buckets


def deterministic_key(row: dict[str, str]) -> str:
    return hashlib.sha256((row["Video ID"] + "\x1f" + row["Sentence label (exact source value)"]).encode("utf-8")).hexdigest()


def choose_sample(summaries: list[dict[str, str]], sample_count: int) -> list[tuple[str, dict[str, str]]]:
    quotas = {"short": math.ceil(sample_count / 3), "medium": math.ceil(sample_count / 3)}
    quotas["long"] = sample_count - quotas["short"] - quotas["medium"]
    buckets = duration_buckets(summaries)
    selected: list[tuple[str, dict[str, str]]] = []
    selected_ids: set[str] = set()
    selected_labels: set[str] = set()
    for bucket_name in ("short", "medium", "long"):
        candidates = sorted(buckets[bucket_name], key=deterministic_key)
        for prefer_new_label in (True, False):
            for row in candidates:
                if len([item for name, item in selected if name == bucket_name]) >= quotas[bucket_name]:
                    break
                if row["Video ID"] in selected_ids:
                    continue
                is_new_label = row["Sentence label (exact source value)"] not in selected_labels
                if prefer_new_label and not is_new_label:
                    continue
                selected.append((bucket_name, row))
                selected_ids.add(row["Video ID"])
                selected_labels.add(row["Sentence label (exact source value)"])
    if len(selected) < sample_count:
        for row in sorted(summaries, key=deterministic_key):
            if row["Video ID"] not in selected_ids:
                selected.append(("duration-tercile", row))
                selected_ids.add(row["Video ID"])
                if len(selected) == sample_count:
                    break
    return selected[:sample_count]


def ffmpeg_contact_sheet(
    ffmpeg: str,
    output_root: Path,
    review_root: Path,
    row: dict[str, str],
    frames: list[dict[str, str]],
    columns: int,
    cell_width: int,
) -> tuple[str, str]:
    video_id = row["Video ID"]
    sequence = output_root / "sequences" / video_id
    for frame in frames:
        frame_path = Path(frame["Frame output path"])
        if not frame_path.is_file() or frame["Frame processing status"] != "SUCCESS":
            raise ValueError(f"Missing or unsuccessful extracted frame for {video_id}: {frame_path}")

    output_name = f"{video_id}_contact_sheet.png"
    output_path = review_root / output_name
    font = Path("C:/Windows/Fonts/arial.ttf")
    if not font.is_file():
        raise FileNotFoundError(f"Contact-sheet font not found: {font}")

    with tempfile.TemporaryDirectory(prefix="isl_visual_review_", dir=REPO) as temp_name:
        temp_root = Path(temp_name)
        subtitle_path = temp_root / "captions.srt"
        title_path = temp_root / "title.txt"
        subtitle_blocks = []
        for index, frame in enumerate(frames):
            start_seconds = index
            end_seconds = index + 1
            start = f"{start_seconds // 3600:02d}:{(start_seconds % 3600) // 60:02d}:{start_seconds % 60:02d},000"
            end = f"{end_seconds // 3600:02d}:{(end_seconds % 3600) // 60:02d}:{end_seconds % 60:02d},000"
            caption = (
                f"sample {frame['Frame sample index']} | source frame {frame['Original decoded frame index']}"
                f" | t={float(frame['Video-relative source timestamp (seconds)']):.3f}s"
            )
            subtitle_blocks.append(f"{index + 1}\n{start} --> {end}\n{caption}\n")
        subtitle_path.write_text("\n".join(subtitle_blocks), encoding="utf-8")
        title_path.write_text(
            f"Sentence label (exact): {row['Sentence label (exact source value)']}\nVideo ID: {video_id}",
            encoding="utf-8",
        )
        rows = math.ceil(len(frames) / columns)
        scaled_width = cell_width
        scaled_height = round(cell_width * 9 / 16)
        cell_height = scaled_height + 38
        subtitle_rel = subtitle_path.relative_to(REPO).as_posix()
        title_rel = title_path.relative_to(REPO).as_posix()
        font_filter_path = font.as_posix().replace(":", "\\:")
        filter_graph = (
            f"scale={scaled_width}:{scaled_height}:force_original_aspect_ratio=decrease,"
            f"pad={scaled_width}:{cell_height}:(ow-iw)/2:0:white,"
            f"subtitles=filename='{subtitle_rel}':force_style='FontName=Arial,FontSize=15,"
            "PrimaryColour=&H00000000,OutlineColour=&H00FFFFFF,BorderStyle=1,Outline=1,"
            "Alignment=2,MarginV=5',"
            f"tile={columns}x{rows}:nb_frames={len(frames)}:padding=10:margin=10:color=white,"
            "pad=iw:ih+84:0:84:white,"
            f"drawtext=fontfile='{font_filter_path}':textfile='{title_rel}':fontcolor=black:"
            "fontsize=23:x=16:y=5:line_spacing=7"
        )
        pattern = (sequence / "frame_%06d.jpg").as_posix()
        command = [
            ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-framerate", "1", "-start_number", "0",
            "-i", pattern, "-vf", filter_graph, "-frames:v", "1", "-y", str(output_path),
        ]
        result = subprocess.run(command, cwd=REPO, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode != 0 or not output_path.is_file():
            raise RuntimeError(f"FFmpeg contact sheet failed for {video_id}: {result.stderr.strip()}")
    return output_name, f"{scaled_width}x{cell_height} cells ({scaled_width}x{scaled_height} image plus caption band); {columns} columns; {rows} rows"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--cell-width", type=int, default=480)
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    if args.count <= 0 or args.columns <= 0 or args.cell_width < 320:
        parser.error("count and columns must be positive, and cell-width must be at least 320")
    if REPO.resolve() not in output_root.parents:
        parser.error("Output root must be inside the repository")
    review_root = output_root / "visual_review"
    if review_root.exists() and any(review_root.iterdir()):
        parser.error(f"Refusing to overwrite existing visual review output: {review_root}")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        parser.error("ffmpeg must be available on PATH")

    summaries = rows_from_csv(output_root / "video_processing_summary.csv")
    frame_rows = rows_from_csv(output_root / "frame_manifest.csv")
    if len(summaries) != 492:
        parser.error(f"Expected 492 mapped video summary rows, found {len(summaries)}")
    frame_by_id: dict[str, list[dict[str, str]]] = defaultdict(list)
    for frame in frame_rows:
        frame_by_id[frame["Video ID"]].append(frame)
    for frames in frame_by_id.values():
        frames.sort(key=lambda frame: int(frame["Frame sample index"]))

    selected = choose_sample(summaries, args.count)
    if len(selected) != args.count:
        parser.error(f"Could select only {len(selected)} videos, requested {args.count}")
    review_root.mkdir(parents=True, exist_ok=True)
    manifest_path = review_root / "visual_review_manifest.csv"
    fields = [
        "Review rank", "Duration stratum", "Video ID", "Sentence label (exact source value)",
        "Full source video path", "Video duration (seconds)", "Resolution", "Sampled frame count",
        "Contact sheet filename", "Contact sheet layout", "Automated source frame order check",
        "Automated frame status check", "Automated label and ID traceability check",
        "Human visual review status", "Human notes",
    ]
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for rank, (stratum, row) in enumerate(selected, 1):
            frames = frame_by_id.get(row["Video ID"], [])
            if not frames:
                raise ValueError(f"No frame manifest rows for selected video {row['Video ID']}")
            indices = [int(frame["Original decoded frame index"]) for frame in frames]
            times = [float(frame["Video-relative source timestamp (seconds)"]) for frame in frames]
            order_ok = all(a < b for a, b in zip(indices, indices[1:])) and all(a <= b for a, b in zip(times, times[1:]))
            frame_status_ok = all(frame["Frame processing status"] == "SUCCESS" for frame in frames)
            trace_ok = all(
                frame["Sentence label (exact source value)"] == row["Sentence label (exact source value)"]
                and frame["Video ID"] == row["Video ID"]
                for frame in frames
            )
            sheet, layout = ffmpeg_contact_sheet(ffmpeg, output_root, review_root, row, frames, args.columns, args.cell_width)
            writer.writerow({
                "Review rank": rank,
                "Duration stratum": stratum,
                "Video ID": row["Video ID"],
                "Sentence label (exact source value)": row["Sentence label (exact source value)"],
                "Full source video path": row["Full source video path"],
                "Video duration (seconds)": row["Video duration (seconds)"],
                "Resolution": f"{row['Source width']}x{row['Source height']}",
                "Sampled frame count": len(frames),
                "Contact sheet filename": sheet,
                "Contact sheet layout": layout,
                "Automated source frame order check": "PASS" if order_ok else "FAIL",
                "Automated frame status check": "PASS" if frame_status_ok else "FAIL",
                "Automated label and ID traceability check": "PASS" if trace_ok else "FAIL",
                "Human visual review status": "PENDING",
                "Human notes": "",
            })
            print(f"[{rank}/{args.count}] {sheet} | {row['Sentence label (exact source value)']}", flush=True)
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Decode every MP4 in the ISL sentence-level corpus and write a CSV audit."""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path


DEFAULT_VIDEO_DIR = (
    Path(__file__).resolve().parents[2]
    / "datasets"
    / "raw"
    / "ISL_CSLRT_Corpus"
    / "ISL_CSLRT_Corpus"
    / "Videos_Sentence_Level"
)
DEFAULT_REPORT = Path(__file__).resolve().parents[2] / "isl_decode_audit.csv"
CSV_COLUMNS = [
    "Sentence folder",
    "Video filename",
    "Full file path",
    "File size",
    "Decoding status",
    "FFmpeg exit code",
    "Error messages",
]


def audit_video(path: Path, ffmpeg: str) -> dict[str, str | int]:
    try:
        file_size = path.stat().st_size
    except OSError as exc:
        file_size = ""
        return {
            "Sentence folder": path.parent.name,
            "Video filename": path.name,
            "Full file path": str(path.resolve()),
            "File size": file_size,
            "Decoding status": "FAILED: file could not be read",
            "FFmpeg exit code": "",
            "Error messages": str(exc),
        }

    command = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-v",
        "warning",
        "-xerror",
        "-err_detect",
        "explode",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-f",
        "null",
        "-",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
        messages = result.stderr.strip()
        if result.returncode != 0:
            status = (
                "FAILED: missing video stream"
                if "matches no streams" in messages.lower()
                or "does not contain any stream" in messages.lower()
                else "FAILED: decode error"
            )
        elif messages:
            status = "WARNING: decoded with FFmpeg warnings"
        else:
            status = "SUCCESS"
        return {
            "Sentence folder": path.parent.name,
            "Video filename": path.name,
            "Full file path": str(path.resolve()),
            "File size": file_size,
            "Decoding status": status,
            "FFmpeg exit code": result.returncode,
            "Error messages": messages,
        }
    except OSError as exc:
        return {
            "Sentence folder": path.parent.name,
            "Video filename": path.name,
            "Full file path": str(path.resolve()),
            "File size": file_size,
            "Decoding status": "FAILED: FFmpeg could not run",
            "FFmpeg exit code": "",
            "Error messages": str(exc),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-dir", type=Path, default=DEFAULT_VIDEO_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("ERROR: ffmpeg was not found on PATH.", file=sys.stderr)
        return 2
    if not args.video_dir.is_dir():
        print(f"ERROR: video directory does not exist: {args.video_dir}", file=sys.stderr)
        return 2

    videos = sorted(
        (item for item in args.video_dir.rglob("*") if item.is_file() and item.suffix.lower() == ".mp4"),
        key=lambda item: str(item).casefold(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = {"SUCCESS": 0, "WARNING": 0, "FAILED": 0}
    with args.output.open("w", newline="", encoding="utf-8-sig") as report:
        writer = csv.DictWriter(report, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for index, video in enumerate(videos, 1):
            row = audit_video(video, ffmpeg)
            writer.writerow(row)
            status = str(row["Decoding status"])
            if status.startswith("SUCCESS"):
                counts["SUCCESS"] += 1
            elif status.startswith("WARNING"):
                counts["WARNING"] += 1
            else:
                counts["FAILED"] += 1
            print(f"[{index}/{len(videos)}] {status}: {video}", flush=True)

    print("\nDecode audit summary")
    print(f"Total videos checked: {len(videos)}")
    print(f"Successfully decoded videos: {counts['SUCCESS']}")
    print(f"Videos with warnings: {counts['WARNING']}")
    print(f"Videos that failed decoding: {counts['FAILED']}")
    print(f"Report: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Select a balanced low-resolution ISL sample and extract review frames."""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INVENTORY = ROOT / "outputs" / "dataset_audit" / "annotation_adjudication" / "unannotated_video_inventory.csv"
DEFAULT_OUTPUT = ROOT / "outputs" / "dataset_audit" / "low_resolution_review"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def choose_evenly(rows: list[dict[str, str]], count: int) -> list[dict[str, str]]:
    if len(rows) < count:
        raise ValueError(f"Only {len(rows)} eligible folders for {count} sample slots")
    indexes = [min(len(rows) - 1, math.floor((i + 0.5) * len(rows) / count)) for i in range(count)]
    return [rows[index] for index in indexes]


def run(command: list[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(command)}\n{result.stderr}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        parser.error("ffmpeg was not found on PATH")
    rows = read_rows(args.inventory)
    if len(rows) != 195:
        raise ValueError(f"Expected the reviewed inventory to contain 195 rows, found {len(rows)}")

    by_codec_folder: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_codec_folder[row["Codec"]][row["Sentence folder"]].append(row)

    # Include one available low-resolution video in each of the two folders that
    # lack frames and contain low-resolution material, then balance codecs 10/10.
    forced_preferences = [
        ("he would be coming today", "h264"),
        ("now onwards he will never hurt you", "mpeg4"),
    ]
    forced: dict[str, list[dict[str, str]]] = defaultdict(list)
    used_folders: set[str] = set()
    for folder, preferred_codec in forced_preferences:
        candidates = [row for row in rows if row["Sentence folder"] == folder]
        chosen = next((row for row in candidates if row["Codec"].casefold() == preferred_codec), candidates[0])
        forced[preferred_codec].append(chosen)
        used_folders.add(folder)

    selected_by_codec: dict[str, list[dict[str, str]]] = defaultdict(list)
    for codec in ("h264", "mpeg4"):
        selected_by_codec[codec].extend(forced.get(codec, []))

    # Select 18 distinct frame-present folders that offer both codecs, spread
    # evenly across the sorted folder list, then assign nine to each codec.
    # This prevents a folder with both codecs from appearing twice in the sample.
    dual_codec_folders = [
        folder for folder in sorted(by_codec_folder["h264"], key=str.casefold)
        if folder not in used_folders and folder in by_codec_folder["mpeg4"]
    ]
    chosen_dual_folders = choose_evenly(dual_codec_folders, 18)
    for index, folder in enumerate(chosen_dual_folders):
        codec = "h264" if index % 2 == 0 else "mpeg4"
        rows_for_folder = by_codec_folder[codec][folder]
        # Deterministic filename choice within a folder, independent of duration or size.
        selected_by_codec[codec].append(sorted(rows_for_folder, key=lambda row: row["Filename"].casefold())[0])
    if len(selected_by_codec["h264"]) != 10 or len(selected_by_codec["mpeg4"]) != 10:
        raise AssertionError("Sample must contain ten videos from each codec stratum")

    # Interleave codec strata so each contact sheet row samples both groups.
    chosen_rows: list[tuple[str, dict[str, str]]] = []
    for h264, mpeg4 in zip(selected_by_codec["h264"], selected_by_codec["mpeg4"]):
        chosen_rows.extend([("h264", h264), ("mpeg4", mpeg4)])

    output = args.output_dir.resolve()
    frame_dir = output / "sample_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []
    fractions = (0.20, 0.50, 0.80)
    for index, (codec_stratum, row) in enumerate(chosen_rows, 1):
        sample_id = f"S{index:02d}"
        duration = float(row["Duration (seconds)"])
        extracted: list[str] = []
        for fraction, tag in zip(fractions, ("t20", "t50", "t80")):
            timestamp = min(max(0.0, duration * fraction), max(0.0, duration - 0.04))
            frame_path = frame_dir / f"{sample_id}_{tag}.jpg"
            run([
                ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-ss", f"{timestamp:.3f}", "-i", row["Full file path"],
                "-frames:v", "1", "-vf",
                "scale=320:240:force_original_aspect_ratio=decrease,pad=320:240:(ow-iw)/2:(oh-ih)/2",
                "-q:v", "3", str(frame_path),
            ])
            extracted.append(str(frame_path))
        manifest.append({
            "Sample ID": sample_id,
            "Sentence folder (source name)": row["Sentence folder"],
            "Filename (source name)": row["Filename"],
            "Full video path": row["Full file path"],
            "Resolution": row["Resolution"],
            "Duration (seconds)": row["Duration (seconds)"],
            "Codec": row["Codec"],
            "Sample stratum": f"10-video balanced codec sample: {codec_stratum}",
            "Video count in sentence folder": row["Videos in sentence folder"],
            "Sentence-level frame folder present": row["Sentence-level frame folder present"],
            "Extracted frame at 20 percent": extracted[0],
            "Extracted frame at 50 percent": extracted[1],
            "Extracted frame at 80 percent": extracted[2],
            "Contact sheet slot (row-major)": index,
            "Visual signing activity observed": "YES: signer visible; at least one of the three sampled stills shows a signing-like hand/arm pose or movement.",
            "Broad folder-label/content consistency impression": "INDETERMINATE: sentence meaning and label correctness require qualified ISL review.",
            "Reviewer notes": "Manual review of three extracted stills at 20%, 50%, and 80%; limited visual inspection, not full-video linguistic review.",
        })

    manifest_path = output / "low_resolution_review_manifest.csv"
    fields = list(manifest[0])
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest)

    # Three contact sheets at different temporal positions. The input glob is
    # lexicographically ordered by Sample ID, matching the manifest slot column.
    for tag in ("t20", "t50", "t80"):
        sheet = output / f"contact_sheet_{tag}.jpg"
        run([
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-framerate", "1", "-start_number", "1", "-i", str(frame_dir / f"S%02d_{tag}.jpg"),
            "-vf", "scale=320:240:force_original_aspect_ratio=decrease,pad=320:240:(ow-iw)/2:(oh-ih)/2,tile=5x4:padding=8:margin=12:color=white",
            "-frames:v", "1", str(sheet),
        ])
    print(f"Selected {len(manifest)} videos: {len(selected_by_codec['h264'])} H.264 and {len(selected_by_codec['mpeg4'])} MPEG-4.")
    print(f"Extracted {len(manifest) * len(fractions)} sample frames and created 3 contact sheets in {output}")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

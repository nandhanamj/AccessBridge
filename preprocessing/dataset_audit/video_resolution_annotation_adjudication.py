"""Cross-check ISL video resolutions against annotation-workbook membership."""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = ROOT / "datasets" / "raw" / "ISL_CSLRT_Corpus" / "ISL_CSLRT_Corpus"
DEFAULT_OUTPUT = ROOT / "outputs" / "dataset_audit" / "annotation_adjudication"
ANNOTATION_REPORT_DIR = ROOT / "outputs" / "dataset_audit" / "annotation_audit"
FRAME_MISSING_LABELS = {
    "he would be coming today",
    "i dont agree",
    "no need to worry dont worry",
    "now onwards he will never hurt you",
}


def load_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames or [], [dict(row) for row in reader]


def write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def path_key(path: str | Path) -> str:
    return str(path).replace("/", "\\").casefold().strip("\\")


def label_key(label: str) -> str:
    return " ".join(label.casefold().split())


def filename_pattern(folder: str, filename: str) -> str:
    stem = Path(filename).stem.casefold().strip()
    folder_key = folder.casefold().strip()
    if stem == folder_key or stem.startswith(folder_key + " ("):
        return "full sentence label in filename"
    if re.fullmatch(r"mvi[_ -]?\d+", stem):
        return "camera-style MVI identifier"
    if stem.startswith(folder_key):
        return "sentence-label prefix"
    return "shortened or other descriptive filename"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repo-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    repo = args.repo_dir.resolve()
    dataset = args.dataset_dir.resolve()
    output = args.output_dir.resolve()
    annotation_reports = repo / "outputs" / "dataset_audit" / "annotation_audit"
    input_paths = {
        "metadata": repo / "isl_video_audit.csv",
        "decode": repo / "isl_decode_audit.csv",
        "annotation_matching": annotation_reports / "video_annotation_matching.csv",
        "label_comparison": annotation_reports / "sentence_label_comparison.csv",
        "missing_files": annotation_reports / "missing_files.csv",
    }
    missing = [str(path) for path in input_paths.values() if not path.is_file()]
    if missing:
        parser.error("Required existing audit report(s) not found: " + "; ".join(missing))

    metadata_headers, metadata_rows = load_csv(input_paths["metadata"])
    decode_headers, decode_rows = load_csv(input_paths["decode"])
    annotation_headers, annotation_rows = load_csv(input_paths["annotation_matching"])
    _, label_rows = load_csv(input_paths["label_comparison"])
    _, missing_rows = load_csv(input_paths["missing_files"])

    video_root = dataset / "Videos_Sentence_Level"
    frame_root = dataset / "Frames_Sentence_Level"
    actual_videos = sorted(
        (p for p in video_root.rglob("*") if p.is_file() and p.suffix.casefold() == ".mp4"),
        key=lambda p: str(p).casefold(),
    )
    metadata_by_path: dict[str, dict[str, str]] = {}
    for row in metadata_rows:
        full = video_root / row["Sentence"] / row["File"]
        metadata_by_path[path_key(full)] = row
    decode_by_path = {path_key(row["Full file path"]): row for row in decode_rows}
    annotation_by_path: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in annotation_rows:
        if row.get("Record type") != "ANNOTATION_ENTRY":
            continue
        rel = row.get("Actual video path (relative to video directory)", "")
        if rel and not row.get("Path match status", "").startswith("ANNOTATION PATH NOT FOUND"):
            annotation_by_path[path_key(video_root / Path(rel))].append(row)

    frame_folders = {
        label_key(path.name): path
        for path in frame_root.iterdir()
        if path.is_dir()
    }
    frame_image_counts = {
        label_key(folder.name): sum(
            1 for image in folder.rglob("*")
            if image.is_file() and image.suffix.casefold() in {".jpg", ".jpeg"}
        )
        for folder in frame_root.iterdir()
        if folder.is_dir()
    }
    missing_frame_folder_labels = {
        label_key(row["Original label"])
        for row in missing_rows
        if row.get("Issue type") == "VIDEO_SENTENCE_FOLDER_WITHOUT_FRAME_FOLDER"
    }
    # Preserve the exact four folder labels explicitly recorded in the prior audit.
    missing_frame_folder_labels |= FRAME_MISSING_LABELS

    video_records: list[dict[str, object]] = []
    for actual in actual_videos:
        full_key = path_key(actual)
        metadata = metadata_by_path.get(full_key)
        decode = decode_by_path.get(full_key)
        if metadata is None:
            raise ValueError(f"Video lacks a metadata row: {actual}")
        if decode is None:
            raise ValueError(f"Video lacks a decode-audit row: {actual}")
        folder = actual.parent.name
        annotation_entries = annotation_by_path.get(full_key, [])
        video_records.append({
            "full_path": actual,
            "folder": folder,
            "filename": actual.name,
            "metadata": metadata,
            "decode": decode,
            "annotated": bool(annotation_entries),
            "annotation_labels": list(dict.fromkeys(row.get("Original sentence label", "") for row in annotation_entries)),
            "frames_present": label_key(folder) in frame_folders,
            "frame_count": frame_image_counts.get(label_key(folder), 0),
            "pattern": filename_pattern(folder, actual.name),
        })

    expected_status = {
        "1920x1080": {True: "Expected: annotated full-HD video", False: "Expected count: 0; unannotated full-HD video is an exception"},
        "320x240": {True: "Expected count: 0; annotated low-resolution video is an exception", False: "Expected: unannotated low-resolution video"},
    }
    matrix = Counter((r["metadata"]["Resolution"], r["annotated"]) for r in video_records)
    cross_rows: list[dict[str, object]] = []
    for resolution in ["1920x1080", "320x240"]:
        for annotated in [True, False]:
            count = matrix[(resolution, annotated)]
            exceptional_cell = (resolution == "1920x1080" and not annotated) or (resolution == "320x240" and annotated)
            if exceptional_cell:
                cell_result = "NO EXCEPTIONS" if count == 0 else "EXCEPTIONS PRESENT"
            else:
                cell_result = "EXPECTED COUNT PRESENT" if count > 0 else "EXPECTED COUNT MISSING"
            cross_rows.append({
                "Record type": "CROSS_TAB",
                "Resolution": resolution,
                "Annotation workbook membership": "YES" if annotated else "NO",
                "Video count": count,
                "Expected relationship": expected_status[resolution][annotated],
                "Result": cell_result,
                "Full path": "",
                "Sentence folder": "",
                "Filename": "",
            })
    for record in video_records:
        resolution = record["metadata"]["Resolution"]
        if (resolution == "1920x1080" and not record["annotated"]) or (resolution == "320x240" and record["annotated"]):
            cross_rows.append({
                "Record type": "EXCEPTION_VIDEO",
                "Resolution": resolution,
                "Annotation workbook membership": "YES" if record["annotated"] else "NO",
                "Video count": 1,
                "Expected relationship": "Resolution and annotation membership do not match the observed 492/195 split",
                "Result": "EXCEPTION",
                "Full path": str(record["full_path"]),
                "Sentence folder": record["folder"],
                "Filename": record["filename"],
            })
    cross_fields = ["Record type", "Resolution", "Annotation workbook membership", "Video count", "Expected relationship", "Result", "Full path", "Sentence folder", "Filename"]

    folder_records: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in video_records:
        folder_records[record["folder"]].append(record)
    inventory_rows: list[dict[str, object]] = []
    for record in video_records:
        if record["annotated"]:
            continue
        metadata = record["metadata"]
        decode = record["decode"]
        inventory_rows.append({
            "Sentence folder": record["folder"],
            "Filename": record["filename"],
            "Full file path": str(record["full_path"]),
            "Metadata sentence label": metadata["Sentence"],
            "Resolution": metadata["Resolution"],
            "Duration (seconds)": metadata["Duration"],
            "Codec": metadata["Codec"],
            "File size (KB, metadata report)": metadata["SizeKB"],
            "File size (bytes, decode report)": decode["File size"],
            "Decoding status": decode["Decoding status"],
            "Videos in sentence folder": len(folder_records[record["folder"]]),
            "Sentence-level frame folder present": "YES" if record["frames_present"] else "NO",
            "Sentence-level JPG/JPEG frames in folder": record["frame_count"],
            "Filename pattern observation": record["pattern"],
        })

    folder_rows: list[dict[str, object]] = []
    for folder in sorted(folder_records, key=str.casefold):
        records = folder_records[folder]
        annotated = [r for r in records if r["annotated"]]
        unannotated = [r for r in records if not r["annotated"]]
        exact_frame_folder = frame_folders.get(label_key(folder))
        frame_present = exact_frame_folder is not None
        labels = list(dict.fromkeys(label for r in annotated for label in r["annotation_labels"] if label))
        details = [
            f"{r['filename']} [{r['metadata']['Resolution']}; {'ANNOTATED' if r['annotated'] else 'NOT LISTED'}]"
            for r in records
        ]
        folder_rows.append({
            "Sentence folder (original)": folder,
            "Videos in folder": len(records),
            "Annotated videos": len(annotated),
            "Unannotated videos": len(unannotated),
            "1920x1080 videos": sum(r["metadata"]["Resolution"] == "1920x1080" for r in records),
            "320x240 videos": sum(r["metadata"]["Resolution"] == "320x240" for r in records),
            "Sentence-level frame folder present": "YES" if frame_present else "NO",
            "Matching frame folder label (original)": exact_frame_folder.name if exact_frame_folder else "",
            "Sentence-level JPG/JPEG frames": frame_image_counts.get(label_key(folder), 0),
            "Annotation sentence labels (original)": " | ".join(labels),
            "Available videos (filename, resolution, annotation status)": " | ".join(details),
            "Filename pattern counts": " | ".join(f"{name}={count}" for name, count in sorted(Counter(r["pattern"] for r in records).items())),
        })

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "resolution_annotation_crosscheck.csv", cross_fields, cross_rows)
    write_csv(
        output / "unannotated_video_inventory.csv",
        ["Sentence folder", "Filename", "Full file path", "Metadata sentence label", "Resolution", "Duration (seconds)", "Codec", "File size (KB, metadata report)", "File size (bytes, decode report)", "Decoding status", "Videos in sentence folder", "Sentence-level frame folder present", "Sentence-level JPG/JPEG frames in folder", "Filename pattern observation"],
        inventory_rows,
    )
    write_csv(
        output / "sentence_folder_coverage.csv",
        ["Sentence folder (original)", "Videos in folder", "Annotated videos", "Unannotated videos", "1920x1080 videos", "320x240 videos", "Sentence-level frame folder present", "Matching frame folder label (original)", "Sentence-level JPG/JPEG frames", "Annotation sentence labels (original)", "Available videos (filename, resolution, annotation status)", "Filename pattern counts"],
        folder_rows,
    )

    annotations_total = sum(record["annotated"] for record in video_records)
    unannotated_total = len(video_records) - annotations_total
    full_hd_annotated = matrix[("1920x1080", True)]
    full_hd_unannotated = matrix[("1920x1080", False)]
    low_annotated = matrix[("320x240", True)]
    low_unannotated = matrix[("320x240", False)]
    pattern_by_group: dict[tuple[str, bool], Counter[str]] = defaultdict(Counter)
    for record in video_records:
        pattern_by_group[(record["metadata"]["Resolution"], record["annotated"])][record["pattern"]] += 1
    folder_combo = Counter(
        (sum(r["metadata"]["Resolution"] == "320x240" for r in rows), sum(r["metadata"]["Resolution"] == "1920x1080" for r in rows))
        for rows in folder_records.values()
    )
    no_frame_folders = [row for row in folder_rows if row["Sentence-level frame folder present"] == "NO"]
    summary = [
        "AccessBridge ISL-CSLRT resolution and annotation adjudication",
        f"Dataset: {dataset}",
        f"Reports: {output}",
        "",
        "Source reports reused:",
        *[f"- {name}: {path}" for name, path in input_paths.items()],
        f"- Annotation matching entries loaded: {len(annotation_rows)} rows ({sum(r.get('Record type') == 'ANNOTATION_ENTRY' for r in annotation_rows)} annotation entries and actual-video absence rows).",
        f"- Sentence-label comparison rows loaded: {len(label_rows)}; missing-file discrepancy rows loaded: {len(missing_rows)}.",
        "",
        "Verified cross-tabulation (actual videos joined by normalized full path):",
        f"- Total videos: {len(video_records)}",
        f"- Annotation workbook members: {annotations_total}",
        f"- Not listed in workbook: {unannotated_total}",
        f"- 1920x1080 and annotated: {full_hd_annotated}",
        f"- 1920x1080 and unannotated: {full_hd_unannotated}",
        f"- 320x240 and annotated: {low_annotated}",
        f"- 320x240 and unannotated: {low_unannotated}",
        f"- All 492 annotated videos are 1920x1080: {'YES' if full_hd_annotated == 492 and low_annotated == 0 else 'NO'}.",
        f"- All 195 unannotated videos are 320x240: {'YES' if low_unannotated == 195 and full_hd_unannotated == 0 else 'NO'}.",
        "- Exceptions: " + ("none" if full_hd_unannotated + low_annotated == 0 else f"{full_hd_unannotated + low_annotated}; see exception rows in resolution_annotation_crosscheck.csv"),
        "",
        "Observed filename and format patterns (evidence, not provenance):",
        f"- 320x240 codecs: {dict(Counter(r['metadata']['Codec'] for r in video_records if r['metadata']['Resolution'] == '320x240'))}; 1920x1080 codecs: {dict(Counter(r['metadata']['Codec'] for r in video_records if r['metadata']['Resolution'] == '1920x1080'))}.",
        f"- Unannotated filename patterns: {dict(pattern_by_group[('320x240', False)])}.",
        f"- Annotated filename patterns: {dict(pattern_by_group[('1920x1080', True)])}.",
        f"- Per-folder low-resolution/full-HD count combinations: {dict(folder_combo)}.",
        "- This supports a systematic difference in naming and encoding/resolution between groups. Filename, codec, duration, and size do not establish whether the files are alternate takes, original recordings, or a separate recording session.",
        "- Do not infer signer identity from parenthesized filename variants or numbered frame subfolders; the prior audit found no metadata establishing signer IDs.",
        "",
        "Folders with no corresponding sentence-frame folder:",
    ]
    for row in no_frame_folders:
        summary.append(
            f"- {row['Sentence folder (original)']}: {row['Videos in folder']} videos; {row['Annotated videos']} listed in workbook; "
            f"{row['Unannotated videos']} unlisted; {row['Available videos (filename, resolution, annotation status)']}"
        )
    summary.extend([
        "",
        "Known gloss mismatch preserved without correction: gloss CSV 'which college school are you from'; video/frame sources 'which collegeschool are you from'.",
        "",
        "Recommendation: keep the 195 unannotated 320x240 videos in a separate review queue until their intended role and labeling scope are confirmed. Do not merge or discard them based on resolution alone. Review representative videos and dataset documentation, reconcile sentence-level labels and annotation coverage, then build a reviewed manifest with explicit include/exclude decisions.",
        "No original video, frame, or annotation files were modified.",
    ])
    (output / "adjudication_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8-sig")
    print(f"Videos joined: {len(video_records)}; annotated: {annotations_total}; unannotated: {unannotated_total}")
    print(f"Cross-tab: 1080p annotated={full_hd_annotated}, unannotated={full_hd_unannotated}; 320x240 annotated={low_annotated}, unannotated={low_unannotated}")
    print(f"Unannotated inventory rows: {len(inventory_rows)}; sentence folders: {len(folder_rows)}; no-frame folders: {len(no_frame_folders)}")
    print(f"Output: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

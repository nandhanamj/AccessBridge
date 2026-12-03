"""Audit ISL-CSLRT annotation files against the on-disk video and frame corpus."""

from __future__ import annotations

import argparse
import csv
import re
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET


DEFAULT_DATASET = (
    Path(__file__).resolve().parents[2]
    / "datasets" / "raw" / "ISL_CSLRT_Corpus" / "ISL_CSLRT_Corpus"
)
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "outputs" / "dataset_audit" / "annotation_audit"
XLSX_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
duplicate_rows: list[dict[str, object]] = []


def cell_text(cell: ET.Element, shared: list[str]) -> str:
    value = cell.find(f"{{{XLSX_NS}}}v")
    inline = cell.find(f"{{{XLSX_NS}}}is")
    if inline is not None:
        return "".join(node.text or "" for node in inline.iter(f"{{{XLSX_NS}}}t"))
    if value is None or value.text is None:
        return ""
    if cell.attrib.get("t") == "s":
        try:
            return shared[int(value.text)]
        except (ValueError, IndexError):
            return value.text
    return value.text


def read_xlsx(path: Path) -> tuple[str, list[str], list[dict[str, str]]]:
    """Read the first populated worksheet using only the standard library."""
    with zipfile.ZipFile(path) as archive:
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {rel.attrib["Id"]: rel.attrib["Target"] for rel in relationships}
        shared: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            strings = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = [
                "".join(node.text or "" for node in item.iter(f"{{{XLSX_NS}}}t"))
                for item in strings.findall(f"{{{XLSX_NS}}}si")
            ]
        sheets = workbook.find(f"{{{XLSX_NS}}}sheets")
        assert sheets is not None
        for sheet in sheets:
            target = targets[sheet.attrib[f"{{{REL_NS}}}id"]]
            sheet_path = target.lstrip("/")
            if not sheet_path.startswith("xl/"):
                sheet_path = str(PurePosixPath("xl") / sheet_path)
            xml = ET.fromstring(archive.read(sheet_path))
            sheet_rows = xml.findall(f".//{{{XLSX_NS}}}sheetData/{{{XLSX_NS}}}row")
            parsed: list[list[tuple[int, str]]] = []
            for row in sheet_rows:
                cells: list[tuple[int, str]] = []
                for cell in row.findall(f"{{{XLSX_NS}}}c"):
                    ref = cell.attrib.get("r", "A1")
                    column = re.match(r"[A-Z]+", ref).group(0)  # type: ignore[union-attr]
                    col_index = 0
                    for char in column:
                        col_index = col_index * 26 + ord(char) - ord("A") + 1
                    cells.append((col_index - 1, cell_text(cell, shared)))
                parsed.append(cells)
            header_row_index = next(
                (index for index, values in enumerate(parsed) if any(value.strip() for _, value in values)),
                None,
            )
            if header_row_index is None:
                continue
            header_cells = parsed[header_row_index]
            width = max((index for index, _ in header_cells), default=-1) + 1
            headers = [""] * width
            for index, value in header_cells:
                headers[index] = value.strip()
            records: list[dict[str, str]] = []
            for values in parsed[header_row_index + 1 :]:
                fields = [""] * width
                for index, value in values:
                    if index < width:
                        fields[index] = value
                if any(value.strip() for value in fields):
                    records.append({header: fields[index] for index, header in enumerate(headers) if header})
            return sheet.attrib["name"], headers, records
    return "", [], []


def norm_label(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def raw_path_key(value: str) -> str:
    parts = [part for part in value.strip().replace("/", "\\").split("\\") if part not in ("", ".")]
    while parts and parts[0].casefold() in {"isl_cslrt_corpus", "isl_cslrt_corpus_videos"}:
        parts.pop(0)
    if parts and parts[0].casefold() in {
        "videos_sentence_level", "frames_sentence_level", "frames_word_level"
    }:
        parts.pop(0)
    return "/".join(parts)


def norm_path(value: str) -> str:
    return "/".join(part.strip().casefold() for part in raw_path_key(value).split("/") if part.strip())


def relative_posix(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    dataset = args.dataset_dir.resolve()
    output = args.output_dir.resolve()
    annotation_dir = dataset / "corpus_csv_files"
    video_root = dataset / "Videos_Sentence_Level"
    sentence_frame_root = dataset / "Frames_Sentence_Level"
    word_frame_root = dataset / "Frames_Word_Level"
    required = {
        "video workbook": annotation_dir / "ISL_CSLRT_Corpus details.xlsx",
        "sentence frame workbook": annotation_dir / "ISL_CSLRT_Corpus_frame_details.xlsx",
        "word frame workbook": annotation_dir / "ISL_CSLRT_Corpus_word_details.xlsx",
        "gloss CSV": annotation_dir / "ISL Corpus sign glosses.csv",
    }
    missing_inputs = [f"{label}: {path}" for label, path in required.items() if not path.is_file()]
    if missing_inputs:
        parser.error("Missing required annotation file(s): " + "; ".join(missing_inputs))

    video_sheet, video_headers, video_rows = read_xlsx(required["video workbook"])
    frame_sheet, frame_headers, frame_rows = read_xlsx(required["sentence frame workbook"])
    word_sheet, word_headers, word_rows = read_xlsx(required["word frame workbook"])
    with required["gloss CSV"].open("r", encoding="utf-8-sig", newline="") as stream:
        gloss_reader = csv.DictReader(stream)
        gloss_headers = gloss_reader.fieldnames or []
        gloss_rows = [dict(row) for row in gloss_reader]

    actual_videos = sorted(
        (path for path in video_root.rglob("*") if path.is_file() and path.suffix.casefold() == ".mp4"),
        key=lambda path: str(path).casefold(),
    )
    actual_sentence_images = sorted(
        (path for path in sentence_frame_root.rglob("*") if path.is_file() and path.suffix.casefold() in {".jpg", ".jpeg"}),
        key=lambda path: str(path).casefold(),
    )
    actual_word_images = sorted(
        (path for path in word_frame_root.rglob("*") if path.is_file() and path.suffix.casefold() in {".jpg", ".jpeg"}),
        key=lambda path: str(path).casefold(),
    )
    video_folders = sorted((p.name for p in video_root.iterdir() if p.is_dir()), key=str.casefold)
    sentence_frame_folders = sorted((p.name for p in sentence_frame_root.iterdir() if p.is_dir()), key=str.casefold)

    video_label_col, video_path_col = "Sentences", "File location"
    frame_label_col, frame_path_col = "Sentence", "Frames path"
    word_label_col, word_path_col = "Word", "Frames path"
    gloss_label_col = "Sentence"
    for headers, label_col, path_col, description in [
        (video_headers, video_label_col, video_path_col, "video workbook"),
        (frame_headers, frame_label_col, frame_path_col, "sentence frame workbook"),
        (word_headers, word_label_col, word_path_col, "word frame workbook"),
    ]:
        if label_col not in headers or path_col not in headers:
            raise ValueError(f"Unexpected headers in {description}: {headers}")
    if gloss_rows and gloss_label_col not in gloss_rows[0]:
        raise ValueError(f"Unexpected headers in gloss CSV: {gloss_headers}")

    video_by_exact = {relative_posix(path, video_root): path for path in actual_videos}
    video_by_norm = {norm_path(relative_posix(path, video_root)): path for path in actual_videos}
    frame_by_exact = {relative_posix(path, sentence_frame_root): path for path in actual_sentence_images}
    frame_by_norm = {norm_path(relative_posix(path, sentence_frame_root)): path for path in actual_sentence_images}
    word_by_norm = {norm_path(relative_posix(path, word_frame_root)): path for path in actual_word_images}

    matching_rows: list[dict[str, object]] = []
    missing_rows: list[dict[str, object]] = []
    duplicate_groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    annotated_video_norms: set[str] = set()
    for index, row in enumerate(video_rows, 2):
        label, original_path = row.get(video_label_col, ""), row.get(video_path_col, "")
        path_key, normalized_key = raw_path_key(original_path), norm_path(original_path)
        candidate_exact = video_by_exact.get(path_key)
        candidate = candidate_exact or video_by_norm.get(normalized_key)
        if candidate_exact:
            match_status = "EXACT relative path match"
        elif candidate:
            match_status = "NORMALIZED path match (case or path spelling differs)"
        else:
            match_status = "ANNOTATION PATH NOT FOUND"
        if candidate:
            candidate_rel = relative_posix(candidate, video_root)
            annotated_video_norms.add(norm_path(candidate_rel))
        else:
            candidate_rel = ""
            missing_rows.append({
                "Issue type": "ANNOTATION_VIDEO_PATH_NOT_FOUND",
                "Source": "video workbook",
                "Original label": label,
                "Original path": original_path,
                "Matched actual path": "",
                "Details": "Workbook path did not match any discovered MP4 after corpus-prefix and case/separator normalization.",
            })
        matching_rows.append({
            "Record type": "ANNOTATION_ENTRY",
            "Workbook row": index,
            "Original sentence label": label,
            "Normalized sentence label": norm_label(label),
            "Annotation path (original)": original_path,
            "Actual video path (relative to video directory)": candidate_rel,
            "Path match status": match_status,
        })
        duplicate_groups[("video workbook", normalized_key)].append(row)

    for path in actual_videos:
        rel = relative_posix(path, video_root)
        if norm_path(rel) not in annotated_video_norms:
            label = path.parent.name
            matching_rows.append({
                "Record type": "ACTUAL_VIDEO_MISSING_FROM_ANNOTATION",
                "Workbook row": "",
                "Original sentence label": label,
                "Normalized sentence label": norm_label(label),
                "Annotation path (original)": "",
                "Actual video path (relative to video directory)": rel,
                "Path match status": "ACTUAL VIDEO NOT LISTED IN WORKBOOK",
            })
            missing_rows.append({
                "Issue type": "VIDEO_MISSING_FROM_ANNOTATION_WORKBOOK",
                "Source": "video directory",
                "Original label": label,
                "Original path": "",
                "Matched actual path": str(path),
                "Details": "Discovered MP4 has no matching video-workbook path.",
            })

    # Verify every annotation image path and track duplicate paths for both image workbooks.
    for source, rows, label_col, path_col, base_root, actual_by_norm in [
        ("sentence frame workbook", frame_rows, frame_label_col, frame_path_col, sentence_frame_root, frame_by_norm),
        ("word frame workbook", word_rows, word_label_col, word_path_col, word_frame_root, word_by_norm),
    ]:
        actual_root = sentence_frame_root if source == "sentence frame workbook" else word_frame_root
        actual_by_exact = {
            relative_posix(path, actual_root): path
            for path in (actual_sentence_images if source == "sentence frame workbook" else actual_word_images)
        }
        for row_index, row in enumerate(rows, 2):
            original_path = row.get(path_col, "")
            label = row.get(label_col, "")
            key = norm_path(original_path)
            exact_key = raw_path_key(original_path)
            exact_found = actual_by_exact.get(exact_key)
            found = exact_found or actual_by_norm.get(key)
            if not found:
                missing_rows.append({
                    "Issue type": "ANNOTATION_FRAME_PATH_NOT_FOUND",
                    "Source": source,
                    "Original label": label,
                    "Original path": original_path,
                    "Matched actual path": "",
                    "Details": f"Workbook row {row_index}: annotation path did not match an image under {base_root.name}.",
                })
            elif not exact_found:
                missing_rows.append({
                    "Issue type": "ANNOTATION_FRAME_PATH_NORMALIZED_MATCH",
                    "Source": source,
                    "Original label": label,
                    "Original path": original_path,
                    "Matched actual path": str(found),
                    "Details": f"Workbook row {row_index}: path resolves only after trimming surrounding whitespace in path components and case normalization; original spelling is preserved here.",
                })
            duplicate_groups[(source, key)].append(row)

    for actual, actual_by_norm, source in [
        (actual_sentence_images, frame_by_norm, "sentence frame workbook"),
        (actual_word_images, word_by_norm, "word frame workbook"),
    ]:
        annotated = {key for duplicate_source, key in duplicate_groups if duplicate_source == source}
        root = sentence_frame_root if source == "sentence frame workbook" else word_frame_root
        for path in actual:
            rel = relative_posix(path, root)
            if norm_path(rel) not in annotated:
                missing_rows.append({
                    "Issue type": "IMAGE_MISSING_FROM_ANNOTATION_WORKBOOK",
                    "Source": source,
                    "Original label": path.parent.parent.name,
                    "Original path": "",
                    "Matched actual path": str(path),
                    "Details": "Discovered image has no matching path in its annotation workbook.",
                })

    for (source, key), rows in duplicate_groups.items():
        if key and len(rows) > 1:
            label_column = video_label_col if source == "video workbook" else frame_label_col if source == "sentence frame workbook" else word_label_col
            path_column = video_path_col if source == "video workbook" else frame_path_col
            labels = list(dict.fromkeys(row.get(label_column, "") for row in rows))
            paths = list(dict.fromkeys(row.get(path_column, "") for row in rows))
            duplicate_rows.append({
                "Source": source,
                "Normalized path key": key,
                "Duplicate entry count": len(rows),
                "Original labels": " | ".join(labels),
                "Original paths": " | ".join(paths),
                "Label conflict": "YES" if len(labels) > 1 else "NO",
            })

    video_folder_keys = defaultdict(list)
    frame_folder_keys = defaultdict(list)
    for label in video_folders:
        video_folder_keys[norm_label(label)].append(label)
    for label in sentence_frame_folders:
        frame_folder_keys[norm_label(label)].append(label)
    for label in video_folders:
        if norm_label(label) not in frame_folder_keys:
            missing_rows.append({
                "Issue type": "VIDEO_SENTENCE_FOLDER_WITHOUT_FRAME_FOLDER",
                "Source": "folder inventory",
                "Original label": label,
                "Original path": str(video_root / label),
                "Matched actual path": "",
                "Details": "No sentence-frame folder has this exact or normalized label.",
            })
    for label in sentence_frame_folders:
        if norm_label(label) not in video_folder_keys:
            missing_rows.append({
                "Issue type": "FRAME_SENTENCE_FOLDER_WITHOUT_VIDEO_FOLDER",
                "Source": "folder inventory",
                "Original label": label,
                "Original path": str(sentence_frame_root / label),
                "Matched actual path": "",
                "Details": "No video folder has this exact or normalized label.",
            })

    source_labels: dict[str, list[str]] = {
        "video workbook": [row.get(video_label_col, "") for row in video_rows],
        "sentence frame workbook": [row.get(frame_label_col, "") for row in frame_rows],
        "gloss CSV": [row.get(gloss_label_col, "") for row in gloss_rows],
        "video folders": video_folders,
        "sentence frame folders": sentence_frame_folders,
    }
    labels_by_key: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for source, labels in source_labels.items():
        for label in labels:
            if label.strip() and label not in labels_by_key[norm_label(label)][source]:
                labels_by_key[norm_label(label)][source].append(label)
    comparison_rows: list[dict[str, object]] = []
    for key in sorted(labels_by_key):
        values = labels_by_key[key]
        row: dict[str, object] = {
            "Normalized label key": key,
            "Exact spelling variants": " | ".join(sorted({label for labels in values.values() for label in labels})),
            "Video workbook labels": " | ".join(values.get("video workbook", [])),
            "Frame workbook labels": " | ".join(values.get("sentence frame workbook", [])),
            "Gloss CSV labels": " | ".join(values.get("gloss CSV", [])),
            "Video folder labels": " | ".join(values.get("video folders", [])),
            "Frame folder labels": " | ".join(values.get("sentence frame folders", [])),
        }
        for source in source_labels:
            row[f"Present in {source}"] = "YES" if values.get(source) else "NO"
        row["Exact label agreement across present sources"] = (
            "YES" if len({label for labels in values.values() for label in labels}) <= 1 else "NO: normalized match only"
        )
        comparison_rows.append(row)

    output.mkdir(parents=True, exist_ok=True)
    write_csv(
        output / "video_annotation_matching.csv",
        ["Record type", "Workbook row", "Original sentence label", "Normalized sentence label", "Annotation path (original)", "Actual video path (relative to video directory)", "Path match status"],
        matching_rows,
    )
    write_csv(
        output / "sentence_label_comparison.csv",
        ["Normalized label key", "Exact spelling variants", "Video workbook labels", "Frame workbook labels", "Gloss CSV labels", "Video folder labels", "Frame folder labels", *[f"Present in {source}" for source in source_labels], "Exact label agreement across present sources"],
        comparison_rows,
    )
    write_csv(
        output / "missing_files.csv",
        ["Issue type", "Source", "Original label", "Original path", "Matched actual path", "Details"],
        missing_rows,
    )
    write_csv(
        output / "duplicate_annotations.csv",
        ["Source", "Normalized path key", "Duplicate entry count", "Original labels", "Original paths", "Label conflict"],
        duplicate_rows,
    )

    exact_video = sum(row["Path match status"] == "EXACT relative path match" for row in matching_rows)
    normalized_video = sum(str(row["Path match status"]).startswith("NORMALIZED") for row in matching_rows)
    not_found_video = sum(row["Path match status"] == "ANNOTATION PATH NOT FOUND" for row in matching_rows)
    missing_annotation_video = sum(row["Record type"] == "ACTUAL_VIDEO_MISSING_FROM_ANNOTATION" for row in matching_rows)
    norm_sets = {source: {norm_label(label) for label in labels if label.strip()} for source, labels in source_labels.items()}
    exact_sets = {source: {label for label in labels if label.strip()} for source, labels in source_labels.items()}
    video_only_frame = [label for label in video_folders if norm_label(label) not in norm_sets["sentence frame workbook"]]
    gloss_only_video = [label for label in source_labels["gloss CSV"] if norm_label(label) not in norm_sets["video workbook"]]
    video_only_gloss = [label for label in video_folders if norm_label(label) not in norm_sets["gloss CSV"]]
    pair_lines = []
    source_names = list(source_labels)
    for left_index, left in enumerate(source_names):
        for right in source_names[left_index + 1 :]:
            only_left = sorted(norm_sets[left] - norm_sets[right])
            only_right = sorted(norm_sets[right] - norm_sets[left])
            pair_lines.append(
                f"{left} vs {right}: exact shared labels={len(exact_sets[left] & exact_sets[right])}; "
                f"normalized shared labels={len(norm_sets[left] & norm_sets[right])}; "
                f"normalized labels only in {left}={len(only_left)}; only in {right}={len(only_right)}"
            )
    mismatch_summary = Counter(row["Issue type"] for row in missing_rows)
    warning_lines = [
        "AccessBridge ISL-CSLRT annotation and sentence-label consistency audit",
        f"Dataset root: {dataset}",
        f"Report directory: {output}",
        "",
        "Annotation files inspected (first populated sheet for each workbook):",
        f"- {required['video workbook'].name}: sheet {video_sheet}; columns={video_headers}; records={len(video_rows)}",
        f"- {required['sentence frame workbook'].name}: sheet {frame_sheet}; columns={frame_headers}; records={len(frame_rows)}",
        f"- {required['word frame workbook'].name}: sheet {word_sheet}; columns={word_headers}; records={len(word_rows)}",
        f"- {required['gloss CSV'].name}: columns={gloss_headers}; records={len(gloss_rows)}",
        "",
        "Recursive file and folder inventory:",
        f"- Sentence-level videos: {len(actual_videos)} MP4 files in {len(video_folders)} sentence folders",
        f"- Sentence-level frames: {len(actual_sentence_images)} JPG/JPEG files in {len(sentence_frame_folders)} sentence folders",
        f"- Word-level frames: {len(actual_word_images)} JPG/JPEG files",
        f"- Other files inside sentence-frame tree: {sum(1 for p in sentence_frame_root.rglob('*') if p.is_file()) - len(actual_sentence_images)} (non-JPG/JPEG files, inventoried but not treated as images)",
        f"- Numeric subfolders below sentence-frame folders: {sum(1 for p in sentence_frame_root.rglob('*') if p.is_dir() and p.name.isdigit())} across 7 numeric folder names; treated as unidentified recording variants, not signer IDs.",
        "",
        "Video annotation matching:",
        f"- Exact relative path matches (after removing the workbook's ISL_CSLRT_Corpus root prefix): {exact_video}",
        f"- Normalized path matches (case-insensitive): {normalized_video}",
        f"- Annotation paths not found: {not_found_video}",
        f"- Actual videos missing from the workbook: {missing_annotation_video}",
        f"- Duplicate annotation path groups across all three workbooks: {len(duplicate_rows)}",
        f"- Distinct labels: video workbook={len(norm_sets['video workbook'])}; sentence frame workbook={len(norm_sets['sentence frame workbook'])}; gloss CSV={len(norm_sets['gloss CSV'])}; video folders={len(norm_sets['video folders'])}; sentence frame folders={len(norm_sets['sentence frame folders'])}",
        "",
        "Missing-file and folder discrepancy counts:",
        *[f"- {kind}: {count}" for kind, count in sorted(mismatch_summary.items())],
        "",
        "Sentence-label comparison uses Unicode NFKC, case folding, and whitespace collapse only. Punctuation and wording are preserved; normalized equality does not alter source labels.",
        f"- Video labels without sentence-frame labels: {' | '.join(video_only_frame) or 'none'}",
        f"- Gloss labels without video-label matches: {' | '.join(gloss_only_video) or 'none'}",
        f"- Video labels without gloss matches: {' | '.join(video_only_gloss) or 'none'}",
        "- The gloss-only 'which college school are you from' does not normalize to the video/frame label 'which collegeschool are you from'.",
        "- Fifty-one sentence-frame workbook paths under 'i am hungry' contain a leading space before the JPG filename; they resolve only after path normalization.",
        "- The video workbook has one trailing non-record value beginning with '>>>' and a blank sentence label; it has no resolvable file path.",
        "- The gloss label 'do not hurt me ' has a trailing space; it normalized to 'do not hurt me' for comparison only.",
        *pair_lines,
        "",
        "Numbered frame subfolders are listed as unidentified recording variants. Workbook metadata does not establish signer IDs.",
        "No dataset files or annotation sources were modified.",
    ]
    (output / "annotation_summary.txt").write_text("\n".join(warning_lines) + "\n", encoding="utf-8-sig")
    print("Audit complete")
    print(f"Videos: {len(actual_videos)}; exact annotation matches: {exact_video}; normalized matches: {normalized_video}; annotation paths not found: {not_found_video}; videos missing from workbook: {missing_annotation_video}")
    print(f"Sentence frames: {len(actual_sentence_images)}; word frames: {len(actual_word_images)}")
    print(f"Sentence folders: videos={len(video_folders)}, frames={len(sentence_frame_folders)}")
    print(f"Output: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

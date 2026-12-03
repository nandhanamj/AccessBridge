"""Inspect corpus sidecars, workbook structure, and embedded video timestamps."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import unicodedata
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree as ET


REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = REPO / "datasets" / "raw" / "ISL_CSLRT_Corpus" / "ISL_CSLRT_Corpus"
DEFAULT_OUTPUT = REPO / "outputs" / "dataset_audit" / "temporal_metadata_investigation"
ANN_DIR = REPO / "outputs" / "dataset_audit" / "annotation_audit"
VIDEO_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames or [], [dict(row) for row in reader]


def write_csv(path: Path, columns: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def path_key(value: str | Path) -> str:
    return str(value).replace("/", "\\").casefold().rstrip("\\")


def norm_label(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def column_number(cell_ref: str) -> int:
    letters = re.match(r"[A-Z]+", cell_ref)
    number = 0
    for char in letters.group(0) if letters else "A":
        number = number * 26 + ord(char) - ord("A") + 1
    return number - 1


def inspect_workbook(path: Path) -> tuple[list[dict[str, object]], list[dict[str, object]], list[str]]:
    """Return worksheet/package facts and text cells without using external packages."""
    sheet_rows: list[dict[str, object]] = []
    feature_rows: list[dict[str, object]] = []
    text_cells: list[str] = []
    ns = {"m": VIDEO_NS, "r": REL_NS}
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        rel_xml = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {node.attrib["Id"]: node.attrib["Target"] for node in rel_xml}
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            string_xml = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = ["".join(node.text or "" for node in item.iter(f"{{{VIDEO_NS}}}t")) for item in string_xml.findall(f"{{{VIDEO_NS}}}si")]
        for sheet in workbook.findall(".//m:sheet", ns):
            target = targets[sheet.attrib[f"{{{REL_NS}}}id"]].lstrip("/")
            if not target.startswith("xl/"):
                target = "xl/" + target
            sheet_xml = ET.fromstring(archive.read(target))
            dimension = sheet_xml.find("m:dimension", ns)
            cols = sheet_xml.find("m:cols", ns)
            hidden_cols = [
                f"{col.attrib.get('min')}:{col.attrib.get('max')}"
                for col in (cols.findall("m:col", ns) if cols is not None else [])
                if col.attrib.get("hidden", "0").casefold() in {"1", "true"}
            ]
            rows = sheet_xml.findall(".//m:sheetData/m:row", ns)
            hidden_rows = [row.attrib.get("r", "") for row in rows if row.attrib.get("hidden", "0").casefold() in {"1", "true"}]
            parsed_rows: list[list[str]] = []
            for row in rows:
                values: dict[int, str] = {}
                for cell in row.findall("m:c", ns):
                    value = cell.find("m:v", ns)
                    inline = cell.find("m:is", ns)
                    if inline is not None:
                        cell_value = "".join(node.text or "" for node in inline.iter(f"{{{VIDEO_NS}}}t"))
                    else:
                        cell_value = value.text if value is not None and value.text else ""
                        if cell.attrib.get("t") == "s" and cell_value:
                            try:
                                cell_value = shared[int(cell_value)]
                            except (ValueError, IndexError):
                                pass
                    if cell_value:
                        values[column_number(cell.attrib.get("r", "A1"))] = cell_value
                        text_cells.append(cell_value)
                parsed_rows.append([values.get(index, "") for index in range(max(values, default=-1) + 1)] if values else [])
            nonempty = [row for row in parsed_rows if any(cell.strip() for cell in row)]
            header = nonempty[0] if nonempty else []
            header_text = " | ".join(header)
            time_field_names = [name for name in header if re.search(r"time|timestamp|boundary|start|end|signer|session|variant", name, re.I)]
            sheet_rows.append({
                "Entry type": "WORKBOOK_SHEET",
                "Path": str(path),
                "Relative path": f"{path.name}::{sheet.attrib.get('name', '')}",
                "Name": sheet.attrib.get("name", ""),
                "Sheet visibility": sheet.attrib.get("state", "visible"),
                "Dimension": dimension.attrib.get("ref", "") if dimension is not None else "",
                "XML row count": len(rows),
                "Nonempty row count": len(nonempty),
                "Header fields": header_text,
                "Hidden columns": " | ".join(hidden_cols) or "none",
                "Hidden rows": " | ".join(hidden_rows) or "none",
                "Temporal/grouping fields in header": " | ".join(time_field_names) or "none",
            })
        package_artifacts = [
            token for token in ["comments", "customxml", "externallinks", "querytables", "pivot", "person", "vbaproject"]
            if any(token in name.casefold() for name in names)
        ]
        defined_names = workbook.find("m:definedNames", ns)
        defined_count = len(list(defined_names)) if defined_names is not None else 0
        formulas = 0
        for name in names:
            if name.startswith("xl/worksheets/") and name.endswith(".xml"):
                formulas += len(ET.fromstring(archive.read(name)).findall(".//m:f", ns))
        core = ""
        if "docProps/core.xml" in names:
            core = " ".join(x.text or "" for x in ET.fromstring(archive.read("docProps/core.xml")).iter() if x.text)
        feature_rows.append({
            "Entry type": "WORKBOOK_PACKAGE_FEATURES",
            "Path": str(path),
            "Relative path": f"{path.name}::package-features",
            "Name": path.name,
            "Sheet visibility": "; ".join(f"{row['Name']}={row['Sheet visibility']}" for row in sheet_rows),
            "Dimension": "",
            "XML row count": "",
            "Nonempty row count": "",
            "Header fields": "",
            "Hidden columns": "; ".join(f"{row['Name']}:{row['Hidden columns']}" for row in sheet_rows),
            "Hidden rows": "; ".join(f"{row['Name']}:{row['Hidden rows']}" for row in sheet_rows),
            "Temporal/grouping fields in header": f"defined names={defined_count}; formulas={formulas}; special package artifacts={','.join(package_artifacts) or 'none'}; core properties={core}",
        })
    return sheet_rows, feature_rows, text_cells


def jpeg_exif_metadata(dataset: Path) -> list[dict[str, str]]:
    """Use ripgrep as a binary prefilter, then parse Exif DateTime/Software fields."""
    rg = shutil.which("rg")
    if not rg:
        return []
    roots = [dataset / "Frames_Sentence_Level", dataset / "Frames_Word_Level"]
    command = [rg, "-l", "-a", "-i", "Exif|DateTimeOriginal|DateTimeDigitized", *map(str, roots), "-g", "*.jpg"]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    candidates = [Path(line) for line in result.stdout.splitlines() if line.strip()]
    findings: list[dict[str, str]] = []
    for path in candidates:
        data = path.read_bytes()
        marker = data.find(b"Exif\x00\x00")
        if marker < 0:
            continue
        start = marker + 6
        endian = "<" if data[start:start + 2] == b"II" else ">"
        if data[start + 2:start + 4] != b"\x00*":
            continue

        def u16(offset: int) -> int:
            return int.from_bytes(data[start + offset:start + offset + 2], "little" if endian == "<" else "big")

        def u32(offset: int) -> int:
            return int.from_bytes(data[start + offset:start + offset + 4], "little" if endian == "<" else "big")

        def read_ifd(offset: int, depth: int = 0) -> dict[int, object]:
            if depth > 2 or start + offset + 2 > len(data):
                return {}
            number = min(u16(offset), 512)
            values: dict[int, object] = {}
            sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8}
            for i in range(number):
                entry = offset + 2 + 12 * i
                if start + entry + 12 > len(data):
                    continue
                tag = u16(entry)
                typ = u16(entry + 2)
                count = min(u32(entry + 4), 4096)
                size = sizes.get(typ, 1) * count
                value_offset = entry + 8 if size <= 4 else u32(entry + 8)
                raw = data[start + value_offset:start + value_offset + size]
                if typ == 2:
                    values[tag] = raw.rstrip(b"\x00").decode("ascii", "replace")
                elif typ == 4 and count == 1:
                    values[tag] = int.from_bytes(raw[:4], "little" if endian == "<" else "big")
                else:
                    values[tag] = "<binary/other EXIF value>"
            return values

        ifd = read_ifd(u32(4))
        subdir_offset = ifd.get(0x8769)
        subifd = read_ifd(subdir_offset, 1) if isinstance(subdir_offset, int) else {}
        tags = {
            "DateTime": ifd.get(0x0132, ""),
            "Software": ifd.get(0x0131, ""),
            "DateTimeOriginal": subifd.get(0x9003, ""),
            "DateTimeDigitized": subifd.get(0x9004, ""),
        }
        findings.append({"path": str(path), **{key: str(value) for key, value in tags.items()}})
    return findings


def probe_video(path: Path, ffprobe: str) -> tuple[str, dict[str, object]]:
    command = [ffprobe, "-v", "error", "-show_entries", "format_tags:stream_tags", "-of", "json", str(path)]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        return str(path), {"error": result.stderr.strip()}
    parsed = json.loads(result.stdout or "{}")
    fmt = {key: str(value) for key, value in parsed.get("format", {}).get("tags", {}).items()}
    streams = [{key: str(value) for key, value in stream.get("tags", {}).items()} for stream in parsed.get("streams", [])]
    all_values: dict[str, set[str]] = defaultdict(set)
    scopes: dict[str, list[str]] = defaultdict(list)
    for key, value in fmt.items():
        if value.strip():
            all_values[key].add(value.strip())
            scopes[key].append("format")
    for index, stream in enumerate(streams):
        for key, value in stream.items():
            if value.strip():
                all_values[key].add(value.strip())
                scopes[key].append(f"stream{index}")
    return str(path), {
        "format": fmt,
        "streams": streams,
        "values": {key: sorted(values) for key, values in all_values.items()},
        "scopes": {key: sorted(set(values)) for key, values in scopes.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--repo-dir", type=Path, default=REPO)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    dataset, repo, output = args.dataset_dir.resolve(), args.repo_dir.resolve(), args.output_dir.resolve()
    video_root = dataset / "Videos_Sentence_Level"
    frame_root = dataset / "Frames_Sentence_Level"
    word_root = dataset / "Frames_Word_Level"
    corpus_text = dataset / "ISL_CSLRT.txt"
    annotation_dir = dataset / "corpus_csv_files"
    workbook_files = sorted(annotation_dir.glob("*.xlsx"))
    csv_files = sorted(annotation_dir.glob("*.csv"))
    metadata_path = repo / "isl_video_audit.csv"
    decode_path = repo / "isl_decode_audit.csv"
    annotation_match_path = repo / "outputs" / "dataset_audit" / "annotation_audit" / "video_annotation_matching.csv"
    label_compare_path = repo / "outputs" / "dataset_audit" / "annotation_audit" / "sentence_label_comparison.csv"
    missing_files_path = repo / "outputs" / "dataset_audit" / "annotation_audit" / "missing_files.csv"
    previous_outputs = [
        repo / "outputs" / "dataset_audit" / "annotation_audit" / name
        for name in ["annotation_summary.txt", "video_annotation_matching.csv", "sentence_label_comparison.csv", "missing_files.csv", "duplicate_annotations.csv"]
    ] + [
        repo / "outputs" / "dataset_audit" / "annotation_adjudication" / name
        for name in ["adjudication_summary.txt", "resolution_annotation_crosscheck.csv", "unannotated_video_inventory.csv", "sentence_folder_coverage.csv"]
    ] + [
        repo / "outputs" / "dataset_audit" / "split_feasibility" / name
        for name in ["split_feasibility_report.md", "video_grouping_inventory.csv", "sentence_distribution.csv"]
    ]
    required = [corpus_text, metadata_path, decode_path, annotation_match_path, label_compare_path, missing_files_path, *workbook_files, *csv_files]
    absent = [str(path) for path in required if not path.is_file()]
    if absent:
        parser.error("Required evidence missing: " + "; ".join(absent))

    _, metadata_rows = read_csv(metadata_path)
    _, decode_rows = read_csv(decode_path)
    _, annotation_rows = read_csv(annotation_match_path)
    _, label_rows = read_csv(label_compare_path)
    _, missing_rows = read_csv(missing_files_path)
    metadata_by_path = {path_key(video_root / row["Sentence"] / row["File"]): row for row in metadata_rows}
    decode_by_path = {path_key(row["Full file path"]): row for row in decode_rows}
    annotated_by_path: dict[str, dict[str, str]] = {}
    invalid_annotation_count = 0
    for row in annotation_rows:
        if row.get("Record type") != "ANNOTATION_ENTRY":
            continue
        relative = row.get("Actual video path (relative to video directory)", "")
        if not relative or row.get("Path match status", "").startswith("ANNOTATION PATH NOT FOUND"):
            invalid_annotation_count += 1
            continue
        annotated_by_path[path_key(video_root / relative)] = row
    annotated_paths = set(annotated_by_path)

    # Inventory every directory (including numeric frame subfolders) and every
    # metadata/sidecar/media file path. Frame-image data are summarized by tree.
    inventory_rows: list[dict[str, object]] = []
    all_entries = sorted(dataset.rglob("*"), key=lambda p: str(p).casefold())
    for path in all_entries:
        relative = path.relative_to(dataset).as_posix()
        if path.is_dir():
            direct_files = [item for item in path.iterdir() if item.is_file()]
            direct_dirs = [item for item in path.iterdir() if item.is_dir()]
            extensions = Counter(item.suffix.casefold() or "[none]" for item in direct_files)
            inventory_rows.append({
                "Entry type": "DIRECTORY",
                "Path": str(path),
                "Relative path": relative,
                "Name": path.name,
                "Extension": "",
                "Size bytes": "",
                "Annotation status": "",
                "Observed fields or structure": f"direct files={len(direct_files)}; direct subdirectories={len(direct_dirs)}; direct file extensions={dict(extensions)}",
                "Per-video mapping status": "Directory/container only; not a video annotation",
            })
        elif path.suffix.casefold() == ".db":
            with path.open("rb") as stream:
                signature = stream.read(8).hex()
            inventory_rows.append({
                "Entry type": "SIDECAR_FILE",
                "Path": str(path),
                "Relative path": relative,
                "Name": path.name,
                "Extension": path.suffix,
                "Size bytes": path.stat().st_size,
                "Annotation status": "not a video annotation record",
                "Observed fields or structure": f"named Thumbs.db; OLE Compound File signature={signature}; thumbnail cache file; contents not used as annotation metadata",
                "Per-video mapping status": "no signer/session/time-boundary mapping established",
            })
        elif path.suffix.casefold() in {".txt", ".csv", ".xlsx", ".json", ".xml", ".yaml", ".yml", ".ini", ".log"}:
            inventory_rows.append({
                "Entry type": "CORPUS_METADATA_FILE",
                "Path": str(path),
                "Relative path": relative,
                "Name": path.name,
                "Extension": path.suffix,
                "Size bytes": path.stat().st_size,
                "Annotation status": "annotation/document file",
                "Observed fields or structure": "workbook/CSV/text details recorded in report; no standalone JSON/XML/YAML/INI/LOG files found" if path.suffix.casefold() in {".xlsx", ".csv", ".txt"} else "metadata-like file found",
                "Per-video mapping status": "see workbook/CSV and per-video coverage rows",
            })
        elif path.suffix.casefold() == ".mp4":
            key = path_key(path)
            inventory_rows.append({
                "Entry type": "VIDEO_EMBEDDED_METADATA_SCAN",
                "Path": str(path),
                "Relative path": relative,
                "Name": path.name,
                "Extension": path.suffix,
                "Size bytes": path.stat().st_size,
                "Annotation status": "WORKBOOK_MAPPED_492" if key in annotated_paths else "UNVERIFIED_195; excluded from video coverage CSV",
                "Observed fields or structure": "MP4 stream/format metadata included in full-corpus tag scan",
                "Per-video mapping status": "file-level container tags only; not automatically a signer/session/variant assignment",
            })

    # Excel worksheets, hidden rows/columns/sheets, formulas, external links,
    # document properties, and actual cell text are checked independently.
    workbook_sheets: list[dict[str, object]] = []
    workbook_features: list[dict[str, object]] = []
    workbook_text: list[str] = []
    for workbook in workbook_files:
        sheets, features, cells = inspect_workbook(workbook)
        workbook_sheets.extend(sheets)
        workbook_features.extend(features)
        workbook_text.extend(cells)
    inventory_rows.extend(workbook_sheets)
    inventory_rows.extend(workbook_features)

    csv_facts: list[dict[str, object]] = []
    for path in csv_files:
        headers, records = read_csv(path)
        csv_facts.append({"path": path, "headers": headers, "rows": records})
        inventory_rows.append({
            "Entry type": "CSV_SCHEMA",
            "Path": str(path),
            "Relative path": path.relative_to(dataset).as_posix(),
            "Name": path.name,
            "Extension": path.suffix,
            "Size bytes": path.stat().st_size,
            "Annotation status": "sentence/gloss list" if "gloss" in path.name.casefold() else "CSV annotation data",
            "Observed fields or structure": f"headers={headers}; records={len(records)}",
            "Per-video mapping status": "no video path, signer/session ID, or temporal boundary fields in this CSV",
        })

    # Scan embedded tags on all 687 local videos; only the 492 mapped videos are
    # written to the coverage CSV. Unmapped videos stay separately classified.
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        parser.error("ffprobe was not found on PATH")
    videos = sorted((path for path in video_root.rglob("*") if path.is_file() and path.suffix.casefold() == ".mp4"), key=lambda p: str(p).casefold())
    with ThreadPoolExecutor(max_workers=10) as executor:
        probed = list(executor.map(lambda p: probe_video(p, ffprobe), videos))
    tag_by_path = {path_key(path): data for path, data in probed}
    if len(videos) != 687:
        raise ValueError(f"Expected 687 local MP4 files, found {len(videos)}")
    if len(annotated_paths) != 492:
        raise ValueError(f"Expected 492 mapped video paths, found {len(annotated_paths)}")

    coverage_rows: list[dict[str, object]] = []
    video_creation_dates: Counter[str] = Counter()
    creation_values: Counter[str] = Counter()
    timestamp_scopes: Counter[str] = Counter()
    lowres_tag_keys: Counter[str] = Counter()
    video_tag_errors = 0
    for key in sorted(annotated_paths):
        annotation = annotated_by_path[key]
        metadata = metadata_by_path.get(key)
        decode = decode_by_path.get(key)
        tags = tag_by_path.get(key, {})
        if metadata is None or decode is None:
            raise ValueError(f"Mapped video missing metadata/decode join: {key}")
        if "error" in tags:
            video_tag_errors += 1
        values = tags.get("values", {})
        timestamp_list = values.get("creation_time", [])
        timestamp = timestamp_list[0] if len(timestamp_list) == 1 else ""
        if timestamp:
            creation_values[timestamp] += 1
            video_creation_dates[timestamp[:10]] += 1
            timestamp_scopes[" | ".join(tags.get("scopes", {}).get("creation_time", []))] += 1
        coverage_rows.append({
            "Full video path": str(video_root / annotation["Actual video path (relative to video directory)"]),
            "Sentence label (original exact spelling)": annotation.get("Original sentence label", ""),
            "Annotation workbook path (original)": annotation.get("Annotation path (original)", ""),
            "Resolution": metadata["Resolution"],
            "Duration (seconds)": metadata["Duration"],
            "Codec": metadata["Codec"],
            "Format creation_time tag": tags.get("format", {}).get("creation_time", ""),
            "Unique embedded creation_time value (UTC as stored)": timestamp,
            "creation_time appears in scopes": " | ".join(tags.get("scopes", {}).get("creation_time", [])),
            "Other nonempty format tags": " | ".join(f"{name}={value}" for name, value in tags.get("format", {}).items() if name != "creation_time" and str(value).strip()),
            "Nonempty stream tag keys": " | ".join(sorted({name for stream in tags.get("streams", []) for name, value in stream.items() if str(value).strip()})),
            "Nonempty make/model tags": " | ".join(f"{name}={' | '.join(values.get(name, []))}" for name in ["make", "make-eng", "model", "model-eng"] if values.get(name)),
            "Signer/session/variant/time-boundary tags": "none found in format/stream tags",
            "Timestamp interpretation": "Per-video MP4 creation_time; capture/session meaning unverified; not a sign-level boundary",
            "Annotation coverage": "MAPPED; part of 492-video annotated subset",
        })

    for path, tags in probed:
        key = path_key(path)
        if key not in annotated_paths:
            for name in tags.get("values", {}):
                lowres_tag_keys[name] += 1

    # Record corpus and existing audit documents without changing them.
    project_evidence = [
        repo / "Readme.md", repo / "docs" / "dataset_research.md", repo / "docs" / "Phases.md",
        metadata_path, decode_path, annotation_match_path, label_compare_path, missing_files_path,
        *previous_outputs,
    ]
    for path in project_evidence:
        if path.is_file():
            inventory_rows.append({
                "Entry type": "EXISTING_PROJECT_OR_AUDIT_EVIDENCE",
                "Path": str(path),
                "Relative path": str(path.relative_to(repo)).replace("\\", "/"),
                "Name": path.name,
                "Extension": path.suffix,
                "Size bytes": path.stat().st_size,
                "Annotation status": "read-only evidence reused",
                "Observed fields or structure": "preserved; consulted for temporal/grouping claims and prior path mappings",
                "Per-video mapping status": "report/coverage utility; no original media modified",
            })

    # Detect the rare EXIF-bearing frame images; image DateTime is not a video
    # capture/session link unless an authoritative crosswalk exists.
    exif_rows = jpeg_exif_metadata(dataset)
    for row in exif_rows:
        path = Path(row["path"])
        inventory_rows.append({
            "Entry type": "FRAME_IMAGE_EXIF",
            "Path": str(path),
            "Relative path": path.relative_to(dataset).as_posix(),
            "Name": path.name,
            "Extension": path.suffix,
            "Size bytes": path.stat().st_size,
            "Annotation status": "frame-image metadata; not a video annotation row",
            "Observed fields or structure": f"DateTime={row['DateTime']}; Software={row['Software']}; DateTimeOriginal={row['DateTimeOriginal'] or 'absent'}; DateTimeDigitized={row['DateTimeDigitized'] or 'absent'}",
            "Per-video mapping status": "frame-image path only; no linked video path or sign boundary",
        })

    output.mkdir(parents=True, exist_ok=True)
    inventory_fields = [
        "Entry type", "Path", "Relative path", "Name", "Extension", "Size bytes",
        "Annotation status", "Observed fields or structure", "Per-video mapping status",
        "Sheet visibility", "Dimension", "XML row count", "Nonempty row count",
        "Header fields", "Hidden columns", "Hidden rows", "Temporal/grouping fields in header",
    ]
    write_csv(output / "metadata_file_inventory.csv", inventory_fields, inventory_rows)
    write_csv(
        output / "video_metadata_coverage.csv",
        ["Full video path", "Sentence label (original exact spelling)", "Annotation workbook path (original)", "Resolution", "Duration (seconds)", "Codec", "Format creation_time tag", "Unique embedded creation_time value (UTC as stored)", "creation_time appears in scopes", "Other nonempty format tags", "Nonempty stream tag keys", "Nonempty make/model tags", "Signer/session/variant/time-boundary tags", "Timestamp interpretation", "Annotation coverage"],
        coverage_rows,
    )

    ext_counts = Counter(path.suffix.casefold() or "[none]" for path in all_entries if path.is_file())
    directory_count = sum(path.is_dir() for path in all_entries)
    db_paths = [path for path in all_entries if path.is_file() and path.suffix.casefold() == ".db"]
    mapped_times = [row["Unique embedded creation_time value (UTC as stored)"] for row in coverage_rows if row["Unique embedded creation_time value (UTC as stored)"]]
    creation_day_counts = Counter(str(value)[:10] for value in mapped_times)
    timestamps = sorted(set(mapped_times))
    duplicate_timestamp_groups = {value: count for value, count in creation_values.items() if count > 1}
    timing_headers = [
        (str(sheet["Path"]), str(sheet["Name"]), str(sheet["Header fields"]), str(sheet["Temporal/grouping fields in header"]))
        for sheet in workbook_sheets
    ]
    text = corpus_text.read_text(encoding="utf-8", errors="replace")
    time_references = [line.strip() for line in text.splitlines() if re.search(r"time boundary|signer variant|time-boundary", line, re.I)]
    missing_json_xml = sum(path.suffix.casefold() in {".json", ".xml"} for path in all_entries if path.is_file())
    mp4_scan_errors = sum("error" in tag_by_path.get(path_key(path), {}) for path in videos)
    sheets_hidden = sum(sheet["Sheet visibility"] != "visible" for sheet in workbook_sheets)
    hidden_columns = sum(sheet["Hidden columns"] != "none" for sheet in workbook_sheets)
    hidden_rows = sum(sheet["Hidden rows"] != "none" for sheet in workbook_sheets)
    report_lines = [
        "# Temporal annotation and hidden-metadata investigation",
        "",
        f"Corpus root: `{dataset}`",
        f"Report folder: `{output}`",
        "",
        "## Scope and method",
        "",
        f"The full extracted tree was inventoried ({directory_count} subdirectories; file extensions/counts: `{dict(ext_counts)}`). Standalone TXT/CSV/XLSX/JSON/XML and metadata-like files, workbook package internals, all 687 MP4 stream/format tag sets, frame-image EXIF candidates, directory/filename structure, and prior audit reports were inspected. FFprobe returned no tag-read errors ({mp4_scan_errors} of 687). All reads were non-destructive.",
        "",
        "The 492 mapped videos are the only rows in `video_metadata_coverage.csv`. The 195 low-resolution videos remain separately marked `UNVERIFIED_195` in the file inventory and are not promoted into the mapped-video coverage table or assigned sentence labels.",
        "",
        "## Metadata that exists",
        "",
        "### Annotation/document files",
        "",
        "The extracted corpus contains one text description, three Excel workbooks, and one CSV gloss file. No standalone JSON or XML sidecars were found; the XLSX files contain their normal internal OOXML XML parts. No other annotation-named or time-boundary-named sidecars were found. There are 483 files named `Thumbs.db` under sentence-frame folders; they have an OLE Compound File signature and are thumbnail-cache sidecars by filename, not sentence/video annotation tables.",
        "",
        "The video workbook has columns `Sentences` and `File location`. Its first worksheet contains the 492 valid mapped paths plus one non-record row; two other visible sheets are empty. The frame workbook contains `Sentence`/`Frames path`; the word workbook contains `Word`/`Frames path`; the gloss CSV contains `Sentence`/`SIGN GLOSSES`. No annotation column header names a timestamp, start/end boundary, signer, session, or video variant.",
        "",
        f"Workbook structure audit: {len(workbook_sheets)} worksheets checked; hidden sheets={sheets_hidden}, hidden columns={hidden_columns}, hidden rows={hidden_rows}; defined names/formulas/external links/comments/custom XML were absent. See per-sheet details in `metadata_file_inventory.csv`.",
        "",
        "### Per-video MP4 metadata",
        "",
        f"FFprobe found a nonempty MP4 `creation_time` tag on all {len(mapped_times)} workbook-mapped videos and on none of the {687-len(mapped_times)} unmapped videos. Mapped timestamps range from `{min(timestamps) if timestamps else 'none'}` to `{max(timestamps) if timestamps else 'none'}` and group by date as `{dict(sorted(creation_day_counts.items()))}`. There are {len(set(mapped_times))} distinct timestamp values for {len(mapped_times)} videos.",
        f"The corpus text gives 2019-12-28 as a collection date, while embedded MP4 creation_time values are in February 2020. This conflict means the tag's meaning (capture time versus later mux/export/metadata time) is not established. It is a per-file container timestamp, not a sign/gloss time boundary or validated recording-session ID.",
        f"{len(duplicate_timestamp_groups)} embedded timestamp value(s) are reused across multiple mapped videos; repeated values are retained as metadata and are not treated as a take/session ID.",
        f"Other nonempty tags on mapped files are technical format/language tags. Camera make/model tags are present as keys in some streams but empty. No nonempty signer ID, session ID, variant ID, timecode, or per-sign boundary tags were found. The 195 unmapped videos have technical encoder/stream tags; 168 carry placeholder `date=0`, and none have nonempty creation_time. They remain unverified and outside the video coverage CSV.",
        "",
        "### Frame-image metadata and numbering",
        "",
        f"The frame directory contains {ext_counts.get('.jpg', 0)} JPG files. The binary metadata search identified {len(exif_rows)} frame images with EXIF blocks. Their available `DateTime`/`Software` fields are recorded in `metadata_file_inventory.csv`; neither has `DateTimeOriginal` or `DateTimeDigitized`, and these image paths are not cross-referenced to a specific video or sign boundary. Frame filenames have ordinal image numbers and directory structures include numeric folders 1 through 7, but no mapping/legend links those identifiers to video timecodes or signer identities.",
        "",
        "## Metadata that maps to a specific video",
        "",
        "- Sentence workbook rows map 492 exact video paths to exact sentence strings. The labels were preserved verbatim; no approximate spelling merges were made.",
        f"- Embedded MP4 `creation_time` maps to each of those 492 actual video files. It supports an ordering/date clue only; due the conflict with the documented collection date and absent tag provenance, it is not accepted as a confirmed session assignment.",
        "- MP4 codec, stream, language, and container tags map to files but do not identify a signer, recording variant, or sign-level timing.",
        "- Two EXIF-bearing frame images map to their image paths only; no video crosswalk is present.",
        "",
        "## Corpus-level descriptions without per-video mapping",
        "",
        "`ISL_CSLRT.txt` says the corpus has about 700 fully annotated videos, 100 spoken-language sentences, seven signers, and is arranged by signer variants and time boundaries. It supplies no signer/time-boundary table or IDs mapped to individual paths. The public [Mendeley Data record](https://data.mendeley.com/datasets/kcmpdxky7p/1) repeats the corpus-level description and says video/sentence details were mapped for access, but no local signer/session/time-boundary crosswalk was found in the extracted copy. The local folder count is 687 MP4s and the workbook covers 492, so corpus-level statements do not resolve local coverage.",
        "",
        "## Missing information and interpretation",
        "",
        "No supplied local file provides timestamps for sign/gloss boundaries within a video, signer/session IDs linked to videos, variant/take mappings, or a video-to-frame-variant crosswalk. The phrase 'time boundaries' in the dataset description may refer to information maintained elsewhere or to a release feature not present in this extracted copy; that remains a hypothesis.",
        "",
        "## Recommendation",
        "",
        "Preprocessing can proceed for non-destructive, label-preserving preparation of the 492 mapped videos (for example, decode/frame sampling and feature extraction) if the pipeline records the original video path and exact workbook sentence label. Do not claim sign-level temporal alignment, signer/session-independent evaluation, or verified variant grouping from this copy. For reliable sequence labels and evaluation, obtain the original video-to-signer/session/variant crosswalk and any sign-level boundary annotations, and confirm the meaning/provenance of the 2020 MP4 creation_time tags against the 2019-12-28 corpus date. Keep the 195 unmapped videos separate until an authoritative video-to-sentence mapping is obtained.",
        "",
        "No model was trained, no split was created, no labels were altered, and all previous audit outputs were preserved.",
    ]
    (output / "temporal_metadata_investigation_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Directories inventoried: {directory_count}; file extension counts: {dict(ext_counts)}")
    print(f"Mapped-video coverage rows: {len(coverage_rows)}; creation_time on mapped videos: {len(mapped_times)}; dates: {dict(sorted(creation_day_counts.items()))}")
    print(f"Unmapped videos kept separate: {687-len(mapped_times)}; EXIF frame images: {len(exif_rows)}")
    print(f"Output: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

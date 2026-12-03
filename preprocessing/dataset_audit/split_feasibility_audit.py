"""Audit grouping metadata and split feasibility for annotated ISL-CSLRT videos."""

from __future__ import annotations

import argparse
import csv
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = REPO / "datasets" / "raw" / "ISL_CSLRT_Corpus" / "ISL_CSLRT_Corpus"
DEFAULT_OUTPUT = REPO / "outputs" / "dataset_audit" / "split_feasibility"
DEFAULT_ANNOTATION_REPORTS = REPO / "outputs" / "dataset_audit" / "annotation_audit"


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames or [], [dict(row) for row in reader]


def write_csv(path: Path, columns: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def full_path_key(path: str | Path) -> str:
    return str(path).replace("/", "\\").casefold().rstrip("\\")


def normalized_label(label: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", label).casefold().split())


def filename_shape(filename: str, sentence: str) -> str:
    stem = Path(filename).stem
    fold_stem = stem.casefold().strip()
    fold_sentence = sentence.casefold().strip()
    if re.fullmatch(r"mvi[_ -]?\d+", fold_stem):
        return "camera-style MVI filename pattern (no identity implied)"
    if fold_stem == fold_sentence:
        return "basename equals sentence label"
    if re.fullmatch(re.escape(fold_sentence) + r"\s*\(\d+\)", fold_stem):
        return "sentence label plus parenthesized number (meaning unknown)"
    if fold_stem.startswith(fold_sentence):
        return "sentence-label prefix"
    return "other/shortened descriptive basename"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--repo-dir", type=Path, default=REPO)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    dataset, repo, output = args.dataset_dir.resolve(), args.repo_dir.resolve(), args.output_dir.resolve()
    audit_dir = repo / "outputs" / "dataset_audit" / "annotation_audit"
    metadata_path = repo / "isl_video_audit.csv"
    decode_path = repo / "isl_decode_audit.csv"
    matching_path = audit_dir / "video_annotation_matching.csv"
    label_comparison_path = audit_dir / "sentence_label_comparison.csv"
    missing_files_path = audit_dir / "missing_files.csv"
    workbook_path = dataset / "corpus_csv_files" / "ISL_CSLRT_Corpus details.xlsx"
    frame_workbook_path = dataset / "corpus_csv_files" / "ISL_CSLRT_Corpus_frame_details.xlsx"
    word_workbook_path = dataset / "corpus_csv_files" / "ISL_CSLRT_Corpus_word_details.xlsx"
    gloss_csv_path = dataset / "corpus_csv_files" / "ISL Corpus sign glosses.csv"
    local_text_path = dataset / "ISL_CSLRT.txt"
    for required in [metadata_path, decode_path, matching_path, label_comparison_path, missing_files_path,
                     workbook_path, frame_workbook_path, word_workbook_path, gloss_csv_path, local_text_path]:
        if not required.is_file():
            parser.error(f"Required evidence file not found: {required}")

    _, metadata_rows = read_csv(metadata_path)
    _, decode_rows = read_csv(decode_path)
    _, matching_rows = read_csv(matching_path)
    _, label_rows = read_csv(label_comparison_path)
    _, missing_rows = read_csv(missing_files_path)
    video_root = dataset / "Videos_Sentence_Level"
    frame_root = dataset / "Frames_Sentence_Level"

    metadata_by_path = {
        full_path_key(video_root / row["Sentence"] / row["File"]): row
        for row in metadata_rows
    }
    decode_by_path = {full_path_key(row["Full file path"]): row for row in decode_rows}
    frame_subfolders: dict[str, list[str]] = defaultdict(list)
    for folder in sorted((p for p in frame_root.iterdir() if p.is_dir()), key=lambda p: p.name.casefold()):
        children = sorted((p.name for p in folder.iterdir() if p.is_dir()), key=str.casefold)
        frame_subfolders[normalized_label(folder.name)] = children

    valid_annotations: dict[str, list[dict[str, str]]] = defaultdict(list)
    invalid_annotation_rows = 0
    unmatched_actual_rows = 0
    for row in matching_rows:
        if row.get("Record type") == "ACTUAL_VIDEO_MISSING_FROM_ANNOTATION":
            unmatched_actual_rows += 1
        if row.get("Record type") != "ANNOTATION_ENTRY":
            continue
        relative = row.get("Actual video path (relative to video directory)", "")
        if not relative or row.get("Path match status", "").startswith("ANNOTATION PATH NOT FOUND"):
            invalid_annotation_rows += 1
            continue
        valid_annotations[full_path_key(video_root / relative)].append(row)

    video_rows: list[dict[str, object]] = []
    sentence_counts: Counter[str] = Counter()
    sentence_labels: dict[str, str] = {}
    for path_key, annotations in valid_annotations.items():
        # One row per actual path is required. Duplicate entries remain visible as an audit flag.
        metadata = metadata_by_path.get(path_key)
        decode = decode_by_path.get(path_key)
        if metadata is None or decode is None:
            raise ValueError(f"Annotation path does not join to both existing audits: {path_key}")
        if len(annotations) != 1:
            raise ValueError(f"Expected one annotation entry per path, found {len(annotations)} for {path_key}")
        annotation = annotations[0]
        workbook_label = annotation.get("Original sentence label", "")
        sentence_counts[workbook_label] += 1
        sentence_labels[workbook_label] = normalized_label(workbook_label)
        actual_full = Path(decode["Full file path"])
        folder = actual_full.parent.name
        frame_dirs = frame_subfolders.get(normalized_label(workbook_label), [])
        video_rows.append({
            "full_path": actual_full,
            "metadata": metadata,
            "decode": decode,
            "annotation": annotation,
            "folder": folder,
            "label": workbook_label,
            "frame_dirs": frame_dirs,
        })
    video_rows.sort(key=lambda row: str(row["full_path"]).casefold())
    if len(video_rows) != 492:
        raise ValueError(f"Expected 492 workbook-mapped videos, found {len(video_rows)}")

    exact_labels = list(sentence_counts)
    normalized_owners: dict[str, list[str]] = defaultdict(list)
    for label in exact_labels:
        normalized_owners[normalized_label(label)].append(label)

    inventory: list[dict[str, object]] = []
    for item in video_rows:
        metadata = item["metadata"]
        decode = item["decode"]
        annotation = item["annotation"]
        label = item["label"]
        folder = item["folder"]
        dirs = item["frame_dirs"]
        inventory.append({
            "Full video path": str(item["full_path"]),
            "Video filename (original)": metadata["File"],
            "Sentence folder (original)": folder,
            "Workbook sentence label (original)": label,
            "Normalized comparison key (not merged)": normalized_label(label),
            "Workbook file path (original)": annotation.get("Annotation path (original)", ""),
            "Video workbook path match status": annotation.get("Path match status", ""),
            "Resolution": metadata["Resolution"],
            "Duration (seconds)": metadata["Duration"],
            "Codec": metadata["Codec"],
            "FPS": metadata["FPS"],
            "File size (KB)": metadata["SizeKB"],
            "Decode status": decode["Decoding status"],
            "Signer ID": "NOT PROVIDED; no video-level mapping",
            "Recording/session ID": "NOT PROVIDED; no video-level mapping",
            "Recording variant ID": "NOT PROVIDED; filename does not establish identity",
            "Time-boundary data": "NOT PROVIDED in local per-video annotation files",
            "Sentence folder role": "Sentence/class folder only; not a signer/session grouping",
            "Filename pattern observation": filename_shape(metadata["File"], label),
            "Subfolder names under matching frame label (unlinked)": " | ".join(dirs),
            "Frame subfolder identity status": "UNLINKED; do not interpret as signer ID" if dirs else "No matching sentence-frame folder",
            "Annotation entry count for normalized full path": len(valid_annotations[full_path_key(item["full_path"])]),
        })

    sentence_distribution: list[dict[str, object]] = []
    for label in sorted(sentence_counts, key=lambda value: (normalized_label(value), value)):
        entries = [item for item in video_rows if item["label"] == label]
        normalized_matches = normalized_owners[normalized_label(label)]
        sentence_distribution.append({
            "Sentence label (original exact spelling)": label,
            "Normalized comparison key (not merged)": normalized_label(label),
            "Exact labels sharing this normalized key": " | ".join(normalized_matches),
            "Normalized-key collision": "YES; kept as separate exact labels" if len(normalized_matches) > 1 else "NO",
            "Annotated video count": sentence_counts[label],
            "Distinct sentence-folder count": len({item["folder"] for item in entries}),
            "Unique signer identities known": 0,
            "Unique sessions known": 0,
            "Group-independent split assessable": "NO; signer/session IDs unavailable",
            "Video filenames (original)": " | ".join(item["metadata"]["File"] for item in entries),
        })

    output.mkdir(parents=True, exist_ok=True)
    write_csv(
        output / "video_grouping_inventory.csv",
        ["Full video path", "Video filename (original)", "Sentence folder (original)", "Workbook sentence label (original)", "Normalized comparison key (not merged)", "Workbook file path (original)", "Video workbook path match status", "Resolution", "Duration (seconds)", "Codec", "FPS", "File size (KB)", "Decode status", "Signer ID", "Recording/session ID", "Recording variant ID", "Time-boundary data", "Sentence folder role", "Filename pattern observation", "Subfolder names under matching frame label (unlinked)", "Frame subfolder identity status", "Annotation entry count for normalized full path"],
        inventory,
    )
    write_csv(
        output / "sentence_distribution.csv",
        ["Sentence label (original exact spelling)", "Normalized comparison key (not merged)", "Exact labels sharing this normalized key", "Normalized-key collision", "Annotated video count", "Distinct sentence-folder count", "Unique signer identities known", "Unique sessions known", "Group-independent split assessable", "Video filenames (original)"],
        sentence_distribution,
    )

    codec_counts = Counter(row["metadata"]["Codec"] for row in video_rows)
    resolution_counts = Counter(row["metadata"]["Resolution"] for row in video_rows)
    sentence_count_distribution = Counter(sentence_counts.values())
    folder_counts = Counter(item["folder"] for item in video_rows)
    frame_numeric_names = sorted({
        child.name for children in frame_subfolders.values() for child in [Path(name) for name in children]
    }, key=str.casefold)
    matching_video_rows = [row for row in matching_rows if row.get("Record type") == "ANNOTATION_ENTRY"]
    exact_mapped = sum("EXACT relative path match" == row.get("Path match status") for row in matching_video_rows)
    normalized_path_mapped = sum(str(row.get("Path match status", "")).startswith("NORMALIZED") for row in matching_video_rows)
    invalid_entries = sum(str(row.get("Path match status", "")).startswith("ANNOTATION PATH NOT FOUND") for row in matching_video_rows)

    report = [
        "# ISL-CSLRT signer/session metadata and split-feasibility audit",
        "",
        f"Dataset directory: `{dataset}`",
        f"Output directory: `{output}`",
        "",
        "## Scope and sources inspected",
        "",
        "The annotated inventory is restricted to the 492 workbook rows that resolve to actual MP4 paths. The 195 low-resolution videos absent from the workbook are not included. One additional non-record workbook row with an invalid path is excluded.",
        "",
        "Inspected local corpus evidence: `ISL_CSLRT.txt`; `ISL_CSLRT_Corpus details.xlsx`; `ISL_CSLRT_Corpus_frame_details.xlsx`; `ISL_CSLRT_Corpus_word_details.xlsx`; and `ISL Corpus sign glosses.csv`. The video workbook's populated worksheet contains only `Sentences` and `File location`; frame and word workbooks contain label and image-path columns; the gloss CSV contains `Sentence` and `SIGN GLOSSES`. No local README was found inside the extracted corpus.",
        "",
        "Reused project evidence: `isl_video_audit.csv`, `isl_decode_audit.csv`, `outputs/dataset_audit/annotation_audit/video_annotation_matching.csv`, `sentence_label_comparison.csv`, and `missing_files.csv`, plus the previous annotation adjudication and low-resolution provenance reports. Existing audit scripts were searched for signer, session, time-boundary, and recording-variant fields; none provide per-video assignments.",
        "",
        "The public [Mendeley Data record](https://data.mendeley.com/datasets/kcmpdxky7p/1) describes 700 videos, seven signers, and organization by signer variants/time boundaries. It also says video and spoken-sentence details were mapped for access. This is corpus-level documentation, not a mapping of a signer/session/variant to each local MP4.",
        "",
        "## Documented facts",
        "",
        "- The local corpus text describes a sentence-level ISL corpus, approximately 700 fully annotated videos, 100 spoken-language sentences, seven signers, and organization by signer variants and time boundaries. It gives a corpus collection date of 2019-12-28.",
        "- The public Mendeley record gives the same broad counts and says video and spoken-language sentence details were mapped for access. It describes capture by a Canon DSLR and variation in angles, backgrounds, and lighting.",
        "- Signer-count details conflict: the local text says two native signers plus five student volunteers, while the public record says two native signers plus four student volunteers; both also state seven signers. This cannot be reconciled from the local files.",
        "- The local video workbook provides sentence text and file path only. It has no signer, session, variant, start-time, or end-time columns. Frame and word annotation files are label/path lists, not video-level signer/session manifests.",
        "",
        "## Directly observed evidence",
        "",
        f"- {len(video_rows)} distinct annotated MP4 paths were joined by normalized full path across the workbook matching report, video metadata audit, and decode audit. Path match results in the annotation report: {exact_mapped} exact relative-path matches, {normalized_path_mapped} normalized-path matches, and {invalid_entries} invalid/non-file annotation row. The additional {unmatched_actual_rows} report rows describe actual videos absent from the workbook and were excluded.",
        f"- Annotated video metadata: resolutions `{dict(resolution_counts)}`; codecs `{dict(codec_counts)}`; exact sentence labels `{len(sentence_counts)}`; sentence folders `{len(folder_counts)}`.",
        f"- Annotated-video counts per sentence label: `{dict(sorted(sentence_count_distribution.items()))}` (count-of-labels by videos-per-label). The detailed exact-label distribution is in `sentence_distribution.csv`.",
        "- Each annotated video is associated with an exact sentence string in the video workbook and a sentence folder. The exact string is retained; normalized comparison keys are informational only and do not merge spelling variants.",
        f"- Numeric frame subfolders observed under sentence-frame folders: `{', '.join(frame_numeric_names) or 'none'}`. They occur only in frame paths, have no documented legend, and are not joined to individual videos. They are not treated as signer IDs or video variants.",
        "- Video basenames include sentence-like text, shortened/descriptive text, and camera-style `MVI_####` patterns. Parenthesized filename numbers and basename patterns have no documented mapping to signer, session, or take. The inventory records these only as filename observations.",
        "",
        "## Grouping metadata availability",
        "",
        "| Grouping field | Availability for each annotated video | Evidence and limitation |",
        "|---|---|---|",
        "| Signer identity | Not available | Corpus documentation states signer counts, but no per-video signer ID or crosswalk is present. |",
        "| Recording session | Not available | A corpus-level date is documented; there is no per-video session ID, capture log, or session-to-file mapping. |",
        "| Recording variant/take | Not available | Filename suffixes and numeric frame folders exist, but no legend links them to take/variant identities. |",
        "| Sentence label | Available | The workbook maps each included path to a sentence string. The label is a target annotation, not evidence of signer/session independence. |",
        "| Sentence folder | Available | Folder name gives a class/container grouping; it is not a signer/session ID and cannot establish an independent split. |",
        "| Temporal boundaries | Not available per video in supplied annotations | Documentation mentions time boundaries, but no local per-video boundary file or fields were found in the supplied workbooks/CSV. |",
        "| Filename family | Observable but not authoritative | Text suffixes and `MVI` identifiers are descriptive clues only; their semantics are undocumented. |",
        "",
        "## Split feasibility",
        "",
        "### Signer-independent split",
        "",
        "**Not currently possible to construct or verify.** The corpus-level count of seven signers is not enough to group files. Any guessed signer assignment from numbered frame folders, attire, filenames, codec, or resolution would be unsupported and could place the same signer in train and test while falsely claiming independence.",
        "",
        "### Session-independent split",
        "",
        "**Not currently possible to construct or verify.** The corpus date is not a session identifier. There is no per-video recording-session ID or capture log. A random split could put videos from the same capture session or setup in all partitions.",
        "",
        "### Video-level random split",
        "",
        "**Technically possible, but not demonstrably leakage-safe.** Sentence labels and 492 mapped file paths support a video-level sampling procedure. Without signer/session/take grouping, closely related recordings or repeated captures of the same sentence could be split across training, validation, and test sets. Shared room, camera, signer, or capture conditions could inflate evaluation performance. No assignments have been created.",
        "",
        "A sentence-held-out split would answer a different task (generalization to unseen sentence classes) and would not solve signer/session leakage. For a sentence-recognition/translation benchmark, sentence labels generally need representation across partitions, while signer/session groups should be separated; the latter is not supported by current metadata.",
        "",
        "## Unknowns and hypotheses",
        "",
        "**Unknown:** Which signer appears in each video; whether files belong to one or multiple recording sessions; what parenthesized filename numbers mean; whether numeric frame subfolders correspond to signer variants; which local paths have temporal boundary annotations elsewhere; and how the local 492 mapped paths relate to the documented corpus total of 700.",
        "",
        "**Hypothesis only:** The phrase 'arranged based on signer variants and time boundaries' suggests that grouping/alignment information may have existed in a fuller release or sidecar annotation that is missing from this extracted copy. It does not establish that the local numbered frame folders are signer IDs or that the supplied 492-video workbook is group-complete.",
        "",
        "## Recommendation",
        "",
        "Do not create a claimed signer-independent or session-independent split from the current files. Request the original video-to-signer/session/variant mapping and any temporal-boundary sidecar from the dataset provider or source archive. Reconcile the 700 documented videos with the 687 local MP4s and the workbook's 492 mapped files. Until then, any video-level random split must be labeled exploratory and leakage risk must be disclosed; preserve grouped capture conditions where verifiable, but do not infer missing identities. The 195 unverified videos remain outside this inventory.",
        "",
        "No model was trained, no split assignments were generated, and no dataset files were modified.",
    ]
    (output / "split_feasibility_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Annotated videos inventoried: {len(inventory)}; exact sentence labels: {len(sentence_counts)}")
    print(f"Video count distribution by sentence: {dict(sorted(sentence_count_distribution.items()))}")
    print(f"Output: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

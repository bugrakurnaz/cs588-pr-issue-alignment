"""Build the canonical 194-pair RQ1 dataset from the original replication package.

Reads the two original files in ``data/original/`` (never modifies them) and writes, in the output folder:

* ``pairs_inputs.jsonl``   model-input fields only (one JSON object per pair)
* ``labels.csv``           ground-truth labels (final + both annotators)
* ``annotation_notes.csv`` annotator free-text rationales (label side, never a model input)
* ``metadata.csv``         evaluation / provenance metadata (merge status, groups, flags)
* ``manifest.json``        checksums, software versions, counts

``python -m src.rq1.build_dataset OUT``    build into OUT. ``scripts/prepare_dataset.py`` also compares the result with data/processed.
"""
from __future__ import annotations

import gzip
import io
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import openpyxl
import pandas as pd

from src.common.project import CLASSES, N_PAIRS, ORIGINAL, pair_id, sha256_bytes, sha256_file
from src.common.safe_unpickle import loads as safe_loads

XLSX, PKL = "Transformer_Labels.xlsx", "prefetched_data.pkl.gz"
# SHA-256 of both files as published in the figshare archive of the original study.
SOURCE_SHA256 = {
    XLSX: "754ad4e89b834e97aa255a1f56f535aadfe8c25289b7b54dcb0b2ac11c53d880",
    PKL: "ce3ca6129c9e057b950c56afe4cc0f2083e861712bc01a1604330c1ea1fc261e",
}

REPO = "huggingface/transformers"
# Rows whose PR/issue numbers are reversed in the spreadsheet. Documented in the
# original Azure_ML_lab.ipynb (prefetch_data): "These prs have been fetched in
# reverse in the excel sheet due to an error so we need to swap them".
# Keys are the (wrong) spreadsheet column-A values.
KNOWN_SWAPPED_XLSX_PR_IDS = {20055, 29475, 22222}
# Indices omitted from prompt2/prompt3 in the original study (largest diffs);
# hard-coded in the original analyze.ipynb as skip_indexes = {110, 191}.
HISTORICAL_SKIPPED_INDICES = {110, 191}


def read_sources():
    data = {}
    for name, digest in SOURCE_SHA256.items():
        if not (ORIGINAL / name).exists():
            raise FileNotFoundError(f"data/original/{name} is missing. DATA_AVAILABILITY.md explains where to download it.")
        data[name] = (ORIGINAL / name).read_bytes()
        if sha256_bytes(data[name]) != digest:
            raise RuntimeError(f"data/original/{name} is not the published file; refusing to build.")
    xlsx_bytes, pkl_gz_bytes = data[XLSX], data[PKL]
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes), data_only=False)
    ws = wb["PR Issue Pairs"]
    header = [c.value for c in ws[1]][:11]
    rows = [r[:11] for r in ws.iter_rows(min_row=2, max_row=1 + N_PAIRS, values_only=True)]
    df = safe_loads(gzip.decompress(pkl_gz_bytes))
    return header, rows, df


_DIFF_HEADER = re.compile(r"^diff --git a/(.+?) b/(.+)$")


def parse_changed_paths(diff: str) -> list[dict]:
    """Derive changed paths and change types from a unified git diff (deterministic)."""
    files: list[dict] = []
    cur = None
    for line in diff.split("\n"):
        m = _DIFF_HEADER.match(line)
        if m:
            cur = {"path": m.group(2), "old_path": m.group(1), "change_type": "modified", "binary": False}
            files.append(cur)
            continue
        if cur is None:
            continue
        if line.startswith("new file mode"):
            cur["change_type"] = "added"
        elif line.startswith("deleted file mode"):
            cur["change_type"] = "deleted"
        elif line.startswith("rename from") or line.startswith("similarity index"):
            cur["change_type"] = "renamed"
        elif line.startswith("Binary files") or line.startswith("GIT binary patch"):
            cur["binary"] = True
    for f in files:
        if f["old_path"] == f["path"]:
            del f["old_path"]
    return files


def connected_groups(pairs: list[tuple[int, int]]) -> list[int]:
    """Group pairs that share a PR or an issue (connected components)."""
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for pr, iss in pairs:
        a, b = find(f"pr{pr}"), find(f"is{iss}")
        if a != b:
            parent[a] = b
    roots = [find(f"pr{pr}") for pr, _ in pairs]
    order: dict[str, int] = {}
    for r in roots:
        order.setdefault(r, len(order))
    return [order[r] for r in roots]


def build(out: Path) -> dict:
    header, rows, df = read_sources()
    expected = ["PR ID", "Issue ID", "Merged/Unmerged", "Labels by Author 1", "Notes of Author 1", None,
                "Labels by Author 2", "Notes of Author 2", "Is Matching", "Final Label", "Final Notes"]
    if header != expected:
        raise RuntimeError(f"Unexpected spreadsheet header: {header}")
    if len(df) != N_PAIRS or len(rows) != N_PAIRS:
        raise RuntimeError("Expected 194 rows in both spreadsheet and prefetched data")

    records, labels, notes, meta = [], [], [], []
    pairs: list[tuple[int, int]] = []
    corrected_flags: list[bool] = []
    for i, r in enumerate(rows):
        x_pr, x_is = int(str(r[0]).strip()), int(str(r[1]).strip())
        p_pr, p_is = int(df.at[i, "pr_id"]), int(df.at[i, "issue_id"])
        corrected = False
        if (x_pr, x_is) != (p_pr, p_is):
            if x_pr in KNOWN_SWAPPED_XLSX_PR_IDS and (x_is, x_pr) == (p_pr, p_is):
                corrected = True
            else:
                raise RuntimeError(f"Row {i + 2}: spreadsheet ({x_pr},{x_is}) != prefetched ({p_pr},{p_is})")
        pairs.append((p_pr, p_is))
        corrected_flags.append(corrected)
    groups = connected_groups(pairs)
    group_sizes = Counter(groups)
    diff_owner: dict[str, list[int]] = defaultdict(list)
    for i in range(N_PAIRS):
        diff_owner[df.at[i, "diff"]].append(i)

    for i, r in enumerate(rows):
        pr, iss = pairs[i]
        pid = pair_id(pr, iss)
        final = str(r[9]).strip()
        a1, a2 = str(r[3]).strip(), str(r[6]).strip()
        for lab in (final, a1, a2):
            if lab not in CLASSES:
                raise RuntimeError(f"Row {i + 2}: unknown label {lab!r}")
        merge = str(r[2]).strip()
        if merge not in ("Merged", "Unmerged"):
            raise RuntimeError(f"Row {i + 2}: bad merge status {merge!r}")
        diff = df.at[i, "diff"]
        changed = parse_changed_paths(diff)
        records.append({
            "pair_id": pid,
            "repo": REPO,
            "pr_number": pr,
            "issue_number": iss,
            "issue_title": df.at[i, "issue_title"],
            "issue_body": df.at[i, "issue_description"],
            "pr_title": df.at[i, "pr_title"],
            "pr_body": df.at[i, "pr_description"],
            "diff": diff,
            "changed_paths": changed,
        })
        labels.append({
            "pair_id": pid,
            "label": final,
            "label_binary": "aligned" if final == "Exact" else "misaligned",
            "requirements_missing": int(final in ("Missing", "Missing and Tangling")),
            "unrelated_changes": int(final in ("Tangling", "Missing and Tangling")),
            "annotator1_label": a1,
            "annotator2_label": a2,
            "annotators_agree": int(a1.lower() == a2.lower()),
        })
        notes.append({
            "pair_id": pid,
            "annotator1_notes": r[4] or "",
            "annotator2_notes": r[7] or "",
            "final_notes": r[10] or "",
        })
        dups = [pair_id(*pairs[j]) for j in diff_owner[diff] if j != i]
        meta.append({
            "pair_id": pid,
            "source_index": i,
            "source_xlsx_row": i + 2,
            "pr_number": pr,
            "issue_number": iss,
            "merge_status": merge,
            "group_id": groups[i],
            "group_size": group_sizes[groups[i]],
            "id_order_corrected": int(corrected_flags[i]),
            "diff_chars": len(diff),
            "diff_lines": diff.count("\n") + (1 if diff and not diff.endswith("\n") else 0),
            "n_changed_files": len(changed),
            "empty_diff": int(not diff.strip()),
            "empty_issue_body": int(not (df.at[i, "issue_description"] or "").strip()),
            "empty_pr_body": int(not (df.at[i, "pr_description"] or "").strip()),
            "historical_prompt23_skipped": int(i in HISTORICAL_SKIPPED_INDICES),
            "identical_diff_with": ";".join(dups),
            "text_snapshot": "fetched_by_original_authors_date_unknown",
        })

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "pairs_inputs.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=False) + "\n")
    pd.DataFrame(labels).to_csv(out / "labels.csv", index=False, lineterminator="\n")
    pd.DataFrame(notes).to_csv(out / "annotation_notes.csv", index=False, lineterminator="\n")
    pd.DataFrame(meta).to_csv(out / "metadata.csv", index=False, lineterminator="\n")

    manifest = {
        "description": "194 PR-issue pairs from huggingface/transformers, built from the replication package of Isik et al.",
        "built_by": "src/rq1/build_dataset.py",
        "sources": {f"data/original/{n}": h for n, h in SOURCE_SHA256.items()},
        "outputs": {n: sha256_file(out / n) for n in ("annotation_notes.csv", "labels.csv", "metadata.csv", "pairs_inputs.jsonl")},
        "counts": {
            "pairs": len(records),
            "unique_prs": len({p for p, _ in pairs}),
            "unique_issues": len({s for _, s in pairs}),
            "groups": len(group_sizes),
            "label_distribution": dict(Counter(l["label"] for l in labels)),
            "merge_distribution": dict(Counter(m["merge_status"] for m in meta)),
        },
    }
    with open(out / "manifest.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return manifest


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print(json.dumps(build(Path(sys.argv[1]))["counts"], indent=2))

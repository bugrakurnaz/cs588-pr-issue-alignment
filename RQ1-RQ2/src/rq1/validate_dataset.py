"""Rebuild the dataset, the folds and the removal sets, and compare them with the archived files. Trains nothing.

``python -m src.rq1.validate_dataset``    writes results/rq1/dataset/{dataset_summary.json,dataset_checks.json} and label_by_merge.csv
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.common.project import CLASSES, EXPERIMENTS_CONFIG, PROCESSED, RQ1_RESULTS, sha256_file
from src.rq1.build_dataset import build
from src.rq1.leakage_scan import refs
from src.rq1.pipelines import INPUTS
from src.rq1.removal_control import PROTOCOL, SETS, define_sets
from src.rq1.splits import SPLITS, SPLITS_FILTERED, check_splits, leakage_pairs, load_labels_and_groups, load_splits, make_splits

OUT = RQ1_RESULTS / "dataset"
FILES = ["pairs_inputs.jsonl", "labels.csv", "annotation_notes.csv", "metadata.csv"]


def checks() -> dict[str, bool]:
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        build(Path(tmp))
        for name in FILES:
            out[f"{name} rebuilt from data/original is byte-identical"] = sha256_file(Path(tmp) / name) == sha256_file(PROCESSED / name)
    ids, y, groups = load_labels_and_groups()
    cv = json.loads((EXPERIMENTS_CONFIG / "baselines.json").read_text(encoding="utf-8"))["cv"]
    keep = ~pd.Series(ids).isin(leakage_pairs()).to_numpy()
    for folder, k in ((SPLITS, slice(None)), (SPLITS_FILTERED, keep)):
        outer, inner = load_splits(folder=folder)  # also compares both files with their saved checksums
        new_outer, new_inner = make_splits(ids[k], y[k], groups[k], cv["outer_k"], cv["inner_k"], cv["repeats"])
        out[f"{folder.name}: folds drawn again from the seeds are identical"] = outer.equals(new_outer) and inner.equals(new_inner)
        check_splits(outer, inner, ids[k], y[k], groups[k])  # stops if a group crosses a fold or a class is absent
        out[f"{folder.name}: no dependency group crosses a fold and every fold has all four classes"] = True
    stored, drawn = json.loads(SETS.read_text(encoding="utf-8")), define_sets(json.loads(PROTOCOL.read_text(encoding="utf-8")))
    out["the 21 removal sets drawn again from the seeds are identical"] = all(stored[k] == v for k, v in drawn.items())
    return out


def summary() -> tuple[dict, pd.DataFrame]:
    d = pd.read_csv(PROCESSED / "labels.csv").merge(pd.read_csv(PROCESSED / "metadata.csv", keep_default_na=False), on="pair_id", validate="one_to_one")
    table = pd.crosstab(d.label, d.merge_status).reindex(CLASSES)
    n = d.label.value_counts()
    records = [json.loads(x) for x in INPUTS.read_text(encoding="utf-8").split("\n") if x]
    return {
        "pairs": len(d), "unique_prs": int(d.pr_number.nunique()), "unique_issues": int(d.issue_number.nunique()), "dependency_groups": int(d.group_id.nunique()),
        "labels": {c: int(n[c]) for c in CLASSES}, "label_percent": {c: round(100 * n[c] / len(d), 2) for c in CLASSES},
        "merge_status": {k: int(v) for k, v in d.merge_status.value_counts().items()},
        "exact_percent_of_merged": round(100 * table.loc["Exact", "Merged"] / table.Merged.sum(), 2),
        "exact_percent_of_unmerged": round(100 * table.loc["Exact", "Unmerged"] / table.Unmerged.sum(), 2),
        "original_annotators": {"raw_agreement": round(float((d.annotator1_label == d.annotator2_label).mean()), 4),
                                "cohen_kappa": round(float(cohen_kappa_score(d.annotator1_label, d.annotator2_label)), 4)},
        "pairs_with_verified_later_text": len(leakage_pairs()),
        "pr_bodies_citing_a_later_number": sum(any(k > r["pr_number"] for k in refs(r["pr_body"])) for r in records),
    }, table


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (RQ1_RESULTS / "baselines").mkdir(parents=True, exist_ok=True)
    info, table = summary()
    table.to_csv(RQ1_RESULTS / "baselines" / "label_by_merge.csv", lineterminator="\n")
    result = checks()
    for name, data in (("dataset_summary", info), ("dataset_checks", result)):
        (OUT / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, ok in result.items():
        print("ok    " if ok else "FAILED", name)
    if not all(result.values()):
        raise RuntimeError("the dataset does not match the archive")


if __name__ == "__main__":
    main()

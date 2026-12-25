"""Heuristic leakage scan of the canonical dataset (read-only; no model training).

Writes results/rq1/baselines/leakage_scan.json. Every finding is a *candidate*
with an evidence string; the report (reports/LEAKAGE_AUDIT.md) states which
ones are verified.

Key verifiable signal: GitHub issue and PR numbers come from one increasing
sequence per repository. A reference ``#N`` (or a /pull/N or /issues/N URL)
with N > pr_number inside a text field means that text was written or edited
after the PR was opened, i.e. it was not available at PR-open time.

Run from the repository root:  ``python -m src.rq1.leakage_scan``
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from src.common.project import PROCESSED, ROOT, RQ1_RESULTS

PROC = PROCESSED
STATS = RQ1_RESULTS / "baselines"

REF = re.compile(r"(?:(?<![\w/&])#(\d{2,6})\b)|(?:github\.com/huggingface/transformers/(?:pull|issues)/(\d{2,6}))")
EDIT_MARKERS = re.compile(r"(?im)^\s*(?:\*\*|__)?(edit|edited|update|updated|upd)\b\s*[:\-\]]")
LABEL_WORDS = re.compile(r"(?i)\btangl\w*|\bmissing and tangling\b|\balignment label\b")
MERGE_WORDS = re.compile(r"(?i)\b(merged|closing (?:this|in favou?r)|superseded|closed in favou?r|lgtm|approved)\b")
WIP = re.compile(r"(?i)\[\s*wip\s*\]|\bwip\b|\bdraft\b")
TEXT_FIELDS = ["issue_title", "issue_body", "pr_title", "pr_body"]


def refs(text: str) -> list[int]:
    out = []
    for a, b in REF.findall(text or ""):
        out.append(int(a or b))
    return out


def main() -> None:
    inputs = [json.loads(l) for l in open(PROC / "pairs_inputs.jsonl", encoding="utf-8")]
    labels = pd.read_csv(PROC / "labels.csv").set_index("pair_id")
    meta = pd.read_csv(PROC / "metadata.csv", keep_default_na=False).set_index("pair_id")
    res: dict = {"n_pairs": len(inputs)}

    # 1. Fields present in model inputs (should contain no label / outcome fields)
    keys = Counter(k for r in inputs for k in r)
    res["input_fields"] = sorted(keys)
    forbidden = {"label", "label_binary", "merge_status", "merged", "final_label", "annotator1_label",
                 "annotator2_label", "prediction", "final_prediction", "notes"}
    res["forbidden_fields_in_inputs"] = sorted(forbidden & set(keys))

    # 2. Post-PR references in text fields
    post = {f: [] for f in TEXT_FIELDS}
    self_ref_issue_body = []
    for r in inputs:
        pr = r["pr_number"]
        for f in TEXT_FIELDS:
            later = sorted({n for n in refs(r[f]) if n > pr})
            if later:
                post[f].append({"pair_id": r["pair_id"], "pr_number": pr, "later_refs": later[:10]})
        if pr in refs(r["issue_body"]) or pr in refs(r["issue_title"]):
            self_ref_issue_body.append(r["pair_id"])
    res["post_pr_number_references"] = {f: {"n_pairs": len(v), "cases": v} for f, v in post.items()}
    res["issue_text_mentions_linked_pr_number"] = self_ref_issue_body

    # 3. Explicit edit markers ("EDIT:", "Update:") in issue / PR bodies
    res["edit_markers"] = {
        f: [r["pair_id"] for r in inputs if EDIT_MARKERS.search(r[f] or "")] for f in ("issue_body", "pr_body")}

    # 4. Label vocabulary and merge/review vocabulary in model inputs
    res["label_vocabulary_in_text"] = {
        f: [r["pair_id"] for r in inputs if LABEL_WORDS.search(r[f] or "")] for f in TEXT_FIELDS}
    res["label_vocabulary_in_diff_pairs"] = [r["pair_id"] for r in inputs if LABEL_WORDS.search(r["diff"])]
    res["merge_review_vocabulary_in_text"] = {
        f: [r["pair_id"] for r in inputs if MERGE_WORDS.search(r[f] or "")] for f in ("pr_title", "pr_body")}
    wip = [r["pair_id"] for r in inputs if WIP.search(r["pr_title"] or "")]
    res["wip_or_draft_in_pr_title"] = {
        "pairs": wip,
        "merge_status_counts": Counter(meta.loc[wip, "merge_status"]),
        "label_counts": Counter(labels.loc[wip, "label"]),
    }

    # 5. Overlap that would leak across CV folds if not grouped
    res["shared_pr_or_issue_groups"] = {
        int(g): sub.index.tolist() for g, sub in meta.groupby("group_id") if len(sub) > 1}
    res["identical_diff_pairs"] = sorted({tuple(sorted([p, q])) for p, q in meta["identical_diff_with"].items() if q})
    bodies = Counter((r["issue_body"] or "").strip() for r in inputs if (r["issue_body"] or "").strip())
    res["identical_nonempty_issue_bodies_across_distinct_issues"] = sum(
        1 for b, n in bodies.items() if n > 1 and len({r["issue_number"] for r in inputs if (r["issue_body"] or "").strip() == b}) > 1)

    # 6. Text-snapshot timing: only one snapshot exists, fetch date not recorded
    res["text_snapshot"] = sorted(set(meta["text_snapshot"]))

    STATS.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(STATS / "leakage_scan.json", "w"), indent=2, default=lambda o: dict(o) if isinstance(o, Counter) else str(o))
    summary = {
        "forbidden_fields_in_inputs": res["forbidden_fields_in_inputs"],
        "post_pr_refs": {f: v["n_pairs"] for f, v in res["post_pr_number_references"].items()},
        "issue_text_mentions_linked_pr": len(self_ref_issue_body),
        "edit_markers": {k: len(v) for k, v in res["edit_markers"].items()},
        "label_vocab": {k: len(v) for k, v in res["label_vocabulary_in_text"].items()},
        "label_vocab_diff": len(res["label_vocabulary_in_diff_pairs"]),
        "merge_vocab": {k: len(v) for k, v in res["merge_review_vocabulary_in_text"].items()},
        "wip": len(wip),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Stage B: score the merged, locked predictions for RQ2. **Omid runs this**, because it needs the ground truth.

    python -m src.evaluate_rq2 --merged MERGED_LLM_PREDICTIONS.zip --sha256 HASH \\
        --labels labels.csv --groups metadata.csv --out OUTPUT_FOLDER [--without NAME=pairs.csv ...]

``--labels`` needs the columns pair_id and label, and ``--groups`` needs pair_id and group_id. ``--without`` repeats
the analysis without a list of pairs. The output has aggregated numbers only. No label, pair id or per-pair
correctness is written, so it can go to Nima. ``RQ2_STAGE_B_RESULTS.zip`` in the output folder is the file to send.

Rules come from ``configs/rq2_analysis.json`` and the primary test from ``group_approval.json``, both frozen before the runs.
"""
from __future__ import annotations

import argparse
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src import report
from src.common import CLASSES, PACKAGE, Stop, load_manifest, now, sha256_file, slug, write_json
from src.importer_check import RUN_KEYS, outcome_counts
from src.inference import (bootstrap_scores, cell_indicators, group_weights, holm, lacks_a_class, percentile_ci, permutation_test,
                           stratified_weights)
from src.merge import load_runs, read_merged
from src.metrics import COLUMNS, count_matrix, scores

SUMMARY = ["macro_f1", "weighted_f1", "accuracy", "balanced_accuracy", "coverage"] + [
    f"misalignment_{m}_{c}" for c in ("conservative", "covered_only") for m in ("precision", "recall", "f1")]
METRICS = SUMMARY + [f"{m}[{c}]" for m in ("precision", "recall", "f1") for c in CLASSES]


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """(only a correct, only b correct, two-sided exact p)."""
    n10, n01 = int((a & ~b).sum()), int((b & ~a).sum())
    n = n10 + n01
    tail = sum(math.comb(n, k) for k in range(min(n10, n01) + 1))
    return n10, n01, min(1.0, 2 * tail / 2 ** n)


def analyse(ids, y, groups, registry: list[dict], runs: dict, rules: dict, subset: str, primary: str) -> dict[str, pd.DataFrame]:
    """All tables for one set of pairs. Descriptive subsets get intervals but no p-values, as in RQ1."""
    keys = [tuple(c[k] for k in RUN_KEYS) for c in registry]
    preds = {}
    for k in keys:
        if k in runs:
            labels = runs[k].set_index("pair_id").label.to_dict()
            preds[k] = np.array([labels.get(p) for p in ids], dtype=object)  # None = no row, counted as wrong
    names = {k: {"model_version": k[1], "condition": k[2]} for k in keys}
    cells = {k: cell_indicators(y, p) for k, p in preds.items()}
    point = {k: {m: float(v) for m, v in scores(c.sum(0).reshape(4, 5)).items()} for k, c in cells.items()}
    note = {"subset": subset, "n": len(y)}

    metrics = pd.DataFrame([{**note, **names[k], **{m: s[m] for m in METRICS},
                             "classes_never_predicted": "; ".join(c for c in CLASSES if not (preds[k] == c).any())} for k, s in point.items()])
    matrices = pd.concat([pd.DataFrame(count_matrix(y, p), index=pd.Index(CLASSES, name="truth"), columns=COLUMNS).reset_index()
                         .assign(**note, **names[k]) for k, p in preds.items()], ignore_index=True)

    per_class = pd.DataFrame([{**note, **names[k], "class": c, **{m: s[f"{m}[{c}]"] for m in ("precision", "recall", "f1")},
                               "support": int((y == c).sum())} for k, s in point.items() for c in CLASSES])

    models = list(dict.fromkeys(k[:2] for k in keys))
    contrasts = []
    for m in models:
        for c in rules["contrasts"]:
            a, b = (next((k for k in keys if k[:2] == m and k[2] == c[side]), None) for side in "ab")
            if a is None or b is None:
                raise Stop(f"{m[1]}: a prompt condition is not registered")
            contrasts.append((m, c, a, b))

    boot_rules, rows = rules["bootstrap"], []
    weights = {"pair_stratified": stratified_weights(y, boot_rules["resamples"], boot_rules["pair_seed"]),
               "dependency_group": group_weights(groups, boot_rules["resamples"], boot_rules["group_seed"])}
    for kind, w in weights.items():
        boot, absent = bootstrap_scores(cells, w), int(lacks_a_class(y, w).sum())
        todo = [(names[k] | {"contrast": ""}, point[k], boot[k], None, None) for k in preds]
        todo += [({"model_version": m[1], "condition": "", "contrast": f"{c['a']} - {c['b']}"}, point[a], boot[a], point[b], boot[b])
                 for m, c, a, b in contrasts if a in preds and b in preds]
        for label, p1, b1, p0, b0 in todo:
            for metric in METRICS:
                est, x = p1[metric], b1[metric]
                if p0 is not None:
                    est, x = est - p0[metric], x - b0[metric]
                lo, hi = percentile_ci(x)
                rows.append({**note, "bootstrap": kind, **label, "metric": metric, "estimate": est, "ci_low": lo, "ci_high": hi,
                             "resamples": len(w), "resamples_lacking_a_class": absent})
    intervals = pd.DataFrame(rows)

    tables = {"rq2_metrics": metrics, "rq2_per_class": per_class, "rq2_confusion_matrices": matrices, "rq2_confidence_intervals": intervals}
    if subset in rules["descriptive_subsets"]:
        return tables
    t, rows = rules["permutation"], []
    for m, c, a, b in contrasts:
        row = {**note, "model_version": m[1], "contrast": f"{c['a']} - {c['b']}", "part_of_h2": c["h2"], "delivered": a in preds and b in preds,
               "macro_f1_difference": np.nan, "accuracy_difference": np.nan, "only_first_correct": np.nan, "only_second_correct": np.nan,
               "primary_test": primary, "p_mcnemar": 1.0, "p_accuracy_group_level": 1.0, "p_macro_f1_pair_level": 1.0, "p_macro_f1_group_level": 1.0}
        if row["delivered"]:
            n10, n01, p = mcnemar_exact(preds[a] == y, preds[b] == y)
            d, p_pair = permutation_test(cells[a], cells[b], t["permutations"], t["pair_seed"], metric=rules["metric"])
            _, p_group = permutation_test(cells[a], cells[b], t["permutations"], t["group_seed"], groups, rules["metric"])
            acc, p_acc = permutation_test(cells[a], cells[b], t["permutations"], t["group_seed"], groups, "accuracy")
            row |= {"macro_f1_difference": d, "accuracy_difference": acc, "only_first_correct": n10, "only_second_correct": n01, "p_mcnemar": p,
                    "p_accuracy_group_level": p_acc, "p_macro_f1_pair_level": p_pair, "p_macro_f1_group_level": p_group}
        rows.append(row)
    tests = pd.DataFrame(rows)
    tests["family_size"] = len(tests)
    for p in ("p_mcnemar", "p_accuracy_group_level", "p_macro_f1_pair_level", "p_macro_f1_group_level"):
        tests[p.replace("p_", "p_holm_", 1)] = holm(tests[p])
    column = {"mcnemar": "p_holm_mcnemar", "macro_f1_permutation": "p_holm_macro_f1_pair_level"}[primary]
    tests["p_holm_primary"] = tests[column]
    ci = intervals[(intervals.bootstrap == "pair_stratified") & (intervals.metric == "macro_f1") & (intervals.contrast != "")]
    tests = tests.merge(ci[["model_version", "contrast", "ci_low", "ci_high"]].rename(columns={"ci_low": "macro_f1_ci_low", "ci_high": "macro_f1_ci_high"}),
                        on=["model_version", "contrast"], how="left", validate="one_to_one")
    return {**tables, "rq2_prompt_comparisons": tests}


def repeatability(deliveries: dict, truth: dict, repetitions: int) -> tuple[pd.DataFrame, str]:
    runs = {k: v for d in deliveries.values() for k, v in load_runs(d["files"], "repeatability").items()}
    if not runs:
        return pd.DataFrame(), "not completed"
    rows = []
    for key in dict.fromkeys(k[:3] for k in runs):
        reps = [runs[k].set_index("pair_id").label for k in sorted(runs) if k[:3] == key]
        ids = sorted(reps[0].index)
        if any(sorted(r.index) != ids for r in reps):
            raise Stop("the repetitions do not cover the same pairs")
        table = np.array([r.loc[ids] for r in reps])
        y = np.array([truth[p] for p in ids])
        f1 = [float(scores(count_matrix(y, r))["macro_f1"]) for r in table]
        rows.append({"model_version": key[1], "condition": key[2], "pairs": len(ids), "repetitions": len(reps),
                     "share_all_identical": float((table == table[0]).all(0).mean()),
                     "mean_pairwise_agreement": float(np.mean([(a == b).mean() for a, b in combinations(table, 2)])) if len(table) > 1 else np.nan,
                     "macro_f1_min": min(f1), "macro_f1_max": max(f1), "macro_f1_range": max(f1) - min(f1)})
    complete = all(r["repetitions"] == repetitions for r in rows) and len(rows) == 3 * len(deliveries)
    return pd.DataFrame(rows), "completed" if complete else "incomplete"


def evaluate(merged: Path, registered: str, labels: Path, groups: Path, out: Path, without: dict[str, Path] | None = None) -> dict:
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise Stop("the output folder is not empty")
    d = read_merged(Path(merged), registered)
    first = d["deliveries"]["openai"]
    rules_file = (PACKAGE / "configs" / "rq2_analysis.json").read_bytes()
    if first["files"]["configs/rq2_analysis.json"] != rules_file:
        raise Stop("configs/rq2_analysis.json here is not the version frozen before the runs")
    rules, primary = json.loads(rules_file), first["registration"]["rq2_primary_test"]
    truth = pd.read_csv(labels, dtype=str).set_index("pair_id").label
    group = pd.read_csv(groups, dtype=str).set_index("pair_id").group_id
    ids = np.array([m["pair_id"] for m in load_manifest()])
    if set(truth.index) != set(ids) or set(group.index) != set(ids) or not truth.isin(CLASSES).all():
        raise Stop("labels and groups must cover exactly the 194 canonical pairs")
    # The order of the RQ1 label file, so that the bootstrap draws are the same pairs as in RQ1.
    ids = truth.index.to_numpy()
    y, g = truth.to_numpy(), group.loc[ids].to_numpy()
    if group.str.isdigit().all():
        g = g.astype(int)
    registry, runs = d["configurations"], d["runs"]

    subsets = {"all_pairs": np.ones(len(ids), bool)}
    for name, column, value in (("common_full_input", "truncation_status", "none"), ("common_answered", "outcome", "answered")):
        subsets[name] = np.logical_and.reduce([np.isin(ids, r.pair_id[r[column] == value]) for r in runs.values()])
    for name, path in (without or {}).items():
        drop = set(pd.read_csv(path, dtype=str).pair_id)
        if not drop or drop - set(ids):
            raise Stop(f"--without {name}: empty list or unknown pairs")
        subsets[f"without_{slug(name)}"] = ~np.isin(ids, list(drop))
    parts = [analyse(ids[k], y[k], g[k], registry, runs, rules, n, primary) for n, k in subsets.items() if k.sum() > 1]
    tables = {t: pd.concat([p[t] for p in parts if t in p], ignore_index=True) for t in parts[0]}
    tables["rq2_coverage"] = pd.DataFrame([{"model_version": k[1], "condition": k[2], **outcome_counts(r, len(ids)),
                                            "coverage": float((r.outcome == "answered").mean()),
                                            "abstention_rate": float((r.outcome == "abstained").mean()),
                                            "invalid_response_rate": float((r.outcome == "rejected").mean()),
                                            "rejected_because_refused": int((r.response_status == "refused").sum()),
                                            "rejected_because_incomplete": int((r.response_status == "incomplete").sum()),
                                            "retried_pairs": int((r.n_attempts > 1).sum())} for k, r in runs.items()])
    tables["rq2_cost_and_latency"] = pd.DataFrame([
        {"model_version": k[1], "condition": k[2], "quantity": q, "n_recorded": len(v), "median": v.median(), "q1": v.quantile(0.25),
         "q3": v.quantile(0.75), "total": v.sum(), "n_unknown": len(r) - len(v)}
        for k, r in runs.items() for q in ("latency_s", "input_tokens", "output_tokens", "cost_usd") for v in [pd.to_numeric(r[q]).dropna()]])
    shared = json.loads(first["files"]["configs/shared_protocol.json"])
    rep, rep_status = repeatability(d["deliveries"], truth.to_dict(), shared["repeatability"]["repetitions"])
    if len(rep):
        tables["rq2_repeatability"] = rep

    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False, lineterminator="\n", float_format="%.6f")
    report.build(out)  # figures and LaTeX tables, made from the CSV files only
    manifest = {"evaluated_utc": now(), "merged_sha256": registered.lower(), "archives": d["report"]["archives"], "labels_sha256": sha256_file(labels),
                "primary_test": primary, "rules": rules, "primary_analysis": "all 194 pairs", "subsets": {k: int(v.sum()) for k, v in subsets.items()},
                "repeatability": rep_status, "conditional_on": "the locked predictions; the intervals do not cover repeated sampling of the models",
                "outputs": {p.name: sha256_file(p) for p in sorted(out.iterdir())}}
    write_json(out / "evaluation_manifest.json", manifest)
    from src.export import _zip
    _zip(out / "RQ2_STAGE_B_RESULTS.zip", "RQ2_STAGE_B_RESULTS", {p.name: p.read_bytes() for p in sorted(out.iterdir())})
    return tables


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--merged", "--labels", "--groups", "--out"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--without", action="append", default=[], metavar="NAME=FILE")
    a = ap.parse_args()
    try:
        tables = evaluate(a.merged, a.sha256, a.labels, a.groups, a.out, {n: Path(p) for n, p in (w.split("=", 1) for w in a.without)})
    except (Stop, ValueError) as e:
        raise SystemExit(f"STOPPED: {e}") from None
    print(tables["rq2_prompt_comparisons"].to_string(index=False))


if __name__ == "__main__":
    main()

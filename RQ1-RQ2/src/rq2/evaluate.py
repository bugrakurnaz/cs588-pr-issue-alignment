"""RQ2: compare the three prompts within each model on the archived answers. Makes no LLM call.

``python -m src.rq2.evaluate``    writes results/rq2/*.csv, tables/rq2/rq2_tables.tex and figures/rq2/

``analyse`` is the frozen Stage B code of the project, unchanged. The rules come from ``configs/experiments/rq2_analysis.json``.
The primary test (paired permutation test on macro-F1) was fixed in ``configs/experiments/group_approval.json`` before scoring.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.common.inference import (bootstrap_scores, cell_indicators, group_weights, holm, lacks_a_class, mcnemar_exact, percentile_ci,
                                  permutation_test, stratified_weights)
from src.common.llm_runs import RUN_KEYS, load_all, outcome_counts
from src.common.metrics import COLUMNS, count_matrix, scores
from src.common.project import CLASSES, EXPERIMENTS_CONFIG, PROCESSED, RQ2_RESULTS
from src.rq1.splits import load_labels_and_groups
from src.rq2 import report

SUMMARY = ["macro_f1", "weighted_f1", "accuracy", "balanced_accuracy", "coverage"] + [
    f"misalignment_{m}_{c}" for c in ("conservative", "covered_only") for m in ("precision", "recall", "f1")]
METRICS = SUMMARY + [f"{m}[{c}]" for m in ("precision", "recall", "f1") for c in CLASSES]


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
                raise RuntimeError(f"{m[1]}: a prompt condition is not registered")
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


def false_alarms(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Pairs whose true label is Exact and that a model called misaligned, from the confusion matrices on all pairs."""
    cm = tables["rq2_confusion_matrices"]
    cm = cm[(cm.subset == "all_pairs") & (cm.truth == "Exact")]
    rows = []
    for r in cm.to_dict("records"):
        n, alarms = sum(r[c] for c in COLUMNS), sum(r[c] for c in CLASSES[1:])
        rows.append({"model_version": r["model_version"], "condition": r["condition"], "exact_pairs": n, "false_alarms": alarms,
                     "false_alarm_rate": alarms / n, **{f"called_{c.lower().replace(' ', '_')}": r[c] for c in CLASSES[1:]}})
    return pd.DataFrame(rows)


def main() -> None:
    rules = json.loads((EXPERIMENTS_CONFIG / "rq2_analysis.json").read_text(encoding="utf-8"))
    primary = json.loads((EXPERIMENTS_CONFIG / "group_approval.json").read_text(encoding="utf-8"))["choices"]["rq2_primary_test"]
    registry = json.loads((EXPERIMENTS_CONFIG / "evaluation.json").read_text(encoding="utf-8"))["comparison_families"]["llm_vs_baseline"]["llm_configurations"]
    ids, y, g = load_labels_and_groups()
    runs = {k: d for k, d in load_all().groupby(RUN_KEYS)}
    if set(runs) != {tuple(c[k] for k in RUN_KEYS) for c in registry}:
        raise RuntimeError("the archived runs are not the six registered configurations")

    subsets = {"all_pairs": np.ones(len(ids), bool)}
    for name, column, value in (("common_full_input", "truncation_status", "none"), ("common_answered", "outcome", "answered")):
        subsets[name] = np.logical_and.reduce([np.isin(ids, r.pair_id[r[column] == value]) for r in runs.values()])
    later = pd.read_csv(PROCESSED / "flags" / "temporal_leakage_evidence.csv", dtype=str).pair_id
    subsets["without_later_text"] = ~np.isin(ids, later)
    parts = [analyse(ids[k], y[k], g[k], registry, runs, rules, n, primary) for n, k in subsets.items()]
    tables = {t: pd.concat([p[t] for p in parts if t in p], ignore_index=True) for t in parts[0]}
    tables["rq2_coverage"] = pd.DataFrame([{"model_version": k[1], "condition": k[2], **outcome_counts(r, len(ids)),
                                            "coverage": float((r.outcome == "answered").mean()),
                                            "abstention_rate": float((r.outcome == "abstained").mean()),
                                            "invalid_response_rate": float((r.outcome == "rejected").mean()),
                                            "rejected_because_refused": int((r.response_status == "refused").sum()),
                                            "rejected_because_incomplete": int((r.response_status == "incomplete").sum()),
                                            "retried_pairs": int((r.n_attempts.astype(int) > 1).sum())} for k, r in runs.items()])
    tables["rq2_cost_and_latency"] = pd.DataFrame([
        {"model_version": k[1], "condition": k[2], "quantity": q, "n_recorded": len(v), "median": v.median(), "q1": v.quantile(0.25),
         "q3": v.quantile(0.75), "total": v.sum(), "n_unknown": len(r) - len(v)}
        for k, r in runs.items() for q in ("latency_s", "input_tokens", "output_tokens", "cost_usd") for v in [pd.to_numeric(r[q]).dropna()]])
    tables["rq2_false_alarms"] = false_alarms(tables)
    RQ2_RESULTS.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(RQ2_RESULTS / f"{name}.csv", index=False, lineterminator="\n", float_format="%.6f")
    report.build(RQ2_RESULTS)
    print(tables["rq2_prompt_comparisons"].query("subset == 'all_pairs'")[
        ["model_version", "contrast", "macro_f1_difference", "p_holm_primary", "accuracy_difference", "p_holm_mcnemar"]].to_string(index=False))


if __name__ == "__main__":
    main()

"""Turn the saved out-of-fold predictions into result tables, intervals and tests.

Reads only saved predictions, splits and labels; it trains nothing.
Run from the repository root:  ``python -m src.rq1.analyze_baselines``
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.rq1.nested_cv import EXPERIMENTS
from src.rq1.pipelines import SYSTEMS
from src.common.project import CLASSES, EXPERIMENTS_CONFIG, ROOT, RQ1_RESULTS
from src.common.metrics import COLUMNS, compute_metrics, count_matrix, scores
from src.common.predictions_io import load_predictions
from src.rq1.splits import SPLITS, leakage_pairs, load_labels_and_groups, load_splits
from src.common.inference import (bootstrap_scores, cell_indicators, group_weights, holm, lacks_a_class,
                                      percentile_ci, permutation_test, stratified_weights)

TABLES, STATS = RQ1_RESULTS / "baselines", RQ1_RESULTS / "baselines"
REPEATS = range(10)
SUMMARY = ["macro_f1", "weighted_f1", "accuracy", "balanced_accuracy", "coverage"] + [
    f"misalignment_{m}_{c}" for c in ("conservative", "covered_only") for m in ("precision", "recall", "f1")]


def load(experiment: str, ids: list[str]) -> dict[tuple[str, int], np.ndarray]:
    root = EXPERIMENTS[experiment][2]
    out = {}
    for s in SYSTEMS:
        for r in REPEATS:
            df, rep = load_predictions(root / s / f"oof_repeat{r}.csv", ids)
            if any(rep.missing_pairs.values()):
                raise RuntimeError(f"{experiment}/{s}/repeat{r} is incomplete")
            out[s, r] = df.set_index("pair_id").predicted_label.reindex(ids).to_numpy()
    return out


def write(df: pd.DataFrame, name: str, folder=TABLES) -> None:
    df.to_csv(folder / name, index=False, lineterminator="\n", float_format="%.6f")


def metric_rows(preds: dict, y, **extra) -> pd.DataFrame:
    rows = []
    for (s, r), p in preds.items():
        m = compute_metrics(y, p)
        rows.append({**extra, "system": s, "repeat": r, "is_primary": r == 0, "n": m["n"],
                     **{k: m[k] for k in SUMMARY}, **{f"f1[{c}]": m[f"f1[{c}]"] for c in CLASSES},
                     "classes_never_predicted": "; ".join(m["classes_never_predicted"])})
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    cols = SUMMARY + [f"f1[{c}]" for c in CLASSES]
    g = df.groupby(by, sort=False)[cols]
    long = pd.concat({k: g.agg(k).stack() for k in ("mean", "std", "min", "max")}, axis=1).reset_index()
    return long.rename(columns={f"level_{len(by)}": "metric", "std": "sd"})


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((EXPERIMENTS_CONFIG / "evaluation.json").read_text())
    ids, y, groups = load_labels_and_groups()
    preds = load("primary", ids.tolist())
    primary = {s: preds[s, 0] for s in SYSTEMS}

    # ---------- metrics ----------
    repeats = metric_rows(preds, y)
    write(repeats, "baseline_repeat_metrics.csv")
    write(summarise(repeats, ["system"]), "baseline_repeat_summary.csv")
    write(repeats[repeats.is_primary].drop(columns=["is_primary"]), "baseline_primary_metrics.csv")
    rows = []
    for (s, r), p in preds.items():
        m = compute_metrics(y, p)
        rows += [{"system": s, "repeat": r, "is_primary": r == 0, "class": c, "precision": m[f"precision[{c}]"],
                  "recall": m[f"recall[{c}]"], "f1": m[f"f1[{c}]"], "support": int((y == c).sum()),
                  "n_predicted": int((p == c).sum())} for c in CLASSES]
    write(pd.DataFrame(rows), "baseline_per_class_metrics.csv")
    for s, p in primary.items():
        cm = pd.DataFrame(count_matrix(y, p), index=pd.Index(CLASSES, name="truth"), columns=COLUMNS)
        cm.to_csv(TABLES / f"confusion_matrix_{s}.csv", lineterminator="\n")

    # ---------- hyperparameters and splits ----------
    rows = []
    for s in SYSTEMS:
        for x in json.loads((EXPERIMENTS["primary"][2] / s / "selected_params.json").read_text()):
            p = x["params"]
            rows.append({"system": s, "repeat": x["repeat"], "outer_fold": x["outer_fold"], "C": p.get("C"),
                         "ngram_range": "-".join(map(str, p["ngram_range"])) if p else "", "min_df": p.get("min_df"),
                         "class_weight": str(p.get("class_weight")) if p else "", "inner_macro_f1": x["inner_macro_f1"],
                         "n_configs_tied_for_best": x["n_configs_tied_for_best"],
                         "n_warnings": sum(x["warnings"].values()),
                         "n_convergence_warnings": sum(v for k, v in x["warnings"].items() if "Convergence" in k),
                         "seconds": x["seconds"]})
    write(pd.DataFrame(rows), "baseline_selected_hyperparameters.csv")
    outer, inner = load_splits(folder=SPLITS)
    wide = inner.pivot(index=["repeat", "pair_id"], columns="outer_fold", values="inner_fold").add_prefix("inner_fold_when_outer_test_is_")
    a = outer.merge(wide.reset_index(), on=["repeat", "pair_id"], how="left")
    a.insert(2, "group_id", a.pair_id.map(dict(zip(ids, groups))))
    for c in wide.columns:
        a[c] = a[c].astype("Int64")  # empty = the pair is in that outer test fold
    write(a, "cv_split_assignments.csv")

    # ---------- bootstrap ----------
    pairs = [tuple(p) for p in cfg["comparison_families"]["baseline_vs_baseline"]]
    cells = {s: cell_indicators(y, p) for s, p in primary.items()}
    b, metrics = cfg["bootstrap"], SUMMARY + [f"f1[{c}]" for c in CLASSES]
    weights = {"pair_stratified": stratified_weights(y, b["resamples"], b["primary"]["seed"]),
               "dependency_group": group_weights(groups, b["resamples"], b["sensitivity"]["seed"])}
    rows, absent_info = [], {}
    for kind, w in weights.items():
        boot, absent = bootstrap_scores(cells, w), lacks_a_class(y, w)
        absent_info[kind] = int(absent.sum())
        point = {s: scores(c.sum(0).reshape(4, 5)) for s, c in cells.items()}
        targets = [(s, "system", point[s], boot[s]) for s in SYSTEMS] + [
            (f"{p} - {q}", "difference", {k: point[p][k] - point[q][k] for k in metrics},
             {k: boot[p][k] - boot[q][k] for k in metrics}) for p, q in pairs]
        for name, what, pt, bt in targets:
            for k in metrics:
                (lo, hi), (lo2, hi2) = percentile_ci(bt[k]), percentile_ci(bt[k][~absent])
                rows.append({"bootstrap": kind, "type": what, "target": name, "metric": k, "estimate": float(pt[k]),
                             "ci_low": lo, "ci_high": hi, "resamples": len(w), "resamples_lacking_a_class": int(absent.sum()),
                             "ci_low_all_classes_present": lo2, "ci_high_all_classes_present": hi2})
    write(pd.DataFrame(rows), "baseline_confidence_intervals.csv")

    # ---------- permutation tests + Holm ----------
    pt = cfg["permutation"]
    rows = []
    for p, q in pairs:
        d, p_pair = permutation_test(cells[p], cells[q], pt["permutations"], pt["primary"]["seed"])
        _, p_group = permutation_test(cells[p], cells[q], pt["permutations"], pt["sensitivity"]["seed"], groups)
        rows.append({"family": "baseline_vs_baseline", "system_a": p, "system_b": q, "macro_f1_difference": d,
                     "p_pair_level": p_pair, "p_group_level": p_group})
    comp = pd.DataFrame(rows)
    comp["p_holm_pair_level"], comp["p_holm_group_level"] = holm(comp.p_pair_level), holm(comp.p_group_level)
    write(comp, "baseline_comparisons.csv", STATS)

    # ---------- sensitivity analyses ----------
    keep = ~np.isin(ids, list(leakage_pairs()))
    retrained = load("filtered_corpus", ids[keep].tolist())
    leak = pd.concat([metric_rows(preds, y, analysis="all_194_pairs"),
                      metric_rows({k: v[keep] for k, v in preds.items()}, y[keep], analysis="rescored_without_9_pairs"),
                      metric_rows(retrained, y[keep], analysis="retrained_without_9_pairs")])
    write(leak, "leakage_sensitivity_metrics.csv")
    write(summarise(leak, ["analysis", "system"]), "leakage_sensitivity_summary.csv")
    masked_preds = load("masked_ids", ids.tolist())
    masked = pd.concat([metric_rows(preds, y, analysis="identifiers_kept"),
                        metric_rows(masked_preds, y, analysis="identifiers_masked")])
    masked["predictions_changed_by_masking"] = [
        0 if a == "identifiers_kept" else int((preds[s, r] != masked_preds[s, r]).sum())
        for a, s, r in zip(masked.analysis, masked.system, masked["repeat"])]
    write(masked, "masked_identifier_sensitivity_metrics.csv")
    write(summarise(masked, ["analysis", "system"]), "masked_identifier_sensitivity_summary.csv")

    (STATS / "inference_summary.json").write_text(json.dumps({
        "conditional_on": "fixed repeat-0 out-of-fold predictions; not retraining uncertainty",
        "resamples_lacking_a_class": absent_info, "resamples": b["resamples"], "permutations": pt["permutations"],
        "comparisons": comp.to_dict("records")}, indent=2) + "\n")
    print("Baseline tables written to results/rq1/baselines.")


if __name__ == "__main__":
    main()

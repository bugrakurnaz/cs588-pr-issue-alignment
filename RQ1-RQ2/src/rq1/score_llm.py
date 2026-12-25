"""Score the six archived LLM configurations against the three primary baselines (RQ1). Makes no LLM call.

``python -m src.rq1.score_llm``

This is the project's scoring code. Labels are derived again from the raw answers (``src/common/llm_runs.py``).
Three things that only served the project's own workflow are left out: the approval gates, the import of new
deliveries and the lock file. All rules, seeds and resample counts come from the frozen
``configs/experiments/evaluation.json``, whose hash is checked before scoring.

The primary analysis uses all 194 pairs. The common subsets are descriptive: they get paired bootstrap
intervals but no p-values, so the registered Holm family of 18 comparisons does not grow.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.rq1.pipelines import SYSTEMS
from src.common.project import CLASSES, EXPERIMENTS_CONFIG, PROCESSED, ROOT, RQ1_RESULTS, sha256_file
from src.common.llm_runs import NUMBERS, RUN_KEYS, load_all, outcome_counts
from src.common.metrics import COLUMNS, compute_metrics, count_matrix, scores
from src.common.predictions_io import load_predictions
from src.common.response_parser import ANSWERED
from src.rq1.splits import load_labels_and_groups
from src.common.inference import (bootstrap_scores, cell_indicators, group_weights, holm, lacks_a_class,
                                      percentile_ci, permutation_test, stratified_weights)

EVALUATION = EXPERIMENTS_CONFIG / "evaluation.json"
LATER_TEXT = PROCESSED / "flags" / "temporal_leakage_evidence.csv"
# SHA-256 of the frozen rules (sorted JSON) with an empty llm_configurations list, taken in Phase 3
# from the unchanged Phase 2 file. Listing configurations is the only edit the rules allow.
FROZEN_RULES = "d8b9b1a5981fc8ca0466ec2fa73f78a6133c41d1c84223e67f35cdc07b69cb8d"
OUT = RQ1_RESULTS / "llm"
FIGURES, LATEX = ROOT / "figures" / "rq1", ROOT / "tables" / "rq1"
REGISTRY_KEYS = [*RUN_KEYS, "prompt_version"]
SUMMARY = ["macro_f1", "weighted_f1", "accuracy", "balanced_accuracy", "coverage"] + [
    f"misalignment_{m}_{c}" for c in ("conservative", "covered_only") for m in ("precision", "recall", "f1")]
NUMERIC_CI = SUMMARY + [f"f1[{c}]" for c in CLASSES]


def read_rules(path: Path = EVALUATION) -> dict:
    rules = json.loads(Path(path).read_text())
    copy = json.loads(json.dumps(rules))
    copy["comparison_families"]["llm_vs_baseline"]["llm_configurations"] = []
    if hashlib.sha256(json.dumps(copy, sort_keys=True).encode()).hexdigest() != FROZEN_RULES:
        raise ValueError("configs/experiments/evaluation.json differs from the frozen rules in more than llm_configurations")
    return rules


def check_registry(registry: list[dict]) -> list[tuple]:
    if not registry:
        raise ValueError("no LLM configuration is registered in configs/experiments/evaluation.json, so nothing can be scored")
    for c in registry:
        if not isinstance(c, dict) or set(c) != set(REGISTRY_KEYS) or not all(isinstance(v, str) and v for v in c.values()):
            raise ValueError(f"each registered configuration needs exactly these text fields: {REGISTRY_KEYS}")
    keys = [tuple(c[k] for k in RUN_KEYS) for c in registry]
    if len({k[:3] for k in keys}) != len(keys):
        raise ValueError("register one predetermined run_id per system, model version and condition")
    return keys


def match(registry: list[dict], runs: pd.DataFrame, allow_undelivered: bool) -> dict[tuple, pd.DataFrame]:
    keys = check_registry(registry)
    delivered = {k: d for k, d in runs.groupby(RUN_KEYS, sort=False)}
    registered = {k[:3] for k in keys}
    unknown = [k for k in delivered if k[:3] not in registered]
    if unknown:
        raise ValueError(f"delivered but not registered: {unknown}. All configurations are registered before any is scored")
    absent = [k for k in keys if k not in delivered]
    if absent and not allow_undelivered:
        raise ValueError(f"registered but not delivered: {absent}")
    if len(absent) == len(keys):
        raise ValueError("none of the registered configurations has been delivered")
    for c, k in zip(registry, keys):
        if k in delivered and set(delivered[k].prompt_version) != {c["prompt_version"]}:
            raise ValueError(f"{k}: the delivered prompt_version is not the registered one")
    return {k: delivered.get(k) for k in keys}


def primary_baselines(ids) -> dict[str, np.ndarray]:
    out = {}
    for s in SYSTEMS:
        df, rep = load_predictions(ROOT / "predictions" / "baselines" / s / "oof_repeat0.csv", ids.tolist())
        if any(rep.missing_pairs.values()):
            raise RuntimeError(f"{s}: incomplete primary predictions")
        out[s] = df.set_index("pair_id").predicted_label.reindex(ids).to_numpy()
    return out


def common_subsets(ids, runs: dict[str, pd.DataFrame]) -> dict[str, np.ndarray]:
    """Masks over ``ids`` shared by every compared system.

    * ``common_full_input``  every LLM was sent the pair untruncated. Depends on the inputs only.
    * ``common_answered``    every LLM gave a usable answer. Depends on the answers, so it can favour
      systems that abstain on hard pairs. The baselines answer every pair.
    * ``without_later_text`` leaves out the nine pairs with verified text from after the PR was opened. The predictions
      stay the same (rescoring), so the baselines were still trained with these pairs.
    """
    full, answered = np.ones(len(ids), bool), np.ones(len(ids), bool)
    for run in runs.values():
        full &= np.isin(ids, run.pair_id[run.truncation_status == "none"])
        answered &= np.isin(ids, run.pair_id[run.outcome == ANSWERED])
    later = pd.read_csv(LATER_TEXT, dtype=str).pair_id
    return {"common_full_input": full, "common_answered": answered, "without_later_text": ~np.isin(ids, later)}


def score_common(preds: dict, llms: list[str], y, masks: dict, bootstrap: dict, note: dict) -> pd.DataFrame:
    """Every system, and every LLM minus every baseline, on each common subset."""
    rows = []
    for subset, keep in masks.items():
        info = {**note, "subset": subset, "n": int(keep.sum()),
                "classes_absent": "; ".join(c for c in CLASSES if not (y[keep] == c).any())}
        if not keep.any():
            rows.append({**info, "type": "empty_subset"})
            continue
        # Stratified within the subset; the same draws serve every system.
        w = stratified_weights(y[keep], bootstrap["resamples"], bootstrap["primary"]["seed"])
        cells = {s: cell_indicators(y[keep], p[keep]) for s, p in preds.items()}
        point, boot = {s: scores(c.sum(0).reshape(4, 5)) for s, c in cells.items()}, bootstrap_scores(cells, w)
        for s, q in [(s, None) for s in preds] + [(s, q) for s in llms for q in SYSTEMS]:
            for k in NUMERIC_CI:
                est, x = point[s][k], boot[s][k]
                if q:
                    est, x = est - point[q][k], x - boot[q][k]
                lo, hi = percentile_ci(x)
                rows.append({**info, "type": "difference" if q else "system", "target": s, "minus_baseline": q or "",
                             "metric": k, "estimate": float(est), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def slug(name: str) -> str:
    return re.sub(r"[^\w.\-]+", "_", name)


def score(rules: dict, runs: pd.DataFrame, out: Path, allow_undelivered: bool = False) -> dict:
    """Compute and write everything. Returns the tables by name."""
    ids, y, groups = load_labels_and_groups()
    family = rules["comparison_families"]["llm_vs_baseline"]
    registry = family["llm_configurations"]
    selected = match(registry, runs, allow_undelivered)
    synthetic = False
    out.mkdir(parents=True, exist_ok=True)
    if family["baselines"] != SYSTEMS:
        raise ValueError("the registered baselines are not the three primary baselines")
    names = {k: " / ".join(k[1:3]) for k in selected}  # model version / condition
    if len(set(names.values())) < len(names):
        names = {k: " / ".join(k[:3]) for k in selected}
    if len({slug(n) for n in names.values()}) < len(names):
        raise ValueError("two configurations have names that differ only in punctuation")
    note = {"data": "SYNTHETIC TEST DATA"} if synthetic else {}

    preds, coverage, numbers = primary_baselines(ids), [], []
    for k, run in selected.items():
        base = {**note, "target": names[k], **dict(zip(RUN_KEYS, k))}
        if run is None:
            coverage.append({**base, "delivered": False})
            continue
        labels = run.set_index("pair_id").label.to_dict()
        preds[names[k]] = np.array([labels.get(p) for p in ids], dtype=object)  # None = no row; never a class
        c = outcome_counts(run, len(ids))
        coverage.append({**base, "delivered": True, "n_pairs": len(ids), **c, "uncovered": len(ids) - c["answered"],
                         "coverage": c["answered"] / len(ids), "truncated_pairs": int((run.truncation_status == "truncated").sum()),
                         "retried_pairs": int((run.n_attempts.astype(int) > 1).sum()),
                         "rendered_inputs_verified": int((run.rendered_input_check == "verified").sum())})
        for col in NUMBERS:
            v = pd.to_numeric(run[col][run[col] != ""])
            numbers.append({**base, "quantity": col, "n_recorded": len(v), "median": v.median(), "q1": v.quantile(0.25),
                            "q3": v.quantile(0.75), "total": v.sum() if len(v) else np.nan})
    llms = [n for n in names.values() if n in preds]
    tables = {"llm_coverage": pd.DataFrame(coverage), "llm_cost_and_latency": pd.DataFrame(numbers)}

    # ---------- point estimates ----------
    metrics, per_class = [], []
    for name, p in preds.items():
        kind = "llm" if name in llms else "baseline"
        subsets = {"all_pairs": np.ones(len(ids), bool)}
        if kind == "llm":
            run = selected[next(k for k in names if names[k] == name)]
            cut = np.isin(ids, run.pair_id[run.truncation_status == "truncated"])
            if cut.any() and not cut.all():
                subsets["without_truncated_pairs"] = ~cut
        for subset, keep in subsets.items():
            m = compute_metrics(y[keep], p[keep])
            metrics.append({**note, "target": name, "type": kind, "subset": subset, "n": m["n"], "n_uncovered": m["n_uncovered"],
                            **{k: m[k] for k in NUMERIC_CI}, "classes_never_predicted": "; ".join(m["classes_never_predicted"])})
        m = compute_metrics(y, p)
        per_class += [{**note, "target": name, "type": kind, "class": c, "precision": m[f"precision[{c}]"], "recall": m[f"recall[{c}]"],
                       "f1": m[f"f1[{c}]"], "support": int((y == c).sum()), "n_predicted": int((p == c).sum())} for c in CLASSES]
    tables |= {"llm_metrics": pd.DataFrame(metrics), "llm_per_class_metrics": pd.DataFrame(per_class)}
    matrices = {n: pd.DataFrame(count_matrix(y, preds[n]), index=pd.Index(CLASSES, name="truth"), columns=COLUMNS) for n in llms}

    # ---------- paired bootstrap: same resamples for every system, and the same as in Phase 2 ----------
    cells, b = {s: cell_indicators(y, p) for s, p in preds.items()}, rules["bootstrap"]
    weights = {"pair_stratified": stratified_weights(y, b["resamples"], b["primary"]["seed"]),
               "dependency_group": group_weights(groups, b["resamples"], b["sensitivity"]["seed"])}
    point, rows = {s: scores(c.sum(0).reshape(4, 5)) for s, c in cells.items()}, []
    for kind, w in weights.items():
        boot, absent = bootstrap_scores(cells, w), lacks_a_class(y, w)
        todo = [("system", s, None) for s in preds] + [("difference", s, q) for s in llms for q in SYSTEMS]
        for what, s, q in todo:
            for k in NUMERIC_CI:
                est, x = point[s][k], boot[s][k]
                if q:
                    est, x = est - point[q][k], x - boot[q][k]
                (lo, hi), (lo2, hi2) = percentile_ci(x), percentile_ci(x[~absent])
                rows.append({**note, "bootstrap": kind, "type": what, "target": s, "minus_baseline": q or "", "metric": k,
                             "estimate": float(est), "ci_low": lo, "ci_high": hi, "resamples": len(w),
                             "resamples_lacking_a_class": int(absent.sum()),
                             "ci_low_all_classes_present": lo2, "ci_high_all_classes_present": hi2})
    tables["llm_confidence_intervals"] = pd.DataFrame(rows)

    # ---------- permutation tests; Holm over the whole registered family ----------
    t, metric, rows = rules["permutation"], family["metric"], []
    for k, name in names.items():
        for q in SYSTEMS:
            row = {**note, "family": "llm_vs_baseline", "target": name, "baseline": q, "delivered": name in preds,
                   f"{metric}_difference": np.nan, "p_pair_level": 1.0, "p_group_level": 1.0}
            if name in preds:
                d, p1 = permutation_test(cells[name], cells[q], t["permutations"], t["primary"]["seed"], metric=metric)
                _, p2 = permutation_test(cells[name], cells[q], t["permutations"], t["sensitivity"]["seed"], groups, metric)
                row |= {f"{metric}_difference": d, "p_pair_level": p1, "p_group_level": p2}
            rows.append(row)
    comp = pd.DataFrame(rows)
    comp["family_size"] = len(comp)
    comp["p_holm_pair_level"], comp["p_holm_group_level"] = holm(comp.p_pair_level), holm(comp.p_group_level)
    tables["llm_vs_baseline_comparisons"] = comp

    # ---------- common subsets (secondary, descriptive) ----------
    masks = common_subsets(ids, {n: selected[k] for k, n in names.items() if n in preds})
    tables["llm_common_subset_metrics"] = score_common(preds, llms, y, masks, b, note)
    tables["llm_common_subset_pairs"] = pd.DataFrame({**note, "pair_id": ids, **{k: v.astype(int) for k, v in masks.items()}})

    # ---------- write ----------
    from src.rq1.llm_outputs import figures, latex  # needs matplotlib only here
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False, lineterminator="\n", float_format="%.6f")
    for name, cm in matrices.items():
        cm.to_csv(out / f"confusion_matrix_{slug(name)}.csv", lineterminator="\n")
    for folder in (FIGURES, LATEX):
        folder.mkdir(parents=True, exist_ok=True)
    figures(tables, matrices, FIGURES, synthetic)
    (LATEX / "llm_results.tex").write_text(latex(tables, synthetic), encoding="utf-8", newline="\n")
    manifest = {
        "synthetic_test_data": synthetic,
        "registered": len(selected), "scored": len(llms), "interim": len(llms) < len(selected), "family_size": len(comp),
        "primary_analysis": "all 194 pairs", "common_subset_sizes": {k: int(v.sum()) for k, v in masks.items()},
        "conditional_on": "fixed predictions; intervals and tests do not cover retraining or repeated sampling of the LLM",
        "rules": rules, "labels_sha256": sha256_file(PROCESSED / "labels.csv"),
        "baseline_predictions_sha256": {s: sha256_file(ROOT / "predictions" / "baselines" / s / "oof_repeat0.csv") for s in SYSTEMS}}
    manifest["outputs"] = {p.name: sha256_file(p) for p in sorted(out.iterdir()) if p.name != "score_manifest.json" and p.is_file()}
    (out / "score_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return tables


def main() -> None:
    tables = score(read_rules(), load_all(), OUT)
    print(tables["llm_vs_baseline_comparisons"].to_string(index=False))
    print(f"Written to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

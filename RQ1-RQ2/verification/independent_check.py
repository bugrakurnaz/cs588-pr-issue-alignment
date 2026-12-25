"""Independent check of the RQ1 and RQ2 results. Makes no LLM call and changes no result.

    python verification/independent_check.py [--out REPORT.json]

It imports nothing from ``src``. The true labels come from the original spreadsheet and the predictions from the raw answers.
Metrics are recalculated with scikit-learn or by counting. The registered resampling is repeated with separate code and the
registered seeds, and once more with other seeds to show the Monte Carlo error. The second run is a check, not a further test.
Run ``scripts/reproduce_rq1.py`` and ``scripts/reproduce_rq2.py`` first, because this program reads their tables in ``results/``.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["Exact", "Missing", "Tangling", "Missing and Tangling"]
BASELINES = ["majority", "tfidf_logreg", "tfidf_linsvm"]
CONDITIONS = ["minimal", "rubric", "decomposed"]
SWAPPED = {"20055", "29475", "22222"}  # reversed in the spreadsheet, documented by the original authors
DRAWS, OTHER_SEED = 10_000, 20261223
TOLERANCE = 1.01e-6  # the stored tables have six decimals


def truth() -> pd.DataFrame:
    """Pair ids and final labels from the original spreadsheet, in its order."""
    sheet = openpyxl.load_workbook(ROOT / "data/original/Transformer_Labels.xlsx")["PR Issue Pairs"]
    rows = []
    for r in sheet.iter_rows(min_row=2, max_row=195, values_only=True):
        pr, issue = str(r[0]).strip(), str(r[1]).strip()
        if pr in SWAPPED:
            pr, issue = issue, pr
        rows.append((f"tr-pr{pr}-is{issue}", next(c for c in CLASSES if c.lower() == str(r[9]).strip().lower()), pr, issue))
    return pd.DataFrame(rows, columns=["pair_id", "label", "pr", "issue"])


def dependency_groups(t: pd.DataFrame) -> np.ndarray:
    """Pairs that share a PR or an issue, found again by repeated merging."""
    g = list(range(len(t)))
    changed = True
    while changed:
        changed = False
        for col in ("pr", "issue"):
            for idx in t.groupby(col).indices.values():
                low = min(g[i] for i in idx)
                for i in idx:
                    changed |= g[i] != low
                    g[i] = low
    return np.array(g)


def own_label(text: str) -> str | None:
    """The label in a JSON answer. None if there is no clean answer."""
    body = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text)
    try:
        label = json.loads(body)["label"]
    except (ValueError, KeyError, TypeError):
        return None
    return next((c for c in CLASSES if c.lower() == str(label).strip().lower()), None)


def archived_predictions() -> dict[tuple[str, str], dict]:
    """(model, condition) -> labels by pair, read from the raw answers."""
    out = {}
    for provider in ("claude", "gpt"):
        for condition in CONDITIONS:
            folder = ROOT / "predictions" / provider / condition
            records = [json.loads(x) for x in (folder / "responses.jsonl").read_text(encoding="utf-8").split("\n") if x]
            table = pd.read_csv(folder / "predictions.csv", dtype=str, keep_default_na=False)
            key = (records[0]["model_version"], records[0]["condition"])
            out[key] = {"labels": {r["pair_id"]: own_label(r["raw_response"]) for r in records}, "table": table.set_index("pair_id").label.to_dict(),
                        "rows": len(table), "records": len(records), "pairs": table.pair_id.nunique(),
                        "records_named": all((r["model_version"], r["condition"]) == key for r in records)}
    return out


# ---------- point metrics with scikit-learn ----------
def metrics(y, p) -> dict:
    kw = {"labels": CLASSES, "zero_division": 0}
    prec, rec, f1, support = precision_recall_fscore_support(y, p, average=None, **kw)
    covered = np.isin(p, CLASSES)
    # Conservative: an uncovered pair counts as the wrong binary answer.
    binary = {"conservative": (y != "Exact", np.where(covered, p != "Exact", y == "Exact")), "covered_only": ((y != "Exact")[covered], (p != "Exact")[covered])}
    out = {"macro_f1": f1.mean(), "weighted_f1": (f1 * support).sum() / len(y), "accuracy": accuracy_score(y, p), "balanced_accuracy": rec.sum() / 4, "coverage": covered.mean()}
    for kind, (a, z) in binary.items():
        b = precision_recall_fscore_support(a.astype(int), z.astype(int), average="binary", zero_division=0)
        out |= {f"misalignment_{m}_{kind}": v for m, v in zip(("precision", "recall", "f1"), b)}
    for i, c in enumerate(CLASSES):
        out |= {f"precision[{c}]": prec[i], f"recall[{c}]": rec[i], f"f1[{c}]": f1[i]}
    return {k: float(v) for k, v in out.items()}


# ---------- resampling, by counting instead of matrix products ----------
def _f1(tp, n):
    return np.divide(2 * tp, n, out=np.zeros(np.broadcast(tp, n).shape), where=n > 0)


def boot_scores(y, p, w) -> dict:
    """Metrics for each row of draw counts ``w`` (resamples x pairs)."""
    n = w.sum(1)
    tp = [w[:, (y == c) & (p == c)].sum(1) for c in CLASSES]
    sup = [w[:, y == c].sum(1) for c in CLASSES]
    pred = [w[:, p == c].sum(1) for c in CLASSES]
    f = [_f1(a, s + q) for a, s, q in zip(tp, sup, pred)]
    says = np.where(np.isin(p, CLASSES), p != "Exact", y == "Exact")  # uncovered: the wrong binary answer
    hit, pos, called = w[:, (y != "Exact") & says].sum(1), w[:, y != "Exact"].sum(1), w[:, says].sum(1)
    return {"macro_f1": sum(f) / 4, "weighted_f1": sum(a * s for a, s in zip(f, sup)) / n, "accuracy": sum(tp) / n,
            "balanced_accuracy": sum(np.divide(a, s, out=np.zeros(len(n)), where=s > 0) for a, s in zip(tp, sup)) / 4,
            "misalignment_f1_conservative": _f1(hit, pos + called), **{f"f1[{c}]": x for c, x in zip(CLASSES, f)}}


def draws(y, g, kind: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "dependency_group":
        k = np.unique(g, return_inverse=True)[1]
        return rng.multinomial(k.max() + 1, np.full(k.max() + 1, 1 / (k.max() + 1)), size=DRAWS)[:, k].astype(np.int64)
    w = np.zeros((DRAWS, len(y)), np.int64)
    for c in CLASSES:  # each class on its own, in the registered order
        i = np.flatnonzero(y == c)
        if len(i):
            w[:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), size=DRAWS)
    return w


def permutation(y, a, b, seed: int, g=None, statistic: str = "macro_f1") -> tuple[float, float]:
    unit = np.arange(len(y)) if g is None else np.unique(g, return_inverse=True)[1]
    swap = np.random.default_rng(seed).integers(0, 2, size=(DRAWS, unit.max() + 1))[:, unit] == 1

    def value(x):  # x: rows of predictions as class numbers
        if statistic == "accuracy":
            return (x == truth_no).mean(1)
        return sum(_f1(((x == c) & (truth_no == c)).sum(1), (x == c).sum(1) + (truth_no == c).sum()) for c in range(4)) / 4

    number = {c: i for i, c in enumerate(CLASSES)}
    truth_no = np.array([number[v] for v in y], np.int8)
    x, z = (np.array([number.get(v, 9) for v in s], np.int8) for s in (a, b))
    observed = float((value(x[None]) - value(z[None]))[0])
    d = np.abs(value(np.where(swap, z, x)) - value(np.where(swap, x, z)))
    return observed, float((1 + (d >= abs(observed) - 1e-12).sum()) / (1 + DRAWS))


def holm(p: list[float]) -> list[float]:
    """Adjusted p_i = the largest of min(1, (m - number of smaller-ranked) * p_j) over all p_j ranked up to p_i."""
    m, rank = len(p), sorted(range(len(p)), key=lambda i: (p[i], i))
    return [max(min(1.0, (m - j) * p[rank[j]]) for j in range(rank.index(i) + 1)) for i in range(m)]


def verify() -> dict:
    rq1, rq2, baselines = ROOT / "results/rq1/llm", ROOT / "results/rq2", ROOT / "results/rq1/baselines"
    checks: dict[str, bool] = {}
    worst: dict[str, float] = {}
    info: dict = {}

    def same(name: str, pairs, tolerance: float = TOLERANCE) -> None:
        d = [abs(float(a) - float(b)) for a, b in pairs]
        worst[name] = max(d)
        checks[name] = len(d) > 0 and not math.isnan(sum(d)) and max(d) <= tolerance
        info.setdefault("values_compared", {})[name] = len(d)

    # ----- truth, groups, alignment -----
    t = truth()
    stored = pd.read_csv(ROOT / "data/processed/labels.csv", dtype=str)
    checks["194 different pairs, and labels.csv equals the original spreadsheet in order and label"] = (
        t.pair_id.nunique() == 194 and stored[["pair_id", "label"]].to_numpy().tolist() == t[["pair_id", "label"]].to_numpy().tolist())
    y, g = t.label.to_numpy(object), dependency_groups(t)
    meta = pd.read_csv(ROOT / "data/processed/metadata.csv", dtype=str).set_index("pair_id").group_id.reindex(t.pair_id)
    checks["189 dependency groups, the same partition as the registered one"] = len(set(g)) == 189 == meta.nunique() == len(set(zip(g, meta)))
    info["true_classes"] = {c: int((y == c).sum()) for c in CLASSES}

    raw = archived_predictions()
    models = list(dict.fromkeys(m for m, _ in raw))
    keys = [(m, c) for m in models for c in CONDITIONS]
    checks["six configurations with one row for each of the 194 pairs"] = set(raw) == set(keys) and all(
        r["rows"] == r["records"] == r["pairs"] == 194 and r["records_named"] and set(r["labels"]) == set(t.pair_id) == set(r["table"]) for r in raw.values())
    checks["label in every delivered row equals the label read again from the raw answer"] = all(r["table"][p] == (v or "ABSTAIN") for r in raw.values() for p, v in r["labels"].items())
    preds = {k: np.array([raw[k]["labels"][p] or "ABSTAIN" for p in t.pair_id], object) for k in keys}
    uncovered = {f"{m} / {c}": int((preds[m, c] == "ABSTAIN").sum()) for m, c in keys}
    info["uncovered"] = uncovered
    for b in BASELINES:
        d = pd.read_csv(ROOT / f"predictions/baselines/{b}/oof_repeat0.csv", dtype=str)
        checks[f"{b}: 194 different pairs"] = len(d) == 194 and set(d.pair_id) == set(t.pair_id)
        preds[b] = d.set_index("pair_id").predicted_label.reindex(t.pair_id).to_numpy(object)
    name = lambda k: k if isinstance(k, str) else " / ".join(k)  # noqa: E731
    points = {k: metrics(y, p) for k, p in preds.items()}
    info["metrics_full_precision"] = {name(k): v for k, v in points.items()}
    info["predicted_classes"] = {name(k): {c: int((p == c).sum()) for c in CLASSES} for k, p in preds.items()}

    # ----- RQ1 tables -----
    T = {n: pd.read_csv(rq1 / f"{n}.csv") for n in ("llm_metrics", "llm_per_class_metrics", "llm_confidence_intervals", "llm_vs_baseline_comparisons", "llm_coverage", "llm_common_subset_metrics")}
    m = T["llm_metrics"].query("subset == 'all_pairs'").set_index("target")
    checks["RQ1 metrics table has the nine configurations with 194 pairs each"] = set(m.index) == {name(k) for k in preds} and len(m) == 9 and set(m.n) == {194}
    same("RQ1 metrics", [(points[k][x], m.loc[name(k), x]) for k in preds for x in points[k] if x in m.columns])
    pc = T["llm_per_class_metrics"].set_index(["target", "class"])
    same("RQ1 per-class values", [(points[k][f"{q}[{c}]"], pc.loc[(name(k), c), q]) for k in preds for c in CLASSES for q in ("precision", "recall", "f1")])
    same("RQ1 class support and predicted totals", [v for k in preds for c in CLASSES for v in (((y == c).sum(), pc.loc[(name(k), c), "support"]), ((preds[k] == c).sum(), pc.loc[(name(k), c), "n_predicted"]))], 0)
    cells = []
    for k in preds:
        path = baselines / f"confusion_matrix_{k}.csv" if isinstance(k, str) else rq1 / f"confusion_matrix_{re.sub(r'[^\w.\-]+', '_', name(k))}.csv"
        cm = pd.read_csv(path, index_col=0)
        ours = confusion_matrix(y, preds[k], labels=CLASSES)
        cells += [(ours[i, j], cm.loc[a, b]) for i, a in enumerate(CLASSES) for j, b in enumerate(CLASSES)] + [(194, cm.to_numpy().sum())]
    same("RQ1 confusion matrices and their totals of 194", cells, 0)
    cov = T["llm_coverage"].set_index("target")
    same("RQ1 coverage", [(points[k]["coverage"], cov.loc[name(k), "coverage"]) for k in keys] + [(194 - uncovered[name(k)], cov.loc[name(k), "answered"]) for k in keys])

    # ----- intervals with the registered seeds, and again with other seeds -----
    seeds = {"pair_stratified": 5880, "dependency_group": 5882}
    ci = T["llm_confidence_intervals"].fillna({"minus_baseline": ""}).set_index(["bootstrap", "type", "target", "minus_baseline", "metric"])[["estimate", "ci_low", "ci_high"]]
    rq2ci = pd.read_csv(rq2 / "rq2_confidence_intervals.csv").fillna({"contrast": "", "condition": ""}).query("subset == 'all_pairs'").set_index(["bootstrap", "model_version", "condition", "contrast", "metric"])[["estimate", "ci_low", "ci_high"]]
    contrasts = [(mod, a, b) for mod in models for a, b in (("rubric", "minimal"), ("decomposed", "minimal"), ("decomposed", "rubric"))]
    first, second, shift = [], [], []
    for kind, seed in seeds.items():
        for turn, s in enumerate((seed, OTHER_SEED)):
            w = draws(y, g, kind, s)
            B = {k: boot_scores(y, p, w) for k, p in preds.items()}
            for x in next(iter(B.values())):
                if turn and x != "macro_f1":
                    continue
                for k in preds:
                    lo, hi = np.percentile(B[k][x], [2.5, 97.5])
                    row = ci.loc[(kind, "system", name(k), "", x)]
                    (shift if turn else first).extend([(lo, row.ci_low), (hi, row.ci_high)])
                    if not isinstance(k, str) and not turn:
                        row = rq2ci.loc[(kind, k[0], k[1], "", x)]
                        second += [(lo, row.ci_low), (hi, row.ci_high), (points[k][x], row.estimate)]
                for k in keys:
                    for q in BASELINES:
                        lo, hi = np.percentile(B[k][x] - B[q][x], [2.5, 97.5])
                        row = ci.loc[(kind, "difference", name(k), q, x)]
                        (shift if turn else first).extend([(lo, row.ci_low), (hi, row.ci_high)])
                        if not turn:
                            first.append((points[k][x] - points[q][x], row.estimate))
                for mod, a, b in contrasts:
                    lo, hi = np.percentile(B[mod, a][x] - B[mod, b][x], [2.5, 97.5])
                    row = rq2ci.loc[(kind, mod, "", f"{a} - {b}", x)]
                    (shift if turn else second).extend([(lo, row.ci_low), (hi, row.ci_high)])
                    if not turn:
                        second.append((points[mod, a][x] - points[mod, b][x], row.estimate))
    same("RQ1 intervals, registered seeds, separate code", first)
    same("RQ2 intervals, registered seeds, separate code", second)
    same("macro-F1 interval limits with other seeds are within 0.01", shift, 0.01)

    # ----- tests -----
    c = T["llm_vs_baseline_comparisons"].set_index(["target", "baseline"])
    order = [(k, q) for k in keys for q in BASELINES]
    checks["RQ1 has exactly the 18 registered comparisons"] = len(c) == 18 and set(c.index) == {(name(k), q) for k, q in order} and set(c.family_size) == {18}
    pair, group, other = ([permutation(y, preds[k], preds[q], s, u) for k, q in order] for s, u in ((5881, None), (5883, g), (OTHER_SEED, None)))
    col = lambda n: [c.loc[(name(k), q), n] for k, q in order]  # noqa: E731
    same("RQ1 differences", zip([d for d, _ in pair], col("macro_f1_difference")))
    same("RQ1 p-values, pairs", zip([p for _, p in pair], col("p_pair_level")))
    same("RQ1 p-values, groups", zip([p for _, p in group], col("p_group_level")))
    same("RQ1 Holm, pairs", zip(holm([p for _, p in pair]), col("p_holm_pair_level")), 2e-5)
    same("RQ1 Holm, groups", zip(holm([p for _, p in group]), col("p_holm_group_level")), 2e-5)
    rq1_raw = [p for _, p in pair]
    alpha = lambda ps: [p < 0.05 for p in ps]  # noqa: E731
    info["rq1_decisions_that_change_with_another_seed"] = [f"{name(k)} against {q}" for (k, q), u, v in zip(order, alpha(holm([p for _, p in pair])), alpha(holm([p for _, p in other]))) if u != v]
    info["rq1_largest_change_of_a_raw_p_with_another_seed"] = max(abs(a[1] - b[1]) for a, b in zip(pair, other))

    h = pd.read_csv(rq2 / "rq2_prompt_comparisons.csv").query("subset == 'all_pairs'").set_index(["model_version", "contrast"])
    index = [(mod, f"{a} - {b}") for mod, a, b in contrasts]
    checks["RQ2 has exactly the six registered contrasts, four for H2"] = len(h) == 6 and set(h.index) == set(index) and int(h.part_of_h2.sum()) == 4 and set(h.primary_test) == {"macro_f1_permutation"}
    A = [(preds[mod, a], preds[mod, b]) for mod, a, b in contrasts]
    pair, group = [permutation(y, a, b, 5881) for a, b in A], [permutation(y, a, b, 5883, g) for a, b in A]
    acc, other = [permutation(y, a, b, 5883, g, "accuracy") for a, b in A], [permutation(y, a, b, OTHER_SEED) for a, b in A]
    only = [(int(((a == y) & (b != y)).sum()), int(((b == y) & (a != y)).sum())) for a, b in A]
    mc = [1.0 if not sum(o) else binomtest(o[0], sum(o), 0.5).pvalue for o in only]
    col2 = lambda n: [h.loc[i, n] for i in index]  # noqa: E731
    same("RQ2 differences", [*zip([d for d, _ in pair], col2("macro_f1_difference")), *zip([d for d, _ in acc], col2("accuracy_difference"))])
    same("RQ2 discordant pairs", [*zip([o[0] for o in only], col2("only_first_correct")), *zip([o[1] for o in only], col2("only_second_correct"))], 0)
    for label, ps, column in (("macro-F1, pairs", [p for _, p in pair], "macro_f1_pair_level"), ("macro-F1, groups", [p for _, p in group], "macro_f1_group_level"),
                              ("exact McNemar", mc, "mcnemar"), ("accuracy, groups", [p for _, p in acc], "accuracy_group_level")):
        same(f"RQ2 p-values, {label}", zip(ps, col2(f"p_{column}")))
        same(f"RQ2 Holm, {label}", zip(holm(ps), col2(f"p_holm_{column}")), 2e-5)
    same("RQ2 primary p equals the Holm-adjusted macro-F1 permutation test", zip(col2("p_holm_primary"), col2("p_holm_macro_f1_pair_level")), 0)
    info["rq2_decisions_that_change_with_another_seed"] = [" ".join(i) for i, u, v in zip(index, alpha(holm([p for _, p in pair])), alpha(holm([p for _, p in other]))) if u != v]

    row = lambda d, p, h: {"difference": d, "p": p, "p_holm": h}  # noqa: E731
    info["tests_full_precision"] = {
        "rq1_pairs": {f"{name(k)} - {q}": row(points[k]["macro_f1"] - points[q]["macro_f1"], p, a) for (k, q), p, a in zip(order, rq1_raw, holm(rq1_raw))},
        "rq2_macro_f1_pairs": {" ".join(i): row(d, p, a) for i, (d, p), a in zip(index, pair, holm([p for _, p in pair]))},
        "rq2_mcnemar": {" ".join(i): row(d, p, a) for i, (d, _), p, a in zip(index, acc, mc, holm(mc))}}

    # ----- RQ1 against RQ2, and the 185 pairs -----
    r = pd.read_csv(rq2 / "rq2_metrics.csv").set_index(["subset", "model_version", "condition"])
    shared = [x for x in points[keys[0]] if x in r.columns]
    same("RQ2 metrics", [(points[k][x], r.loc[("all_pairs", *k), x]) for k in keys for x in shared])
    later = set(pd.read_csv(ROOT / "data/processed/flags/temporal_leakage_evidence.csv", dtype=str).pair_id)
    keep = ~t.pair_id.isin(later).to_numpy()
    sub = T["llm_common_subset_metrics"].fillna({"minus_baseline": ""}).query("subset == 'without_later_text' and type == 'system' and metric == 'macro_f1'").set_index("target")
    values = {k: metrics(y[keep], p[keep])["macro_f1"] for k, p in preds.items()}
    checks["185 pairs remain without the nine pairs with later text"] = int(keep.sum()) == 185 and set(sub.n) == {185} and set(r.loc["without_later_text"].n) == {185}
    same("macro-F1 on the 185 pairs, RQ1", [(values[k], sub.loc[name(k), "estimate"]) for k in preds])
    same("macro-F1 on the 185 pairs, RQ2", [(values[k], r.loc[("without_later_text", *k), "macro_f1"]) for k in keys])
    info["macro_f1_on_185_pairs"] = {name(k): v for k, v in values.items()}
    # Stage B also writes its six tests for the 185 pairs (sensitivity).
    s = pd.read_csv(rq2 / "rq2_prompt_comparisons.csv").query("subset == 'without_later_text'").set_index(["model_version", "contrast"])
    A = [(preds[mod, a][keep], preds[mod, b][keep]) for mod, a, b in contrasts]
    ps = [permutation(y[keep], a, b, 5881)[1] for a, b in A]
    only = [(int(((a == y[keep]) & (b != y[keep])).sum()), int(((b == y[keep]) & (a != y[keep])).sum())) for a, b in A]
    mc = [1.0 if not sum(o) else binomtest(o[0], sum(o), 0.5).pvalue for o in only]
    for label, v, column in (("macro-F1", ps, "macro_f1_pair_level"), ("exact McNemar", mc, "mcnemar")):
        same(f"RQ2 p-values on the 185 pairs, {label}", zip(v, [s.loc[i, f"p_{column}"] for i in index]))
        same(f"RQ2 Holm on the 185 pairs, {label}", zip(holm(v), [s.loc[i, f"p_holm_{column}"] for i in index]), 2e-5)
    cm2 = pd.read_csv(rq2 / "rq2_confusion_matrices.csv").query("subset == 'all_pairs'").set_index(["model_version", "condition", "truth"])
    same("RQ2 confusion matrices", [(confusion_matrix(y, preds[k], labels=CLASSES)[i, j], cm2.loc[(*k, a), b]) for k in keys for i, a in enumerate(CLASSES) for j, b in enumerate(CLASSES)], 0)

    failed = [k for k, v in checks.items() if not v]
    return {"passed": not failed, "failed": failed, "checks": {k: bool(v) for k, v in checks.items()}, "largest_difference": worst, **info}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "verification" / "independent_check.json")
    a = ap.parse_args()
    r = verify()
    a.out.write_text(json.dumps(r, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{sum(r['checks'].values())} of {len(r['checks'])} checks passed", *(f"FAILED: {x}" for x in r["failed"]), sep="\n")
    raise SystemExit(0 if r["passed"] else 1)


if __name__ == "__main__":
    main()

"""Compare removing the nine flagged pairs with the 20 matched random removals (configs/experiments/robustness.json).

Reads saved predictions only; it trains nothing. Descriptive: no significance test is made.
Run from the repository root:  ``python -m src.rq1.analyze_controls``
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.rq1.removal_control import FLAGGED, OUT, PROTOCOL, SETS
from src.common.project import CLASSES, ROOT, RQ1_RESULTS
from src.common.metrics import compute_metrics
from src.common.predictions_io import load_predictions
from src.rq1.splits import load_labels_and_groups

TABLES = RQ1_RESULTS / "baselines"
METRICS = ["macro_f1", "weighted_f1", "accuracy", "balanced_accuracy", "misalignment_f1_conservative", *(f"f1[{c}]" for c in CLASSES)]
NAMES = {"tfidf_logreg": "TF-IDF + logistic regression", "tfidf_linsvm": "TF-IDF + linear SVM"}


def metric_table() -> pd.DataFrame:
    ids, y, _ = load_labels_and_groups()
    truth = pd.Series(y, index=ids)
    protocol, rows = json.loads(PROTOCOL.read_text()), []
    for name, d in json.loads(SETS.read_text())["sets"].items():
        kept = [p for p in ids if p not in set(d["removed"])]
        for s in protocol["training"]["systems"]:
            oof = pd.read_csv(OUT / name / s / "oof.csv")
            for r in range(10):
                old, _ = load_predictions(ROOT / "predictions" / "baselines" / s / f"oof_repeat{r}.csv", ids.tolist())
                new = oof[oof.run_id == f"repeat{r}"].set_index("pair_id").predicted_label
                if sorted(new.index) != sorted(kept):
                    raise RuntimeError(f"{name}/{s}/repeat{r}: predictions do not cover the remaining pairs exactly once")
                for analysis, p in (("rescored", old.set_index("pair_id").predicted_label), ("retrained", new)):
                    m = compute_metrics(truth[kept].to_numpy(), p[kept].to_numpy())
                    rows.append({"set_id": name, "seed": d["seed"], "system": s, "analysis": analysis, "repeat": r,
                                 "is_primary": r == 0, "n": m["n"], **{k: m[k] for k in METRICS},
                                 "classes_never_predicted": "; ".join(m["classes_never_predicted"])})
    return pd.DataFrame(rows).astype({"seed": "Int64"})


def summarise(metrics: pd.DataFrame) -> pd.DataFrame:
    """One row per set, system and metric, with the mean over ten repeats and repeat 0 of each quantity."""
    long = metrics.melt(["set_id", "system", "analysis", "repeat"], METRICS, "metric").pivot(
        index=["set_id", "system", "metric", "repeat"], columns="analysis", values="value")
    long["change"] = long.retrained - long.rescored
    g = long.groupby(level=["set_id", "system", "metric"], sort=False)
    out = pd.concat({"mean_10_repeats": g.mean(), "repeat_0": long.xs(0, level="repeat")}, names=["scope"])
    out["repeats_with_lower_retrained"] = (long.change < 0).groupby(level=["set_id", "system", "metric"]).sum().reindex(out.index.droplevel("scope")).to_numpy()
    return out.reset_index()


def position(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scope, s, metric), d in summary.groupby(["scope", "system", "metric"], sort=False):
        for q in ("rescored", "retrained", "change"):
            v = d.set_index("set_id")[q]
            f, c = v[FLAGGED], v.drop(FLAGGED).to_numpy()
            sd = c.std(ddof=1)
            rows.append({"scope": scope, "system": s, "metric": metric, "quantity": q, "flagged": f, "control_mean": c.mean(),
                         "control_sd": sd, "control_min": c.min(), "control_q1": np.quantile(c, 0.25), "control_median": np.median(c),
                         "control_q3": np.quantile(c, 0.75), "control_max": c.max(), "n_controls": len(c),
                         "controls_below_flagged": int((c < f - 1e-12).sum()), "controls_equal_to_flagged": int((abs(c - f) <= 1e-12).sum()),
                         "flagged_minus_control_mean": f - c.mean(), "z": (f - c.mean()) / sd if sd > 1e-12 else np.nan})
    return pd.DataFrame(rows)


def figure(summary: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    from src.rq1.plot_baselines import BLUE, GRID, INK, MUTED, save

    d = summary[(summary.scope == "mean_10_repeats") & (summary.metric == "macro_f1")]
    rows = [("rescored", "Rescored"), ("retrained", "Retrained")]
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 3.7), height_ratios=[2, 1], layout="constrained", sharex="row")
    rng = np.random.default_rng(0)  # vertical jitter only
    for col, s in enumerate(NAMES):
        for ax, qs in ((axes[0, col], rows), (axes[1, col], [("change", "Retrained − rescored")])):
            for i, (q, _) in enumerate(qs):
                v = d[d.system == s].set_index("set_id")[q]
                c = v.drop(FLAGGED)
                ax.scatter(c, i + rng.uniform(-0.16, 0.16, len(c)), s=20, color=MUTED, alpha=0.55, lw=0, label="20 random removals" if i == 0 else None)
                ax.plot([c.mean()] * 2, [i - 0.27, i + 0.27], color=INK, lw=1.4, label="Mean of the random removals" if i == 0 else None)
                ax.scatter(v[FLAGGED], i, s=64, marker="D", color=BLUE, edgecolor="white", lw=1.2, zorder=4, label="Nine flagged pairs removed" if i == 0 else None)
            ax.set_yticks(range(len(qs)), [n for _, n in qs])
            ax.set_ylim(len(qs) - 0.5, -0.5)
            ax.tick_params(labelleft=col == 0)
            ax.grid(axis="x", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
        axes[0, col].set_title(NAMES[s])
        axes[0, col].set_xlabel("Macro-F1, mean of 10 repeats")
        axes[1, col].set_xlabel("Change in macro-F1, mean of 10 repeats")
        axes[1, col].axvline(0, color=INK, lw=0.8, zorder=1)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, loc="outside lower center", ncol=3, fontsize=8)
    save(fig, "robustness_control_macro_f1")


def latex(pos: pd.DataFrame) -> str:
    tex = {"tfidf_logreg": "TF--IDF + LR", "tfidf_linsvm": "TF--IDF + linear SVM"}
    label = {"rescored": "Rescored", "retrained": "Retrained", "change": "Change"}
    d = pos[(pos.scope == "mean_10_repeats") & (pos.metric == "macro_f1")]
    body = []
    for s in tex:
        for i, r in enumerate(d[d.system == s].itertuples()):
            sign = "+" if r.quantity == "change" else ""
            v = [f"${x:{sign}.3f}$" for x in (r.flagged, r.control_mean, r.control_min, r.control_max)]
            body.append(f"    {tex[s] if i == 0 else ''} & {label[r.quantity]} & {v[0]} & {v[1]} $\\pm$ {r.control_sd:.3f} & "
                        f"[{v[2]}, {v[3]}] & {r.controls_below_flagged} of {r.n_controls} \\\\")
        body.append(r"    \midrule")
    return r"""% Generated by src/rq1/analyze_controls.py from results/rq1/baselines. Do not edit the numbers by hand.
% Needs \usepackage{booktabs}.
\begin{table*}[t]
  \centering
  \caption{Removing the nine flagged pairs compared with 20 random removals of nine unflagged pairs with the same labels.
  Values are macro-F1 on the 185 remaining pairs, averaged over the ten cross-validation repeats. Rescored: the original
  models, evaluated without the removed pairs. Retrained: the pairs are also removed from training, with the original folds.
  Exploratory; no significance test was made.}
  \label{tab:rq1-removal-control}
  \begin{tabular}{llcccc}
    \toprule
    System & Quantity & Flagged pairs & Random, mean $\pm$ SD & Random, range & Random sets below flagged \\
    \midrule
""" + "\n".join(body[:-1]) + r"""
    \bottomrule
  \end{tabular}
\end{table*}
"""


def main() -> None:
    metrics = metric_table()
    summary = summarise(metrics)
    pos = position(summary)
    for df, name in ((metrics, "metrics"), (summary, "summary"), (pos, "position")):
        df.to_csv(TABLES / f"robustness_control_{name}.csv", index=False, lineterminator="\n", float_format="%.6f")
    figure(summary)
    out = ROOT / "tables" / "rq1" / "rq1_robustness_table.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(latex(pos), encoding="utf-8", newline="\n")
    print(pos[pos.metric == "macro_f1"].to_string(index=False))


if __name__ == "__main__":
    main()

"""Figures from the saved result tables.  Run:  ``python -m src.rq1.plot_baselines``"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from src.rq1.pipelines import SYSTEMS  # noqa: E402
from src.common.project import CLASSES, ROOT, RQ1_RESULTS  # noqa: E402

TABLES, FIGURES = RQ1_RESULTS / "baselines", ROOT / "figures" / "rq1"
NAMES = {"majority": "Majority class", "tfidf_logreg": "TF-IDF + logistic regression", "tfidf_linsvm": "TF-IDF + linear SVM"}
BLUE, INK, MUTED, GRID, LIGHT = "#257de0", "#191919", "#666666", "#e6e6e6", "#9cc3f0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "ytick.left": False,
                     "axes.titlesize": 10, "axes.titlelocation": "left", "pdf.fonttype": 42})


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def macro_f1() -> None:
    ci = pd.read_csv(TABLES / "baseline_confidence_intervals.csv")
    ci = ci[(ci.bootstrap == "pair_stratified") & (ci.type == "system") & (ci.metric == "macro_f1")].set_index("target")
    rep = pd.read_csv(TABLES / "baseline_repeat_metrics.csv")
    fig, ax = plt.subplots(figsize=(6.6, 2.5))
    for i, s in enumerate(SYSTEMS):
        r = ci.loc[s]
        ax.plot([r.ci_low, r.ci_high], [i, i], color=BLUE, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(r.estimate, i, s=64, color=BLUE, edgecolor="white", lw=1.5, zorder=3,
                   label="Repeat 0 (primary), 95% bootstrap interval" if i == 0 else None)
        others = rep[(rep.system == s) & ~rep.is_primary].macro_f1
        ax.scatter(others, [i + 0.3] * len(others), s=16, color=MUTED, alpha=0.55, lw=0, zorder=2,
                   label="Repeats 1–9" if i == 0 else None)
        ax.annotate(f"{r.estimate:.3f}", (r.estimate, i), xytext=(0, 7), textcoords="offset points", ha="center")
    ax.set_yticks(range(3), [NAMES[s] for s in SYSTEMS])
    ax.set_ylim(2.55, -0.5)
    ax.set_xlim(0, max(0.6, ci.ci_high.max() + 0.05))
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Four-class macro-F1 (194 pairs)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.24), ncol=2, fontsize=8)
    save(fig, "baseline_macro_f1")


def confusion() -> None:
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", BLUE])
    short = ["Exact", "Missing", "Tangling", "M & T"]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.1), sharey=True)
    for ax, s in zip(axes, SYSTEMS):
        cm = pd.read_csv(TABLES / f"confusion_matrix_{s}.csv", index_col=0)[CLASSES]
        share = cm.div(cm.sum(axis=1), axis=0).to_numpy()
        ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, cm.iat[i, j], ha="center", va="center", color="white" if share[i, j] > 0.7 else INK)
        ax.set_xticks(range(4), short, rotation=30, ha="right")
        ax.set_yticks(range(4), short)
        ax.set_title(NAMES[s])
        ax.set_xlabel("Predicted")
        ax.set_xticks([x - 0.5 for x in range(1, 4)], minor=True)
        ax.set_yticks([x - 0.5 for x in range(1, 4)], minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("True label")
    fig.text(0.01, -0.07, "Cells show pair counts; shading shows the share of each true class. M & T = Missing and Tangling. Repeat 0.",
             color=MUTED, fontsize=8)
    save(fig, "baseline_confusion_matrices")


def per_class() -> None:
    d = pd.read_csv(TABLES / "baseline_per_class_metrics.csv")
    d = d[d.is_primary]
    fig, axes = plt.subplots(1, 4, figsize=(9, 1.9), sharey=True)
    for ax, c in zip(axes, CLASSES):
        sub = d[d["class"] == c].set_index("system").loc[SYSTEMS]
        ax.barh(range(3), sub.f1, height=0.5, color=BLUE)
        for i, v in enumerate(sub.f1):
            ax.text(v + 0.03, i, f"{v:.2f}", va="center")
        ax.set_xlim(0, 1.08)
        ax.set_xticks([0, 0.5, 1])
        ax.set_title(f"{c} (n = {sub.support.iloc[0]})", fontsize=9)
        ax.set_yticks(range(3), [NAMES[s] for s in SYSTEMS])
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("F1")
    axes[0].invert_yaxis()
    save(fig, "baseline_per_class_f1")


def sensitivity() -> None:
    leak = pd.read_csv(TABLES / "leakage_sensitivity_metrics.csv")
    mask = pd.read_csv(TABLES / "masked_identifier_sensitivity_metrics.csv")
    d = pd.concat([leak, mask[mask.analysis == "identifiers_masked"]])
    names = {"all_194_pairs": "All 194 pairs", "rescored_without_9_pairs": "Rescored without 9 pairs",
             "retrained_without_9_pairs": "Retrained without 9 pairs", "identifiers_masked": "Identifiers masked, retrained"}
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.3), sharey=True, sharex=True)
    for ax, s in zip(axes, SYSTEMS[1:]):
        for i, a in enumerate(names):
            v = d[(d.system == s) & (d.analysis == a)]
            ax.plot([v.macro_f1.min(), v.macro_f1.max()], [i, i], color=LIGHT, lw=2, solid_capstyle="round",
                    label="Range over 10 repeats" if i == 0 else None)
            ax.scatter(v.macro_f1.mean(), i, marker="|", s=90, color=INK, zorder=3, label="Mean" if i == 0 else None)
            p = v[v.is_primary].macro_f1.iloc[0]
            ax.scatter(p, i, s=48, color=BLUE, edgecolor="white", lw=1.2, zorder=4, label="Repeat 0" if i == 0 else None)
            ax.annotate(f"{p:.3f}", (p, i), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8)
        ax.set_yticks(range(4), names.values())
        ax.set_title(NAMES[s])
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("Macro-F1")
    axes[0].set_ylim(3.4, -0.6)
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.9, -0.28), ncol=3, fontsize=8)
    save(fig, "sensitivity_macro_f1")


def main() -> None:
    macro_f1(), confusion(), per_class(), sensitivity()


if __name__ == "__main__":
    main()

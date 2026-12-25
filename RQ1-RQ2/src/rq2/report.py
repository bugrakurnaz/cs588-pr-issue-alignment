"""Figures and LaTeX tables for the paper, made only from the aggregated CSV tables of Stage B. No ground truth is needed.

    python -m src.rq2.report FOLDER

``FOLDER`` holds the rq2_*.csv files. Existing figures and tables in it are written again with the same content.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from src.common.project import CLASSES, CONDITIONS, ROOT

FIGURES, LATEX = ROOT / "figures" / "rq2", ROOT / "tables" / "rq2"
INK, MUTED, GRID, BLUE = "#1f1f1e", "#6b6a66", "#e4e3de", "#2a78d6"
SHORT = {"Exact": "Exact", "Missing": "Missing", "Tangling": "Tangling", "Missing and Tangling": "Missing and\nTangling", "Uncovered": "No label"}
TEST_NAMES = {"mcnemar": "exact McNemar test on correctness", "macro_f1_permutation": "paired permutation test on macro-F1"}


def _read(folder: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(folder / f"rq2_{name}.csv", keep_default_na=True)


def _tex(text: str) -> str:
    return str(text).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def _p(value: float) -> str:
    return "$<$0.001" if value < 0.001 else f"{value:.3f}"


def _table(caption: str, label: str, columns: str, head: list[str], rows: list[list[str]]) -> str:
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    return (f"\\begin{{table}}[t]\n\\centering\\small\n\\caption{{{caption}}}\n\\label{{tab:{label}}}\n\\begin{{tabular}}{{{columns}}}\n\\toprule\n"
            + " & ".join(head) + f" \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n")


def latex(folder: Path) -> None:
    """rq2_tables.tex. Needs the booktabs package."""
    m, ci, tests, cov = (_read(folder, n) for n in ("metrics", "confidence_intervals", "prompt_comparisons", "coverage"))
    per, all_pairs = _read(folder, "per_class"), "all_pairs"
    synthetic = "SYNTHETIC TEST DATA. " if m.model_version.astype(str).str.startswith("synthetic").any() else ""
    ci = ci[(ci.subset == all_pairs) & (ci.bootstrap == "pair_stratified") & (ci.metric == "macro_f1") & ci.contrast.isna()].set_index(["model_version", "condition"])
    cov = cov.set_index(["model_version", "condition"])
    main = m[m.subset == all_pairs]
    parts = [_table(synthetic + f"Results by prompt on {main.n.iloc[0]} pairs. Pairs without a usable label count as wrong. Intervals: 95\\% paired bootstrap.",
                    "rq2-results", "llrlrrr", ["Model", "Prompt", "Macro-F1", "95\\% CI", "Weighted F1", "Accuracy", "Coverage"],
                    [[_tex(r.model_version), r.condition, f"{r.macro_f1:.3f}", "[{:.3f}, {:.3f}]".format(*ci.loc[(r.model_version, r.condition), ["ci_low", "ci_high"]]),
                      f"{r.weighted_f1:.3f}", f"{r.accuracy:.3f}", f"{cov.loc[(r.model_version, r.condition), 'coverage']:.3f}"] for r in main.itertuples()])]
    t = tests[tests.subset == all_pairs]
    primary = t.primary_test.iloc[0]
    parts.append(_table(
        synthetic + f"Differences between prompts within each model. $p$ values are Holm-adjusted over {len(t)} contrasts. "
        f"Primary test: {TEST_NAMES[primary]}. The other columns are complementary. H2 covers the contrasts marked with *.",
        "rq2-contrasts", "llrlrrrr",
        ["Model", "Contrast", "$\\Delta$ macro-F1", "95\\% CI", "$p$ macro-F1", "$p$ macro-F1, groups", "$\\Delta$ accuracy", "$p$ McNemar"],
        [[_tex(r.model_version), _tex(r.contrast.replace(" - ", " vs. ")) + ("*" if r.part_of_h2 else ""), f"{r.macro_f1_difference:+.3f}",
          f"[{r.macro_f1_ci_low:+.3f}, {r.macro_f1_ci_high:+.3f}]", _p(r.p_holm_macro_f1_pair_level), _p(r.p_holm_macro_f1_group_level),
          f"{r.accuracy_difference:+.3f}", _p(r.p_holm_mcnemar)] for r in t.itertuples()]))
    per = per[per.subset == all_pairs]
    wide = [[_tex(k[0]), k[1]] + [f"{v:.2f}" for c in CLASSES for v in g[g["class"] == c][["precision", "recall", "f1"]].iloc[0]]
            for k, g in per.groupby(["model_version", "condition"], sort=False)]
    parts.append(_table(synthetic + "Precision, recall and F1 of each class: " + "; ".join(CLASSES) + ".", "rq2-classes", "ll" + "rrr" * 4,
                        ["Model", "Prompt"] + ["P", "R", "F1"] * 4, wide))
    sub = m[m.subset != all_pairs]
    if len(sub):
        parts.append(_table(synthetic + "Sensitivity to the set of pairs. The common subsets are descriptive.", "rq2-subsets", "lrllrr",
                            ["Subset", "Pairs", "Model", "Prompt", "Macro-F1", "Accuracy"],
                            [[_tex(r.subset), str(r.n), _tex(r.model_version), r.condition, f"{r.macro_f1:.3f}", f"{r.accuracy:.3f}"] for r in sub.itertuples()]))
    LATEX.mkdir(parents=True, exist_ok=True)
    (LATEX / "rq2_tables.tex").write_text("% Made by src/report.py from the rq2_*.csv files. Needs \\usepackage{booktabs}.\n\n" + "\n".join(parts), encoding="utf-8", newline="\n")


def figures(folder: Path) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcdefaults()  # RQ1 sets its own style when both run in one process
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": "#c9c8c2", "font.size": 9,
                         "svg.hashsalt": "rq2"})

    def save(fig, name):
        if synthetic:
            fig.text(0.5, 0.5, "SYNTHETIC TEST DATA", ha="center", va="center", rotation=20, fontsize=26, color="#d03b3b", alpha=0.25, zorder=10)
        fig.savefig(FIGURES / f"{name}.png", dpi=200, bbox_inches="tight", metadata={"Software": None})
        fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
        plt.close(fig)

    ci = _read(folder, "confidence_intervals")
    synthetic = ci.model_version.astype(str).str.startswith("synthetic").any()
    ci = ci[(ci.subset == "all_pairs") & (ci.bootstrap == "pair_stratified") & (ci.metric == "macro_f1")]
    for name, d, label, zero in (("rq2_macro_f1", ci[ci.contrast.isna()], "condition", False),
                                 ("rq2_macro_f1_differences", ci[ci.contrast.notna()], "contrast", True)):
        models = list(dict.fromkeys(d.model_version))
        fig, axes = plt.subplots(len(models), 1, figsize=(6.4, 0.6 + 1.25 * len(models)), sharex=True, squeeze=False)
        for ax, model in zip(axes[:, 0], models):
            rows = d[d.model_version == model]
            for i, r in enumerate(rows.itertuples()):
                ax.plot([r.ci_low, r.ci_high], [i, i], color=BLUE, lw=2, solid_capstyle="round")
                ax.scatter(r.estimate, i, s=52, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
                ax.annotate(f"{r.estimate:+.3f}" if zero else f"{r.estimate:.3f}", (r.estimate, i), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
            ax.set_yticks(range(len(rows)), [getattr(r, label).replace(" - ", " vs. ") for r in rows.itertuples()])
            ax.set_ylim(len(rows) - 0.5, -0.8)
            ax.set_title(model, loc="left", fontsize=9, fontweight="bold")
            ax.grid(axis="x", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            ax.spines[["top", "right", "left"]].set_visible(False)
            if zero:
                ax.axvline(0, color=MUTED, lw=1)
            else:
                ax.set_xlim(left=0)
        axes[-1, 0].set_xlabel(("Difference in macro-F1" if zero else "Four-class macro-F1") + f", {d.n.iloc[0]} pairs, 95% bootstrap interval")
        fig.tight_layout()
        save(fig, name)

    cm = _read(folder, "confusion_matrices")
    cm = cm[cm.subset == "all_pairs"]
    models, columns = list(dict.fromkeys(cm.model_version)), [*CLASSES, "Uncovered"]
    ramp = LinearSegmentedColormap.from_list("blue", ["#f5f9fe", "#86b6ef", "#184f95"])
    fig, axes = plt.subplots(len(models), 3, figsize=(10.4, 3.1 * len(models) + 0.4), squeeze=False)
    for i, model in enumerate(models):
        for j, condition in enumerate(CONDITIONS):
            ax, t = axes[i, j], cm[(cm.model_version == model) & (cm.condition == condition)].set_index("truth")[columns].loc[CLASSES]
            share = t.div(t.sum(axis=1).where(lambda s: s > 0, 1), axis=0)
            ax.pcolormesh(share.to_numpy(), cmap=ramp, vmin=0, vmax=1, edgecolor="white", linewidth=2)
            for y in range(4):
                for x in range(5):
                    ax.text(x + 0.5, y + 0.5, int(t.iloc[y, x]), ha="center", va="center", color="white" if share.iloc[y, x] > 0.6 else INK)
            ax.set_xticks([x + 0.5 for x in range(5)], [SHORT[c] for c in columns] if i == len(models) - 1 else [""] * 5, rotation=40, ha="right", rotation_mode="anchor")
            ax.set_yticks([y + 0.5 for y in range(4)], [SHORT[c] for c in CLASSES] if j == 0 else [""] * 4)
            ax.invert_yaxis()
            ax.set_aspect("equal")
            ax.tick_params(length=0)
            ax.spines[:].set_visible(False)
            ax.set_title(f"{model}, {condition}", fontsize=9)
    fig.supylabel("True class", fontsize=9)
    fig.supxlabel("Predicted class. Numbers are pairs; colour is the share of the true class.", fontsize=9)
    fig.tight_layout()
    save(fig, "rq2_confusion_matrices")


def build(folder: Path) -> None:
    latex(Path(folder))
    figures(Path(folder))


if __name__ == "__main__":
    if len(sys.argv) != 2 or not (Path(sys.argv[1]) / "rq2_metrics.csv").exists():
        raise SystemExit("usage: python -m src.rq2.report FOLDER   (the folder with the rq2_*.csv files)")
    try:
        build(Path(sys.argv[1]))
    except FileNotFoundError as e:
        raise SystemExit(f"STOPPED: {e}") from None

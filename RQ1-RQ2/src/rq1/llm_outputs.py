"""Figures and LaTeX for ``src.rq1.score_llm``. Reads only the tables passed in."""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src.rq1.pipelines import SYSTEMS
from src.common.project import CLASSES
from src.rq1.plot_baselines import BLUE, GRID, INK, MUTED, NAMES

BASE = "#8a8a8a"


def _save(fig, out: Path, name: str, synthetic: bool) -> None:
    if synthetic:
        fig.text(0.5, 0.5, "SYNTHETIC TEST DATA", fontsize=26, color="#c0392b", alpha=0.35, ha="center", va="center", rotation=12)
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def _intervals(ax, d: pd.DataFrame, labels: list[str], colors: list[str]) -> None:
    for i, (r, color) in enumerate(zip(d.itertuples(), colors)):
        ax.plot([r.ci_low, r.ci_high], [i, i], color=color, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(r.estimate, i, s=48, color=color, edgecolor="white", lw=1.2, zorder=3)
        ax.annotate(f"{r.estimate:.3f}", (r.estimate, i), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.7)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def figures(tables: dict, matrices: dict, out: Path, synthetic: bool) -> None:
    ci = tables["llm_confidence_intervals"]
    ci = ci[(ci.bootstrap == "pair_stratified") & (ci.metric == "macro_f1")]
    llms = list(matrices)

    d = ci[ci.type == "system"].set_index("target").loc[[*SYSTEMS, *llms]]
    fig, ax = plt.subplots(figsize=(6.6, 0.8 + 0.42 * len(d)))
    _intervals(ax, d, [NAMES.get(t, t) for t in d.index], [BASE] * 3 + [BLUE] * len(llms))
    ax.set_xlim(0, max(0.6, d.ci_high.max() + 0.05))
    ax.set_xlabel("Four-class macro-F1 (194 pairs), 95% bootstrap interval. Grey: baselines. Blue: language models.")
    _save(fig, out, "llm_macro_f1", synthetic)

    fig, axes = plt.subplots(1, 3, figsize=(9, 0.9 + 0.42 * len(llms)), sharey=True, sharex=True)
    for ax, q in zip(axes, SYSTEMS):
        d = ci[(ci.type == "difference") & (ci.minus_baseline == q)].set_index("target").loc[llms]
        ax.axvline(0, color=INK, lw=0.8, zorder=1)
        _intervals(ax, d, llms, [BLUE] * len(llms))
        ax.set_title(f"minus {NAMES[q]}", fontsize=9)
        ax.set_xlabel("Macro-F1 difference")
    _save(fig, out, "llm_minus_baselines", synthetic)

    cmap, short, cols = LinearSegmentedColormap.from_list("blue", ["#ffffff", BLUE]), ["Exact", "Missing", "Tangling", "M & T"], 3
    n_rows = -(-len(llms) // cols)
    fig, axes = plt.subplots(n_rows, cols, figsize=(9.6, 3.3 * n_rows), squeeze=False, layout="constrained")
    for ax in axes.flat[len(llms):]:
        ax.set_axis_off()
    for ax, name in zip(axes.flat, llms):
        cm = matrices[name]
        share = cm.div(cm.sum(axis=1), axis=0).to_numpy()
        ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
        for i in range(4):
            for j in range(5):
                ax.text(j, i, cm.iat[i, j], ha="center", va="center", color="white" if share[i, j] > 0.7 else INK)
        ax.axvline(3.5, color=MUTED, lw=1)
        ax.set_xticks(range(5), [*short, "Uncovered"], rotation=30, ha="right")
        ax.set_yticks(range(4), short)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True label")
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    _save(fig, out, "llm_confusion_matrices", synthetic)


_ESCAPE = {"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", **{c: "\\" + c for c in "&%$#_{}"}}
TEX = {"majority": "Majority class", "tfidf_logreg": "TF--IDF + LR", "tfidf_linsvm": "TF--IDF + linear SVM"}


def escape(text: str) -> str:
    return re.sub(r"[\\~^&%$#_{}]", lambda m: _ESCAPE[m.group()], text)


def _p(v: float) -> str:
    return "$<$0.001" if v < 0.001 else f"{v:.3f}"


def latex(tables: dict, synthetic: bool) -> str:
    m = tables["llm_metrics"]
    m = m[m.subset == "all_pairs"].set_index("target")
    ci = tables["llm_confidence_intervals"]
    ci = ci[ci.metric == "macro_f1"]
    s = ci[(ci.type == "system") & (ci.bootstrap == "pair_stratified")].set_index("target")
    d = ci[ci.type == "difference"].set_index(["bootstrap", "target", "minus_baseline"])
    comp = tables["llm_vs_baseline_comparisons"]
    name = lambda t: TEX.get(t, escape(t))  # noqa: E731
    main = "\n".join(
        f"    {name(t)} & {r.macro_f1:.3f} & [{s.ci_low[t]:.3f}, {s.ci_high[t]:.3f}] & {r.weighted_f1:.3f} & {r.accuracy:.3f} & "
        f"{r.balanced_accuracy:.3f} & {r.misalignment_f1_conservative:.3f} & {r.misalignment_f1_covered_only:.3f} & {100 * r.coverage:.1f} \\\\"
        for t, r in m.iterrows())
    classes = "\n".join(f"    {name(t)} & " + " & ".join(f"{r[f'f1[{c}]']:.3f}" for c in CLASSES) + r" \\" for t, r in m.iterrows())
    rows = []
    for r in comp.itertuples():
        if not r.delivered:
            rows.append(f"    {name(r.target)} & {name(r.baseline)} & \\multicolumn{{5}}{{c}}{{registered, not delivered}} \\\\")
            continue
        a, g = (d.loc[(k, r.target, r.baseline)] for k in ("pair_stratified", "dependency_group"))
        rows.append(f"    {name(r.target)} & {name(r.baseline)} & {a.estimate:+.3f} & [{a.ci_low:.3f}, {a.ci_high:.3f}] & "
                    f"[{g.ci_low:.3f}, {g.ci_high:.3f}] & {_p(r.p_holm_pair_level)} & {_p(r.p_holm_group_level)} \\\\")
    pairs = "\n".join(rows)
    c = tables["llm_common_subset_metrics"]
    c = c[(c.type == "system") & (c.metric == "macro_f1")] if "metric" in c else c.iloc[:0]
    c = {k: d.set_index("target") for k, d in c.groupby("subset")}
    size = {k: int(d.n.iloc[0]) for k, d in tables["llm_common_subset_metrics"].groupby("subset")}
    cell = lambda k, t: f"{c[k].estimate[t]:.3f} & [{c[k].ci_low[t]:.3f}, {c[k].ci_high[t]:.3f}]" if k in c else "-- & --"  # noqa: E731
    common = "\n".join(f"    {name(t)} & {r.macro_f1:.3f} & {cell('common_full_input', t)} & {cell('common_answered', t)} \\\\"
                       for t, r in m.iterrows())
    warn = r"\textbf{SYNTHETIC TEST DATA, NOT A RESULT.} " if synthetic else ""
    return rf"""% Generated by src/rq1/score_llm.py. Do not edit the numbers by hand. Needs \usepackage{{booktabs}}.
\begin{{table*}}[t]
  \centering
  \small
  \caption{{{warn}Four-class and binary results on the 194-pair internal benchmark (retrospective classification of the
  final PR state). Intervals: 95\% paired bootstrap stratified by class, conditional on the predictions. Pairs without a usable
  answer count as errors, except in the covered-only column.}}
  \label{{tab:rq1-llm}}
  \begin{{tabular}}{{lcccccccc}}
    \toprule
    & & & & & & \multicolumn{{2}}{{c}}{{Misalignment F1}} & \\
    \cmidrule(lr){{7-8}}
    System & Macro-F1 & 95\% CI & Weighted F1 & Accuracy & Bal.\ acc. & All pairs & Covered & Coverage (\%) \\
    \midrule
{main}
    \bottomrule
  \end{{tabular}}
\end{{table*}}

\begin{{table*}}[t]
  \centering
  \caption{{{warn}Macro-F1 differences between each language model and each baseline. $p$-values: two-sided permutation tests,
  Holm-adjusted over the {len(comp)} preregistered comparisons.}}
  \label{{tab:rq1-llm-vs-baselines}}
  \begin{{tabular}}{{llccccc}}
    \toprule
    System & Baseline & Difference & 95\% CI (pairs) & 95\% CI (groups) & $p$ (pairs) & $p$ (groups) \\
    \midrule
{pairs}
    \bottomrule
  \end{{tabular}}
\end{{table*}}

\begin{{table*}}[t]
  \centering
  \caption{{{warn}Per-class F1. Missing and Tangling has only four pairs, so its values are descriptive.}}
  \label{{tab:rq1-llm-per-class}}
  \begin{{tabular}}{{lcccc}}
    \toprule
    System & Exact ($n=132$) & Missing ($n=26$) & Tangling ($n=32$) & Miss.\ and Tang.\ ($n=4$) \\
    \midrule
{classes}
    \bottomrule
  \end{{tabular}}
\end{{table*}}

\begin{{table*}}[t]
  \centering
  \small
  \caption{{{warn}Macro-F1 on common subsets. Within a column, every system is scored on the same pairs. The 194-pair column is the
  primary analysis. Full input: every model received the pair untruncated. Answered: every model gave a usable answer.
  The subset results are descriptive.}}
  \label{{tab:rq1-llm-common}}
  \begin{{tabular}}{{lccccc}}
    \toprule
    & All ($n=194$) & \multicolumn{{2}}{{c}}{{Full input ($n={size["common_full_input"]}$)}} & \multicolumn{{2}}{{c}}{{Answered ($n={size["common_answered"]}$)}} \\
    \cmidrule(lr){{2-2}} \cmidrule(lr){{3-4}} \cmidrule(lr){{5-6}}
    System & Macro-F1 & Macro-F1 & 95\% CI & Macro-F1 & 95\% CI \\
    \midrule
{common}
    \bottomrule
  \end{{tabular}}
\end{{table*}}
"""

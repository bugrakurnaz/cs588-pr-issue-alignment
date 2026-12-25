"""Figures for the RQ1 manuscript, from ``Results``. A pending value is written as "pending" and no mark is drawn for it."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import src.rq1.plot_baselines  # noqa: E402,F401  the shared plot style
from src.common.project import CLASSES  # noqa: E402
from src.rq1.paper_results import SYNTHETIC_MARK, TABLES, Results, System  # noqa: E402

COLORS = {"baseline": "#8a8a8a", "anthropic": "#2a78d6", "openai": "#eb6834"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SHORT = {"Exact": "Exact", "Missing": "Missing", "Tangling": "Tangling", "Missing and Tangling": "M & T", "Uncovered": "No label"}


def _finish(fig, r: Results, out: Path, name: str, pending: bool) -> None:
    if r.synthetic:
        fig.text(0.5, 0.5, SYNTHETIC_MARK, fontsize=26, color="#c0392b", alpha=0.35, ha="center", va="center", rotation=12)
    if pending:
        fig.text(1, 1.0, "PENDING: language models not scored", fontsize=9, color="#b3261e", weight="bold", ha="right", va="bottom")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def _positions(systems: list[System]) -> list[float]:
    """One row per system with a gap between the groups."""
    y, out, last = 0.0, [], None
    for s in systems:
        group = s.model if s.condition else "baseline"
        y += 0 if last is None else 1 if group == last else 1.5
        out.append(y)
        last = group
    return out


def _axis(ax, systems, y, labels=True) -> None:
    ax.set_yticks(y, [s.label for s in systems] if labels else [""] * len(y))
    ax.set_ylim(max(y) + 0.6, -0.8)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _point(ax, y, v, color, x_pending, fmt=".3f") -> None:
    if v is None:
        ax.text(x_pending, y, "pending", color=MUTED, fontsize=8, style="italic", va="center", ha="center")
        return
    ax.plot([v[1], v[2]], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
    ax.scatter(v[0], y, s=40, color=color, edgecolor="white", lw=1.2, zorder=3)
    ax.annotate(f"{v[0]:{fmt}}", (v[0], y), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7.5)


def scores(r: Results, out: Path) -> None:
    y = _positions(r.systems)
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.7), sharey=True)
    for ax, (m, title) in zip(axes, (("macro_f1", "Macro-F1 (primary)"), ("accuracy", "Accuracy"), ("weighted_f1", "Weighted F1"))):
        for s, yy in zip(r.systems, y):
            _point(ax, yy, r.metric(s, m), COLORS[s.provider], 0.5)
        ax.set_xlim(0, 1)
        ax.set_title(title)
        ax.set_xlabel("Score, 95% bootstrap interval")
        _axis(ax, r.systems, y)
    _finish(fig, r, out, "fig_llm_scores", not r.final)


def differences(r: Results, out: Path) -> None:
    y = _positions(r.llms)
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.9), sharey=True, sharex=True)
    for ax, b in zip(axes, r.baselines):
        for s, yy in zip(r.llms, y):
            v = r.comparison(s, b.key)
            _point(ax, yy, v and (v["difference"], v["low"], v["high"]), COLORS[s.provider], 0.0, "+.3f")
        ax.axvline(0, color=INK, lw=0.8, zorder=1, alpha=1 if r.final else 0.15)
        ax.set_title(f"minus {b.model}")
        ax.set_xlabel("Macro-F1 difference")
        _axis(ax, r.llms, y)
        if not r.final:
            ax.set_xlim(-0.5, 0.5)
    _finish(fig, r, out, "fig_llm_differences", not r.final)


def _confusion(r: Results, systems: list[System], out: Path, name: str, cols: int, size: tuple) -> None:
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", COLORS["anthropic"]])
    rows = -(-len(systems) // cols)
    uncovered = any(r.matrix(s) is not None and r.matrix(s).Uncovered.sum() for s in systems)
    columns = [*CLASSES, "Uncovered"] if uncovered else CLASSES
    fig, axes = plt.subplots(rows, cols, figsize=size, squeeze=False, sharex=True, sharey=True, layout="constrained")
    for ax, s in zip(axes.flat, systems):
        cm = r.matrix(s)
        ax.set_title(s.label, fontsize=9)
        ax.set_xticks(range(len(columns)), [SHORT[c] for c in columns], rotation=30, ha="right")
        ax.set_yticks(range(4), [SHORT[c] for c in CLASSES])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        if cm is None:
            ax.imshow([[0.0] * len(columns)] * 4, cmap=LinearSegmentedColormap.from_list("g", ["#f4f4f4", "#f4f4f4"]))
            ax.text((len(columns) - 1) / 2, 1.5, "pending", ha="center", va="center", color=MUTED, style="italic", fontsize=10)
            continue
        cm = cm[columns]
        share = cm.div(cm.sum(axis=1), axis=0).to_numpy()
        ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
        for i in range(4):
            for j in range(len(columns)):
                ax.text(j, i, int(cm.iat[i, j]), ha="center", va="center", color="white" if share[i, j] > 0.7 else INK, fontsize=9)
    fig.supxlabel("Predicted label", fontsize=9, color=MUTED)
    fig.supylabel("True label", fontsize=9, color=MUTED)
    _finish(fig, r, out, name, any(r.matrix(s) is None for s in systems))


def confusion(r: Results, out: Path) -> None:
    _confusion(r, r.baselines, out, "fig_baseline_confusion", 3, (7.2, 2.5))
    _confusion(r, r.llms, out, "fig_llm_confusion", 3, (7.4, 4.6))


def classes(r: Results, out: Path) -> None:
    y = _positions(r.systems)
    fig, axes = plt.subplots(1, 4, figsize=(9.4, 3.4), sharey=True, sharex=True)
    for ax, c in zip(axes, CLASSES):
        n = 0
        for s, yy in zip(r.systems, y):
            v = r.per_class(s, c)
            if v is None:
                ax.text(0.5, yy, "pending", color=MUTED, fontsize=8, style="italic", va="center", ha="center")
                continue
            n = v["support"]
            ax.barh(yy, v["f1"], height=0.55, color=COLORS[s.provider])
            ax.text(v["f1"] + 0.03, yy, f"{v['f1']:.2f}", va="center", fontsize=8)
        ax.set_xlim(0, 1.12)
        ax.set_xticks([0, 0.5, 1])
        ax.set_title(f"{SHORT[c]} (n = {n})", fontsize=9)
        ax.set_xlabel("F1")
        _axis(ax, r.systems, y)
    _finish(fig, r, out, "fig_llm_classes", not r.final)


def leakage(r: Results, out: Path) -> None:
    y = _positions(r.systems)
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    top = 0.6
    for s, yy in zip(r.systems, y):
        a, b, t = r.metric(s, "macro_f1"), r.without_later_text(s), r.retrained(s)
        if a is None:
            ax.text(0.3, yy, "pending", color=MUTED, fontsize=8, style="italic", va="center", ha="center")
            continue
        top = max(top, a[0] + 0.05, b[0] + 0.05)
        ax.plot([a[0], b[0]], [yy, yy], color=COLORS[s.provider], lw=1.5, zorder=2)
        first = s is r.systems[0]
        ax.scatter(a[0], yy, s=44, color=COLORS[s.provider], zorder=3, label="All 194 pairs" if first else None)
        ax.scatter(b[0], yy, s=44, facecolor="white", edgecolor=COLORS[s.provider], lw=1.6, zorder=4, label="185 pairs, same predictions" if first else None)
        if t:
            ax.scatter(t[0], yy, s=44, marker="x", color=COLORS[s.provider], lw=1.8, zorder=4, label="185 pairs, trained again (baselines)" if first else None)
    ax.set_xlim(0, min(1, top))
    ax.set_xlabel("Macro-F1")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=3, fontsize=8, handletextpad=0.2)
    _axis(ax, r.systems, y)
    _finish(fig, r, out, "fig_llm_leakage", not r.final)


def cost(r: Results, out: Path) -> None:
    y = _positions(r.llms)
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.7), sharey=True)
    for ax, (q, title) in zip(axes, (("latency_s", "Latency per request (s)"), ("output_tokens", "Output tokens per request"), ("cost_usd", "Total cost (USD)"))):
        for s, yy in zip(r.llms, y):
            v = r.cost(s, q)
            if v is None:
                ax.text(0.5, yy, "pending", color=MUTED, fontsize=8, style="italic", va="center", ha="center")
            elif q == "cost_usd":
                ax.barh(yy, v["total"], height=0.5, color=COLORS[s.provider])
                ax.annotate(f"{v['total']:.2f}", (v["total"], yy), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
            else:
                ax.plot([v["q1"], v["q3"]], [yy, yy], color=COLORS[s.provider], lw=2, solid_capstyle="round")
                ax.scatter(v["median"], yy, s=40, color=COLORS[s.provider], edgecolor="white", lw=1.2, zorder=3)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.12 if r.final else 1)
        ax.set_title(title)
        ax.set_xlabel("" if q == "cost_usd" else "Median and quartiles")
        _axis(ax, r.llms, y)
    _finish(fig, r, out, "fig_llm_cost", not r.final)


def controls(r: Results, out: Path) -> None:
    """Verified Phase 3 result: every control set is one mark."""
    d = pd.read_csv(TABLES / "robustness_control_summary.csv")
    d = d[(d.scope == "mean_10_repeats") & (d.metric == "macro_f1")]
    fig, ax = plt.subplots(figsize=(4.6, 1.75))
    for i, (s, name) in enumerate((("tfidf_logreg", "LR"), ("tfidf_linsvm", "Linear SVM"))):
        x = d[d.system == s].set_index("set_id").change
        c = x.drop("flagged")
        ax.scatter(c, [i] * len(c), s=26, color=COLORS["baseline"], alpha=0.6, lw=0, label="20 matched random removals" if i == 0 else None)
        ax.scatter(x["flagged"], i, s=60, marker="D", color=COLORS["openai"], edgecolor="white", lw=1, zorder=3, label="Nine flagged pairs" if i == 0 else None)
        ax.annotate(f"{x['flagged']:+.3f}".replace("-", "\u2212"), (x["flagged"], i), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks([0, 1], ["LR", "Linear SVM"])
    ax.set_ylim(1.5, -0.6)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Change in macro-F1 when the nine pairs leave the training data")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.38), ncol=2, fontsize=8)
    fig.savefig(out / "fig_controls.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def build(r: Results, out: Path) -> list[str]:
    out = Path(out)
    for f in (scores, differences, confusion, classes, leakage, cost, controls):
        f(r, out)
    return sorted(p.name for p in out.glob("fig_*.pdf"))

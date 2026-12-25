from itertools import product

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from src.common.project import CLASSES, ROOT

FIGURES = ROOT / "figures" / "rq2"
TICKS = [label.replace("and Tangling", "and\nTangling") for label in CLASSES]
INK, MUTED, KEPT, EMPTY = "#1f1f1e", "#6b6a66", "#ecebe7", "#fafaf8"
STYLE = {"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "font.size": 8}
BLUES = LinearSegmentedColormap.from_list("blue", ["#dbe9fa", "#86b6ef", "#184f95"])


def draw_panel(ax, counts, top):
    for y, x in product(range(len(CLASSES)), repeat=2):
        n = int(counts[y, x])
        fill = KEPT if x == y else BLUES(n / top) if n else EMPTY
        ax.add_patch(Rectangle((x, y), 1, 1, facecolor=fill, edgecolor="white", linewidth=2))
        if n:
            ink = MUTED if x == y else "white" if n / top > 0.75 else INK
            ax.text(x + 0.5, y + 0.5, n, ha="center", va="center", color=ink)
    ax.set(xlim=(0, len(CLASSES)), ylim=(len(CLASSES), 0), aspect="equal")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)


def draw(moves):
    panels = moves.groupby(["model_version", "from_condition", "to_condition"], sort=False)
    models = moves.model_version.nunique()
    top = max(1, moves[moves.from_label != moves.to_label].pairs.max())
    centers, blank = [i + 0.5 for i in range(len(CLASSES))], [""] * len(CLASSES)
    with plt.rc_context():
        plt.rcdefaults()
        plt.rcParams.update(STYLE)
        fig, axes = plt.subplots(models, len(panels) // models, figsize=(7.2, 2.25 * models + 0.6))
        for i, ((model, before, after), panel) in enumerate(panels):
            ax, last_row, first_column = axes.flat[i], i >= len(axes.flat) - axes.shape[1], i % axes.shape[1] == 0
            table = panel.pivot(index="from_label", columns="to_label", values="pairs").loc[CLASSES, CLASSES]
            draw_panel(ax, table.to_numpy(), top)
            ax.set_xticks(centers, TICKS if last_row else blank, rotation=40, ha="right", rotation_mode="anchor")
            ax.set_yticks(centers, TICKS if first_column else blank)
            ax.set_title(f"{model}:\n{before} to {after}", fontsize=8)
        fig.supylabel("Label with the first prompt", fontsize=8)
        note = "Label with the second prompt. Numbers are pairs. Gray: same label. Blue: the label changed."
        fig.supxlabel(note, fontsize=8)
        fig.tight_layout(h_pad=2)
        FIGURES.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURES / "rq2_label_changes.pdf", bbox_inches="tight", metadata={"CreationDate": None})
        fig.savefig(FIGURES / "rq2_label_changes.png", dpi=200, bbox_inches="tight", metadata={"Software": None})
        plt.close(fig)

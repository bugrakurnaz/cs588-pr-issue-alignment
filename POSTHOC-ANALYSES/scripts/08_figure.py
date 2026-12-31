"""Confusion matrices of eight systems (Figure 4 of the paper)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import FIGURES, RESULTS

FIGURES.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
cm = pd.read_csv(RESULTS / "confusion_matrices_all_systems.csv")
C = ["Exact", "Missing", "Tangling", "Missing and Tangling"]
names = [s for s in cm.system.unique() if s != "Majority class"]
fig, axes = plt.subplots(2, 4, figsize=(7, 3.7), sharex=True, sharey=True)
for ax, s in zip(axes.flat, names[:1] + names[2:5] + names[1:2] + names[5:]):
    m = cm[cm.system == s].set_index("truth").loc[C, C].to_numpy()
    ax.imshow(m / m.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)  # colour: share of the true class
    for i in range(4):
        for j in range(4):
            ax.text(j, i, m[i, j], ha="center", va="center", fontsize=7, color="white" if m[i, j] / m[i].sum() > 0.55 else "#0b0b0b", fontweight="bold" if i == j else "normal")
    ax.set_title(s.replace("Claude Sonnet 5.6", "Claude").replace("GPT-6.1 Sol", "GPT"), fontsize=8)
    ax.set_xticks(range(4), ["E", "M", "T", "M&T"])
    ax.set_yticks(range(4), [f"{n} ({k})" for n, k in zip(["Exact", "Missing", "Tangling", "M&T"], m.sum(1))])
    ax.tick_params(length=0, labelsize=7)
    ax.spines[:].set_visible(False)
fig.supxlabel("Predicted label", fontsize=8)
fig.supylabel("Human label", fontsize=8)
fig.tight_layout(h_pad=1.0)
fig.savefig(FIGURES / "confusion_matrices.pdf", metadata={"CreationDate": None})
fig.savefig(FIGURES / "confusion_matrices.png", dpi=200)

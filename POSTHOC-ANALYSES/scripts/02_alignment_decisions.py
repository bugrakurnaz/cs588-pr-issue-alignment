"""Missing and Tangling as two binary tasks, and one table of comparable metrics for all nine systems.

Post hoc: no hypothesis test is made, only intervals. The binary decisions are the projection of the
four-class label. Intervals: 10,000 percentile bootstrap resamples of the pairs within each true class (as registered), and of
whole dependency groups as a sensitivity analysis. The resamples are the same for all systems.
"""
import numpy as np
import pandas as pd

from common import (BASELINES, CLASSES, CONDITIONS, DIMENSIONS, GROUP_SEED, MODELS, PAIR_SEED, RESAMPLES, bootstrap_scores, cell_indicators,
                    group_weights, percentile_ci, reference, save, scores, stratified_weights, systems)


def div(a, b):
    return np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=b != 0)


def binary(cm, positive):
    """Metrics of one dimension from 4x5 count matrices (rows truth, columns prediction; the last column is empty here)."""
    p = np.array([c in positive for c in CLASSES])
    cm = np.asarray(cm, float)[..., :4]
    tp, fn = cm[..., p, :][..., p].sum((-1, -2)), cm[..., p, :][..., ~p].sum((-1, -2))
    fp, tn = cm[..., ~p, :][..., p].sum((-1, -2)), cm[..., ~p, :][..., ~p].sum((-1, -2))
    f1, f0 = div(2 * tp, 2 * tp + fp + fn), div(2 * tn, 2 * tn + fp + fn)
    rec, spec = div(tp, tp + fn), div(tn, tn + fp)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn), dict(precision=div(tp, tp + fp), recall=rec, specificity=spec, f1=f1, macro_f1=(f1 + f0) / 2,
                                                  accuracy=div(tp + tn, tp + tn + fp + fn), balanced_accuracy=(rec + spec) / 2)


y, group = reference()
S = systems(y.index)
cells = {s: cell_indicators(y.label, p) for s, p in S.items()}
weights = {"pair_stratified": stratified_weights(y.label, RESAMPLES, PAIR_SEED), "dependency_group": group_weights(group, RESAMPLES, GROUP_SEED)}
draws = {w: {s: (W @ c).reshape(-1, 4, 5) for s, c in cells.items()} for w, W in weights.items()}

metrics, intervals, differences = [], [], []
for dim, positive in DIMENSIONS.items():
    boot = {w: {s: binary(d, positive)[1] for s, d in x.items()} for w, x in draws.items()}
    point = {s: tuple({k: float(v) for k, v in part.items()} for part in binary(c.sum(0).reshape(4, 5), positive)) for s, c in cells.items()}
    for s in S:
        counts, m = point[s]
        metrics.append(dict(dimension=dim, system=s, support_positive=int(counts["tp"] + counts["fn"]), support_negative=int(counts["fp"] + counts["tn"]),
                            **{k: int(v) for k, v in counts.items()}, precision_defined=bool(counts["tp"] + counts["fp"]), **m))
        for w in boot:
            for k in m:
                lo, hi = percentile_ci(boot[w][s][k])
                intervals.append(dict(dimension=dim, system=s, bootstrap=w, metric=k, estimate=m[k], ci_low=lo, ci_high=hi))
    pairs = [(f"{m}, {c}", "TF-IDF + LR") for m in MODELS.values() for c in CONDITIONS]
    pairs += [(f"{m}, {a}", f"{m}, {b}") for m in MODELS.values() for a, b in (("rubric", "minimal"), ("decomposed", "minimal"), ("decomposed", "rubric"))]
    for a, b in pairs:
        for w in boot:
            for k in ("precision", "recall", "specificity", "f1", "macro_f1", "balanced_accuracy"):
                lo, hi = percentile_ci(boot[w][a][k] - boot[w][b][k])
                differences.append(dict(dimension=dim, first=a, second=b, bootstrap=w, metric=k, difference=point[a][1][k] - point[b][1][k], ci_low=lo, ci_high=hi))
save(metrics, "dimension_metrics.csv")
save(intervals, "dimension_confidence_intervals.csv")
save(differences, "dimension_differences.csv")

wide, classes, confusion = [], [], []
for s, c in cells.items():
    cm = c.sum(0).reshape(4, 5)
    m = {k: float(v) for k, v in scores(cm).items()}
    b = {k: bootstrap_scores({s: c}, weights["pair_stratified"])[s][k] for k in ("macro_f1", "weighted_f1", "accuracy", "balanced_accuracy", "misalignment_f1_conservative")}
    row = dict(system=s)
    for k, name in dict(macro_f1="macro_f1", weighted_f1="weighted_f1", accuracy="accuracy", balanced_accuracy="balanced_accuracy", misalignment_f1_conservative="misaligned_f1").items():
        lo, hi = percentile_ci(b[k])
        row |= {name: m[k], f"{name}_low": lo, f"{name}_high": hi}
    wide.append(row | dict(misaligned_precision=m["misalignment_precision_conservative"], misaligned_recall=m["misalignment_recall_conservative"]))
    for i, k in enumerate(CLASSES):
        classes.append(dict(system=s, label=k, support=int(cm[i].sum()), predicted=int(cm[:, i].sum()), precision=m[f"precision[{k}]"], recall=m[f"recall[{k}]"], f1=m[f"f1[{k}]"]))
        confusion.append(dict(system=s, truth=k, **{j: int(n) for j, n in zip(CLASSES, cm[i])}))
save(wide, "metrics_all_systems.csv")
save(classes, "per_class_all_systems.csv")
save(confusion, "confusion_matrices_all_systems.csv")

# The two annotators of the original study, as a reference for how hard each decision is
rows = []
for dim, positive in {"four classes": None, **DIMENSIONS}.items():
    a, b = ((y[k] if positive is None else y[k].isin(positive)) for k in ("annotator1_label", "annotator2_label"))
    ab = pd.crosstab(a, b)
    ab = ab.reindex(index=ab.index.union(ab.columns), columns=ab.index.union(ab.columns), fill_value=0).to_numpy() / len(y)
    po, pe = np.trace(ab), ab.sum(0) @ ab.sum(1)
    rows.append(dict(decision=dim, pairs=len(y), agreement=po, cohen_kappa=(po - pe) / (1 - pe)))
save(rows, "original_annotator_agreement.csv")
print(pd.DataFrame(metrics).round(3).to_string(index=False), "\n", pd.DataFrame(wide).round(3).to_string(index=False), "\n", pd.DataFrame(rows))

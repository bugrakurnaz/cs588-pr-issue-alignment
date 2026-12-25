# Copied from the RQ1 repository (src/evaluation/metrics.py). Only the imports were changed. Do not edit.
"""Metrics for RQ1, following the frozen rules in ``configs/evaluation.json``.

Four classes: labels are always the four classes and zero_division=0. An ABSTAIN
or missing prediction stays in the denominator. It is a false negative for its
true class, a false positive for no class, and wrong for accuracy.

Binary misalignment (positive = Missing, Tangling, Missing and Tangling):
* conservative: every uncovered pair is an error. On a misaligned pair it is a
  false negative; on an Exact pair it joins the precision denominator;
* covered-only: uncovered pairs are left out, to be read together with coverage.

Everything is derived from a 4x5 count matrix (rows = truth, last column =
uncovered), so the bootstrap can compute thousands of matrices at once.
"""
from __future__ import annotations

import numpy as np

from src.common import CLASSES

ABSTAIN = "ABSTAIN"
COLUMNS = [*CLASSES, "Uncovered"]
_ROW = {c: i for i, c in enumerate(CLASSES)}
_COL = {**_ROW, ABSTAIN: 4, None: 4}


def encode_truth(y_true) -> np.ndarray:
    try:
        return np.array([_ROW[v] for v in y_true])
    except KeyError as e:
        raise ValueError(f"invalid true label {e}") from None


def encode_pred(y_pred) -> np.ndarray:
    """Class index, or 4 for ABSTAIN and None (missing). Any other value is an error."""
    try:
        return np.array([_COL[v] for v in y_pred])
    except (KeyError, TypeError) as e:
        raise ValueError(f"invalid predicted label {e}") from None


def count_matrix(y_true, y_pred) -> np.ndarray:
    t, p = encode_truth(y_true), encode_pred(y_pred)
    if len(t) != len(p) or len(t) == 0:
        raise ValueError("y_true and y_pred must be non-empty and of equal length")
    return np.bincount(t * 5 + p, minlength=20).reshape(4, 5)


def _div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=b != 0)


def scores(cm: np.ndarray) -> dict[str, np.ndarray]:
    """All scalar metrics for count matrices of shape (..., 4, 5)."""
    cm = np.asarray(cm, float)
    tp = np.diagonal(cm[..., :4], axis1=-2, axis2=-1)
    support, predicted, n = cm.sum(-1), cm[..., :4].sum(-2), cm.sum((-1, -2))
    prec, rec, f1 = _div(tp, predicted), _div(tp, support), _div(2 * tp, predicted + support)
    out = {
        "macro_f1": f1.mean(-1),
        "weighted_f1": _div((f1 * support).sum(-1), n),
        "accuracy": _div(tp.sum(-1), n),
        "balanced_accuracy": rec.mean(-1),
        "coverage": 1 - _div(cm[..., 4].sum(-1), n),
    }
    for i, c in enumerate(CLASSES):
        out |= {f"precision[{c}]": prec[..., i], f"recall[{c}]": rec[..., i], f"f1[{c}]": f1[..., i]}
    b_tp, b_fn, b_fp = cm[..., 1:, 1:4].sum((-1, -2)), cm[..., 1:, 0].sum(-1), cm[..., 0, 1:4].sum(-1)
    u_pos, u_neg = cm[..., 1:, 4].sum(-1), cm[..., 0, 4]
    for name, fn, fp in (("conservative", b_fn + u_pos, b_fp + u_neg), ("covered_only", b_fn, b_fp)):
        out |= {f"misalignment_precision_{name}": _div(b_tp, b_tp + fp),
                f"misalignment_recall_{name}": _div(b_tp, b_tp + fn),
                f"misalignment_f1_{name}": _div(2 * b_tp, 2 * b_tp + fp + fn)}
    return out


def compute_metrics(y_true, y_pred) -> dict:
    cm = count_matrix(y_true, y_pred)
    return {"n": int(cm.sum()), "n_uncovered": int(cm[:, 4].sum()),
            "classes_never_predicted": [c for i, c in enumerate(CLASSES) if cm[:, i].sum() == 0],
            **{k: float(v) for k, v in scores(cm).items()}}


def macro_f1(y_true, y_pred) -> float:
    return float(scores(count_matrix(y_true, y_pred))["macro_f1"])

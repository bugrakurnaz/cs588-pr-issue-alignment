"""Paired bootstrap, permutation tests and Holm correction for fixed predictions.

All inference here is conditional on the saved predictions: it describes the
uncertainty from which pairs were sampled, not from retraining the models.
Rules: ``configs/experiments/evaluation.json``.
"""
from __future__ import annotations

import math

import numpy as np

from src.common.metrics import encode_pred, encode_truth, scores

EPS = 1e-12


def cell_indicators(y_true, y_pred) -> np.ndarray:
    """N x 20 one-hot matrix; summing rows gives the flattened 4x5 count matrix."""
    out = np.zeros((len(y_true), 20))
    out[np.arange(len(y_true)), encode_truth(y_true) * 5 + encode_pred(y_pred)] = 1
    return out


def stratified_weights(y_true, resamples: int, seed: int) -> np.ndarray:
    """How often each pair is drawn when pairs are resampled within each true class."""
    rng, t = np.random.default_rng(seed), encode_truth(y_true)
    w = np.zeros((resamples, len(t)))
    for c in np.unique(t):
        idx = np.flatnonzero(t == c)
        w[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=resamples)
    return w


def group_weights(groups, resamples: int, seed: int) -> np.ndarray:
    """Whole dependency groups are resampled; every pair of a drawn group is included."""
    _, g = np.unique(groups, return_inverse=True)
    n = g.max() + 1
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=resamples)[:, g].astype(float)


def bootstrap_scores(cells: dict[str, np.ndarray], weights: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """Metrics per resample. The same weights are used for every system, which makes them paired."""
    return {s: scores((weights @ c).reshape(-1, 4, 5)) for s, c in cells.items()}


def lacks_a_class(y_true, weights: np.ndarray) -> np.ndarray:
    t = encode_truth(y_true)
    return np.any([weights[:, t == c].sum(1) == 0 for c in range(4)], axis=0)


def percentile_ci(x: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def permutation_test(a: np.ndarray, b: np.ndarray, permutations: int, seed: int, groups=None,
                     metric: str = "macro_f1") -> tuple[float, float]:
    """(observed a - b, two-sided p). Swaps the two systems per pair, or per whole group."""
    unit = np.arange(len(a)) if groups is None else np.unique(groups, return_inverse=True)[1]
    swap = np.random.default_rng(seed).integers(0, 2, size=(permutations, unit.max() + 1))[:, unit].astype(float)
    base_a, base_b, d = a.sum(0), b.sum(0), swap @ (b - a)

    def m(cells):
        return scores(cells.reshape(-1, 4, 5))[metric]

    observed = float((m(base_a) - m(base_b))[0])
    diff = m(base_a + d) - m(base_b - d)
    return observed, float((1 + (np.abs(diff) >= abs(observed) - EPS).sum()) / (1 + permutations))


def holm(p_values) -> np.ndarray:
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(p_values, float)
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    out = np.empty(len(p))
    out[order] = adjusted
    return out


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """(only a correct, only b correct, two-sided exact p)."""
    n10, n01 = int((a & ~b).sum()), int((b & ~a).sum())
    n = n10 + n01
    tail = sum(math.comb(n, k) for k in range(min(n10, n01) + 1))
    return n10, n01, min(1.0, 2 * tail / 2 ** n)

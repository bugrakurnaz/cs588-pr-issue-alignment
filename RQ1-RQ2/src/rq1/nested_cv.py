"""Nested cross-validation for the RQ1 baselines, using the saved splits.

For each outer fold, hyperparameters are chosen by macro-F1 on pooled inner
out-of-fold predictions. Vectorizers and classifier are fitted on inner-training
data only, the chosen pipeline is refitted on the outer-training split, and the
outer test fold is predicted once.

Experiments:
A new training run is written to ``regenerated/`` and never replaces the archived predictions, which are in:
* ``primary``          all 194 pairs                  -> predictions/baselines/
* ``masked_ids``       identifiers removed from text  -> predictions/sensitivity/masked_ids/
* ``filtered_corpus``  without the nine leakage pairs -> predictions/sensitivity/filtered_corpus/

Run from the repository root:  ``python -m src.rq1.nested_cv primary --jobs 4``
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
import warnings
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import scipy
import sklearn
from joblib import Parallel, delayed

from src.rq1.pipelines import CONFIG, SYSTEMS, build_pipeline, load_config, load_features, param_grid
from src.common.project import EXPERIMENTS_CONFIG, PROCESSED, ROOT, sha256_file
from src.common.metrics import macro_f1
from src.common.predictions_io import validate_predictions
from src.rq1.splits import SPLITS, SPLITS_FILTERED, load_labels_and_groups, load_splits

# The archived predictions. ``main`` never writes here: a new training run goes to ``regenerated/``.
EXPERIMENTS = {
    "primary": (SPLITS, False, ROOT / "predictions" / "baselines", "oof"),
    "masked_ids": (SPLITS, True, ROOT / "predictions" / "sensitivity" / "masked_ids", "oof_masked_ids"),
    "filtered_corpus": (SPLITS_FILTERED, False, ROOT / "predictions" / "sensitivity" / "filtered_corpus", "oof_filtered"),
}


def _fit(estimator, X, y, log: Counter) -> None:
    """Fit in place and count every warning raised."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimator.fit(X, y)
    log.update(f"{w.category.__name__}: {str(w.message).splitlines()[0][:160]}" for w in caught)


def inner_search(system: str, X: pd.DataFrame, y: np.ndarray, inner_fold: np.ndarray, config: dict, log: Counter):
    """Return (best params, macro-F1 of every configuration in grid order).

    TF-IDF depends only on (ngram_range, min_df), so it is fitted once per inner
    fold for each of those settings and shared by the classifier settings. The
    result is the same as fitting every full pipeline separately (tested).
    """
    grid = param_grid(system, config)
    if len(grid) == 1:
        return grid[0], []
    pred = np.empty((len(grid), len(y)), dtype=object)
    views = sorted({(p["ngram_range"], p["min_df"]) for p in grid})
    for g in np.unique(inner_fold):
        tr, va = np.flatnonzero(inner_fold != g), np.flatnonzero(inner_fold == g)
        for view in views:
            members = [i for i, p in enumerate(grid) if (p["ngram_range"], p["min_df"]) == view]
            tfidf = build_pipeline(system, grid[members[0]], config).named_steps["tfidf"]
            Xtr, Xva = tfidf.fit_transform(X.iloc[tr]), tfidf.transform(X.iloc[va])
            for i in members:
                clf = build_pipeline(system, grid[i], config).named_steps["clf"]
                _fit(clf, Xtr, y[tr], log)
                pred[i, va] = clf.predict(Xva)
    scores = [macro_f1(y, p) for p in pred]
    return grid[int(np.argmax(scores))], scores  # first maximum: grid order is the tie-break


def run_outer_fold(system, repeat, fold, X, y, outer_fold, inner_fold, config) -> dict:
    """``inner_fold`` holds -1 for the outer test pairs."""
    start = time.perf_counter()
    tr, te = np.flatnonzero(outer_fold != fold), np.flatnonzero(outer_fold == fold)
    if (inner_fold[te] != -1).any() or (inner_fold[tr] < 0).any():
        raise RuntimeError("outer test pairs must be absent from the inner folds")
    log: Counter = Counter()
    params, scores = inner_search(system, X.iloc[tr], y[tr], inner_fold[tr], config, log)
    pipe = build_pipeline(system, params, config)
    _fit(pipe, X.iloc[tr], y[tr], log)
    return {"system": system, "repeat": int(repeat), "outer_fold": int(fold), "params": params,
            "inner_macro_f1": max(scores) if scores else None,
            "n_configs_tied_for_best": scores.count(max(scores)) if scores else 1,
            "inner_scores": scores, "warnings": dict(log),
            "pair_ids": X.index[te].tolist(), "predicted": [str(v) for v in pipe.predict(X.iloc[te])],
            "seconds": round(time.perf_counter() - start, 2)}


def run(systems, repeats, X, y, outer: pd.DataFrame, inner: pd.DataFrame, config: dict, jobs: int = 1) -> list[dict]:
    pos = pd.Series(range(len(X)), index=X.index)
    tasks = []
    for r in repeats:
        o = outer[outer.repeat == r].set_index("pair_id").outer_fold.reindex(X.index).to_numpy()
        for f in np.unique(o):
            sub = inner[(inner.repeat == r) & (inner.outer_fold == f)]
            i = np.full(len(X), -1)
            i[pos[sub.pair_id].to_numpy()] = sub.inner_fold.to_numpy()
            tasks += [(s, r, f, X, y, o, i, config) for s in systems]
    return Parallel(n_jobs=jobs)(delayed(run_outer_fold)(*t) for t in tasks)


def save(results: list[dict], ids: list[str], out_root, condition: str, config: dict) -> None:
    """Write predictions, selected hyperparameters and all inner scores per system."""
    order = {p: i for i, p in enumerate(ids)}
    for system in dict.fromkeys(x["system"] for x in results):
        mine = [x for x in results if x["system"] == system]
        out = out_root / system
        out.mkdir(parents=True, exist_ok=True)
        for r in sorted({x["repeat"] for x in mine}):
            df = pd.DataFrame([(p, system, condition, f"repeat{r}", lab, x["outer_fold"])
                               for x in mine if x["repeat"] == r for p, lab in zip(x["pair_ids"], x["predicted"])],
                              columns=["pair_id", "system", "condition", "run_id", "predicted_label", "outer_fold"])
            df = df.sort_values("pair_id", key=lambda s: s.map(order))
            if any(validate_predictions(df, ids).missing_pairs.values()):
                raise RuntimeError(f"{system} repeat {r}: incomplete out-of-fold predictions")
            df.to_csv(out / f"oof_repeat{r}.csv", index=False, lineterminator="\n")
        keep = ["repeat", "outer_fold", "params", "inner_macro_f1", "n_configs_tied_for_best", "warnings", "seconds"]
        (out / "selected_params.json").write_text(json.dumps([{k: x[k] for k in keep} for x in mine], indent=2) + "\n")
        grid = param_grid(system, config)
        rows = [{"repeat": x["repeat"], "outer_fold": x["outer_fold"], **p, "inner_macro_f1": s}
                for x in mine for p, s in zip(grid, x["inner_scores"])]
        if rows:
            pd.DataFrame(rows).to_csv(out / "inner_scores.csv", index=False, lineterminator="\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=list(EXPERIMENTS))
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    config = load_config()
    if not config["execution"]["approved"]:
        raise SystemExit("Not executed: " + config["execution"]["reason"])
    split_dir, mask, archived, condition = EXPERIMENTS[args.experiment]
    out_root = ROOT / "regenerated" / archived.relative_to(ROOT)
    outer, inner = load_splits(folder=split_dir)
    ids, y, _ = load_labels_and_groups()
    X = load_features(mask_ids=mask)
    if X.index.tolist() != ids.tolist():
        raise RuntimeError("inputs and labels are not aligned")
    keep = np.isin(ids, outer.pair_id.unique())
    ids, y, X = ids[keep], y[keep], X[keep]
    started = datetime.now(timezone.utc)
    results = run(SYSTEMS, sorted(outer.repeat.unique()), X, y, outer, inner, config, args.jobs)
    save(results, ids.tolist(), out_root, condition, config)
    log: Counter = Counter()
    for x in results:
        log.update(x["warnings"])
    run_dir = ROOT / "regenerated" / "experiments" / args.experiment
    run_dir.mkdir(parents=True, exist_ok=True)
    predictions = sorted(p for s in SYSTEMS for p in (out_root / s).glob("*"))
    (run_dir / "run_manifest.json").write_text(json.dumps({
        "experiment": args.experiment, "n_pairs": len(ids), "systems": SYSTEMS,
        "repeats": sorted(int(r) for r in outer.repeat.unique()),
        "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat(), "jobs": args.jobs,
        "seconds_summed_over_folds": {s: round(sum(x["seconds"] for x in results if x["system"] == s), 1) for s in SYSTEMS},
        "warnings": dict(log),
        "baselines_config_sha256": sha256_file(CONFIG),
        "evaluation_config_sha256": sha256_file(EXPERIMENTS_CONFIG / "evaluation.json"),
        "splits": split_dir.relative_to(ROOT).as_posix(),
        "splits_manifest_sha256": sha256_file(split_dir / "splits_manifest.json"),
        "inputs_sha256": sha256_file(PROCESSED / "pairs_inputs.jsonl"),
        "labels_sha256": sha256_file(PROCESSED / "labels.csv"),
        "code_sha256": {f: sha256_file(ROOT / f) for f in (
            "src/rq1/nested_cv.py", "src/rq1/pipelines.py", "src/common/metrics.py", "src/rq1/splits.py")},
        "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "platform": platform.platform(),
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        "outputs": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in predictions},
    }, indent=2) + "\n")
    print(f"{args.experiment}: saved {len(SYSTEMS)} systems x {outer.repeat.nunique()} repeats, {len(ids)} pairs each.")


if __name__ == "__main__":
    main()

"""Matched random-removal control for the nine flagged temporal-leakage pairs (Phase 3).

Protocol: ``configs/experiments/robustness.json``. The removal sets are written once, before
any training. Every set, including the flagged one, is trained on the primary
Phase 2 folds restricted to the 185 remaining pairs.

``python -m src.rq1.removal_control --jobs 4``    train every set again into ``regenerated/`` (finished sets are skipped)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import scipy
import sklearn
from joblib import Parallel, delayed
from scipy.sparse import hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

from src.rq1.nested_cv import _fit
from src.rq1.pipelines import CONFIG, FEATURE_COLUMNS, build_pipeline, load_config, load_features, param_grid
from src.common.project import CLASSES, EXPERIMENTS_CONFIG, PROCESSED, ROOT, sha256_file
from src.common.metrics import macro_f1
from src.rq1.splits import SPLITS, check_splits, leakage_pairs, load_labels_and_groups, load_splits

PROTOCOL = EXPERIMENTS_CONFIG / "robustness.json"
SETS = PROCESSED / "removal_sets" / "removal_sets.json"
OUT = ROOT / "predictions" / "robustness"
NEW = ROOT / "regenerated" / "predictions" / "robustness"  # never the archive
EXPERIMENT = ROOT / "regenerated" / "experiments" / "removal_control"
FLAGGED = "flagged"


# ---------- removal sets ----------
def draw(seed: int, ids, y, eligible, per_class: dict) -> list[str]:
    rng = np.random.default_rng(seed)
    return [str(p) for c, k in per_class.items() for p in rng.choice(ids[eligible & (y == c)], k, replace=False)]


def restrict(outer, inner, removed):
    return outer[~outer.pair_id.isin(removed)], inner[~inner.pair_id.isin(removed)]


def feasible(removed, outer, inner, ids, y, groups) -> tuple[bool, dict | str]:
    keep = ~np.isin(ids, list(removed))
    try:
        rows = check_splits(*restrict(outer, inner, removed), ids[keep], y[keep], groups[keep])
    except ValueError as e:
        return False, str(e)
    return True, {k: {c: int(v) for c, v in d.items()}
                  for k, d in pd.DataFrame(rows).groupby("part")[CLASSES].min().to_dict("index").items()}


def define_sets(protocol: dict) -> dict:
    ids, y, groups = load_labels_and_groups()
    outer, inner = load_splits()
    rule, flagged = protocol["removal"], leakage_pairs()
    size = pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy()
    eligible = ~np.isin(ids, list(flagged)) & (size == 1)
    ok, info = feasible(flagged, outer, inner, ids, y, groups)
    if not ok:
        raise RuntimeError(f"flagged set is infeasible: {info}")
    sets = {FLAGGED: {"seed": None, "removed": [p for p in ids if p in flagged], "min_class_count_by_part": info}}
    seen, skipped, seed = set(), [], rule["first_seed"]
    while len(sets) <= rule["n_control_sets"]:
        removed = draw(seed, ids, y, eligible, rule["per_class"])
        ok, info = feasible(removed, outer, inner, ids, y, groups)
        if frozenset(removed) in seen or not ok:
            skipped.append({"seed": seed, "reason": "infeasible: " + info if not ok else "repeats an earlier set"})
        else:
            seen.add(frozenset(removed))
            sets[f"control_{len(sets):02d}"] = {"seed": seed, "removed": removed, "min_class_count_by_part": info}
        seed += 1
    return {"eligible_by_class": {c: int((eligible & (y == c)).sum()) for c in rule["per_class"]},
            "skipped_seeds": skipped, "sets": sets}


# ---------- training ----------
class FoldTfidf:
    """TF-IDF fitted on training rows, from token counts computed once per text.

    Counting the tokens of a text uses no other text. The vocabulary (min_df) and
    the IDF weights come from the training rows only, so the matrices equal those of
    the Phase 2 pipelines. A test compares them; values differ by at most about 4e-16,
    because row entries are summed in another order.
    """

    def __init__(self, X: pd.DataFrame, config: dict):
        self.counts, self.sublinear = {}, {}
        for name in FEATURE_COLUMNS:
            view = dict(config["systems"]["tfidf_logreg"]["vectorizers"][name])
            self.sublinear[name] = view.pop("sublinear_tf")
            for ng in {tuple(g) for g in config["systems"]["tfidf_logreg"]["grid"]["ngram_range"]}:
                self.counts[name, ng] = CountVectorizer(**view, ngram_range=ng, dtype=np.float64).fit_transform(X[name]).tocsr()

    def __call__(self, train, other, ngram_range, min_df):
        a, b = [], []
        for name in FEATURE_COLUMNS:
            c = self.counts[name, ngram_range]
            tr = c[train]
            keep = np.flatnonzero(np.bincount(tr.indices, minlength=c.shape[1]) >= min_df)
            tr = tr[:, keep]
            t = TfidfTransformer(sublinear_tf=self.sublinear[name]).fit(tr)
            a.append(t.transform(tr))
            b.append(t.transform(c[other][:, keep]))
        return hstack(a, format="csr"), hstack(b, format="csr")


def run_fold(tfidf, systems, repeat, fold, y, outer_fold, inner_fold, config) -> list[dict]:
    """One outer fold for all systems. ``outer_fold`` is -1 for removed pairs; ``inner_fold`` is -1 outside training."""
    tr, te = np.flatnonzero((outer_fold != fold) & (outer_fold >= 0)), np.flatnonzero(outer_fold == fold)
    if (inner_fold[te] != -1).any() or (inner_fold[tr] < 0).any() or (inner_fold[outer_fold < 0] != -1).any():
        raise RuntimeError("outer test pairs and removed pairs must be absent from the inner folds")
    grids = {s: param_grid(s, config) for s in systems}
    pred = {s: np.empty((len(g), len(y)), dtype=object) for s, g in grids.items()}
    seconds, logs = Counter(), {s: Counter() for s in systems}
    views = sorted({(p["ngram_range"], p["min_df"]) for g in grids.values() for p in g})
    for g in np.unique(inner_fold[tr]):
        itr, iva = tr[inner_fold[tr] != g], tr[inner_fold[tr] == g]
        for view in views:
            A, B = tfidf(itr, iva, *view)
            for s in systems:
                start = time.perf_counter()
                for i, p in enumerate(grids[s]):
                    if (p["ngram_range"], p["min_df"]) == view:
                        clf = build_pipeline(s, p, config).named_steps["clf"]
                        _fit(clf, A, y[itr], logs[s])
                        pred[s][i, iva] = clf.predict(B)
                seconds[s] += time.perf_counter() - start
    out = []
    for s in systems:
        scores = [macro_f1(y[tr], p[tr]) for p in pred[s]]
        best = grids[s][int(np.argmax(scores))]  # first maximum: grid order is the tie-break
        A, B = tfidf(tr, te, best["ngram_range"], best["min_df"])
        clf = build_pipeline(s, best, config).named_steps["clf"]
        _fit(clf, A, y[tr], logs[s])
        out.append({"system": s, "repeat": int(repeat), "outer_fold": int(fold), "params": best,
                    "inner_macro_f1": max(scores), "n_configs_tied_for_best": scores.count(max(scores)),
                    "warnings": dict(logs[s]), "classifier_seconds": round(seconds[s], 2),
                    "inner_scores": scores, "test_index": te, "predicted": clf.predict(B)})
    return out


def fold_tasks(ids, outer, inner, repeats):
    pos = {p: i for i, p in enumerate(ids)}
    for r in repeats:
        o = np.full(len(ids), -1)
        sub = outer[outer.repeat == r]
        o[[pos[p] for p in sub.pair_id]] = sub.outer_fold
        for f in range(4):
            n = np.full(len(ids), -1)
            sub = inner[(inner.repeat == r) & (inner.outer_fold == f)]
            n[[pos[p] for p in sub.pair_id]] = sub.inner_fold
            yield r, f, o, n


def save_set(name: str, results: list[dict], ids, config) -> None:
    for s in dict.fromkeys(x["system"] for x in results):
        mine = [x for x in results if x["system"] == s]
        folder = NEW / name / s
        folder.mkdir(parents=True, exist_ok=True)
        rows = sorted((x["repeat"], i, ids[i], x["outer_fold"], str(p)) for x in mine for i, p in zip(x["test_index"], x["predicted"]))
        pd.DataFrame([(name, s, f"repeat{r}", p, f, lab) for r, _, p, f, lab in rows],
                     columns=["set_id", "system", "run_id", "pair_id", "outer_fold", "predicted_label"]).to_csv(
            folder / "oof.csv", index=False, lineterminator="\n")
        keep = ["repeat", "outer_fold", "params", "inner_macro_f1", "n_configs_tied_for_best", "warnings", "classifier_seconds"]
        (folder / "selected_params.json").write_text(json.dumps([{k: x[k] for k in keep} for x in mine], indent=1) + "\n")
        pd.DataFrame([{"repeat": x["repeat"], "outer_fold": x["outer_fold"], **p, "inner_macro_f1": v} for x in mine
                      for p, v in zip(param_grid(s, config), x["inner_scores"])]).to_csv(
            folder / "inner_scores.csv", index=False, lineterminator="\n")


def run(jobs: int) -> None:
    config, protocol, defined = load_config(), json.loads(PROTOCOL.read_text()), json.loads(SETS.read_text())
    if not config["execution"]["approved"]:
        raise SystemExit("Not executed: " + config["execution"]["reason"])
    if defined["protocol_sha256"] != sha256_file(PROTOCOL):
        raise SystemExit("configs/experiments/robustness.json changed after the removal sets were defined")
    ids, y, groups = load_labels_and_groups()
    outer, inner = load_splits()
    X = load_features()
    if X.index.tolist() != ids.tolist():
        raise RuntimeError("inputs and labels are not aligned")
    tfidf, systems = FoldTfidf(X, config), protocol["training"]["systems"]
    EXPERIMENT.mkdir(parents=True, exist_ok=True)
    with Parallel(n_jobs=jobs) as pool:
        for name, d in defined["sets"].items():
            manifest = EXPERIMENT / f"{name}.json"
            if manifest.exists():
                continue
            started, clock = datetime.now(timezone.utc), time.perf_counter()
            ok, info = feasible(d["removed"], outer, inner, ids, y, groups)
            if not ok:
                raise RuntimeError(f"{name}: {info}")
            o, n = restrict(outer, inner, d["removed"])
            parts = pool(delayed(run_fold)(tfidf, systems, r, f, y, of, nf, config)
                         for r, f, of, nf in fold_tasks(ids, o, n, range(config["cv"]["repeats"])))
            results = [x for part in parts for x in part]
            save_set(name, results, ids, config)
            log: Counter = Counter()
            for x in results:
                log.update(x["warnings"])
            manifest.write_text(json.dumps({
                "set_id": name, "seed": d["seed"], "removed": d["removed"], "n_pairs": len(ids) - len(d["removed"]),
                "systems": systems, "repeats": config["cv"]["repeats"], "started_utc": started.isoformat(),
                "wall_seconds": round(time.perf_counter() - clock, 1), "jobs": jobs, "warnings": dict(log),
                "sets_defined_utc": defined["defined_utc"], "removal_sets_sha256": sha256_file(SETS),
                "protocol_sha256": sha256_file(PROTOCOL), "baselines_config_sha256": sha256_file(CONFIG),
                "splits_manifest_sha256": sha256_file(SPLITS / "splits_manifest.json"),
                "inputs_sha256": sha256_file(PROCESSED / "pairs_inputs.jsonl"),
                "labels_sha256": sha256_file(PROCESSED / "labels.csv"),
                "code_sha256": {f: sha256_file(ROOT / f) for f in (
                    "src/rq1/removal_control.py", "src/rq1/nested_cv.py", "src/rq1/pipelines.py",
                    "src/common/metrics.py", "src/rq1/splits.py")},
                "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
                "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                             "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
                "outputs": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in sorted((NEW / name).rglob("*")) if p.is_file()},
            }, indent=1) + "\n")
            print(f"{name}: done in {time.perf_counter() - clock:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    run(args.jobs)


if __name__ == "__main__":
    main()

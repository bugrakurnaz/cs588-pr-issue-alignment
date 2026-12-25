"""Create, save and load the nested cross-validation splits (decision D6).

Splits depend only on the labels, ``group_id`` and the fixed seeds in
``configs/experiments/baselines.json``. They are written once, before any training, and the
training code reads them from disk instead of recomputing them.

Files in ``data/processed/splits/``:
* ``outer_folds.csv``  repeat, pair_id, outer_fold (the fold in which the pair is tested)
* ``inner_folds.csv``  repeat, outer_fold, pair_id, inner_fold (outer-training pairs only)
* ``splits_manifest.json``  seeds, checksums and per-fold class counts

``data/processed/splits_filtered/`` has the same files for the corpus without the nine
verified temporal-leakage pairs (sensitivity analysis, same seeds).

Run from the repository root:  ``python -m src.rq1.splits``
"""
from __future__ import annotations

import json
import platform
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

from src.common.project import CLASSES, EXPERIMENTS_CONFIG, PROCESSED, ROOT, sha256_file

SPLITS = PROCESSED / "splits"
SPLITS_FILTERED = PROCESSED / "splits_filtered"
LEAKAGE_EVIDENCE = PROCESSED / "flags" / "temporal_leakage_evidence.csv"
PROC = PROCESSED
CONFIG = EXPERIMENTS_CONFIG / "baselines.json"
OUTER_SEED, INNER_SEED = 588, 1588


def load_labels_and_groups() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = pd.read_csv(PROC / "labels.csv")
    meta = pd.read_csv(PROC / "metadata.csv", keep_default_na=False)
    if labels.pair_id.tolist() != meta.pair_id.tolist():
        raise RuntimeError("labels.csv and metadata.csv are not aligned")
    return labels.pair_id.to_numpy(), labels.label.to_numpy(), meta.group_id.to_numpy()


def leakage_pairs() -> set[str]:
    """The nine pairs with verified text written after the PR was opened."""
    return set(pd.read_csv(LEAKAGE_EVIDENCE).pair_id)


def _kfold(k: int, seed: int, y, groups):
    with warnings.catch_warnings():
        # Expected for the inner folds when a class has as many members as folds or fewer.
        warnings.filterwarnings("ignore", message="The least populated class")
        yield from StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(
            np.zeros(len(y)), y, groups)


def make_splits(ids, y, groups, outer_k: int, inner_k: int, repeats: int):
    outer, inner = [], []
    for r in range(repeats):
        for f, (tr, te) in enumerate(_kfold(outer_k, OUTER_SEED + r, y, groups)):
            outer += [(r, ids[i], f) for i in te]
            for g, (_, va) in enumerate(_kfold(inner_k, INNER_SEED + r, y[tr], groups[tr])):
                inner += [(r, f, ids[tr[i]], g) for i in va]
    order = {p: i for i, p in enumerate(ids)}
    o = pd.DataFrame(outer, columns=["repeat", "pair_id", "outer_fold"])
    n = pd.DataFrame(inner, columns=["repeat", "outer_fold", "pair_id", "inner_fold"])
    o = o.sort_values(["repeat", "pair_id"], key=lambda s: s.map(order) if s.name == "pair_id" else s)
    n = n.sort_values(["repeat", "outer_fold", "pair_id"], key=lambda s: s.map(order) if s.name == "pair_id" else s)
    return o.reset_index(drop=True), n.reset_index(drop=True)


def check_splits(outer: pd.DataFrame, inner: pd.DataFrame, ids, y, groups) -> list[dict]:
    """Raise ValueError on any violation; return per-fold class counts."""
    label, group, everything = dict(zip(ids, y)), dict(zip(ids, groups)), set(ids)
    rows = []

    def counts(part: str, r: int, f: int, g, pairs: set):
        c = {k: 0 for k in CLASSES}
        for p in pairs:
            c[label[p]] += 1
        if min(c.values()) < 1:
            raise ValueError(f"{part} repeat={r} outer={f} inner={g} lacks a class: {c}")
        rows.append({"part": part, "repeat": r, "outer_fold": f, "inner_fold": g, "n": len(pairs), **c})

    def disjoint_groups(a: set, b: set, where: str):
        if {group[p] for p in a} & {group[p] for p in b}:
            raise ValueError(f"group crosses the boundary at {where}")

    for r, o in outer.groupby("repeat"):
        if len(o) != len(ids) or set(o.pair_id) != everything:
            raise ValueError(f"repeat {r}: outer folds do not test every pair exactly once")
        for f, te_rows in o.groupby("outer_fold"):
            te = set(te_rows.pair_id)
            tr = everything - te
            disjoint_groups(tr, te, f"repeat {r} outer {f}")
            counts("outer_test", r, f, "", te)
            counts("outer_train", r, f, "", tr)
            sub = inner[(inner.repeat == r) & (inner.outer_fold == f)]
            if len(sub) != len(tr) or set(sub.pair_id) != tr:
                raise ValueError(f"repeat {r} outer {f}: inner folds do not partition the outer-training set")
            for g, va_rows in sub.groupby("inner_fold"):
                va = set(va_rows.pair_id)
                disjoint_groups(tr - va, va, f"repeat {r} outer {f} inner {g}")
                counts("inner_val", r, f, g, va)
                counts("inner_train", r, f, g, tr - va)
    return rows


def load_splits(verify: bool = True, folder: Path = SPLITS) -> tuple[pd.DataFrame, pd.DataFrame]:
    if verify:
        man = json.loads((folder / "splits_manifest.json").read_text())
        for name, h in man["files"].items():
            if sha256_file(folder / name) != h:
                raise RuntimeError(f"{name} differs from the checksum saved before training")
    return pd.read_csv(folder / "outer_folds.csv"), pd.read_csv(folder / "inner_folds.csv")


def create(folder: Path, ids, y, groups, cv: dict, note: str) -> None:
    outer, inner = make_splits(ids, y, groups, cv["outer_k"], cv["inner_k"], cv["repeats"])
    rows = check_splits(outer, inner, ids, y, groups)
    if (folder / "splits_manifest.json").exists():
        old_o, old_i = load_splits(folder=folder)
        if not (old_o.equals(outer) and old_i.equals(inner)):
            raise RuntimeError(f"Saved splits in {folder.name} exist and differ; refusing to overwrite them.")
        print(f"{folder.name}: already saved and identical; nothing written.")
        return
    folder.mkdir(parents=True, exist_ok=True)
    outer.to_csv(folder / "outer_folds.csv", index=False, lineterminator="\n")
    inner.to_csv(folder / "inner_folds.csv", index=False, lineterminator="\n")
    pd.DataFrame(rows).to_csv(folder / "fold_class_counts.csv", index=False, lineterminator="\n")
    files = ["outer_folds.csv", "inner_folds.csv", "fold_class_counts.csv"]
    manifest = {
        "corpus": note, "n_pairs": len(ids),
        "splitter": "sklearn.model_selection.StratifiedGroupKFold(shuffle=True)",
        "outer_k": cv["outer_k"], "inner_k": cv["inner_k"], "repeats": cv["repeats"],
        "outer_seed": f"{OUTER_SEED} + repeat", "inner_seed": f"{INNER_SEED} + repeat",
        "primary_repeat": cv["primary_repeat"],
        "seeds_changed_or_searched": False,
        "labels_sha256": sha256_file(PROC / "labels.csv"),
        "metadata_sha256": sha256_file(PROC / "metadata.csv"),
        "files": {f: sha256_file(folder / f) for f in files},
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
    }
    (folder / "splits_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{folder.name}: saved {cv['repeats']} repeats; {len(rows)} folds checked.")


def main() -> None:
    cv = json.loads(CONFIG.read_text())["cv"]
    ids, y, groups = load_labels_and_groups()
    create(SPLITS, ids, y, groups, cv, "all 194 pairs")
    keep = ~np.isin(ids, list(leakage_pairs()))
    create(SPLITS_FILTERED, ids[keep], y[keep], groups[keep], cv, "without the nine verified temporal-leakage pairs")


if __name__ == "__main__":
    main()

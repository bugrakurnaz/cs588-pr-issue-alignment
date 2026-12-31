"""Shared loading code of the post hoc analyses. Reads archived files only and never writes into them."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]


def folder(option, variable, marker):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument(option)
    value = getattr(p.parse_known_args()[0], option.strip("-")) or os.environ.get(variable)
    if not value or not (Path(value) / marker).exists():
        sys.exit(f"Give the folder with {option} or {variable} (it must contain {marker})")
    return Path(value).resolve()


PKG = folder("--rq12", "RQ12_PACKAGE", "predictions/claude")
OUT = Path(os.environ.get("POSTHOC_OUT", HERE / "reproduced"))  # the archived results/ and figures/ are never overwritten
RESULTS, FIGURES = OUT / "results", OUT / "figures"
sys.path.insert(1, str(PKG))
from src.common.inference import bootstrap_scores, cell_indicators, group_weights, percentile_ci, stratified_weights  # noqa: E402
from src.common.metrics import scores  # noqa: E402

CLASSES = ["Exact", "Missing", "Tangling", "Missing and Tangling"]
CONDITIONS = ["minimal", "rubric", "decomposed"]
BASELINES = {"majority": "Majority class", "tfidf_logreg": "TF-IDF + LR", "tfidf_linsvm": "TF-IDF + SVM"}
MODELS = {"claude": "Claude Sonnet 5.6", "gpt": "GPT-6.1 Sol"}
DIMENSIONS = {"missing": {"Missing", "Missing and Tangling"}, "tangling": {"Tangling", "Missing and Tangling"}}
RESAMPLES, PAIR_SEED, GROUP_SEED = 10_000, 5880, 5882  # the registered values of configs/experiments/evaluation.json


def reference():
    y = pd.read_csv(PKG / "data/processed/labels.csv").set_index("pair_id")
    group = pd.read_csv(PKG / "data/processed/metadata.csv").set_index("pair_id").group_id.reindex(y.index)
    return y, group


def llm(provider, condition):
    return pd.read_csv(PKG / f"predictions/{provider}/{condition}/predictions.csv", keep_default_na=False).set_index("pair_id")


def responses(provider, condition):
    text = (PKG / f"predictions/{provider}/{condition}/responses.jsonl").read_text(encoding="utf-8")
    return {r["pair_id"]: r for r in map(json.loads, filter(None, text.split("\n")))}


def systems(index):
    """Name -> predicted labels, in the order of the index: three baselines (repeat 0, the registered primary run), then six configurations."""
    out = {}
    for b, name in BASELINES.items():
        d = pd.read_csv(PKG / f"predictions/baselines/{b}/oof_repeat0.csv").set_index("pair_id").predicted_label
        out[name] = d.reindex(index)
    for m, name in MODELS.items():
        for c in CONDITIONS:
            out[f"{name}, {c}"] = llm(m, c).label.reindex(index)
    assert all(s.isin(CLASSES).all() for s in out.values()), "every pair needs a valid label"
    return out


def save(rows, name):
    t = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    t.to_csv(RESULTS / name, index=False, float_format="%.6f", lineterminator="\n")
    return t

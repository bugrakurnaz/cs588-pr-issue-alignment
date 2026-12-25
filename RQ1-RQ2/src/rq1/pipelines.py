"""The three RQ1 baselines as sklearn pipelines (decision D8; BASELINE_EXPERIMENT_PLAN section 3).

``load_features`` is the only entry point for model inputs. It keeps five text
fields and drops everything else, so labels, notes, merge status, id fields and
historical predictions have no route into the pipeline.
"""
from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.common.project import EXPERIMENTS_CONFIG, PROCESSED, ROOT

INPUTS = PROCESSED / "pairs_inputs.jsonl"
CONFIG = EXPERIMENTS_CONFIG / "baselines.json"
NL_FIELDS = ["issue_title", "issue_body", "pr_title", "pr_body"]
FEATURE_COLUMNS = ["nl_text", "code"]
SYSTEMS = ["majority", "tfidf_logreg", "tfidf_linsvm"]


def load_config() -> dict:
    return json.loads(CONFIG.read_text())


# "#123", "GH-123" and the number in GitHub issue, pull and comment URLs
_IDENTIFIER = re.compile(r"(#|\bGH-|/(?:issues|pull|pulls)/|issuecomment-|discussion_r|pullrequestreview-)\d+", re.I)


def mask_identifiers(record: dict) -> dict:
    """Copy of the record with explicit PR/issue identifiers removed from the four text fields."""
    own = re.compile(rf"(?<!\w)(?:{record['pr_number']}|{record['issue_number']})(?!\w)")
    return {**record, **{f: own.sub("", _IDENTIFIER.sub(r"\1", record[f])) for f in NL_FIELDS}}


def features_from_records(records: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        {"nl_text": ["\n".join(r[f] for f in NL_FIELDS) for r in records],
         "code": [r["diff"] for r in records]},
        index=pd.Index([r["pair_id"] for r in records], name="pair_id"), columns=FEATURE_COLUMNS)


def load_features(path: Path = INPUTS, mask_ids: bool = False) -> pd.DataFrame:
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    return features_from_records([mask_identifiers(r) for r in records] if mask_ids else records)


def param_grid(system: str, config: dict) -> list[dict]:
    """All configurations, ordered from simplest to most complex.

    Selection takes the first maximum, so this order is the tie-break:
    smaller C, unigrams, class_weight None (the plan's order), then min_df 2.
    """
    grid = config["systems"][system]["grid"]
    if not grid:
        return [{}]
    return [{"C": c, "ngram_range": tuple(ng), "class_weight": cw, "min_df": md}
            for c, ng, cw, md in itertools.product(
                sorted(grid["C"]), sorted(grid["ngram_range"]),
                sorted(grid["class_weight"], key=lambda v: v is not None),
                sorted(grid["min_df"], reverse=True))]


def _vectorizers(config: dict, params: dict) -> ColumnTransformer:
    views = config["systems"]["tfidf_logreg"]["vectorizers"]
    return ColumnTransformer(
        [(name, TfidfVectorizer(**views[name], ngram_range=params["ngram_range"], min_df=params["min_df"]), name)
         for name in FEATURE_COLUMNS],
        remainder="drop")


def build_pipeline(system: str, params: dict, config: dict) -> Pipeline:
    if system == "majority":
        return Pipeline([("clf", DummyClassifier(strategy="most_frequent"))])
    fixed = config["systems"][system]["fixed"]
    model = {"tfidf_logreg": LogisticRegression, "tfidf_linsvm": LinearSVC}[system]
    clf = model(C=params["C"], class_weight=params["class_weight"], **fixed)
    return Pipeline([("tfidf", _vectorizers(config, params)), ("clf", clf)])

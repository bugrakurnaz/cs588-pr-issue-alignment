"""Standard prediction format and validator for every system evaluated in RQ1.

All systems (baselines, GPT, Claude, open models, historical outputs) are stored
as one CSV per run with these columns:

    pair_id        canonical id from data/processed/labels.csv (required)
    system         e.g. "tfidf_logreg", "gpt-<version>", "claude-<version>" (required)
    condition      prompt / configuration name, e.g. "minimal", "rubric", "decomposed", "oof" (required)
    run_id         free-form id of the run (seed, date, repeat) (required)
    predicted_label  one of the four classes, or "ABSTAIN" for parse failures (required)
    raw_output_ref optional path/hash of the raw model response (LLMs)

Rules enforced by ``validate_predictions``:
* every pair_id exists in the canonical dataset; no duplicates within one
  (system, condition, run_id);
* labels are exactly one of the four class strings or ABSTAIN;
* coverage is reported; missing pairs are never silently dropped. Evaluation
  code must treat a missing or ABSTAIN prediction as an error for that pair
  (it counts as incorrect) and report the abstain count separately.

Team members' predictions keyed by PR/issue numbers can be mapped with
``pair_id_from_numbers``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.common.project import CLASSES, ROOT, pair_id

REQUIRED = ["pair_id", "system", "condition", "run_id", "predicted_label"]
ABSTAIN = "ABSTAIN"
VALID_LABELS = set(CLASSES) | {ABSTAIN}


@dataclass
class ValidationReport:
    n_rows: int
    n_runs: int
    coverage: dict          # (system, condition, run_id) -> fraction of canonical pairs covered
    abstains: dict          # (system, condition, run_id) -> count
    missing_pairs: dict     # (system, condition, run_id) -> list of pair_ids


def canonical_pair_ids(root: Path = ROOT) -> list[str]:
    return pd.read_csv(root / "data" / "processed" / "labels.csv")["pair_id"].tolist()


def pair_id_from_numbers(pr_number: int, issue_number: int) -> str:
    return pair_id(int(pr_number), int(issue_number))


def validate_predictions(df: pd.DataFrame, canonical: list[str]) -> ValidationReport:
    missing_cols = [c for c in REQUIRED if c not in df.columns]
    if missing_cols:
        raise ValueError(f"missing required columns: {missing_cols}")
    if df[REQUIRED].isna().any().any():
        raise ValueError("null values in required columns")
    bad = sorted(set(df["predicted_label"]) - VALID_LABELS)
    if bad:
        raise ValueError(f"invalid labels: {bad}")
    canon = set(canonical)
    unknown = sorted(set(df["pair_id"]) - canon)
    if unknown:
        raise ValueError(f"unknown pair_ids: {unknown[:5]}")
    keys = ["system", "condition", "run_id"]
    dup = df.duplicated(keys + ["pair_id"])
    if dup.any():
        raise ValueError(f"duplicate predictions for {df.loc[dup, 'pair_id'].tolist()[:5]}")
    cov, abst, miss = {}, {}, {}
    for k, sub in df.groupby(keys):
        cov[k] = len(sub) / len(canon)
        abst[k] = int((sub["predicted_label"] == ABSTAIN).sum())
        miss[k] = sorted(canon - set(sub["pair_id"]))
    return ValidationReport(len(df), len(cov), cov, abst, miss)


def load_predictions(path: Path, canonical: list[str] | None = None) -> tuple[pd.DataFrame, ValidationReport]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False).replace({"": None})
    rep = validate_predictions(df, canonical or canonical_pair_ids())
    return df, rep

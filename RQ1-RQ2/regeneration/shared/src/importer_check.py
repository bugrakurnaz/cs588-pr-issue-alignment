"""The checks of the RQ1 importer, so that a delivery can be tested before it is sent.

Copied from the RQ1 repository (src/evaluation/llm_runs.py, ``validate_delivery``). Only the imports, the
manifest source and the id lookup differ. The RQ1 importer has the final word. Do not edit.
"""
from __future__ import annotations

import io
import json
import re

import pandas as pd

from src.common import SOURCE_FIELDS as HASHED_FIELDS, load_manifest, sha256_text
from src.metrics import ABSTAIN
from src.response_parser import ANSWERED, FORMATS, parse_response

RUN_KEYS = ["system", "model_version", "condition", "run_id"]
RUN_CONSTANTS = ["prompt_version", "prompt_sha256", "response_format", "input_fields"]  # one value per run
NUMBERS = ["latency_s", "input_tokens", "output_tokens", "cost_usd"]
COLUMNS = ["pair_id", "pr_number", "issue_number", *RUN_KEYS, *RUN_CONSTANTS, "access_date", "source_input_hash",
           "rendered_input_hash", "rendered_chars", "truncation_status", "truncation_details", "raw_response_ref",
           "predicted_label", *NUMBERS]
OPTIONAL = {"pair_id", "pr_number", "issue_number", "predicted_label", *NUMBERS}
SENT_ONLY = ["rendered_input_hash", "rendered_chars", "raw_response_ref", "access_date"]
TRUNCATION = {"none", "truncated", "not_sent"}
OUTCOMES = ["answered", "abstained", "rejected", "no_response", "not_sent", "missing_row"]
INPUT_FIELDS = {*HASHED_FIELDS, "changed_paths"}
IDENTITY_NOTE = ("The source hash identifies the original text of a pair, not what the model received. "
                 "Input equivalence with other systems is not claimed.")
_SHA = re.compile(r"[0-9a-f]{64}")


def build_manifest() -> pd.DataFrame:
    m = pd.DataFrame(load_manifest()).rename(columns={"source_input_hash": "input_hash"})
    return m.astype({c: int for c in m.columns if c.endswith(("_number", "_chars"))})


def _resolve_ids(df: pd.DataFrame, manifest: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Stricter than RQ1: ids and numbers must both be present and equal the manifest."""
    known = {(r.pair_id, str(r.pr_number), str(r.issue_number)) for r in manifest.itertuples()}
    for i, r in enumerate(df.itertuples(), start=2):
        if (r.pair_id, r.pr_number, r.issue_number) not in known:
            raise ValueError(f"line {i}: pair_id, pr_number and issue_number do not match a canonical pair")
    return df.pair_id.tolist(), []


def read_responses(data: bytes) -> dict[str, dict]:
    out = {}
    for i, line in enumerate(data.decode("utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            raise ValueError(f"responses line {i}: not valid JSON") from None
        need = {"response_id", "pair_id", *RUN_KEYS, "attempt", "raw_response"}
        if not isinstance(r, dict) or need - set(r):
            raise ValueError(f"responses line {i}: missing fields {sorted(need - set(r)) if isinstance(r, dict) else 'all'}")
        if not (r["raw_response"] is None or isinstance(r["raw_response"], str)):
            raise ValueError(f"responses line {i}: raw_response must be the unedited text, or null if nothing came back")
        if type(r["attempt"]) is not int or r["attempt"] < 1:
            raise ValueError(f"responses line {i}: attempt must be 1, 2, ...")
        if r["response_id"] in out:
            raise ValueError(f"responses line {i}: duplicate response_id {r['response_id']!r}")
        out[r["response_id"]] = r
    return out


def _check_rows(df: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    def fail(mask, message):
        if mask.any():
            raise ValueError(f"{message}: {df.pair_id[mask].tolist()[:5]}")

    sent = df.truncation_status != "not_sent"
    fail(df.duplicated([*RUN_KEYS, "pair_id"], keep=False), "duplicate rows")
    fail(~df.truncation_status.isin(TRUNCATION), f"truncation_status must be one of {sorted(TRUNCATION)}")
    for c in [*RUN_KEYS, *RUN_CONSTANTS, "source_input_hash"]:
        fail(df[c] == "", f"{c} is empty")
    for c in SENT_ONLY:
        fail(sent & (df[c] == ""), f"{c} is empty for a sent pair")
        fail(~sent & (df[c] != ""), f"{c} must be empty for a not_sent pair")
    fail((df.truncation_status != "none") & (df.truncation_details == ""),
         "truncation_details must say what was cut, or why the pair was not sent")
    expected = df.pair_id.map(manifest.set_index("pair_id").input_hash)
    fail(df.source_input_hash != expected, "source_input_hash differs from the canonical input")
    fail(~df.prompt_sha256.str.fullmatch(_SHA.pattern), "prompt_sha256 must be 64 lowercase hex characters")
    fail(sent & ~df.rendered_input_hash.str.fullmatch(_SHA.pattern), "rendered_input_hash must be 64 lowercase hex characters")
    fail(sent & df.rendered_input_hash.isin({*manifest.input_hash}),
         "rendered_input_hash repeats a source hash; it must be computed from the text sent to the model")
    fail(sent & df.duplicated([*RUN_KEYS, "rendered_input_hash"], keep=False), "two pairs of a run share a rendered_input_hash")
    fail(sent & ~df.rendered_chars.str.fullmatch(r"[1-9]\d*"), "rendered_chars must be a positive integer")
    fail(~df.response_format.isin(FORMATS), f"response_format must be one of {FORMATS}")
    fail(~df.input_fields.map(lambda v: set(v.split(";")) <= INPUT_FIELDS), f"input_fields must be ';'-separated names from {sorted(INPUT_FIELDS)}")
    for c in NUMBERS:
        fail(~df[c].str.fullmatch(r"(\d+(\.\d+)?([eE][+-]?\d+)?)?"), f"{c} must be a non-negative number or empty")
    for key, run in df.groupby(RUN_KEYS):
        for c in RUN_CONSTANTS:
            if run[c].nunique() > 1:
                raise ValueError(f"{c} must be the same in the whole run {key}")
    return df


def _attach_responses(df: pd.DataFrame, responses: dict, require_decisions: bool) -> pd.DataFrame:
    """Derive outcome and label of every row from its last attempt."""
    attempts: dict[tuple, list] = {}
    for r in responses.values():
        attempts.setdefault((r["pair_id"], *(str(r[k]) for k in RUN_KEYS)), []).append(r)
    rows = []
    for d in df.to_dict("records"):
        mine = sorted(attempts.pop((d["pair_id"], *(d[k] for k in RUN_KEYS)), []), key=lambda r: r["attempt"])
        d |= {"n_attempts": len(mine), "rendered_input_check": "", "reject_reason": "", "decisions": ""}
        if d["truncation_status"] == "not_sent":
            if mine:
                raise ValueError(f"{d['pair_id']} is marked not_sent but has a response")
            if d["predicted_label"] not in ("", ABSTAIN):
                raise ValueError(f"{d['pair_id']} is marked not_sent but has a label")
            rows.append({**d, "outcome": "not_sent", "label": ABSTAIN})
            continue
        if [r["attempt"] for r in mine] != list(range(1, len(mine) + 1)) or not mine:
            raise ValueError(f"{d['pair_id']}: attempts must be numbered 1, 2, ... and all of them delivered")
        last = mine[-1]
        if last["response_id"] != d["raw_response_ref"]:
            raise ValueError(f"{d['pair_id']}: raw_response_ref must name the last attempt, {last['response_id']!r}")
        parsed = [None if r["raw_response"] is None else parse_response(r["raw_response"], d["response_format"], require_decisions)
                  for r in mine]
        if any(p is not None and p.status != "rejected" for p in parsed[:-1]):
            raise ValueError(f"{d['pair_id']}: a usable answer was retried; only failed responses may be retried")
        rendered = last.get("rendered_input")
        if rendered is not None and (sha256_text(rendered) != d["rendered_input_hash"] or len(rendered) != int(d["rendered_chars"])):
            raise ValueError(f"{d['pair_id']}: rendered_input does not match rendered_input_hash and rendered_chars")
        d["rendered_input_check"] = "declared" if rendered is None else "verified"
        p = parsed[-1]
        d |= {"outcome": "no_response", "label": ABSTAIN} if p is None else {
            "outcome": p.status, "label": p.label, "reject_reason": p.reason, "decisions": json.dumps(p.decisions) if p.decisions else ""}
        if d["predicted_label"] and d["predicted_label"] != d["label"]:
            raise ValueError(f"{d['pair_id']}: predicted_label {d['predicted_label']!r} disagrees with the raw response "
                             f"({d['label']}, {d['outcome']} {d['reject_reason']})".rstrip())
        rows.append(d)
    if attempts:
        raise ValueError(f"responses without a row in the predictions file: {list(attempts)[:3]}")
    return pd.DataFrame(rows)


def outcome_counts(run: pd.DataFrame, n_pairs: int) -> dict:
    c = run.outcome.value_counts()
    return {**{o: int(c.get(o, 0)) for o in OUTCOMES[:-1]}, "missing_row": n_pairs - len(run)}


def validate_delivery(csv: bytes, jsonl: bytes, require_decisions: bool = True) -> tuple[pd.DataFrame, dict]:
    """Return the normalised rows and a report. Raises ValueError on any problem; nothing is filled in."""
    manifest = build_manifest()
    df = pd.read_csv(io.BytesIO(csv), dtype=str, keep_default_na=False)
    absent = [c for c in COLUMNS if c not in df.columns and c not in OPTIONAL]
    if absent:
        raise ValueError(f"missing columns: {absent}")
    if df.empty:
        raise ValueError("the file has no rows")
    df = df.reindex(columns=COLUMNS).astype(object).where(lambda d: d.notna(), "").map(lambda v: str(v).strip())
    df["pair_id"], notes = _resolve_ids(df, manifest)
    known = manifest.set_index("pair_id")
    df[["pr_number", "issue_number"]] = known.loc[df.pair_id, ["pr_number", "issue_number"]].to_numpy()
    df = _attach_responses(_check_rows(df, manifest), read_responses(jsonl), require_decisions)
    runs = []
    for key, run in df.groupby(RUN_KEYS, sort=False):
        fields = run.input_fields.iloc[0].split(";")
        source = known.loc[run.pair_id, [f"{f}_chars" for f in fields if f in HASHED_FIELDS]].sum(axis=1).to_numpy()
        short = run.pair_id[(run.truncation_status == "none") & (pd.to_numeric(run.rendered_chars).to_numpy() < source)].tolist()
        counts = outcome_counts(run, len(manifest))
        runs.append({**dict(zip(RUN_KEYS, key)), **{c: run[c].iloc[0] for c in RUN_CONSTANTS}, "outcomes": counts,
                     "coverage": counts[ANSWERED] / len(manifest),
                     "reject_reasons": run.reject_reason[run.reject_reason != ""].value_counts().to_dict(),
                     "missing_pairs": [p for p in manifest.pair_id if p not in set(run.pair_id)],
                     "truncated_pairs": int((run.truncation_status == "truncated").sum()),
                     "retried_pairs": int((run.n_attempts > 1).sum()),
                     "rendered_inputs_verified": int((run.rendered_input_check == "verified").sum()),
                     "rendered_inputs_only_declared": int((run.rendered_input_check == "declared").sum()),
                     "warning_marked_untruncated_but_shorter_than_source": short})
    return df, {"input_identity": IDENTITY_NOTE, "runs": runs, "id_notes": notes}

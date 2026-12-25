"""The archived answers of the two language models, read and checked again. Makes no LLM call.

Each file ``predictions/<provider>/<condition>/responses.jsonl`` holds one record per request with the unedited answer
text. For every record this module

* builds the exact text that was sent again from the prompt file and the pair, and compares its SHA-256 with the hash
  recorded at the time of the request,
* derives the label again from the raw answer with the project's strict parser,
* calculates the cost again from the token counts and the list price in ``configs/models/<provider>.json``.

``predictions.csv`` next to it is the parsed table. It must equal what is derived here.
"""
from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd

from src.common.metrics import ABSTAIN
from src.common.project import CONDITIONS, MODELS_CONFIG, N_PAIRS, PROCESSED, PROMPTS, PROVIDERS, ROOT, SOURCE_FIELDS, sha256_bytes, sha256_text
from src.common.response_parser import parse_response

RUN_KEYS = ["system", "model_version", "condition", "run_id"]
NUMBERS = ["latency_s", "input_tokens", "output_tokens", "cost_usd"]
OUTCOMES = ["answered", "abstained", "rejected", "no_response", "not_sent", "missing_row"]
COLUMNS = ["pair_id", *RUN_KEYS, "prompt_version", "prompt_sha256", "rendered_input_hash", "truncation_status", "n_attempts",
           "rendered_input_check", "response_status", "outcome", "label", "reject_reason", *NUMBERS]
EMPTY = "[empty]"


@lru_cache
def protocol() -> dict:
    return json.loads((MODELS_CONFIG / "shared_protocol.json").read_text(encoding="utf-8"))


@lru_cache
def provider_config(provider: str) -> dict:
    return json.loads((MODELS_CONFIG / f"{provider}.json").read_text(encoding="utf-8"))


@lru_cache
def pairs() -> dict[str, dict]:
    lines = (PROCESSED / "pairs_inputs.jsonl").read_text(encoding="utf-8").split("\n")
    return {r["pair_id"]: r for r in map(json.loads, filter(None, lines))}


@lru_cache
def template(condition: str) -> str:
    data = (PROMPTS / f"{condition}.txt").read_bytes()
    if sha256_bytes(data) != protocol()["prompt_sha256"][condition]:
        raise RuntimeError(f"configs/prompts/{condition}.txt is not the archived prompt")
    return data.decode("utf-8")


def render(record: dict, condition: str) -> str:
    """The exact user message of one request. No text was truncated in the runs and no system prompt was used."""
    data = "\n\n".join(f"<{f}>\n{record[f] if record[f].strip() else EMPTY}\n</{f}>" for f in SOURCE_FIELDS)
    before, _, after = template(condition).partition("{{INPUT}}")
    return before + data + after


def cost_usd(provider: str, usage: dict, tier: str | None) -> float:
    """Cost of one request at the list price that was recorded before the runs."""
    config = provider_config(provider)
    p = config["price"]
    fresh = usage["input_tokens"]  # how the two APIs count cached tokens differs, but there were none
    if usage["cached_input_tokens"] or usage["cache_write_tokens"]:
        raise RuntimeError("cached tokens are not expected in these runs")
    long = p["long_context_above"] is not None and usage["input_tokens"] > p["long_context_above"]
    factor = config.get("execution", {}).get("price_factor_by_returned_tier", {}).get(tier, 1)
    return factor * (fresh * p["input"] * (p["long_input_factor"] if long else 1)
                     + usage["output_tokens"] * p["output"] * (p["long_output_factor"] if long else 1)) / 1e6


def folder(provider: str, condition: str):
    return ROOT / "predictions" / provider / condition


@lru_cache
def read_responses(provider: str, condition: str) -> tuple[dict, ...]:
    text = (folder(provider, condition) / "responses.jsonl").read_text(encoding="utf-8")
    return tuple(json.loads(x) for x in text.split("\n") if x)


def parse_run(provider: str, condition: str) -> pd.DataFrame:
    """One row per request, derived only from the raw records, the prompt and the pairs."""
    rows, seen, config = [], set(), provider_config(provider)
    for r in read_responses(provider, condition):
        where = f"{provider}/{condition}/{r['pair_id']}"
        if r["condition"] != condition or r["model_version"] != config["assigned_model"] or r["returned_model"] != config["returned_model"]:
            raise RuntimeError(f"{where}: unexpected model or condition")
        if r["pair_id"] in seen or r["attempt"] != 1:
            raise RuntimeError(f"{where}: every pair was answered in one attempt, so a second record is an error")
        seen.add(r["pair_id"])
        if sha256_text(render(pairs()[r["pair_id"]], condition)) != r["rendered_input_hash"]:
            raise RuntimeError(f"{where}: the text built from prompt and pair differs from the text that was sent")
        if r["refused"] or not r["complete"]:
            raise RuntimeError(f"{where}: a refused or incomplete answer is not expected in these runs")
        if abs(cost_usd(provider, r["usage"], r["service_tier"]) - r["cost_usd"]) > 1e-9:
            raise RuntimeError(f"{where}: the cost does not follow from the tokens and the list price")
        # The minimal and rubric prompts ask for the label only, so the two binary decisions are optional.
        p = parse_response(r["raw_response"], "json", require_decisions=condition == "decomposed")
        rows.append({"pair_id": r["pair_id"], **{k: r[k] for k in RUN_KEYS}, "prompt_version": protocol()["prompt_versions"][condition],
                     "prompt_sha256": protocol()["prompt_sha256"][condition], "rendered_input_hash": r["rendered_input_hash"],
                     "truncation_status": "none", "n_attempts": 1, "rendered_input_check": "verified", "response_status": r["response_status"],
                     "outcome": p.status,
                     "label": p.label if p.status == "answered" else ABSTAIN, "reject_reason": p.reason, "latency_s": r["latency_s"],
                     "input_tokens": r["usage"]["input_tokens"], "output_tokens": r["usage"]["output_tokens"], "cost_usd": f"{r['cost_usd']:.8f}"})
    if len(seen) != N_PAIRS:
        raise RuntimeError(f"{provider}/{condition}: {len(seen)} of {N_PAIRS} pairs")
    return pd.DataFrame(rows, columns=COLUMNS).astype(str)


def load_run(provider: str, condition: str) -> pd.DataFrame:
    """The parsed run, after comparing it with the archived ``predictions.csv``."""
    derived = parse_run(provider, condition)
    stored = pd.read_csv(folder(provider, condition) / "predictions.csv", dtype=str, keep_default_na=False)
    if not derived.equals(stored):
        raise RuntimeError(f"predictions/{provider}/{condition}/predictions.csv differs from the labels derived from the raw answers")
    return derived


@lru_cache
def load_all() -> pd.DataFrame:
    return pd.concat([load_run(p, c) for p in PROVIDERS for c in CONDITIONS], ignore_index=True)


def outcome_counts(run: pd.DataFrame, n_pairs: int) -> dict:
    c = run.outcome.value_counts()
    return {**{o: int(c.get(o, 0)) for o in OUTCOMES[:-1]}, "missing_row": n_pairs - len(run)}

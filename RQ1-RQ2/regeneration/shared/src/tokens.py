"""Input tokens counted by the provider, stored by the exact text and settings they were counted for.

A count is found through two hashes: the SHA-256 of the rendered text and the SHA-256 of the settings that can change the
count (provider, model, effort). If the model, the effort, a prompt, an input or the truncation changes, the old count is not found and
the text must be counted again. First requests and format retries are different texts and have their own counts.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from src.common import CONDITIONS, Stop, Workspace, csv_text, sha256_text, write_text
from src.render import render, rendered_hash

KINDS = ("first", "format_retry")


def settings_hash(model: dict) -> str:
    return sha256_text(json.dumps({k: model[k] for k in ("provider", "model_version", "effort")}, sort_keys=True))


def texts(ws: Workspace, pairs: dict) -> list[dict]:
    """All texts that a run can send: 582 first requests and their 582 possible format retries."""
    budget, rows = ws.config()["truncation"]["max_source_chars"], []
    for kind in KINDS:
        for c in CONDITIONS:
            for pid, r in pairs.items():
                text = render(r, c, budget, retry=kind == "format_retry")[0]
                rows.append({"kind": kind, "condition": c, "pair_id": pid, "rendered_input_hash": rendered_hash(text), "rendered_chars": len(text)})
    return rows


def _path(ws: Workspace) -> Path:
    return ws.runs / "connectivity" / "token_counts.csv"


def load(ws: Workspace) -> dict[str, int]:
    """rendered_input_hash -> tokens, only for the current model settings."""
    path, wanted = _path(ws), settings_hash(ws.config()["model"])
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {r["rendered_input_hash"]: int(r["input_tokens"]) for r in csv.DictReader(f) if r["settings_sha256"] == wanted}


def save(ws: Workspace, rows: list[dict], counts: dict[str, int]) -> None:
    m = ws.config()["model"]
    write_text(_path(ws), csv_text([{**r, "model_version": m["model_version"], "effort": m["effort"], "settings_sha256": settings_hash(m),
                                     "input_tokens": counts[r["rendered_input_hash"]]} for r in rows if r["rendered_input_hash"] in counts]))


def limit_problem(tokens: int, choice: dict, max_output: int | None) -> str | None:
    """Why a request with this many input tokens is not allowed, or None."""
    if choice["max_input_tokens"] and tokens > choice["max_input_tokens"]:
        return f"{tokens} input tokens are more than the approved maximum of {choice['max_input_tokens']}"
    if choice["context_window"] and tokens + (max_output or 0) > choice["context_window"]:
        return f"{tokens} input tokens plus {max_output or 0} output tokens do not fit the context window of {choice['context_window']}"
    return None


def problems(ws: Workspace, rows: list[dict]) -> list[str]:
    """Missing counts, and every counted text that is too long. ``rows`` comes from ``texts``."""
    counts, m = load(ws), ws.config()["model"]
    missing = sum(r["rendered_input_hash"] not in counts for r in rows)
    out = [f"{missing} of {len(rows)} texts have no token count for the current model, effort and text (run: python -m src.runner count-tokens)"] if missing else []
    for r in rows:
        n = counts.get(r["rendered_input_hash"])
        if n is not None and (p := limit_problem(n, m, m["max_output_tokens"])):
            out.append(f"{r['pair_id']}, {r['condition']}, {r['kind']}: {p}")
    return out


def require(ws: Workspace, pairs: dict) -> dict[str, int]:
    """The counts of all texts. Stops if one is missing or too long. Nothing is estimated here."""
    found = problems(ws, texts(ws, pairs))
    if found:
        raise Stop("no request was sent.\n- " + "\n- ".join(found[:10]))
    return load(ws)


def reserved_tokens(counted: int, rule: dict) -> int:
    """The count plus a small margin. Anthropic says that the real number may differ by a small amount."""
    return int(counted * (1 + rule["margin_fraction"])) + rule["margin_tokens"]

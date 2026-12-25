"""The preflight checklist. No paid call and no connection; it reads what the free checks left behind."""
from __future__ import annotations

import os
import platform
import re
import sys
from importlib import metadata

from src import protocol, tokens
from src.common import PACKAGE, Workspace, load_pairs, now, read_json, write_json

OK, OPEN, PERSON = "ok", "OPEN", "YOU MUST CHECK"


def _installation() -> tuple[str, str]:
    path, wrong = PACKAGE / "requirements.in", []
    for name, wanted in re.findall(r"^([\w.-]+)==(\S+)", path.read_text(encoding="utf-8") if path.exists() else "", re.M):
        try:
            found = metadata.version(name)
        except metadata.PackageNotFoundError:
            found = "not installed"
        if found != wanted:
            wrong.append(f"{name}: {found} instead of {wanted}")
    if sys.version_info < (3, 12):
        wrong.append("Python 3.12 or newer is needed")
    return (OPEN, "; ".join(wrong)) if wrong else (OK, f"Python {platform.python_version()} on {platform.system()}, pinned packages installed")


def check(ws: Workspace, rpm: int | None = None, tpm: int | None = None) -> dict:
    m, runs = ws.config()["model"], ws.runs / "connectivity"
    report = protocol.dry_run(ws)
    counted = report["input_tokens_source"] == "counted by the provider"
    total, longest, n = report["input_tokens_high"], report["longest_input_tokens"], report["requests"]
    model = runs / "model_check.json"
    verified = model.exists() and read_json(model)["requested_model"] == m["model_version"]
    found = tokens.problems(ws, tokens.texts(ws, load_pairs()))
    items = [("installation and launcher", *_installation()),
             ("API key", *((OK, f"{m['api_key_variable']} is set; its value is not shown") if os.environ.get(m["api_key_variable"])
                           else (OPEN, f"{m['api_key_variable']} is not set"))),
             ("API credit and billing limit", PERSON, "credit on the API account (a chat subscription is not credit) and a spending limit in the provider's console"),
             ("exact model", *((OK, f"{m['model_version']} answers for this key") if verified else (OPEN, "run verify-model, which is free"))),
             ("longest input fits the model", *((OK, f"{longest} input tokens, counted") if counted and not found
                                                else (OPEN, found[0] if found else "not counted yet")))]
    if rpm:
        items.append(("requests per minute", OK, f"{rpm} per minute: at least {n / rpm:.1f} minutes"))
    else:
        items.append(("requests per minute", PERSON, "read the limit in the console and repeat with --rpm NUMBER"))
    if tpm:
        fits = longest <= tpm
        items.append(("input tokens per minute", OK if fits else OPEN,
                      f"{tpm} per minute: at least {total / tpm:.1f} minutes for {total} input tokens" if fits else
                      f"the longest request has {longest} tokens, more than the {tpm} per minute of this account, so it may never be accepted"))
    else:
        items.append(("input tokens per minute", PERSON, "read the limit for this model in the console, also a separate long-context limit if there is one, "
                                                         "and repeat with --tpm NUMBER"))
    out = {"utc": now(), "paid_calls": 0, "checklist": [{"item": i, "state": s, "detail": d} for i, s, d in items],
           "ready": all(s == OK for _, s, _ in items if s != PERSON),
           "note": "ready covers only what the program can see. The real time also depends on the length of the answers and on the load at the provider."}
    write_json(runs / "preflight.json", out)
    return out

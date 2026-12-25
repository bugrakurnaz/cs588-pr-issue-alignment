"""Validation, cost estimate, freezing, registration and spending authorization. Nothing here makes a paid call."""
from __future__ import annotations

import csv
import re
import sys
from importlib import metadata
from pathlib import Path

from src.common import (CONDITIONS, DATA_SHA256, N_PAIRS, PACKAGE, PROVIDER_CHOICES, SOURCE_FIELDS, Run, Stop, Workspace, csv_text, load_pairs,
                        now, read_json, runs_of, sha256_file, sha256_text, write_json, write_text)
from src import tokens
from src.providers import PROVIDERS
from src.render import render, rendered_hash, template_hashes

STAGES = ["connectivity", "primary", "repeatability"]
PROBE_TEXT = "Reply with the single word OK."  # no benchmark content
PROBE_MAX_OUTPUT = 4096
FROZEN_CODE = ["common.py", "render.py", "providers.py", "runner.py", "protocol.py", "export.py", "merge.py", "importer_check.py",
               "status.py", "tokens.py", "preflight.py", "response_parser.py", "label_parser.py", "metrics.py", "inference.py", "evaluate_rq2.py", "report.py"]
PRIMARY_TESTS = ["mcnemar", "macro_f1_permutation"]
# What both members must share. Compared before the runs (registrations) and again before the merge.
SHARED = ["shared_protocol_sha256", "group_approval_sha256", "rq2_analysis_sha256", "prompt_sha256", "data_sha256", "rendered_inputs_sha256",
          "code_sha256"]


def _date(text) -> bool:
    return bool(re.fullmatch(r"\d{4}-\d\d-\d\d", text or ""))


def approval_problems(ws: Workspace) -> list[str]:
    """What is still open in the one file that both members share."""
    a, out = ws.approval(), []
    c, where = a["choices"], "group_approval.json: "
    if a["shared_protocol_sha256"] != sha256_file(ws.configs / "shared_protocol.json"):
        out.append(where + "it was made for a different shared_protocol.json")
    if a["rq2_analysis_sha256"] != sha256_file(ws.configs / "rq2_analysis.json"):
        out.append(where + "it was made for a different rq2_analysis.json")
    for slot in ("anthropic", "openai"):
        out += [f"{where}choices.{slot}.{k} is open" for k in PROVIDER_CHOICES if c[slot][k] in (None, "")]
    tokens, chars = c["max_output_tokens"], c["truncation_max_source_chars"]
    if type(tokens) is not int or tokens < 1024:
        out.append(where + "choices.max_output_tokens is open (a whole number, 1024 or more)")
    if chars != "none" and (type(chars) is not int or chars <= 0):
        out.append(where + 'choices.truncation_max_source_chars is open ("none" or a number of characters)')
    if c["rq2_primary_test"] not in PRIMARY_TESTS:
        out.append(f"{where}choices.rq2_primary_test is open (one of {PRIMARY_TESTS})")
    if [p["name"] for p in a["approved_by"]] != ["Omid", "Nima"] or not all(_date(p["date"]) for p in a["approved_by"]):
        out.append(where + "approved_by needs the dates (YYYY-MM-DD) on which Omid and Nima agreed")
    return out


def shared_budget_problems(ws: Workspace, rows: list[dict]) -> list[str]:
    """One input rule must fit BOTH models. A provider may never shorten its own inputs.

    The member's own model is checked with the provider's counts as soon as they exist. The other model can only be
    checked with the character estimate here; its owner's package checks it with counts before freezing.
    """
    choices, e, out = ws.approval()["choices"], ws.config()["estimate"], []
    longest = upper_input_tokens(max(r["rendered_chars"] for r in rows), e)
    counted = tokens.load(ws)
    for slot in ("anthropic", "openai"):
        if slot == ws.provider()["slot"] and counted:
            continue  # tokens.problems checks every counted text
        if problem := tokens.limit_problem(longest, choices[slot], choices["max_output_tokens"]):
            out.append(f"{slot}: the longest text may not fit (estimate from characters): {problem}. "
                       "The group must set one shared truncation budget or choose another model.")
    return out


def model_problems(ws: Workspace) -> list[str]:
    """What this member still has to enter in provider.json, and whether it is the assigned model."""
    m, out = ws.config()["model"], []
    if m.get("assigned_model") and (m["model_version"], m["effort"]) != (m["assigned_model"], m["assigned_effort"]):
        out.append(f"the approved model {m['model_version']!r} with effort {m['effort']!r} is not the assigned one "
                   f"({m['assigned_model']!r}, {m['assigned_effort']!r}). Substitutions need a new decision by Omid and Nima.")
    out += [f"provider.json: price.{f} is not set" for f in ("input", "cached_input", "cache_write", "output", "source", "checked_on") if m["price"].get(f) in (None, "")]
    p = m["price"]
    if p.get("long_context_above") and not (p.get("long_input_factor") and p.get("long_output_factor")):
        out.append("provider.json: price has a long-context limit but no factors")
    if ws.root == PACKAGE and (m["provider"] not in PROVIDERS or m["system"].upper().startswith("SYNTHETIC") or m.get("base_url")):
        out.append("provider.json: only the official API of the provider is allowed")
    return out


def problems(ws: Workspace, rows: list[dict] | None = None) -> list[str]:
    """Everything that still prevents freezing, in plain words."""
    c, out = ws.config(), approval_problems(ws) + model_problems(ws)
    if c["input_fields"] != SOURCE_FIELDS or list(c["prompt_versions"]) != CONDITIONS or c["pairs"] != N_PAIRS:
        out.append("shared_protocol.json does not match this code")
    if c["prompt_sha256"] != template_hashes():
        out.append("a prompt file differs from the shared protocol")
    if set(c["dataset"][k] for k in ("pairs_inputs_sha256", "input_manifest_sha256")) != set(DATA_SHA256.values()):
        out.append("the dataset hashes differ from the shared protocol")
    out += shared_budget_problems(ws, rows or rendered_rows(ws, load_pairs()))
    out += tokens.problems(ws, tokens.texts(ws, load_pairs()))
    if not c["model"].get("returned_model"):
        out.append("provider.json: returned_model is not set (run the connectivity check and copy the name that the API returned)")
    check, probe = ws.runs / "connectivity" / "model_check.json", ws.runs / "connectivity" / "probe_log.json"
    if not check.exists() or read_json(check)["requested_model"] != c["model"]["model_version"]:
        out.append("the model has not been verified with the API key (run: python -m src.runner verify-model)")
    good = [e for e in (read_json(probe) if probe.exists() else []) if e.get("settings") == probe_settings(c) and e.get("returned_model")
            and e["returned_model"] == c["model"]["returned_model"] and not e.get("refused")]
    if not good:
        out.append("no successful connectivity check with the approved model, effort and returned name (run: python -m src.runner probe)")
    return out


def probe_settings(c: dict) -> dict:
    return {k: c["model"][k] for k in ("model_version", "effort", "temperature")}


def upper_input_tokens(chars: int, estimate: dict) -> int:
    return int(chars / estimate["chars_per_token_low"]) + 1


def price_of(price: dict, input_tokens: float, output_tokens: float, cached: float = 0, written: float = 0) -> float:
    """Dollars for one request. ``input_tokens`` includes cached and written tokens."""
    long = price.get("long_context_above") and input_tokens > price["long_context_above"]
    fi, fo = (price["long_input_factor"], price["long_output_factor"]) if long else (1, 1)
    rate = lambda k: price["input"] if price.get(k) is None else price[k]  # noqa: E731
    plain = input_tokens - cached - written
    return (fi * (plain * price["input"] + cached * rate("cached_input") + written * rate("cache_write")) + fo * output_tokens * price["output"]) / 1e6


def reservation(price: dict, input_tokens: int, max_output: int) -> float:
    """The most that one request can cost: all input at the cache-write price, the whole output limit, long-context factors."""
    return price_of(price, input_tokens, max_output, written=input_tokens if (price.get("cache_write") or 0) > price["input"] else 0)


def rendered_rows(ws: Workspace, pairs: dict) -> list[dict]:
    """Every first-attempt text of the primary run. The text does not depend on the provider."""
    budget = ws.config()["truncation"]["max_source_chars"]
    rows = []
    for c in CONDITIONS:
        for pid, r in pairs.items():
            text, src = render(r, c, budget)
            rows.append({"condition": c, "pair_id": pid, "rendered_input_hash": rendered_hash(text), "rendered_chars": len(text),
                         "truncation_status": src.status, "truncation_details": src.details})
        if len({x["rendered_input_hash"] for x in rows if x["condition"] == c}) != len(pairs):
            raise Stop(f"two pairs have the same rendered input for {c}")
    return rows


def rendered_digest(rows: list[dict]) -> str:
    """One hash for all 582 texts. Equal for both members if and only if they send identical texts."""
    return sha256_text("\n".join(f"{r['condition']} {r['pair_id']} {r['rendered_input_hash']}" for r in rows))


def dry_run(ws: Workspace, workers: int = 4) -> dict:
    """Render everything, estimate tokens, cost and time, write a manifest. Imports no SDK and opens no connection."""
    c, pairs = ws.config(), load_pairs()
    rows, e, m = rendered_rows(ws, pairs), c["estimate"], c["model"]
    out = ws.runs / "dry_run"
    write_text(out / "rendered_inputs.csv", csv_text(rows))
    longest = max(rows, key=lambda r: r["rendered_chars"])
    counts, every = tokens.load(ws), tokens.texts(ws, pairs)
    exact = all(r["rendered_input_hash"] in counts for r in every)
    retry_rows = [r for r in every if r["kind"] == "format_retry"]
    if exact:
        lo = hi = [counts[r["rendered_input_hash"]] for r in rows]
        lo_retry = hi_retry = [counts[r["rendered_input_hash"]] for r in retry_rows]
    else:
        lo, lo_retry = ([r["rendered_chars"] / e["chars_per_token_high"] for r in x] for x in (rows, retry_rows))
        hi, hi_retry = ([upper_input_tokens(r["rendered_chars"], e) for r in x] for x in (rows, retry_rows))
    n = len(rows)
    report = {"made_calls": 0, "pairs": len(pairs), "requests": n, "unique_texts": len({r["rendered_input_hash"] for r in rows}),
              "provider": m["slot"], "model_version": m["model_version"], "effort": m["effort"], "prompt_sha256": template_hashes(),
              "rendered_inputs_sha256": rendered_digest(rows),
              "longest_input": {k: longest[k] for k in ("pair_id", "condition", "rendered_chars")},
              "truncated_pairs": sum(r["truncation_status"] == "truncated" for r in rows if r["condition"] == "minimal"),
              "input_characters_per_condition": {k: sum(r["rendered_chars"] for r in rows if r["condition"] == k) for k in CONDITIONS},
              "input_tokens_source": "counted by the provider" if exact else "estimated from characters",
              "input_tokens_low": round(sum(lo)), "input_tokens_high": round(sum(hi)),
              "longest_input_tokens": round(max(hi)), "requests_above_long_context_price": sum(
                  bool(m["price"].get("long_context_above")) and t > m["price"]["long_context_above"] for t in hi),
              "format_retry_extra_input_tokens_per_text": round((sum(hi_retry) - sum(hi)) / n, 1),
              "output_tokens_low": n * e["output_tokens_low"], "output_tokens_high": n * e["output_tokens_high"]}
    if m["price"]["input"] is None or m["price"]["output"] is None:
        report["cost_usd"] = "unknown: enter the current price in configs/provider.json"
    else:
        report["cost_usd_low"] = round(sum(price_of(m["price"], t, e["output_tokens_low"]) for t in lo), 2)
        report["cost_usd_high"] = round(sum(price_of(m["price"], t, e["output_tokens_high"]) for t in hi), 2)
        if m["max_output_tokens"]:
            report["cost_usd_worst_case_first_requests"] = round(sum(reservation(m["price"], t, m["max_output_tokens"]) for t in hi), 2)
            report["cost_usd_worst_case_extra_if_every_text_needed_its_format_retry"] = round(
                sum(reservation(m["price"], t, m["max_output_tokens"]) for t in hi_retry), 2)
    report["workers"] = workers
    report["hours_low"] = round(n * e["seconds_per_request_low"] / workers / 3600, 1)
    report["hours_high"] = round(n * e["seconds_per_request_high"] / workers / 3600, 1)
    report["note"] = ("Output tokens include hidden reasoning. Output tokens and seconds per request are assumptions, not measurements. "
                      "Low and high cost do not include retries or the optional repeatability runs. The hours do not include waiting for the "
                      "rate limits of the account; see the preflight command.")
    report["what_the_cost_is"] = ("A local estimate from list prices. It is not a bill and not a limit at the provider. The authorized amount is "
                                  "enforced by this program only. Set a spending limit in the provider's console as well.")
    report["open_items"] = problems(ws, rows)
    write_json(out / "report.json", report)
    return report


# ---------- optional repeatability ----------

def repeatability_pairs(ws: Workspace, pairs: dict) -> list[str]:
    a = read_json(ws.configs / "repeatability_approval.json")
    path = ws.configs / "repeatability_pairs.csv"
    if a["approved"] is not True or len(a["approved_by"]) < 2 or not _date(a["date"]) or not a["max_usd_per_member"] or not a["pair_list_sha256"]:
        raise Stop("repeatability runs are optional and not approved. configs/repeatability_approval.json must be complete first.")
    if not path.exists() or sha256_file(path) != a["pair_list_sha256"]:
        raise Stop(f"{path.name} is missing or is not the approved list")
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows, columns = list(reader), reader.fieldnames
    if columns != ["pair_id"]:
        raise Stop(f"{path.name} must have the single column pair_id. Do not open or use a list with labels or strata.")
    ids = [r["pair_id"] for r in rows]
    if not ids or len(set(ids)) != len(ids) or set(ids) - set(pairs):
        raise Stop(f"{path.name} has duplicate, unknown or no pair ids")
    if ids != sorted(ids):
        raise Stop(f"{path.name} must be sorted by pair_id, so that its order cannot give away the strata")
    return ids


# ---------- freezing and registration ----------

def snapshot(ws: Workspace) -> dict:
    """Hashes of everything that must not change once the runs have started."""
    return {"shared_protocol_sha256": sha256_file(ws.configs / "shared_protocol.json"),
            "group_approval_sha256": sha256_file(ws.configs / "group_approval.json"),
            "rq2_analysis_sha256": sha256_file(ws.configs / "rq2_analysis.json"),
            "provider_sha256": sha256_file(ws.configs / "provider.json"),
            "prompt_sha256": template_hashes(), "data_sha256": DATA_SHA256,
            "code_sha256": {n: sha256_file(PACKAGE / "src" / n) for n in FROZEN_CODE}}


def versions(provider: str) -> dict:
    out = {"python": sys.version.split()[0]}
    try:
        out[provider] = metadata.version(provider)
    except metadata.PackageNotFoundError:
        out[provider] = "not installed"
    return out


def freeze(ws: Workspace) -> dict:
    """Fix the protocol and write the registration that goes to Omid before the primary run."""
    if ws.lock_file.exists():
        raise Stop("the protocol is already frozen")
    rows = rendered_rows(ws, load_pairs())
    open_items = problems(ws, rows)
    if open_items:
        raise Stop("not frozen. Still open:\n- " + "\n- ".join(open_items))
    c = ws.config()
    m, shot, digest = c["model"], snapshot(ws), rendered_digest(rows)
    if c["truncation"]["max_source_chars"] is None and digest != c["rendered_inputs_sha256_untruncated"]:
        raise Stop("the rendered texts differ from the shared protocol")
    counts = tokens.require(ws, load_pairs())
    first = [counts[r["rendered_input_hash"]] for r in rows]
    configurations = [{**r.keys, "prompt_version": r.prompt_version} for r in runs_of(c, "primary")]
    frozen = now()
    registration = {"registration_format": 1, "protocol_id": c["protocol_id"], "member": m["member"], "provider": m["provider"], "frozen_utc": frozen,
                    "configurations": configurations, "planned_requests": len(rows),
                    "model": {k: m[k] for k in ("system", "model_version", "returned_model", "effort", "temperature", "max_output_tokens", "max_input_tokens", "context_window")},
                    "counted_input_tokens": {"total_first_requests": sum(first), "longest": max(first), "longest_with_format_retry": max(counts.values())},
                    "truncation_max_source_chars": c["truncation"]["max_source_chars"] or "none", "run_id": c["run_id"],
                    "rq2_primary_test": ws.approval()["choices"]["rq2_primary_test"],
                    "software": versions(m["provider"]), **{k: shot[k] for k in SHARED if k in shot}, "rendered_inputs_sha256": digest,
                    "provider_sha256": shot["provider_sha256"], "status": "frozen before the primary run; no benchmark request has been sent"}
    path = ws.deliverables / m["registration"]
    write_json(path, registration)
    lock = {"frozen_utc": frozen, "snapshot": shot, "rendered_inputs_sha256": digest, "registration_for_rq1": configurations,
            "registration_file": m["registration"], "registration_sha256": sha256_file(path)}
    write_json(ws.lock_file, lock)
    return {"frozen": True, "send_to_omid_now": str(path), "sha256": lock["registration_sha256"]} if m["member"] != "Omid" else \
        {"frozen": True, "registration": str(path), "sha256": lock["registration_sha256"]}


def require_frozen(ws: Workspace) -> dict:
    if not ws.lock_file.exists():
        raise Stop("the protocol is not frozen. Run: python -m src.runner freeze")
    lock, current = read_json(ws.lock_file), snapshot(ws)
    changed = [k for k in current if current[k] != lock["snapshot"][k]]
    path = ws.deliverables / lock["registration_file"]
    if not path.exists() or sha256_file(path) != lock["registration_sha256"]:
        changed.append(lock["registration_file"])
    if changed:
        raise Stop(f"changed after freezing: {changed}. Restore the frozen files, or ask Omid and Nima how to record a deviation.")
    return lock


# ---------- spending authorization ----------

def authorization(ws: Workspace, stage: str) -> dict:
    path = ws.configs / "authorizations.json"
    a = (read_json(path) if path.exists() else {}).get(stage)
    if not a:
        raise Stop(f"no authorization for paid calls in stage '{stage}'. {ws.provider()['member']} must run this in a terminal: "
                   f"python -m src.runner authorize --stage {stage} --max-usd AMOUNT")
    if stage != "connectivity" and a["protocol_lock_sha256"] != sha256_file(ws.lock_file):
        raise Stop("the authorization belongs to a different protocol lock")
    return a


def authorize(ws: Workspace, stage: str, max_usd: float, ask=input, terminal: bool | None = None) -> dict:
    """Written by a person at a keyboard. An agent must not run this or answer its questions."""
    member = ws.provider()["member"]
    if not (sys.stdin.isatty() if terminal is None else terminal):
        raise Stop(f"authorize needs a person at an interactive terminal. An agent must not answer for {member}.")
    if approval_problems(ws):
        raise Stop("no paid call can be authorized before Omid and Nima have agreed (GROUP_APPROVAL_CHECKLIST.md)")
    if not 0 < max_usd < float("inf"):
        raise Stop("--max-usd must be positive")
    sent = None
    if stage != "connectivity":
        lock = require_frozen(ws)
        if member != "Omid":
            sent = ask(f"Has Omid received {lock['registration_file']} and confirmed that both registrations match? Type yes or no: ").strip().lower()
            if sent != "yes":
                raise Stop(f"not authorized. Send deliverables/{lock['registration_file']} to Omid and wait for the confirmation.")
    if stage == "repeatability":
        repeatability_pairs(ws, load_pairs())
        approved = read_json(ws.configs / "repeatability_approval.json")["max_usd_per_member"]
        if max_usd > approved:
            raise Stop(f"the group approved at most {approved} USD for repeatability")
    phrase = f"I authorize up to {max_usd:.2f} USD for {stage}"
    print(f"Paid API calls, stage '{stage}', at most {max_usd:.2f} USD in total for this stage. This program stops before the amount could be passed.")
    print("It is a local limit, calculated from list prices. It does not change the billing limit at the provider. Set that one in the console too.")
    if ask(f"Type exactly: {phrase}\n> ").strip() != phrase:
        raise Stop("not authorized")
    name = ask("Your name: ").strip()
    if not name:
        raise Stop("not authorized: no name")
    path = ws.configs / "authorizations.json"
    data = read_json(path) if path.exists() else {}
    if stage in data:
        data.setdefault("replaced", []).append({"stage": stage, **data[stage]})
    data[stage] = {"max_usd": max_usd, "authorized_by": name, "authorized_utc": now(), "registration_sent_confirmed": sent == "yes",
                   "protocol_lock_sha256": sha256_file(ws.lock_file) if stage != "connectivity" else None}
    write_json(path, data)
    return data[stage]


def describe(run: Run) -> str:
    return f"{run.model['model_version']} / {run.condition} / {run.run_id}"

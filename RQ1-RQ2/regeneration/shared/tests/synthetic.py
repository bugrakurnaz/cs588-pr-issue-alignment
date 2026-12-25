"""SYNTHETIC models for tests. Nothing here was produced by a real model.

System names start with SYNTHETIC, and the RQ1 importer refuses to store such runs in the project.
"""
from __future__ import annotations

import json
import random
import shutil
import threading
from dataclasses import replace

from src import protocol, tokens
from src.common import CLASSES, PACKAGE, Workspace, load_pairs, now, read_json, sha256_file, sha256_text, write_json
from src.providers import Reply, SendFailed
from src.response_parser import IMPLIED


def answer(label: str, decomposed: bool) -> str:
    if not decomposed:
        return json.dumps({"label": label})
    missing, unrelated = next(d for d, c in IMPLIED.items() if c == label)
    return json.dumps({"covered_requirements": ["synthetic"], "missing_requirements": ["synthetic"] if missing else [],
                       "unrelated_change_evidence": ["synthetic"] if unrelated else [], "requirements_missing": missing,
                       "unrelated_changes": unrelated, "label": label})


class Model:
    """Answers with a label that depends only on the text. ``script`` maps a request number to a reply or an error."""

    calls: list = []
    script: dict = {}
    guard = threading.Lock()

    def __init__(self, model: dict, timeout_s: float):
        self.model = model

    def send(self, text: str) -> Reply:
        with Model.guard:
            Model.calls.append(sha256_text(self.model["model_version"] + text))
            planned = Model.script.get(len(Model.calls))
        if isinstance(planned, (SendFailed, BaseException)):
            raise planned
        if isinstance(planned, Reply):  # a complete reply with its own provider status
            return replace(planned, returned_model=self.model["model_version"], usage={"input_tokens": len(text) // 4, "output_tokens": 20})
        rng = random.Random(self.model["model_version"] + text)
        body = planned if planned is not None else answer(rng.choice(CLASSES), "covered_requirements" in text)
        usage = {"input_tokens": len(text) // 4, "cached_input_tokens": 0, "cache_write_tokens": 0, "output_tokens": 20, "reasoning_tokens": 0}
        return Reply(body, self.model["model_version"], "refusal" if body == "REFUSED" else "end", body == "REFUSED", usage, {"synthetic": True},
                     body != "REFUSED")

    def count_tokens(self, text: str) -> int:
        return len(text) // 4

    def describe_model(self):
        return {"id": self.model["model_version"], "synthetic": True}, []


PROVIDERS = {"anthropic": Model, "openai": Model}


MEMBERS = {"anthropic": ("Nima", "NIMA_RQ1_CLAUDE_PREDICTIONS", "NIMA_RQ1_REGISTRATION.json"),
           "openai": ("Omid", "OMID_RQ1_GPT_PREDICTIONS", "OMID_RQ1_REGISTRATION.json")}
PRICE = {"input": 2.0, "cached_input": 0.1, "cache_write": 2.5, "output": 10.0, "long_context_above": 272000, "long_input_factor": 2,
         "long_output_factor": 1.5, "source": "synthetic", "checked_on": "2000-01-01"}


def approve(ws: Workspace, **choices) -> None:
    """A completed group approval for synthetic models. Identical for both members."""
    a = read_json(PACKAGE / "configs" / "group_approval.json")
    a["choices"] = {"anthropic": {"model_version": "synthetic-claude", "effort": "medium", "max_input_tokens": 900000, "context_window": 900000},
                    "openai": {"model_version": "synthetic-gpt", "effort": "medium", "max_input_tokens": 900000, "context_window": 900000},
                    "max_output_tokens": 2000, "truncation_max_source_chars": "none", "rq2_primary_test": "macro_f1_permutation", **choices}
    a["approved_by"] = [{"name": "Omid", "date": "2000-01-01"}, {"name": "Nima", "date": "2000-01-01"}]
    write_json(ws.configs / "group_approval.json", a)


def checked(ws: Workspace) -> None:
    """What verify-model, count-tokens and probe leave behind."""
    c = ws.config()
    rows = tokens.texts(ws, load_pairs())
    tokens.save(ws, rows, {r["rendered_input_hash"]: r["rendered_chars"] // 4 for r in rows})
    write_json(ws.runs / "connectivity" / "model_check.json", {"requested_model": c["model"]["model_version"], "synthetic": True})
    write_json(ws.runs / "connectivity" / "probe_log.json", [{"utc": now(), "settings": protocol.probe_settings(c), "usd_used_or_reserved": 0,
                                                              "returned_model": c["model"]["returned_model"], "refused": False}])


def workspace(root, slot="anthropic", frozen=True, limit=1e6, **choices) -> Workspace:
    ws = Workspace(root)
    root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(PACKAGE / "configs", root / "configs", ignore=shutil.ignore_patterns("protocol_lock.json", "authorizations.json", "repeatability_pairs.csv"))
    member, delivery, registration = MEMBERS[slot]
    model = {"anthropic": "synthetic-claude", "openai": "synthetic-gpt"}[slot]
    write_json(root / "configs" / "provider.json", {"slot": slot, "member": member, "provider": slot, "system": f"SYNTHETIC-{slot}", "assigned_model": None,
                                                    "assigned_effort": None, "returned_model": model, "api_key_variable": "SYNTHETIC_KEY",
                                                    "delivery": delivery, "registration": registration, "price": PRICE})
    write_json(root / "configs" / "repeatability_approval.json", {"approved": False, "approved_by": [], "date": None, "max_usd_per_member": None,
                                                                  "pair_list_sha256": None})
    approve(ws, **choices)
    Model.calls, Model.script = [], {}
    if frozen:
        checked(ws)
        protocol.freeze(ws)
        authorize(ws, "primary", limit)
    return ws


def authorize(ws: Workspace, stage: str, limit: float = 1e6) -> None:
    answers = [f"I authorize up to {limit:.2f} USD for {stage}", "test"]
    if stage != "connectivity" and ws.provider()["member"] != "Omid":
        answers.insert(0, "yes")
    it = iter(answers)
    protocol.authorize(ws, stage, limit, ask=lambda _: next(it), terminal=True)


def approve_repeatability(ws: Workspace, ids: list[str]) -> None:
    path = ws.configs / "repeatability_pairs.csv"
    path.write_text("pair_id\n" + "\n".join(ids) + "\n", encoding="utf-8", newline="\n")
    write_json(ws.configs / "repeatability_approval.json", {"approved": True, "approved_by": ["Omid", "Nima"], "date": "2000-01-01",
                                                            "max_usd_per_member": 1e6, "pair_list_sha256": sha256_file(path)})


def truth(seed: int = 1) -> dict[str, str]:
    """Invented labels. The real ones are not in this package."""
    rng = random.Random(seed)
    return {p: rng.choices(CLASSES, [1, 1, 1, 1])[0] for p in load_pairs()}

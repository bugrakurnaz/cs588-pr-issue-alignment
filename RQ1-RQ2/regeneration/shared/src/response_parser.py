# Copied from the RQ1 repository (src/evaluation/response_parser.py). Only the imports were changed. Do not edit.
"""Parse one raw LLM response into a label, a refusal to answer, or a rejection with a reason.

Two formats are accepted. The run declares which one its prompt asked for.

``text``  The response starts with one label, read by ``label_parser.parse_label``. It is rejected
          when another label stands in the opening clause ("Exact, maybe Missing") or when a later
          sentence states a different label ("Final label: Tangling", or just "Tangling.").

``json``  The whole response is one JSON object, optionally inside a single Markdown code fence:

              {"requirements_missing": false, "unrelated_changes": true, "label": "Tangling"}

          ``label`` is required. The two decisions must be JSON booleans, given together, and must
          imply the label. They may be left out only when ``require_decisions`` is False. The optional
          lists ``missing_requirements`` and ``unrelated_change_evidence`` must agree with them.

A model may answer ``ABSTAIN``. That is an explicit abstention and is kept apart from a rejected
response. Neither is ever turned into an alignment class, and nothing is repaired or guessed.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from src.label_parser import parse_label
from src.metrics import ABSTAIN

FORMATS = ("text", "json")
ANSWERED, ABSTAINED, REJECTED = "answered", "abstained", "rejected"
IMPLIED = {(False, False): "Exact", (True, False): "Missing", (False, True): "Tangling", (True, True): "Missing and Tangling"}
DECISIONS = ("requirements_missing", "unrelated_changes")
EVIDENCE = {"missing_requirements": "requirements_missing", "unrelated_change_evidence": "unrelated_changes"}
OTHER_LABEL_KEYS = {"final_label", "classification", "alignment", "alignment_label", "answer", "prediction", "predicted_label"}
_CANON = {c.lower(): c for c in IMPLIED.values()}

_ABSTAIN = re.compile(r"^[\s\"'`*_]*(?:(?:final\s+)?(?:label|classification|answer)[\s\"'`*_]*[:=-][\s\"'`*_]*)?abstain[\s\"'`*_.]*$", re.I)
_CLAUSE_END = re.compile(r"[.:;\n(\u2013\u2014]|(?:^|\s)-\s|\bbecause\b|\bsince\b", re.I)
_CLASS_WORD = re.compile(r"\b(exact|missing|tangling)\b", re.I)
_LATER = re.compile(r"\b(?:label|classification|answer)\b[\s\"'`*_]*(?:is\b|[:=])\s*(.*)", re.I)
_BARE = re.compile(r"[\s\"'`*_#>-]*(missing and tangling|exact|missing|tangling)[\s\"'`*_.]*", re.I)
_FENCE = re.compile(r"\A\s*```(?:json)?[ \t]*\n(.*?)\n?[ \t]*```\s*\Z", re.S | re.I)


@dataclass(frozen=True)
class Parsed:
    status: str                 # answered, abstained or rejected
    label: str                  # one of the four classes, or ABSTAIN
    reason: str = ""            # why it was rejected
    decisions: tuple | None = None
    extra_keys: tuple = field(default=())


def _reject(reason: str) -> Parsed:
    return Parsed(REJECTED, ABSTAIN, reason)


def parse_text(response: str) -> Parsed:
    if _ABSTAIN.match(response):
        return Parsed(ABSTAINED, ABSTAIN)
    label = parse_label(response)
    if label == ABSTAIN:
        return _reject("ambiguous_label" if _CLASS_WORD.search(response) else "no_label")
    start = re.search(re.escape(label), response, re.I)
    rest = response[start.end():]
    # A closing quote or emphasis may follow the label. A question mark withdraws it.
    tail = re.sub(r"^[\s\"'`*_\])]*", "", rest)
    if tail.startswith("?") or _CLASS_WORD.search(_CLAUSE_END.split(tail, maxsplit=1)[0]):
        return _reject("ambiguous_label")
    for line in re.split(r"[\n.;]", rest):
        m = _LATER.search(line)
        stated = parse_label(m.group(1)) if m else ABSTAIN
        bare = _BARE.fullmatch(line)
        if stated not in (ABSTAIN, label) or (bare and _CANON[bare.group(1).lower()] != label):
            return _reject("conflicting_labels")
    return Parsed(ANSWERED, label)


class _DuplicateKey(ValueError):
    pass


def _object(pairs):
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise _DuplicateKey
    return dict(pairs)


def _constant(name):
    raise ValueError(f"{name} is not valid JSON")


def parse_json(response: str, require_decisions: bool = True) -> Parsed:
    fenced = _FENCE.match(response)
    try:
        data = json.loads(fenced.group(1) if fenced else response, object_pairs_hook=_object, parse_constant=_constant)
    except _DuplicateKey:
        return _reject("duplicate_key")
    except (ValueError, RecursionError):
        return _reject("malformed_json")
    if not isinstance(data, dict):
        return _reject("not_a_json_object")
    raw = data.get("label")
    if not isinstance(raw, str):
        return _reject("missing_label" if raw is None else "invalid_label")
    extra = tuple(sorted(set(data) - {"label", *DECISIONS, *EVIDENCE}))
    for k in OTHER_LABEL_KEYS & set(extra):
        if not isinstance(data[k], str) or data[k].strip().lower() != raw.strip().lower():
            return _reject("conflicting_labels")
    given = [data.get(k) for k in DECISIONS]
    present = [v is not None for v in given]
    if raw.strip().upper() == ABSTAIN:
        return _reject("inconsistent_abstention") if any(present) else Parsed(ABSTAINED, ABSTAIN, extra_keys=extra)
    label = _CANON.get(raw.strip().lower())
    if label is None:
        return _reject("invalid_label")
    if not all(present):
        if any(present) or require_decisions:
            return _reject("missing_binary_decision")
        decisions = None
    else:
        if not all(isinstance(v, bool) for v in given):
            return _reject("invalid_binary_decision")
        decisions = tuple(given)
        if IMPLIED[decisions] != label:
            return _reject("conflicting_binary_decisions")
    implied = dict(zip(DECISIONS, decisions or next(d for d, c in IMPLIED.items() if c == label)))
    for key, decision in EVIDENCE.items():
        if key in data and data[key] is not None:
            if not isinstance(data[key], list):
                return _reject("invalid_evidence")
            # An empty list next to a "true" decision is incomplete evidence, not a contradiction.
            if data[key] and not implied[decision]:
                return _reject("inconsistent_evidence")
    return Parsed(ANSWERED, label, decisions=decisions, extra_keys=extra)


def parse_response(response: str | None, fmt: str, require_decisions: bool = True) -> Parsed:
    if fmt not in FORMATS:
        raise ValueError(f"response format must be one of {FORMATS}")
    if not isinstance(response, str) or not response.strip():
        return _reject("empty_response")
    return parse_text(response) if fmt == "text" else parse_json(response, require_decisions)

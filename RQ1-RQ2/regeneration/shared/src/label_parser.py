# Copied from the RQ1 repository (src/evaluation/label_parser.py). Only the imports were changed. Do not edit.
"""Strict label parser for LLM responses, shared by historical and future outputs.

A response is accepted only if it starts with a label, optionally inside quotes
or Markdown emphasis and optionally after "Label:" or similar. The longest label
is tried first. A label followed by another joined label ("Missing or Tangling")
is ambiguous. Everything else becomes ABSTAIN; nothing is guessed.
"""
from __future__ import annotations

import re

from src.metrics import ABSTAIN

_OPEN = r"[\s\"'`*_#\[(]*"
_LABEL = r"(missing and tangling|exact|missing|tangling)"
_START = re.compile(rf"^{_OPEN}(?:(?:final\s+)?(?:label|classification|answer)\b[\s\"'`*_]*[:=-]?{_OPEN})?{_LABEL}\b", re.I)
_JOINED = re.compile(r"^[\s\"'`*_]*(?:and|or|&|\+|/|,)[\s\"'`*_]*(?:exact|missing|tangling)\b", re.I)
_CANON = {c.lower(): c for c in ("Exact", "Missing", "Tangling", "Missing and Tangling")}


def parse_label(response: str | None) -> str:
    if not isinstance(response, str):
        return ABSTAIN
    m = _START.match(response)
    if m is None or _JOINED.match(response[m.end():]):
        return ABSTAIN
    return _CANON[m.group(1).lower()]

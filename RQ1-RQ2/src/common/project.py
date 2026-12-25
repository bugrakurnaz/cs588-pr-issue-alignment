"""Paths, class names, hashes and pair ids shared by all research questions."""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / "data" / "original"
PROCESSED = ROOT / "data" / "processed"
EXPERIMENTS_CONFIG = ROOT / "configs" / "experiments"
MODELS_CONFIG = ROOT / "configs" / "models"
PROMPTS = ROOT / "configs" / "prompts"
RQ1_RESULTS = ROOT / "results" / "rq1"
RQ2_RESULTS = ROOT / "results" / "rq2"

CLASSES = ["Exact", "Missing", "Tangling", "Missing and Tangling"]
CONDITIONS = ["minimal", "rubric", "decomposed"]
PROVIDERS = ["claude", "gpt"]
SOURCE_FIELDS = ["issue_title", "issue_body", "pr_title", "pr_body", "diff"]
N_PAIRS = 194


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pair_id(pr: int, issue: int) -> str:
    return f"tr-pr{pr}-is{issue}"

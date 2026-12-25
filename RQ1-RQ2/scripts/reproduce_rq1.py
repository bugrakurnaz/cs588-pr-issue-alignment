"""Reproduce RQ1 (classification performance): dataset checks, baselines, six LLM configurations, tests, tables and figures.

    python scripts/reproduce_rq1.py

Offline. No API key is needed or used."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from src.common.pipeline import finish, run  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(finish({"RQ1": run("rq1")}))

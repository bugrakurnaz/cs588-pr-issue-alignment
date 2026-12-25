"""Check the two original files, rebuild the 194-pair dataset and compare it with data/processed.

    python scripts/prepare_dataset.py

Offline. If a file in data/original/ is missing, DATA_AVAILABILITY.md says where to download it.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from src.common.offline import enforce_offline  # noqa: E402
from src.rq1 import validate_dataset  # noqa: E402

if __name__ == "__main__":
    enforce_offline()
    validate_dataset.main()

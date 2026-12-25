"""Reproduce RQ1 and RQ2 from the archived predictions, then check them with independent code.

    python scripts/reproduce_all.py              about one minute
    python scripts/reproduce_all.py --retrain    also trains the baselines of the primary run again (several minutes)

Offline. No API key is needed or used. The exit code is 0 if nothing failed, otherwise 1.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

import argparse  # noqa: E402
import subprocess  # noqa: E402

from src.common.pipeline import finish, run  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retrain", action="store_true", help="also train the primary baselines again and compare the predictions")
    ap.add_argument("--jobs", type=int, default=4, help="parallel jobs for --retrain")
    a = ap.parse_args()
    ok = {rq.upper(): run(rq) for rq in ("rq1", "rq2")}
    print("\n===== Independent check =====", flush=True)
    ok["Independent check"] = subprocess.run([sys.executable, str(ROOT / "verification" / "independent_check.py")]).returncode == 0
    if a.retrain:
        ok["Retraining"] = subprocess.run([sys.executable, str(ROOT / "scripts" / "retrain_baselines.py"), "primary", "--jobs", str(a.jobs)]).returncode == 0
    return finish(ok)


if __name__ == "__main__":
    raise SystemExit(main())

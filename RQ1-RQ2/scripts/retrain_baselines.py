"""Train the TF-IDF baselines again and compare every prediction with the archived ones. Offline and free.

    python scripts/retrain_baselines.py primary --jobs 4            about 5 minutes with 4 cores
    python scripts/retrain_baselines.py masked_ids --jobs 4         sensitivity: PR and issue numbers removed from the text
    python scripts/retrain_baselines.py filtered_corpus --jobs 4    sensitivity: without the nine pairs with later text
    python scripts/retrain_baselines.py removal_control --jobs 4    robustness: 21 removal sets, about two hours

New predictions go to ``regenerated/``. The archive is never changed.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")  # as in the original runs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["PYTHONPATH"] = str(ROOT)  # for the worker processes

import argparse  # noqa: E402

import pandas as pd  # noqa: E402

from src.common.offline import enforce_offline  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=["primary", "masked_ids", "filtered_corpus", "removal_control"])
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    enforce_offline()
    from src.rq1 import nested_cv, removal_control
    if a.experiment == "removal_control":
        removal_control.run(a.jobs)
        archive, new, pattern = removal_control.OUT, removal_control.NEW, "*/*/oof.csv"
    else:
        sys.argv = ["nested_cv", a.experiment, "--jobs", str(a.jobs)]
        nested_cv.main()
        archive = nested_cv.EXPERIMENTS[a.experiment][2]
        new, pattern = ROOT / "regenerated" / archive.relative_to(ROOT), "*/oof_repeat*.csv"
    files, total, different = sorted(archive.glob(pattern)), 0, 0
    for f in files:
        x, y = pd.read_csv(f, dtype=str), pd.read_csv(new / f.relative_to(archive), dtype=str)
        total += len(x)
        different += len(x) if x.shape != y.shape else int((x != y).any(axis=1).sum())
    print(f"{a.experiment}: {len(files)} files, {total - different} of {total} predictions identical to the archive.")
    return 0 if files and not different else 1


if __name__ == "__main__":
    raise SystemExit(main())

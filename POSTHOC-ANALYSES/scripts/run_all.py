"""Runs every post hoc analysis, the independent check, and the comparison with the archived results.

    python scripts/run_all.py [--rq12 ../RQ1-RQ2] [--rq3 ../RQ3] [--original 27896433.zip]

Reads archived files only, needs no network and no API key, and writes into reproduced/.
"""
import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--rq12", default=ROOT.parent / "RQ1-RQ2", type=Path)
p.add_argument("--rq3", default=ROOT.parent / "RQ3", type=Path)
p.add_argument("--original", type=Path, help="replication package of Isik et al. (27896433.zip), only for historical_models_same_pairs.csv")
a = p.parse_args()
out = ROOT / "reproduced"
shutil.rmtree(out, ignore_errors=True)
env = os.environ | {"RQ12_PACKAGE": str(a.rq12.resolve()), "RQ3_PACKAGE": str(a.rq3.resolve()), "POSTHOC_OUT": str(out), "PYTHONDONTWRITEBYTECODE": "1"}
env.pop("ORIGINAL_ZIP", None)
if a.original:
    if not a.original.is_file():
        sys.exit(f"Not found: {a.original}")
    env["ORIGINAL_ZIP"] = str(a.original.resolve())


def run(script, *extra):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *extra], env=env, capture_output=True, text=True)
    print(f"{'ok    ' if r.returncode == 0 else 'FAILED'} {script}", flush=True)
    if r.returncode or script == "verify.py":
        print(r.stdout[-2000:] + r.stderr[-2000:])
    return r.returncode


with ThreadPoolExecutor(4) as pool:
    codes = list(pool.map(run, ["01_integrity.py", "02_alignment_decisions.py", "03_cost_and_latency.py", "04_prompt_effects.py",
                                "05_rq3_agreement.py", "06_robustness.py", "07_additional_analyses.py"]))
codes.append(run("08_figure.py"))
codes.append(run("verify.py", "--rq12", env["RQ12_PACKAGE"], "--rq3", env["RQ3_PACKAGE"]))

same, bad, skipped = 0, [], []
for f in sorted((ROOT / "results").glob("*.csv")):
    new = out / "results" / f.name
    if not new.exists() and f.name == "historical_models_same_pairs.csv" and not a.original:
        skipped.append(f.name)
    elif new.exists() and new.read_text(encoding="utf-8").splitlines() == f.read_text(encoding="utf-8").splitlines():
        same += 1
    else:
        bad.append(f.name)
print(f"{same} result files equal the archived ones, {len(bad)} differ{': ' + ', '.join(bad) if bad else ''}")
if skipped:
    print(f"Not reproduced without --original: {', '.join(skipped)}")
sys.exit(int(any(codes) or bool(bad)))

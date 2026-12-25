"""Runs the steps of one research question, compares the outputs and writes ``verification/report_<rq>.json``."""
from __future__ import annotations

import json
import platform
import sys
import time
import traceback
from importlib import import_module
from importlib.metadata import version

from src.common.compare import archive_checks
from src.common.offline import enforce_offline
from src.common.project import ROOT

PACKAGES = ["numpy", "scipy", "pandas", "scikit-learn", "matplotlib", "openpyxl"]
STEPS = {
    "rq1": ["src.rq1.validate_dataset", "src.rq1.leakage_scan", "src.rq1.analyze_baselines", "src.rq1.plot_baselines", "src.rq1.latex_table",
            "src.rq1.count_minority_predictions", "src.rq1.analyze_controls", "src.rq1.score_llm", "src.rq1.paper_outputs"],
    "rq2": ["src.rq2.evaluate", "src.rq2.usage", "src.rq2.label_changes"],
}


def finish(states: dict[str, bool]) -> int:
    """Print the overall result. Exit code: 0 if nothing failed, otherwise 1."""
    line = "=" * 60
    print(f"\n{line}\nRESULT")
    for k, ok in states.items():
        print(f"  {k:<18} {'reproduced, no failed check' if ok else 'FAILED'}")
    print(f"  Details of every check: verification/report_*.json\n{line}")
    return 0 if all(states.values()) else 1


def run(rq: str) -> bool:
    """True if no step and no comparison failed."""
    removed = enforce_offline()
    print(f"===== {rq.upper()} (offline: network blocked; removed variables: {', '.join(removed) or 'none'}) =====", flush=True)
    checks, clock = [], time.perf_counter()
    for step in STEPS[rq]:
        start = time.perf_counter()
        print(f"--- {step}", flush=True)
        try:
            import_module(step).main()
            checks.append({"check": f"step {step}", "status": "PASSED", "detail": f"{time.perf_counter() - start:.1f} s"})
        except Exception:
            traceback.print_exc()
            checks.append({"check": f"step {step}", "status": "FAILED", "detail": traceback.format_exc().splitlines()[-1]})
            break
    if all(c["status"] == "PASSED" for c in checks):
        checks += archive_checks(rq)
    count = {s: sum(c["status"] == s for c in checks) for s in ("PASSED", "FAILED")}
    report = {"research_question": rq, "summary": count, "python": platform.python_version(), "platform": platform.system(),
              "packages": {p: version(p) for p in PACKAGES}, "checks": checks}
    (ROOT / "verification" / f"report_{rq}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"\n{rq.upper()}: " + ", ".join(f"{v} {k.lower()}" for k, v in count.items()) + f" in {time.perf_counter() - clock:.0f} s. Details: verification/report_{rq}.json")
    for c in checks:
        if c["status"] != "PASSED":
            print(f"  {c['status']}: {c['check']}\n      {c['detail']}")
    sys.stdout.flush()
    return count["FAILED"] == 0

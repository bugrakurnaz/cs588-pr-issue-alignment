"""Assemble the runner of one model for an optional and PAID new run. This program itself sends nothing.

    python scripts/prepare_regeneration.py --provider claude --out ../claude-run
    python scripts/prepare_regeneration.py --provider gpt    --out ../gpt-run

Every file is compared with regeneration/<provider>/original_manifest.csv, the manifest of the package used on 23 December 2026.
Code, configurations, prompts and data are identical to it. Internal guides are left out, and one test that needs them.
Nothing is paid until you add your own API key and type an authorization with a spending limit in the new folder.
regeneration/README.md describes the steps, the costs and the limits.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {"configs/shared_protocol.json": "models/shared_protocol.json", "configs/rq2_analysis.json": "experiments/rq2_analysis.json",
           "configs/group_approval.json": "experiments/group_approval.json"}


ADAPTED = {"tests/test_pipeline.py"}  # without the test of an internal report template


def sorted_inputs() -> bytes:
    """The pairs in the order of the runs. The order of data/processed gives away the merge status, so the runs did not use it."""
    lines = [x for x in (ROOT / "data/processed/pairs_inputs.jsonl").read_text(encoding="utf-8").split("\n") if x]
    records = sorted((json.loads(x)["pr_number"], json.loads(x)["issue_number"], x) for x in lines)
    return "".join(x + "\n" for *_, x in records).encode("utf-8")


def assemble(provider: str, out: Path) -> int:
    """Write the folder and return the number of files that equal the original package."""
    source = ROOT / "regeneration"
    shutil.copytree(source / "shared", out)
    shutil.copytree(source / provider, out, dirs_exist_ok=True)
    (out / "prompts").mkdir()
    for f in (ROOT / "configs/prompts").glob("*.txt"):
        shutil.copyfile(f, out / "prompts" / f.name)
    for target, name in (CONFIGS | {"configs/provider.json": f"models/{provider}.json"}).items():
        shutil.copyfile(ROOT / "configs" / name, out / target)
    (out / "data" / "pairs_inputs.jsonl").write_bytes(sorted_inputs())
    with open(out / "original_manifest.csv", encoding="utf-8", newline="") as f:
        original = {r["path"]: r["sha256"] for r in csv.DictReader(f)}
    (out / "original_manifest.csv").unlink()
    files = {p.relative_to(out).as_posix(): p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()}
    actual = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    if wrong := [k for k, v in actual.items() if k not in ADAPTED and original.get(k) != v]:
        raise SystemExit(f"STOPPED: these files differ from the original package: {wrong}")
    # Everything that decides what is sent must be there. Only guides, templates and references may be absent.
    if absent := [k for k in original.keys() - actual.keys() if not k.endswith(".md") and not k.startswith("templates/")]:
        raise SystemExit(f"STOPPED: missing files: {sorted(absent)}")
    with open(out / "FILE_MANIFEST.csv", "w", encoding="utf-8", newline="") as f:  # the runner checks its files with it
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["path", "bytes", "sha256"])
        w.writerows([k, len(v), actual[k]] for k, v in files.items())
    (out / "launch.sh").chmod(0o755)
    return len(actual) - len(ADAPTED)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", choices=["claude", "gpt"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("STOPPED: the output folder exists already")
    if a.out.resolve().is_relative_to(ROOT):
        raise SystemExit("STOPPED: choose a folder outside this repository, because the labels are here and the run must not see them")
    n = assemble(a.provider, a.out)
    print(f"{n} files identical to the original package, {len(ADAPTED)} adapted test file: {a.out}")
    print("No request was sent. Read regeneration/README.md before you continue: a new run costs money.")


if __name__ == "__main__":
    sys.exit(main())

"""Combine the two members' archives. No language model is called and no ground truth is read.

Before the runs, compare the two registrations:
    python -m src.merge check --claude NIMA_RQ1_REGISTRATION.json --openai OMID_RQ1_REGISTRATION.json

After both archives are final:
    python -m src.merge merge --claude NIMA_RQ1_CLAUDE_PREDICTIONS.zip --claude-sha256 HASH \\
        --openai OMID_RQ1_GPT_PREDICTIONS.zip --openai-sha256 HASH --out MERGED_LLM_PREDICTIONS.zip

The merged archive holds both delivered archives byte for byte, one table with all 1,164 predictions, and a report.
"""
from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import pandas as pd

from src.common import CONDITIONS, N_PAIRS, Stop, load_manifest, now, sha256_bytes, write_json
from src.importer_check import RUN_KEYS, validate_delivery
from src.protocol import SHARED
from src.status import check_statuses

SLOTS = {"anthropic": "Nima", "openai": "Omid"}
ROOT_NAME = "MERGED_LLM_PREDICTIONS"
SAME = [*SHARED, "protocol_id", "run_id", "truncation_max_source_chars", "rq2_primary_test", "planned_requests"]


def check_registrations(regs: dict[str, dict]) -> list[dict]:
    """The six configurations, if both members froze the same protocol. Stops at any difference."""
    out = []
    for slot, member in SLOTS.items():
        r = regs[slot]
        if (r["provider"], r["member"]) != (slot, member):
            raise Stop(f"expected the {slot} registration of {member}, got {r['provider']} of {r['member']}")
        if [c["condition"] for c in r["configurations"]] != CONDITIONS or r["planned_requests"] != N_PAIRS * len(CONDITIONS):
            raise Stop(f"{member}: the registration must have the three prompt conditions and {N_PAIRS * len(CONDITIONS)} requests")
        if any(c["model_version"] != r["model"]["model_version"] or c["run_id"] != r["run_id"] for c in r["configurations"]):
            raise Stop(f"{member}: one model and one run id must be used for all three prompts")
        out += r["configurations"]
    a, b = regs["anthropic"], regs["openai"]
    different = [k for k in SAME if a[k] != b[k]]
    if a["model"]["max_output_tokens"] != b["model"]["max_output_tokens"]:
        different.append("max_output_tokens")
    if different:
        raise Stop(f"the two members did not freeze the same protocol. Different: {different}")
    if len({tuple(c[k] for k in RUN_KEYS) for c in out}) != 2 * len(CONDITIONS):
        raise Stop("the configurations are not distinct")
    return out


def read_checked_zip(data: bytes, registered: str, what: str) -> dict[str, bytes]:
    """Files by their path below the root folder, after checking the archive hash and SHA256SUMS."""
    if sha256_bytes(data) != registered.strip().lower():
        raise Stop(f"{what}: this is not the archive whose SHA-256 was registered")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        files = {n.split("/", 1)[1]: z.read(n) for n in z.namelist()}
    sums = dict(reversed(line.split("  ", 1)) for line in files.pop("SHA256SUMS").decode().splitlines())
    if sums != {n: sha256_bytes(d) for n, d in files.items()}:
        raise Stop(f"{what}: a file does not match SHA256SUMS")
    return files


def read_delivery(data: bytes, registered: str, slot: str) -> dict:
    """One member's archive: checked, parsed again from the raw responses, and complete."""
    what = f"archive of {SLOTS[slot]}"
    files = read_checked_zip(data, registered, what)
    lock, stage_a = json.loads(files["configs/protocol_lock.json"]), json.loads(files["logs/STAGE_A_LOCK.json"])
    registration = files[lock["registration_file"]]
    if stage_a["protocol_lock_sha256"] != sha256_bytes(files["configs/protocol_lock.json"]):
        raise Stop(f"{what}: the Stage A lock belongs to a different protocol")
    if stage_a["deliverables"] != {n.removeprefix("primary/"): sha256_bytes(d) for n, d in files.items() if n.startswith("primary/")}:
        raise Stop(f"{what}: the primary files differ from the Stage A lock")
    if lock["registration_sha256"] != sha256_bytes(registration):
        raise Stop(f"{what}: the registration differs from the frozen one")
    for name in ("shared_protocol", "group_approval", "rq2_analysis", "provider"):
        if lock["snapshot"][f"{name}_sha256"] != sha256_bytes(files[f"configs/{name}.json"]):
            raise Stop(f"{what}: configs/{name}.json differs from the frozen one")
    reg = json.loads(registration)
    runs, wanted = load_runs(files, "primary"), {tuple(c[k] for k in RUN_KEYS) for c in reg["configurations"]}
    if set(runs) != wanted:
        raise Stop(f"{what}: the runs are not the registered ones")
    canonical = sorted(m["pair_id"] for m in load_manifest())
    for key, df in runs.items():
        if sorted(df.pair_id) != canonical:
            raise Stop(f"{what}: {key[2]} does not have every canonical pair exactly once")
    return {"files": files, "lock": lock, "registration": reg, "registration_sha256": lock["registration_sha256"], "stage_a": stage_a, "runs": runs}


def load_runs(files: dict, stage: str) -> dict[tuple, pd.DataFrame]:
    """Every run of a stage, parsed again from the raw responses."""
    out = {}
    for name in sorted(files):
        if name.startswith(f"{stage}/predictions/"):
            jsonl = files[name.replace("/predictions/", "/responses/").removesuffix(".csv") + ".jsonl"]
            delivered = pd.read_csv(io.BytesIO(files[name]), dtype=str, keep_default_na=False)
            decisions = delivered.condition.iloc[0] == "decomposed"
            df, _ = validate_delivery(files[name], jsonl, require_decisions=decisions)
            check_statuses(delivered.to_dict("records"), [json.loads(x) for x in jsonl.decode("utf-8").split("\n") if x],
                           dict(zip(df.pair_id, df.outcome)), decisions, name)
            df["response_status"] = df.pair_id.map(delivered.set_index("pair_id").response_status)
            out[tuple(df[RUN_KEYS].iloc[0])] = df
    return out


def first_text_hashes(files: dict) -> dict[tuple, str]:
    """Hash of the first text sent for each (prompt, pair)."""
    out = {}
    for n, d in files.items():
        if n.startswith("primary/responses/"):
            for line in d.decode("utf-8").split("\n"):
                if line and (r := json.loads(line))["attempt"] == 1:
                    out[r["condition"], r["pair_id"]] = r["rendered_input_hash"]
    return out


def combine(archives: dict[str, bytes], hashes: dict[str, str], registered: dict[str, dict] | None = None) -> dict:
    """Check both archives against each other. ``registered``: the registrations received before the runs."""
    d = {slot: read_delivery(archives[slot], hashes[slot], slot) for slot in SLOTS}
    if registered is not None and any(d[s]["registration"] != registered[s] for s in SLOTS):
        raise Stop("a registration in the archives differs from the one received before the runs")
    configurations = check_registrations({s: d[s]["registration"] for s in SLOTS})
    a, b = (first_text_hashes(d[s]["files"]) for s in SLOTS)
    both = a.keys() & b.keys()
    if any(a[k] != b[k] for k in both):
        raise Stop("the two providers received different texts for the same pair and prompt")
    table = pd.concat([df for s in SLOTS for df in d[s]["runs"].values()], ignore_index=True)
    return {"deliveries": d, "configurations": configurations, "table": table, "identical_first_texts": len(both),
            "runs": {k: v for s in SLOTS for k, v in d[s]["runs"].items()}}


def merge(claude: Path, claude_sha: str, openai: Path, openai_sha: str, out: Path, registered: dict[str, dict] | None = None) -> dict:
    out = Path(out)
    if out.exists():
        raise Stop(f"{out.name} exists already and is not replaced")
    archives, hashes = {"anthropic": Path(claude).read_bytes(), "openai": Path(openai).read_bytes()}, {"anthropic": claude_sha, "openai": openai_sha}
    c = combine(archives, hashes, registered)
    names = {"anthropic": Path(claude).name, "openai": Path(openai).name}
    outcomes = {f"{k[1]} / {k[2]}": df.outcome.value_counts().to_dict() for k, df in c["runs"].items()}
    report = {"merged_utc": now(), "predictions": len(c["table"]), "configurations": c["configurations"], "outcomes": outcomes,
              "identical_first_texts_across_providers": c["identical_first_texts"], "registrations_compared_with_earlier_copies": registered is not None,
              "archives": {s: {"path": f"archives/{s}.zip", "delivered_as": names[s], "sha256": hashes[s].strip().lower(),
                               "locked_utc": c["deliveries"][s]["stage_a"]["locked_utc"]} for s in SLOTS},
              "shared": {k: c["deliveries"]["openai"]["registration"][k] for k in SAME},
              "note": "No language model was called and no ground truth was read."}
    files = {f"archives/{s}.zip": archives[s] for s in SLOTS}
    files["merged_predictions.csv"] = c["table"].to_csv(index=False, lineterminator="\n").encode("utf-8")
    files["llm_configurations.json"] = (json.dumps(c["configurations"], indent=2) + "\n").encode()
    files["merge_report.json"] = (json.dumps(report, indent=2) + "\n").encode()
    from src.export import _zip
    info = _zip(out, ROOT_NAME, files)
    return {**info, "predictions": report["predictions"], "outcomes": outcomes}


def read_merged(path: Path, registered: str) -> dict:
    files = read_checked_zip(Path(path).read_bytes(), registered, "merged archive")
    report = json.loads(files["merge_report.json"])
    out = combine({s: files[f"archives/{s}.zip"] for s in SLOTS}, {s: report["archives"][s]["sha256"] for s in SLOTS})
    return {**out, "report": report}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check")
    for n in ("--claude", "--openai"):
        p.add_argument(n, type=Path, required=True)
    p.add_argument("--out", type=Path, help="write the six configurations for the RQ1 registry")
    p = sub.add_parser("merge")
    for n in ("--claude", "--openai", "--out"):
        p.add_argument(n, type=Path, required=True)
    for n in ("--claude-sha256", "--openai-sha256"):
        p.add_argument(n, required=True)
    p.add_argument("--claude-registration", type=Path)
    p.add_argument("--openai-registration", type=Path)
    a = ap.parse_args()
    read = lambda path: json.loads(path.read_text(encoding="utf-8"))  # noqa: E731
    try:
        if a.cmd == "check":
            found = check_registrations({"anthropic": read(a.claude), "openai": read(a.openai)})
            if a.out:
                write_json(a.out, found)
            result = {"compatible": True, "configurations": found}
        else:
            if bool(a.claude_registration) != bool(a.openai_registration):
                raise Stop("give both earlier registrations or none")
            regs = {"anthropic": read(a.claude_registration), "openai": read(a.openai_registration)} if a.claude_registration else None
            result = merge(a.claude, a.claude_sha256, a.openai, a.openai_sha256, a.out, regs)
    except (Stop, ValueError, KeyError) as e:
        raise SystemExit(f"STOPPED: {type(e).__name__ + ' ' if isinstance(e, KeyError) else ''}{e}") from None
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

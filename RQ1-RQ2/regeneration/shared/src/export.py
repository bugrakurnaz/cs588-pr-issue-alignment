"""Build, check and lock the prediction files, and pack the deliverables. No ground truth is read here."""
from __future__ import annotations

import csv
import io
import json
import platform
import shutil
import statistics
import zipfile
from importlib import metadata
from pathlib import Path

from src import protocol
from src.common import PACKAGE, Run, Stop, Workspace, load_manifest, load_pairs, now, read_json, sha256_bytes, sha256_file, write_json, write_text
from src.importer_check import COLUMNS, validate_delivery
from src.metrics import ABSTAIN
from src.render import render, rendered_hash, template_hashes
from src.status import check_statuses, text_for_importer
from src.runner import DONE, Journal, ProcessLock, open_journals, status

EXTRA = ["response_status", "n_attempts", "retry_reason", "returned_model", "finish_reason", "cost_status", "failed_sends"]  # the RQ1 importer ignores these


def build(ws: Workspace, run: Run, journal: Journal, ids: list[str]) -> tuple[bytes, bytes]:
    """(predictions CSV, responses JSONL) of one run, from its journal."""
    c, pairs = ws.config(), load_pairs()
    source = {m["pair_id"]: m["source_input_hash"] for m in load_manifest()}
    failed: dict[str, int] = {}
    for line in journal.path.read_text(encoding="utf-8").split("\n") if journal.path.exists() else []:
        if line and (e := json.loads(line))["event"] == "send_failed":
            failed[e["pair_id"]] = failed.get(e["pair_id"], 0) + 1
    rows, records = [], []
    for pid in ids:
        state = journal.state(pid)
        outcome = state.status(c["retry"])
        if outcome not in DONE:
            raise Stop(f"{run.key}: {pid} is not finished ({outcome})")
        rec, budget = pairs[pid], c["truncation"]["max_source_chars"]
        row = {"pair_id": pid, "pr_number": rec["pr_number"], "issue_number": rec["issue_number"], **run.keys,
               "prompt_version": run.prompt_version, "prompt_sha256": template_hashes()[run.condition], "response_format": "json",
               "input_fields": ";".join(c["input_fields"]), "source_input_hash": source[pid], "failed_sends": failed.get(pid, 0)}
        if outcome == "not_sent":
            rows.append({**row, "truncation_status": "not_sent", "truncation_details": "the provider refused to process the request; see the log",
                         "response_status": "not_sent", "n_attempts": 0, "cost_status": "none"})
            continue
        attempts = [{**e} for e in state.replies]
        if outcome == "no_response":
            text, src = render(rec, run.condition, budget, retry=bool(attempts))
            n = len(attempts) + 1
            attempts.append({"response_id": f"{run.key}-{pid}-{n}", "attempt": n, "raw_response": None, "utc": _last_send(journal, pid),
                             "rendered_input_hash": rendered_hash(text), "rendered_chars": len(text), "truncation_status": src.status,
                             "truncation_details": src.details, "usage": {}, "cost_usd": None, "latency_s": None, "returned_model": None,
                             "finish_reason": "no_response", "refused": False, "complete": False, "response_status": "no_response",
                             "reject_reason": "", "provider_payload": None})
        for a in attempts:
            text, _ = render(rec, run.condition, budget, retry=a["attempt"] > 1)
            if rendered_hash(text) != a["rendered_input_hash"]:
                raise Stop(f"{run.key}: {pid}: the text sent cannot be reproduced; prompts or inputs changed")
            records.append({"response_id": a["response_id"], "pair_id": pid, **run.keys, "attempt": a["attempt"],
                            "raw_response": text_for_importer(a["raw_response"], a["refused"], a["complete"], a["finish_reason"]),
                            "provider_text": a["raw_response"], "response_status": a["response_status"], "complete": a["complete"],
                            "rendered_input": text, "rendered_input_hash": a["rendered_input_hash"], "utc": a["utc"],
                            "returned_model": a["returned_model"], "finish_reason": a["finish_reason"], "refused": a["refused"],
                            "reject_reason": a["reject_reason"], "latency_s": a["latency_s"], "usage": a["usage"], "cost_usd": a["cost_usd"],
                            "provider_payload": a["provider_payload"]})
        last = attempts[-1]
        # Totals over all attempts. If one part is unknown, the total is unknown and stays empty.
        total = lambda values: "" if any(v is None for v in values) else sum(values)  # noqa: E731
        cost = total([a["cost_usd"] for a in attempts])
        # A send that ended in a timeout or a lost connection may have been billed, and that cost is not known.
        unknown = cost == "" or failed.get(pid) or state.unknown_sends
        rows.append({**row, "access_date": last["utc"][:10], "rendered_input_hash": last["rendered_input_hash"], "rendered_chars": last["rendered_chars"],
                     "truncation_status": last["truncation_status"], "truncation_details": last["truncation_details"],
                     "raw_response_ref": last["response_id"], "latency_s": "" if last["latency_s"] is None else last["latency_s"],
                     "input_tokens": total([a["usage"].get("input_tokens") for a in attempts]),
                     "output_tokens": total([a["usage"].get("output_tokens") for a in attempts]),
                     "cost_usd": "" if cost == "" else f"{cost:.8f}", "cost_status": "unknown" if cost == "" else "partly_unknown" if unknown else "known",
                     "response_status": last["response_status"], "n_attempts": len(attempts), "retry_reason": attempts[0]["reject_reason"] if len(attempts) > 1 else "",
                     "returned_model": last["returned_model"] or "", "finish_reason": last["finish_reason"] or ""})
    jsonl = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode("utf-8")
    first, _ = validate_delivery(_csv(rows), jsonl, require_decisions=journal.require_decisions)
    check_statuses(rows, records, dict(zip(first.pair_id, first.outcome)), journal.require_decisions, run.key)
    for r, label in zip(rows, first.label):  # the label always comes from the RQ1 parser
        r["predicted_label"] = "" if r["truncation_status"] == "not_sent" else label
    return _csv(rows), jsonl


def _last_send(journal: Journal, pid: str) -> str:
    sent = ""
    for line in journal.path.read_text(encoding="utf-8").split("\n"):
        if line and (e := json.loads(line))["pair_id"] == pid and e["event"] == "send":
            sent = e["utc"]
    return sent


def _csv(rows: list[dict]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, [*COLUMNS, *EXTRA], restval="", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _quartiles(values: list[float]) -> dict:
    if not values:
        return {"n_recorded": 0, "median": None, "q1": None, "q3": None, "total": None}
    q = statistics.quantiles(values, n=4, method="inclusive") if len(values) > 1 else [values[0]] * 3
    return {"n_recorded": len(values), "median": q[1], "q1": q[0], "q3": q[2], "total": sum(values)}


def export_stage(ws: Workspace, stage: str) -> dict:
    """Write and validate the files of one stage. Refuses an unfinished run."""
    if not status(ws, stage)["complete"]:
        raise Stop(f"the {stage} stage is not finished; see: python -m src.runner status --stage {stage}")
    out = ws.deliverables / stage
    if out.exists():
        shutil.rmtree(out)
    pairs = load_pairs()
    ids = list(pairs) if stage == "primary" else protocol.repeatability_pairs(ws, pairs)
    report, costs = {}, []
    for run, j in open_journals(ws, stage).values():
        data, jsonl = build(ws, run, j, ids)
        df, checked = validate_delivery(data, jsonl, require_decisions=j.require_decisions)
        for folder, name, content in (("predictions", f"{run.key}.csv", data), ("responses", f"{run.key}.jsonl", jsonl)):
            (out / folder).mkdir(parents=True, exist_ok=True)
            (out / folder / name).write_bytes(content)
        report[run.key] = {**checked["runs"][0], "json_decisions_required": j.require_decisions}
        table = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
        for column in ("latency_s", "input_tokens", "output_tokens", "cost_usd"):
            costs.append({"run": run.key, "quantity": column, **_quartiles([float(r[column]) for r in table if r[column]]),
                          "n_unknown": sum(not r[column] for r in table)})
        if stage == "primary" and len(df) != len(pairs):
            raise Stop(f"{run.key}: {len(df)} rows instead of {len(pairs)}")
    write_json(out / "validation_report.json", {"validated_utc": now(), "runs": report})
    with open(out / "cost_and_latency.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, costs[0], lineterminator="\n")
        w.writeheader()
        w.writerows(costs)
    return report


def _hashes(folder: Path) -> dict[str, str]:
    return {p.relative_to(folder).as_posix(): sha256_file(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def lock_stage_a(ws: Workspace) -> dict:
    """End of Stage A. After this, the primary run can never be changed or continued."""
    lock = protocol.require_frozen(ws)
    if ws.stage_a_lock.exists():
        raise Stop("Stage A is already locked")
    with ProcessLock(ws):
        report = export_stage(ws, "primary")
        write_json(ws.stage_a_lock, {"locked_utc": now(), "protocol_frozen_utc": lock["frozen_utc"], "protocol_lock_sha256": sha256_file(ws.lock_file),
                                     "journals": {k: sha256_file(j.path) for k, (_, j) in open_journals(ws, "primary").items()},
                                     "deliverables": _hashes(ws.deliverables / "primary")})
    return {"locked": True, "outcomes": {k: r["outcomes"] for k, r in report.items()}}


def require_stage_a(ws: Workspace) -> dict:
    if not ws.stage_a_lock.exists():
        raise Stop("Stage A is not locked. Finish the primary run and use: python -m src.runner lock")
    lock = read_json(ws.stage_a_lock)
    if lock["deliverables"] != _hashes(ws.deliverables / "primary"):
        raise Stop("the locked prediction files changed")
    if lock["journals"] != {k: sha256_file(j.path) for k, (_, j) in open_journals(ws, "primary").items()}:
        raise Stop("the journals changed after the lock")
    return lock


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for name in ("anthropic", "openai", "pandas", "numpy"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def _zip(target: Path, root: str, files: dict[str, bytes]) -> dict:
    files["SHA256SUMS"] = "".join(f"{sha256_bytes(d)}  {n}\n" for n, d in sorted(files.items())).encode()
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for n in sorted(files):
            z.writestr(f"{root}/{n}", files[n])
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None or {n: z.read(f"{root}/{n}") for n in files} != files:
            raise Stop(f"{target.name}: the ZIP check failed")
    return {"file": str(target), "sha256": sha256_file(target), "files": len(files)}


def _tree(folder: Path, prefix: str) -> dict[str, bytes]:
    return {f"{prefix}/{p.relative_to(folder).as_posix()}": p.read_bytes() for p in sorted(folder.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts}


def _repeatability(ws: Workspace) -> str:
    """complete, incomplete or not started."""
    if not (ws.runs / "repeatability").exists():
        return "not started"
    return "complete" if status(ws, "repeatability")["complete"] else "incomplete"


def completeness(ws: Workspace) -> dict:
    """Counts for the completeness report. Every number is taken again from the locked files."""
    pairs, primary, runs = list(load_pairs()), ws.deliverables / "primary", {}
    report = read_json(primary / "validation_report.json")["runs"]
    for run, _ in open_journals(ws, "primary").values():
        with open(primary / "predictions" / f"{run.key}.csv", encoding="utf-8", newline="") as f:
            ids = [row["pair_id"] for row in csv.DictReader(f)]
        runs[run.key] = {"rows": len(ids), "distinct_pairs": len(set(ids)), "every_canonical_pair_once": sorted(ids) == sorted(pairs),
                         "retried_pairs": report[run.key]["retried_pairs"], "truncated_pairs": report[run.key]["truncated_pairs"],
                         "rendered_inputs_verified": report[run.key]["rendered_inputs_verified"], **report[run.key]["outcomes"]}
    planned = len(pairs) * len(runs)
    return {"planned_predictions": planned, "prediction_records": sum(r["rows"] for r in runs.values()),
            "with_usable_label": sum(r["answered"] for r in runs.values()),
            "complete": len(runs) == 3 and all(r["every_canonical_pair_once"] for r in runs.values()), "runs": runs,
            "note": "A record without a usable label is kept with its outcome. It counts as wrong in the evaluation."}


def summary_text(ws: Workspace, lock: dict, done: dict, repeat: str) -> str:
    """README.md of the archive. Facts only, taken from the files."""
    config, spent = ws.config(), status(ws)["usd_used_or_reserved"]
    m, outcomes = config["model"], ["answered", "abstained", "rejected", "no_response", "not_sent"]
    out = [f"# {m['delivery']}", "", f"Primary predictions of `{m['model_version']}`, run by {m['member']}, for RQ1 and RQ2.", "",
           f"Protocol frozen {lock['protocol_frozen_utc']}, Stage A locked {lock['locked_utc']}. No ground truth was used.", "",
           f"**{done['prediction_records']} of {done['planned_predictions']} planned records. Complete: {'yes' if done['complete'] else 'NO'}.**", "",
           "| Run | " + " | ".join(o.replace("_", " ") for o in outcomes) + " | Retried | Truncated |", "|---" * (len(outcomes) + 3) + "|"]
    out += [f"| {k} | " + " | ".join(str(r[o]) for o in outcomes) + f" | {r['retried_pairs']} | {r['truncated_pairs']} |" for k, r in done["runs"].items()]
    out += ["", f"Cost known or reserved for unknown requests: {spent:.2f} USD. Repeatability runs: **{repeat}**.", "", "## Use", "",
            "Omid imports this archive with `python -m src.evaluation.distributed intake` in the RQ1 repository. No file has to be renamed or edited.",
            "The single files also work with the RQ1 importer, with `D` as the extracted folder:", "", "```bash"]
    out += [f'python -m src.evaluation.llm_runs import "$D/primary/predictions/{r.key}.csv" "$D/primary/responses/{r.key}.jsonl"'
            + ("" if j.require_decisions else " --label-only-json") for r, j in open_journals(ws, "primary").values()]
    out += ["```", "", "## Settings", "",
            f"`{m['model_version']}`, answered as `{m['returned_model']}`, effort `{m['effort']}`, temperature `{m['temperature']}`, "
            f"at most {m['max_output_tokens']} output tokens, truncation `{config['truncation']['max_source_chars'] or 'none'}`.", "", "## Files", "",
            "| Path | Content |", "|---|---|",
            "| `primary/predictions/` | One CSV per prompt, 194 rows each |",
            "| `primary/responses/` | One JSONL per prompt, one line per attempt: raw response, exact text sent, provider response object |",
            "| `completeness_report.json`, `primary/validation_report.json` | Completeness and the checks of the RQ1 importer |",
            f"| `{m['registration']}` | The registration made before the runs |",
            "| `configs/`, `prompts/`, `manifests/`, `src/` | Frozen protocol, approval, settings, templates, input manifest, code |",
            "| `logs/` | Every request event, connectivity checks, dry run, Stage A lock |",
            "| `SHA256SUMS` | Checksum of every file |", "", "## Columns", "",
            "`latency_s` is the last attempt. Tokens and cost are totals over all attempts. An empty value means unknown. "
            f"The extra columns {', '.join(f'`{c}`' for c in EXTRA)} are ignored by the RQ1 importer.", ""]
    return "\n".join(out)


CONFIGS = ["shared_protocol.json", "group_approval.json", "provider.json", "rq2_analysis.json", "repeatability_approval.json", "protocol_lock.json",
           "authorizations.json"]


def package_predictions(ws: Workspace) -> dict:
    """The member's archive for RQ1 and RQ2, and a file with its SHA-256."""
    lock = require_stage_a(ws)
    protocol.require_frozen(ws)
    m, repeat = ws.config()["model"], _repeatability(ws)
    target = ws.deliverables / f"{m['delivery']}.zip"
    if target.exists():
        raise Stop(f"{target.name} exists already. Its hash may be registered, so it is not replaced.")
    if repeat == "complete":
        export_stage(ws, "repeatability")
    done = completeness(ws)
    if not done["complete"]:
        raise Stop("the prediction files are not complete")
    files = _tree(ws.deliverables / "primary", "primary")
    if repeat == "complete":
        files |= _tree(ws.deliverables / "repeatability", "repeatability")
    files |= {f"configs/{n}": (ws.configs / n).read_bytes() for n in CONFIGS}
    files[m["registration"]] = (ws.deliverables / m["registration"]).read_bytes()
    files["manifests/input_manifest.csv"] = (PACKAGE / "data" / "input_manifest.csv").read_bytes()
    files |= _tree(PACKAGE / "prompts", "prompts") | _tree(PACKAGE / "src", "src") | _tree(ws.runs, "logs")
    files["software_versions.json"] = _json({"platform": platform.platform(), **_versions()})
    files["completeness_report.json"] = _json(done)
    files["README.md"] = summary_text(ws, lock, done, repeat).encode("utf-8")
    info = _zip(target, m["delivery"], files)
    write_text(target.with_name(target.name + ".sha256"), f"{info['sha256']}  {target.name}\n")
    return {**info, "predictions": done["prediction_records"], "repeatability": repeat}


def _json(data) -> bytes:
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def package_rq2(ws: Workspace, evaluation: Path | None) -> dict:
    """RQ2_RESULTS.zip. Provisional without the Stage B tables. With them, every text in drafts/ must be finished."""
    require_stage_a(ws)
    protocol.require_frozen(ws)
    m = ws.config()["model"]
    mine = ws.deliverables / f"{m['delivery']}.zip"
    if not mine.exists():
        raise Stop("build the prediction archive first (export)")
    names = ["RQ2_SUMMARY.md", "METHODOLOGY.md", "RESULTS.md", "DISCUSSION.md", "THREATS_TO_VALIDITY.md"]
    absent = [n for n in names if not (ws.root / "drafts" / n).exists()]
    if absent:
        raise Stop(f"missing in drafts/: {absent}. Copy them from templates/rq2_drafts/ and fill them in.")
    files = {n if n == "RQ2_SUMMARY.md" else f"drafts/{n}": (ws.root / "drafts" / n).read_bytes() for n in names}
    if evaluation is not None:
        tables = read_stage_b(evaluation)
        manifest = json.loads(tables["evaluation_manifest.json"])
        if manifest["archives"].get(m["slot"], {}).get("sha256") != sha256_file(mine):
            raise Stop("the Stage B tables belong to a different prediction archive")
        unfinished = [n for n, d in files.items() if b"[[" in d]
        if unfinished:
            raise Stop(f"placeholders [[...]] are still open in {unfinished}")
        files |= {f"evaluation/{n}": d for n, d in tables.items()}
    else:
        files["PROVISIONAL.md"] = (b"# Provisional\n\nThe evaluation against the ground truth is pending. RQ2 is not answered yet, and this archive "
                                   b"contains no performance result.\n")
    files["predictions_reference.json"] = _json({"archive": mine.name, "sha256": sha256_file(mine), "files": _hashes(ws.deliverables / "primary")})
    files |= {f"primary/{n}": (ws.deliverables / "primary" / n).read_bytes() for n in ("cost_and_latency.csv", "validation_report.json")}
    files |= {f"configs/{n}": (ws.configs / n).read_bytes() for n in CONFIGS if n != "authorizations.json"}
    files |= _tree(PACKAGE / "prompts", "prompts") | _tree(PACKAGE / "src", "src")
    files["software_versions.json"] = _json({"platform": platform.platform(), **_versions()})
    return {**_zip(ws.deliverables / "RQ2_RESULTS.zip", "RQ2_RESULTS", files), "provisional": evaluation is None}


def read_stage_b(path: Path) -> dict[str, bytes]:
    """The Stage B tables from the ZIP or the extracted folder, checked against their manifest."""
    path = Path(path)
    if path.is_dir():
        files = {p.relative_to(path).as_posix(): p.read_bytes() for p in sorted(path.rglob("*")) if p.is_file()}
    else:
        with zipfile.ZipFile(path) as z:
            files = {n.split("/", 1)[1]: z.read(n) for n in z.namelist() if not n.endswith("/")}
    if "evaluation_manifest.json" not in files:
        raise Stop("evaluation_manifest.json is missing in the Stage B results")
    for n, d in json.loads(files["evaluation_manifest.json"])["outputs"].items():
        if sha256_bytes(files.get(n, b"")) != d:
            raise Stop(f"the Stage B file {n} is missing or changed")
    return files

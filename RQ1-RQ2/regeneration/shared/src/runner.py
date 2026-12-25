"""Command line for the experiments.  Run from the package folder:  ``python -m src.runner COMMAND``

``next`` does the next possible steps and says what a person has to do. The other commands are its single steps.

No API key and no cost:
  check                      files, hashes and open decisions
  preflight                  checklist: installation, key, model, limits, longest input, shortest possible time
  dry-run                    render all inputs, estimate tokens, cost and time
  freeze                     fix the protocol and write the registration (all decisions must be made)
  status                     progress, spending and blockers
  resolve                    record a person's decision about a pair that cannot be completed
  lock                       validate and lock the finished primary run (end of Stage A)
  export                     build the prediction archive in deliverables/
  package-rq2                (Nima) build deliverables/RQ2_RESULTS.zip

Needs the API key, sends no benchmark classification request:
  verify-model               does the key have access to exactly this model
  count-tokens               input tokens of all 582 texts and their format retries, counted by the provider

Paid. Needs an authorization that the member typed in a terminal:
  authorize                  (person only) allow paid calls up to a limit
  probe                      one tiny request without benchmark content
  run                        send the missing requests; safe to stop and start again

Every event is appended to ``runs/<stage>/<run>/journal.jsonl`` and flushed to disk before the next step, so a
finished answer is never requested again. The file is never rewritten.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

from src import protocol, tokens
from src.common import (PACKAGE, Run, Stop, Workspace, csv_text, load_env, load_pairs, now, read_json, runs_of, sha256_file, sha256_text,
                        write_json, write_text)
from src.providers import PROVIDERS, SendFailed
from src.render import render, rendered_hash
from src.status import USABLE, final_status

DONE = {"answered", "abstained", "refused", "rejected_twice", "no_response", "not_sent"}


@dataclass
class PairState:
    """What the journal says about one pair of one run."""
    replies: list = field(default_factory=list)       # response events, in order
    failed_sends: int = 0                             # counted failures since the last reply
    unknown_sends: int = 0                            # sent, but the process stopped before the result was written
    resolution: str | None = None
    open_send: bool = False
    reserved: float = 0.0                             # worst-case cost of the open send

    def status(self, limits: dict) -> str:
        if self.resolution in ("not_sent", "no_response"):
            return self.resolution
        if self.replies:
            last = self.replies[-1]["response_status"]
            if last in USABLE or last == "refused":
                return last
            if len(self.replies) > limits["format_retries"]:
                return "rejected_twice"
        if self.resolution == "request_rejected" or self.failed_sends + self.unknown_sends >= limits["failed_sends_per_attempt"]:
            return "needs_decision"
        return "retry_format" if self.replies else "pending"


class Journal:
    """Append-only event file of one run."""

    def __init__(self, folder: Path, require_decisions: bool):
        self.path, self.require_decisions = folder / "journal.jsonl", require_decisions
        self.pairs: dict[str, PairState] = {}
        self.spent, self.lock = 0.0, threading.Lock()
        if self.path.exists():
            data = self.path.read_bytes()
            if data and not data.endswith(b"\n"):  # the process died while writing the last line
                cut = data.rfind(b"\n") + 1
                with open(folder / "journal_fragments.txt", "ab") as f:
                    f.write(data[cut:] + b"\n")
                with open(self.path, "r+b") as f:
                    f.truncate(cut)
                data = data[:cut]
            for i, line in enumerate(data.decode("utf-8").split("\n"), start=1):
                if line:
                    try:
                        self._apply(json.loads(line))
                    except (ValueError, KeyError) as e:
                        raise Stop(f"{self.path}: line {i} is damaged ({e!r}). Keep the file and ask Omid and Nima.") from None

    def _apply(self, e: dict) -> None:
        s = self.pairs.setdefault(e["pair_id"], PairState())
        if e["event"] == "send":
            if s.open_send:
                s.unknown_sends += 1
            s.open_send = True
            s.reserved = e["reserved_usd"]
            self.spent += e["reserved_usd"]      # replaced by the real cost when the result is known
            return
        if e["event"] == "response":
            s.open_send = False
            if e["cost_usd"] is not None:
                self.spent += e["cost_usd"] - s.reserved
            s.replies.append(e)
            s.failed_sends = s.unknown_sends = 0
            if s.resolution == "request_rejected":
                s.resolution = None
        elif e["event"] == "send_failed":
            s.open_send = False
            if not e["may_be_billed"]:
                self.spent -= s.reserved
            if e["kind"] == "retryable":
                s.failed_sends += 1
            elif e["kind"] == "request_rejected":
                s.resolution = "request_rejected"
        elif e["event"] == "resolved":
            if e["decision"] == "send_again":
                s.failed_sends = s.unknown_sends = 0
                s.resolution, s.open_send = None, False
            else:
                s.resolution = e["decision"]
        else:
            raise ValueError(f"unknown event {e['event']}")

    def state(self, pair_id: str) -> PairState:
        return self.pairs.setdefault(pair_id, PairState())

    def close_interrupted(self) -> None:
        """Sends without a result at start-up. The answer, if any, is lost; the send counts as failed."""
        for s in self.pairs.values():
            if s.open_send:
                s.open_send, s.unknown_sends = False, s.unknown_sends + 1

    def write(self, event: dict) -> None:
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            self._apply(event)


def open_journals(ws: Workspace, stage: str) -> dict[str, tuple[Run, Journal]]:
    return {r.key: (r, Journal(ws.runs / stage / r.key, r.condition == "decomposed")) for r in runs_of(ws.config(), stage)}


class ProcessLock:
    """One runner per workspace, so that no request is sent twice."""

    def __init__(self, ws: Workspace):
        self.path = ws.runs / "runner.lock"

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise Stop(f"another runner is active, or one was killed: {self.path.read_text(encoding='utf-8')}. "
                       f"If no runner is active, delete {self.path} and start again.") from None
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"pid {os.getpid()} since {now()}")
        return self

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)


class Budget:
    """Known cost, plus an upper estimate for every request whose cost is not known. No request starts above the limit."""

    def __init__(self, limit: float, journals):
        self.limit, self.journals, self.lock = limit, journals, threading.Lock()

    def spent(self) -> float:
        return sum(j.spent for j in self.journals)

    def reserve(self, amount: float, record) -> None:
        with self.lock:
            if self.spent() + amount > self.limit:
                raise Stop(f"spending limit reached: {self.spent():.2f} USD used or reserved, the next request may cost up to "
                           f"{amount:.2f} USD, and the authorized local limit is {self.limit:.2f} USD. This is not a message from the provider. A new total can be authorized.")
            record()


def start_client(c: dict, providers=None):
    m = c["model"]
    try:
        return (providers or PROVIDERS)[m["provider"]](m, c["timeout_s"])
    except SendFailed as e:
        raise Stop(str(e)) from None
    except Exception as e:  # missing SDK
        raise Stop(f"the client cannot start ({type(e).__name__}: {e}). Install the packages in requirements.txt.") from None


def execute(ws: Workspace, stage: str, max_requests: int | None = None, workers: int = 4, providers=None, sleep=time.sleep) -> dict:
    """Send every missing request of a stage. ``providers`` is replaced in tests only."""
    c, limits = ws.config(), ws.config()["retry"]
    if not 1 <= workers <= 32:
        raise Stop("workers must be between 1 and 32")
    protocol.require_frozen(ws)
    if stage == "primary" and ws.stage_a_lock.exists():
        raise Stop("Stage A is locked. The primary run cannot be continued or repeated.")
    limit = protocol.authorization(ws, stage)["max_usd"]
    pairs = load_pairs()
    counts = tokens.require(ws, pairs)  # provider counts for exactly these texts, all within the limits
    ids = list(pairs) if stage == "primary" else protocol.repeatability_pairs(ws, pairs)
    if stage == "repeatability":
        fixed, digest = ws.runs / stage / "pair_list_sha256.json", sha256_text("\n".join(ids))
        if fixed.exists() and read_json(fixed)["sha256"] != digest:
            raise Stop("the repeatability pair list changed after the first run")

    with ProcessLock(ws):
        journals = open_journals(ws, stage)
        for _, j in journals.values():
            j.close_interrupted()
        if stage == "repeatability":
            write_json(fixed, {"sha256": digest, "pairs": len(ids)})
        # A fixed random order over all runs. Prompt conditions are mixed, so a change at the provider during
        # the run does not fall on one condition only.
        tasks = [(run, j, pid) for run, j in journals.values() for pid in ids]
        tasks.sort(key=lambda t: sha256_text(f"{c['run_order_seed']}|{t[0].run_id}|{t[2]}|{t[0].key}"))
        tasks = [t for t in tasks if t[1].state(t[2]).status(limits) in ("pending", "retry_format")]
        budget = Budget(limit, [j for _, j in journals.values()])
        adapter = start_client(c, providers)
        stop, blockers, counter, counter_lock = threading.Event(), [], [0], threading.Lock()

        def block(message: str) -> None:
            blockers.append(message)
            stop.set()

        def one(run: Run, j: Journal, pid: str) -> None:
            m, waits, rng = run.model, 0, random.Random(f"{run.key}{pid}")
            while not stop.is_set():
                state = j.state(pid)
                status = state.status(limits)
                if status not in ("pending", "retry_format"):
                    if status == "needs_decision":
                        block(f"{protocol.describe(run)}, {pid}: {limits['failed_sends_per_attempt']} failed sends. A person must decide (see `resolve`).")
                    return
                attempt = len(state.replies) + 1
                text, src = render(pairs[pid], run.condition, c["truncation"]["max_source_chars"], retry=attempt > 1)
                base = {"pair_id": pid, "attempt": attempt, "rendered_input_hash": rendered_hash(text), "rendered_chars": len(text)}
                counted = counts[base["rendered_input_hash"]]
                worst = protocol.reservation(m["price"], tokens.reserved_tokens(counted, c["token_budget"]), m["max_output_tokens"])
                with counter_lock:
                    if max_requests is not None and counter[0] >= max_requests:
                        stop.set()
                        return
                    counter[0] += 1
                try:
                    budget.reserve(worst, lambda: j.write({"event": "send", "utc": now(), **base, "counted_input_tokens": counted, "reserved_usd": worst}))
                except Stop as e:
                    return block(str(e))
                start, clock = now(), time.perf_counter()
                try:
                    r = adapter.send(text)
                except SendFailed as e:
                    timeout_like = e.kind == "retryable"  # the provider may have worked on it
                    j.write({"event": "send_failed", "utc": now(), **base, "kind": e.kind, "http_status": e.status, "message": str(e),
                             "seconds": round(time.perf_counter() - clock, 3), "may_be_billed": timeout_like})
                    if e.kind == "fatal":
                        return block(f"{m['model_version']}: {e}")
                    if e.kind == "request_rejected":
                        return block(f"{protocol.describe(run)}, {pid}: the provider rejected the request: {e}")
                    if e.retry_after is not None and e.retry_after > limits["longest_wait_s"]:
                        return block(f"{m['model_version']}: the provider asks to wait {e.retry_after:.0f} s. This may be a spending cap of the account: {e}")
                    if e.kind == "rate_limit":
                        waits += 1
                        if waits > limits["rate_limit_waits"]:
                            return block(f"{m['model_version']}: still rate limited after {waits - 1} waits")
                        pause = e.retry_after if e.retry_after is not None else min(300, 5 * 2 ** min(waits, 6))
                    else:
                        steps = limits["backoff_s"]
                        pause = e.retry_after if e.retry_after is not None else steps[min(state.failed_sends + state.unknown_sends, len(steps)) - 1]
                    sleep(pause * (1 + 0.2 * rng.random()))
                    continue
                seconds = round(time.perf_counter() - clock, 3)
                u = r.usage
                known = u.get("input_tokens") is not None and u.get("output_tokens") is not None
                cost = protocol.price_of(m["price"], u["input_tokens"], u["output_tokens"], u.get("cached_input_tokens") or 0,
                                         u.get("cache_write_tokens") or 0) if known else None
                final, reason = final_status(r.text, r.refused, r.complete, j.require_decisions)
                j.write({"event": "response", "utc": now(), "sent_utc": start, **base, "response_id": f"{run.key}-{pid}-{attempt}",
                         "truncation_status": src.status, "truncation_details": src.details, "raw_response": r.text,
                         "refused": r.refused, "complete": r.complete, "finish_reason": r.finish_reason, "returned_model": r.returned_model,
                         "latency_s": seconds, "usage": u, "cost_usd": None if cost is None else round(cost, 8),
                         "response_status": final, "reject_reason": reason, "provider_payload": r.payload})
                if r.returned_model != m["returned_model"]:
                    return block(f"{m['model_version']}: the API answered as {r.returned_model!r}, but {m['returned_model']!r} was frozen. "
                                 "The answer is stored. Omid and Nima must decide before the run continues.")

        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            queue, active, done = iter(tasks), set(), 0
            try:
                while True:
                    while len(active) < workers and not stop.is_set() and (t := next(queue, None)):
                        active.add(pool.submit(one, *t))
                    if not active:
                        break
                    finished, active = wait(active, return_when=FIRST_COMPLETED)
                    for f in finished:
                        f.result()
                        done += 1
                        if done % 10 == 0 or done == len(tasks):
                            print(f"{now()}  {done}/{len(tasks)} pairs in this session, {budget.spent():.2f} USD used or reserved, "
                                  f"{(took := time.perf_counter() - started) / 60:.1f} min, about {took / done * (len(tasks) - done) / 60:.0f} min left", flush=True)
            except BaseException:
                stop.set()  # finish the requests that are already sent, then leave
                raise
        write_json(ws.runs / stage / "last_session.json", {"ended_utc": now(), "requests": counter[0], "workers": workers, "blockers": blockers})
    if blockers:
        raise Stop("stopped; all finished work is saved.\n- " + "\n- ".join(dict.fromkeys(blockers)))
    return status(ws, stage)


def status(ws: Workspace, stage: str = "primary") -> dict:
    """Counts only. Predicted labels are not shown, so progress cannot influence the prompts."""
    limits, out, spent = ws.config()["retry"], {}, 0.0
    pairs = load_pairs()
    ids = list(pairs) if stage == "primary" else protocol.repeatability_pairs(ws, pairs)
    for run, j in open_journals(ws, stage).values():
        counts: dict[str, int] = {}
        for p in ids:
            s = j.state(p).status(limits)
            counts[s] = counts.get(s, 0) + 1
        spent += j.spent
        out[run.key] = {"finished": sum(n for s, n in counts.items() if s in DONE), "of": len(ids), **counts}
    done = all(v["finished"] == v["of"] for v in out.values())
    return {"stage": stage, "complete": done, "usd_used_or_reserved": round(spent, 4), "runs": out}


def resolve(ws: Workspace, stage: str, run_key: str, pair_id: str, decision: str, reason: str, decided_by: str) -> None:
    """Record a person's decision. It never sets a label."""
    if stage == "primary" and ws.stage_a_lock.exists():
        raise Stop("Stage A is locked")
    if not reason.strip() or not decided_by.strip():
        raise Stop("a reason and the name of the person are needed")
    journals = open_journals(ws, stage)
    if run_key not in journals:
        raise Stop(f"unknown run {run_key!r}; use one of {list(journals)}")
    j = journals[run_key][1]
    if pair_id not in load_pairs():
        raise Stop("unknown pair")
    s = j.state(pair_id)
    j.close_interrupted()
    if s.status(ws.config()["retry"]) != "needs_decision":
        raise Stop("this pair does not need a decision; a pair with an answer can never be changed")
    rejected = s.resolution == "request_rejected"
    if decision == "not_sent" and (not rejected or s.replies):
        raise Stop("not_sent is only for a request that the provider refused to process")
    if decision == "no_response" and rejected and not s.replies:
        raise Stop("the provider refused to process this request, so record it as not_sent")
    with ProcessLock(ws):
        j.write({"event": "resolved", "utc": now(), "pair_id": pair_id, "decision": decision, "reason": reason, "decided_by": decided_by})


def _need_model(ws: Workspace) -> dict:
    c = ws.config()
    missing = [k for k in ("model_version", "effort", "max_input_tokens", "context_window") if not c["model"][k]]
    if missing:
        raise Stop(f"the model of this package is not chosen yet: {missing} in configs/group_approval.json")
    wrong = [p for p in protocol.model_problems(ws) if "assigned" in p or "official" in p]
    if wrong:
        raise Stop("\n- ".join(wrong))
    return c


def verify_model(ws: Workspace, providers=None) -> dict:
    """Ask the models endpoint for exactly this id. No text is generated. Another model is never tried."""
    c = _need_model(ws)
    m, adapter = c["model"], start_client(c, providers)
    try:
        info, found = adapter.describe_model()
    except SendFailed as e:
        raise Stop(f"{m['model_version']} is not available to this account or key: {e}\nDo not switch to another model. "
                   "Omid and Nima must decide.") from None
    if found:
        raise Stop(f"{m['model_version']}: " + "; ".join(found) + ". Omid and Nima must decide.")
    out = {"utc": now(), "requested_model": m["model_version"], "api_answer": info}
    write_json(ws.runs / "connectivity" / "model_check.json", out)
    return {"available": m["model_version"], "limits_reported": {k: info.get(k) for k in ("max_input_tokens", "max_tokens") if info.get(k)}}


def count_tokens(ws: Workspace, providers=None, sleep=time.sleep) -> dict:
    """Input tokens of all 582 texts and their 582 format retries, from the provider's counting endpoint. No classification.
    Counts that are still valid are kept, so the command can be repeated after an interruption."""
    c = _need_model(ws)
    m, adapter, pairs = c["model"], start_client(c, providers), load_pairs()
    rows, counts = tokens.texts(ws, pairs), tokens.load(ws)
    todo = [r for r in rows if r["rendered_input_hash"] not in counts]

    def one(row: dict) -> tuple[str, int]:
        text = render(pairs[row["pair_id"]], row["condition"], c["truncation"]["max_source_chars"], retry=row["kind"] == "format_retry")[0]
        for pause in [*c["retry"]["backoff_s"], None]:
            try:
                return row["rendered_input_hash"], adapter.count_tokens(text)
            except SendFailed as e:
                if pause is None or e.kind not in ("retryable", "rate_limit"):
                    raise Stop(f"token counting failed for {row['pair_id']} ({row['condition']}): {e}") from None
                sleep(min(e.retry_after or pause, 300))

    with ThreadPoolExecutor(max_workers=4) as pool:
        try:
            for i in range(0, len(todo), 40):
                counts |= dict(pool.map(one, todo[i:i + 40]))
                print(f"{now()}  {min(i + 40, len(todo))}/{len(todo)} texts counted", flush=True)
        finally:
            tokens.save(ws, rows, counts)
    first, retry = ([counts[r["rendered_input_hash"]] for r in rows if r["kind"] == k] for k in tokens.KINDS)
    too_long = tokens.problems(ws, rows)
    return {"texts": len(rows), "counted_now": len(todo), "input_tokens_total": sum(first), "longest_input_tokens": max(first),
            "longest_format_retry_tokens": max(retry), "longest_fits": not too_long, **({"too_long": too_long} if too_long else {}),
            "next": "dry-run now uses these counts for its cost estimate"}


def probe(ws: Workspace, providers=None) -> dict:
    """One small paid request with the approved model and effort. It has no benchmark content."""
    limit = protocol.authorization(ws, "connectivity")["max_usd"]
    c = _need_model(ws)
    if c["model"]["price"]["input"] is None or c["model"]["price"]["output"] is None:
        raise Stop("enter the current price in configs/provider.json first")
    m = {**c["model"], "max_output_tokens": protocol.PROBE_MAX_OUTPUT}
    path = ws.runs / "connectivity" / "probe_log.json"
    log = read_json(path) if path.exists() else []
    worst = protocol.reservation(m["price"], 200, m["max_output_tokens"])
    if sum(e["usd_used_or_reserved"] for e in log) + worst > limit:
        raise Stop(f"the check may cost up to {worst:.2f} USD, which does not fit the authorized {limit:.2f} USD")
    adapter = start_client({**c, "model": m}, providers)
    entry = {"utc": now(), "settings": protocol.probe_settings(c), "text": protocol.PROBE_TEXT, "usd_used_or_reserved": worst}
    log.append(entry)
    write_json(path, log)
    clock = time.perf_counter()
    try:
        r = adapter.send(protocol.PROBE_TEXT)
    except SendFailed as e:
        entry["error"] = f"{e.kind}: {e}"
        raise Stop(f"the connectivity check failed: {e}") from None
    else:
        u = r.usage
        if u.get("input_tokens") is not None and u.get("output_tokens") is not None:
            entry["usd_used_or_reserved"] = protocol.price_of(m["price"], u["input_tokens"], u["output_tokens"])
        entry |= {"returned_model": r.returned_model, "finish_reason": r.finish_reason, "refused": r.refused, "raw_response": r.text, "usage": u,
                  "seconds": round(time.perf_counter() - clock, 3), "provider_payload": r.payload}
    finally:
        write_json(path, log)
    if m.get("returned_model") and r.returned_model != m["returned_model"]:
        raise Stop(f"the API answered as {r.returned_model!r}, not as {m['returned_model']!r}. Omid and Nima must decide.")
    return {k: v for k, v in entry.items() if k != "provider_payload"}


def next_steps(ws: Workspace, workers: int) -> dict:
    """The whole workflow. Does every step that is allowed now, then says what a person has to do. Repeat until it is finished."""
    from src import export
    member, runs = ws.provider()["member"], ws.runs / "connectivity"
    cmd = "python -m src.runner"

    def person(todo: str, *details) -> dict:
        return {"waiting_for": member, "to_do": todo, **({"details": list(details)} if details else {}), "then": f"{cmd} next"}

    load_pairs()
    if ws.stage_a_lock.exists():
        target = ws.deliverables / f"{ws.provider()['delivery']}.zip"
        if not target.exists() and (todo := repeat_step(ws, workers, person, cmd)):
            return todo
        info = {"file": str(target)} if target.exists() else export.package_predictions(ws)
        return {"stage_a": "finished", **info, "to_do": "send this archive and its .sha256 file to Omid" if member != "Omid" else "keep for the merge"}
    if not ws.lock_file.exists():
        report = protocol.dry_run(ws, workers)
        print(json.dumps({k: v for k, v in report.items() if k.startswith(("cost", "hours", "input_tokens", "requests"))}, indent=2), flush=True)
        c = ws.config()
        if waiting := protocol.approval_problems(ws):
            return person("confirm GROUP_APPROVAL_CHECKLIST.md. This is a review package. The experiment starts with the approved package, "
                          "which holds the dates on which Omid and Nima agreed.", *waiting)
        key = c["model"]["api_key_variable"]
        if not os.environ.get(key) and ws.root == PACKAGE:
            return person(f"copy .env.example to .env and enter {key}. A chat subscription is not API access.")
        if not (runs / "model_check.json").exists():
            verify_model(ws)
        if any("no token count" in p for p in tokens.problems(ws, tokens.texts(ws, load_pairs()))):
            count_tokens(ws)
            protocol.dry_run(ws, workers)
        left = protocol.problems(ws)
        if any("connectivity check" in p for p in left):
            try:
                protocol.authorization(ws, "connectivity")
            except Stop:
                return person(f"allow one tiny paid test in your own terminal: {cmd} authorize --stage connectivity --max-usd 1")
            if not any("connectivity check" not in p and "returned_model" not in p for p in model_open(left)):
                probe(ws)
                left = protocol.problems(ws)
        if left:
            return person("close the open items. The shared ones are closed by the group_approval.json that Omid sends.", *left)
        return {**protocol.freeze(ws), **person("send the registration to Omid" if member != "Omid" else "compare both registrations with src.merge"),
                "after_that": f"{cmd} authorize --stage primary --max-usd AMOUNT"}
    protocol.require_frozen(ws)
    s = status(ws)
    if not s["complete"]:
        try:
            protocol.authorization(ws, "primary")
        except Stop:
            return person(f"authorize the primary run in your own terminal: {cmd} authorize --stage primary --max-usd AMOUNT")
        execute(ws, "primary", workers=workers)
    export.lock_stage_a(ws)
    return next_steps(ws, workers)


def repeat_step(ws: Workspace, workers: int, person, cmd: str) -> dict | None:
    """The optional repeatability runs, after the lock and before the archive. Nothing happens if they are not approved."""
    if read_json(ws.configs / "repeatability_approval.json")["approved"] is not True or status(ws, "repeatability")["complete"]:
        return None
    try:
        protocol.authorization(ws, "repeatability")
    except Stop:
        return person(f"authorize the approved repeatability runs: {cmd} authorize --stage repeatability --max-usd AMOUNT")
    execute(ws, "repeatability", workers=workers)
    return None


def model_open(items: list[str]) -> list[str]:
    return [p for p in items if p.startswith("provider.json") or "assigned" in p]


def shown(text: str) -> str:
    """The launchers set RUNNER_COMMAND, so that the commands in messages can be copied as they are."""
    return text.replace("python -m src.runner", os.environ.get("RUNNER_COMMAND") or "python -m src.runner")


def changed_files() -> list[str]:
    """Delivered files that differ from FILE_MANIFEST.csv. The approval, price and pair-list files are meant to be edited."""
    path = PACKAGE / "FILE_MANIFEST.csv"
    if not path.exists():
        return ["FILE_MANIFEST.csv is missing"]
    editable = {f"configs/{n}.json" for n in ("group_approval", "provider", "repeatability_approval")}
    with open(path, encoding="utf-8", newline="") as f:
        return [r["path"] for r in csv.DictReader(f) if r["path"] not in editable
                and (not (PACKAGE / r["path"]).exists() or sha256_file(PACKAGE / r["path"]) != r["sha256"])]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "dry-run", "verify-model", "count-tokens", "probe", "freeze", "lock", "export"):
        sub.add_parser(name)
    sub.add_parser("package-rq2").add_argument("--evaluation", type=Path, help="the ZIP or folder with the Stage B tables from Omid")
    p = sub.add_parser("preflight")
    p.add_argument("--rpm", type=int, help="requests per minute of your account, from the provider's console")
    p.add_argument("--tpm", type=int, help="input tokens per minute of your account for this model, from the provider's console")
    p = sub.add_parser("status")
    p.add_argument("--stage", choices=["primary", "repeatability"], default="primary")
    p = sub.add_parser("authorize")
    p.add_argument("--stage", choices=protocol.STAGES, required=True)
    p.add_argument("--max-usd", type=float, required=True)
    p = sub.add_parser("next")
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("run")
    p.add_argument("--stage", choices=["primary", "repeatability"], default="primary")
    p.add_argument("--max-requests", type=int, help="stop after this many requests")
    p.add_argument("--workers", type=int, default=4, help="requests at the same time (1 to 32)")
    p = sub.add_parser("resolve")
    p.add_argument("--stage", choices=["primary", "repeatability"], default="primary")
    p.add_argument("--run", required=True)
    p.add_argument("--pair", required=True)
    p.add_argument("--decision", choices=["send_again", "no_response", "not_sent"], required=True)
    p.add_argument("--reason", required=True)
    p.add_argument("--decided-by", required=True)
    a, ws = ap.parse_args(argv), Workspace(PACKAGE)
    load_env()
    from src import export
    simple = {"dry-run": protocol.dry_run, "verify-model": verify_model, "count-tokens": count_tokens, "probe": probe, "freeze": protocol.freeze,
              "lock": export.lock_stage_a, "export": export.package_predictions}
    try:
        if a.cmd == "check":
            load_pairs()
            out = {"inputs": "194 pairs, all hashes correct", "frozen": ws.lock_file.exists(), "changed_package_files": changed_files()}
            if ws.lock_file.exists():
                protocol.require_frozen(ws)
            else:
                out["open_items"] = protocol.problems(ws)
        elif a.cmd == "preflight":
            from src import preflight
            out = preflight.check(ws, a.rpm, a.tpm)
        elif a.cmd == "status":
            out = status(ws, a.stage)
        elif a.cmd == "authorize":
            out = protocol.authorize(ws, a.stage, a.max_usd)
        elif a.cmd == "next":
            out = next_steps(ws, a.workers)
        elif a.cmd == "run":
            out = execute(ws, a.stage, a.max_requests, a.workers)
        elif a.cmd == "resolve":
            resolve(ws, a.stage, a.run, a.pair, a.decision, a.reason, a.decided_by)
            out = {"recorded": a.pair}
        elif a.cmd == "package-rq2":
            out = export.package_rq2(ws, a.evaluation)
        else:
            out = simple[a.cmd](ws)
    except Stop as e:
        raise SystemExit(shown(f"STOPPED: {e}")) from None
    print(shown(json.dumps(out, indent=2, ensure_ascii=False)))


if __name__ == "__main__":
    main()

"""Flex Processing for the OpenAI run.  ``python -m src.flex COMMAND``, the same commands as ``src.runner``, plus ``cost``.

The files that both members froze stay byte-identical to the ones in Nima's package. This module is not one of them. It starts the
same runner and replaces only what Flex needs:

  FlexProvider       the same request with service_tier "flex", and the OpenAI errors sorted for Flex and for a prepaid account
  execute            the same loop, plus: check of the returned tier, its price, no charge for a request without capacity,
                     and a request that does not fit the budget waits for running requests before the run stops
  probe              also checks the returned tier
  count_tokens       counts one text first, because OpenAI does not say whether counting is free
  approval_problems  also asks for the agreement to the amendment and for an unchanged copy of this file

Prompts, inputs, model, effort, output limit, order, format retries, status rules, journal and export are the shared ones.
"""
from __future__ import annotations

import json
import random
import re
import socket
import sys
import threading
import time
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import date
from pathlib import Path

from src import protocol, runner, tokens
from src.common import CONDITIONS, PACKAGE, Run, Stop, Workspace, load_pairs, now, read_json, sha256_file, sha256_text, write_json
from src.providers import OpenAIProvider, Reply, SendFailed
from src.render import render, rendered_hash
from src.status import final_status

TIER = "flex"
NO_CAPACITY = "flex_unavailable"
# HTTP 429 that waiting cannot solve: the credit or a limit of the account is used up.
ACCOUNT = {"insufficient_quota", "credit_balance_exhausted", "organization_spend_limit_exceeded", "project_spend_limit_exceeded",
           "api_key_spend_limit_exceeded", "organization_usage_limit_exceeded"}
KEY = re.compile(r"sk-[\w\-*.]{3,}")
SAMPLE_CHARS = 80_000  # size of the one text that is counted first
_shared = {n: getattr(m, n) for m, n in ((protocol, "approval_problems"), (protocol, "problems"), (runner, "probe"), (runner, "count_tokens"))}


# ---------- the request ----------

def _keepalive() -> list[tuple]:
    """A Flex answer can take minutes in which nothing is sent. Keep-alive packets stop routers from dropping the connection."""
    out = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    for name, value in (("TCP_KEEPIDLE", 60), ("TCP_KEEPINTVL", 60), ("TCP_KEEPCNT", 5)):
        if hasattr(socket, name):
            out.append((socket.IPPROTO_TCP, getattr(socket, name), value))
    return out


def _number(headers, name: str) -> float | None:
    try:
        value = float(headers.get(name))
    except (TypeError, ValueError):
        return None
    return value if 0 <= value < float("inf") else None


def refine(failed: SendFailed, original: BaseException | None) -> SendFailed:
    """The failure sorted for Flex, without any part of an API key. ``no_capacity`` and ``billed`` are added for the journal."""
    headers = getattr(getattr(original, "response", None), "headers", {}) or {}
    body = getattr(original, "body", None)
    body = body if isinstance(body, dict) else {}
    body = body["error"] if isinstance(body.get("error"), dict) else body
    names = {str(x) for x in (getattr(original, "code", None), getattr(original, "type", None), body.get("code"), body.get("type")) if x}
    kind, after, message = failed.kind, failed.retry_after, KEY.sub("[key]", str(failed))
    ms = _number(headers, "retry-after-ms")
    after = ms / 1000 if ms is not None else after
    if failed.status == 429 and names & ACCOUNT:
        kind = "fatal"
        message = "the credit or a spending limit of the OpenAI account is used up. Check Billing and Limits on platform.openai.com. " + message
    elif failed.status == 400 and body.get("param") == "service_tier":
        kind, message = "fatal", "OpenAI does not accept Flex Processing for this request. Nothing is sent at the Standard price. " + message
    elif kind in ("rate_limit", "retryable") and str(headers.get("x-should-retry", "")).lower() == "false":
        kind, message = "fatal", "OpenAI says that this request should not be repeated now. " + message
    out = SendFailed(kind, message, failed.status, after)
    out.no_capacity = NO_CAPACITY in names
    # Not charged: a refused request (HTTP 4xx) and a request that never reached OpenAI. After a timeout, a lost connection or a
    # server error that is not known, so the reservation stays.
    never_sent = type(getattr(original, "__cause__", None)).__name__ in ("ConnectError", "ConnectTimeout", "PoolTimeout")
    refused = failed.status is not None and 400 <= failed.status < 500 and failed.status != 408
    out.billed = failed.kind != "fatal" and not never_sent and not refused or (failed.status or 0) >= 500
    return out


class FlexProvider(OpenAIProvider):
    """The shared adapter. Only the service tier of the request is another one."""

    def __init__(self, model: dict, timeout_s: float):
        super().__init__(model, timeout_s)
        if not urllib.request.getproxies():
            import httpx2
            self.client = self.client.with_options(http_client=self.sdk.DefaultHttpxClient(
                timeout=timeout_s, transport=httpx2.HTTPTransport(socket_options=_keepalive())))
        create = self.client.responses.create
        self.client.responses.create = lambda **request: create(**{**request, "service_tier": TIER})

    def _call(self, method, *args):
        try:
            return method(*args)
        except SendFailed as e:
            raise refine(e, e.__context__) from None

    def send(self, text: str) -> Reply:
        return self._call(super().send, text)

    def count_tokens(self, text: str) -> int:
        return self._call(super().count_tokens, text)

    def describe_model(self):
        return self._call(super().describe_model)


# ---------- agreement, code and tier ----------

def _is_date(value) -> bool:
    try:
        return date.fromisoformat(value) is not None
    except (TypeError, ValueError):
        return False


def execution_problems(ws: Workspace) -> list[str]:
    x = ws.provider().get("execution") or {}
    out = []
    if x.get("service_tier") != TIER:
        out.append("provider.json: execution.service_tier must be flex")
    if x.get("code_sha256") != sha256_file(Path(__file__)):
        out.append("src/flex.py is not the version named in provider.json. Restore both from the original ZIP.")
    open_ = [n for n in ("Omid", "Nima") if not _is_date((x.get("agreed") or {}).get(n))]
    if open_:
        out.append(f"PROTOCOL_EXECUTION_AMENDMENT.md: the date of agreement is missing for {' and '.join(open_)}")
    return out


def approval_problems(ws: Workspace) -> list[str]:
    return _shared["approval_problems"](ws) + execution_problems(ws)


def tier_of(payload) -> str | None:
    return (payload or {}).get("service_tier")


def problems(ws: Workspace, rows=None) -> list[str]:
    out, path = _shared["problems"](ws, rows), ws.runs / "connectivity" / "probe_log.json"
    if not any(tier_of(e.get("provider_payload")) == TIER for e in (read_json(path) if path.exists() else [])):
        out.append("no successful connectivity check with service tier flex (run: python -m src.runner probe)")
    return out


def cost_of(model: dict, usage: dict, tier: str | None) -> float | None:
    """Dollars at the price of the tier that really answered. None if tokens or tier are not known: then the reservation stays."""
    factor = model["execution"]["price_factor_by_returned_tier"].get(tier)
    if factor is None or usage.get("input_tokens") is None or usage.get("output_tokens") is None:
        return None
    return factor * protocol.price_of(model["price"], usage["input_tokens"], usage["output_tokens"], usage.get("cached_input_tokens") or 0,
                                      usage.get("cache_write_tokens") or 0)


def wrong_tier(tier: str | None) -> str:
    return (f"OpenAI answered with service tier {tier!r} instead of 'flex', so another price applies. The answer is stored. No further request is sent. "
            "Look at the usage page. To go on, authorize the stage again in your own terminal.")


# ---------- free or tiny checks ----------

def probe(ws: Workspace, providers=None) -> dict:
    out = _shared["probe"](ws, providers)
    path = ws.runs / "connectivity" / "probe_log.json"
    log = read_json(path)
    tier = tier_of(log[-1].get("provider_payload"))
    if tier != TIER:
        cost = cost_of(ws.config()["model"], log[-1].get("usage") or {}, tier)
        if cost is not None:
            log[-1]["usd_used_or_reserved"] = cost
            write_json(path, log)
        raise Stop(wrong_tier(tier))
    return {**out, "service_tier": tier}


def _marker(ws: Workspace) -> Path:
    return ws.runs / "connectivity" / "counting_is_free.json"


def count_tokens(ws: Workspace, providers=None, sleep=time.sleep) -> dict:
    """OpenAI does not say whether counting is free. So one text is counted first, and a person looks at the usage page."""
    if _marker(ws).exists():
        return _shared["count_tokens"](ws, providers, sleep)
    c, pairs = runner._need_model(ws), load_pairs()
    rows, counts = tokens.texts(ws, pairs), tokens.load(ws)
    one = min(rows, key=lambda r: abs(r["rendered_chars"] - SAMPLE_CHARS))
    if one["rendered_input_hash"] not in counts:
        text = render(pairs[one["pair_id"]], one["condition"], c["truncation"]["max_source_chars"], retry=one["kind"] == "format_retry")[0]
        try:
            counts[one["rendered_input_hash"]] = runner.start_client(c, providers).count_tokens(text)
        except SendFailed as e:
            raise Stop(f"token counting failed: {e}") from None
        tokens.save(ws, rows, counts)
    n = counts[one["rendered_input_hash"]]
    raise Stop(f"one text was counted ({n} tokens). OpenAI does not say whether counting is free. Wait a few minutes and look at "
               f"https://platform.openai.com/settings/organization/usage. If counting were billed as input, about {n * 2 / 1e6:.2f} USD would appear. "
               "If there is no charge, count the other texts with: python -m src.runner count-tokens --confirmed-free\n"
               "If there is a charge, stop and do not count the rest.")


# ---------- the run ----------

class FlexBudget(runner.Budget):
    """The shared limit. A request that does not fit waits until running requests have replaced their reservations by real costs."""

    def __init__(self, limit: float, journals):
        super().__init__(limit, journals)
        self.changed, self.running = threading.Condition(), 0

    def reserve_or_wait(self, amount: float, record, stop: threading.Event) -> bool:
        with self.changed:
            while self.running and not stop.is_set() and self.spent() + amount > self.limit:
                self.changed.wait(1)
            if stop.is_set():
                return False
            self.reserve(amount, record)
            self.running += 1
            return True

    def finished(self) -> None:
        with self.changed:
            self.running -= 1
            self.changed.notify_all()


def execute(ws: Workspace, stage: str, max_requests: int | None = None, workers: int = 4, providers=None, sleep=None) -> dict:
    """Send every missing request of a stage with Flex. ``providers`` and ``sleep`` are replaced in tests only."""
    c, limits = ws.config(), ws.config()["retry"]
    if not 1 <= workers <= 32:
        raise Stop("workers must be between 1 and 32")
    protocol.require_frozen(ws)
    if found := execution_problems(ws):
        raise Stop("no request was sent.\n- " + "\n- ".join(found))
    if stage == "primary" and ws.stage_a_lock.exists():
        raise Stop("Stage A is locked. The primary run cannot be continued or repeated.")
    authorized = protocol.authorization(ws, stage)
    pairs = load_pairs()
    counts = tokens.require(ws, pairs)
    ids = list(pairs) if stage == "primary" else protocol.repeatability_pairs(ws, pairs)
    if stage == "repeatability":
        fixed, digest = ws.runs / stage / "pair_list_sha256.json", sha256_text("\n".join(ids))
        if fixed.exists() and read_json(fixed)["sha256"] != digest:
            raise Stop("the repeatability pair list changed after the first run")

    with runner.ProcessLock(ws):
        journals = runner.open_journals(ws, stage)
        for _, j in journals.values():
            j.close_interrupted()
        other = [r for _, j in journals.values() for s in j.pairs.values() for r in s.replies if r.get("service_tier") != TIER]
        if any(r["utc"] > authorized["authorized_utc"] for r in other):
            raise Stop(wrong_tier(other[-1].get("service_tier")))
        if stage == "repeatability":
            write_json(fixed, {"sha256": digest, "pairs": len(ids)})
        tasks = [(run, j, pid) for run, j in journals.values() for pid in ids]  # the order of the shared runner
        tasks.sort(key=lambda t: sha256_text(f"{c['run_order_seed']}|{t[0].run_id}|{t[2]}|{t[0].key}"))
        tasks = [t for t in tasks if t[1].state(t[2]).status(limits) in ("pending", "retry_format")]
        budget = FlexBudget(authorized["max_usd"], [j for _, j in journals.values()])
        adapter = runner.start_client(c, providers)
        stop, blockers, counter, guard = threading.Event(), [], [0], threading.Lock()
        pause_for = sleep or stop.wait  # a stop ends every pause at once

        def block(message: str) -> None:
            blockers.append(message)
            stop.set()

        def one(run: Run, j: runner.Journal, pid: str) -> None:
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
                with guard:
                    if max_requests is not None and counter[0] >= max_requests:
                        stop.set()
                        return
                    counter[0] += 1
                sent = {"event": "send", **base, "counted_input_tokens": counted, "requested_service_tier": TIER, "reserved_usd": worst}
                try:
                    if not budget.reserve_or_wait(worst, lambda: j.write({**sent, "utc": now()}), stop):
                        with guard:
                            counter[0] -= 1
                        return
                except Stop as e:
                    return block(str(e))
                start, clock = now(), time.perf_counter()
                try:
                    try:
                        r = adapter.send(text)
                    except SendFailed as e:
                        failure = e
                        j.write({"event": "send_failed", "utc": now(), **base, "kind": e.kind, "http_status": e.status, "message": str(e),
                                 "no_flex_capacity": getattr(e, "no_capacity", False), "seconds": round(time.perf_counter() - clock, 3),
                                 "may_be_billed": getattr(e, "billed", e.kind == "retryable")})
                    else:
                        failure, tier = None, tier_of(r.payload)
                        cost = cost_of(m, r.usage, tier)
                        final, reason = final_status(r.text, r.refused, r.complete, j.require_decisions)
                        j.write({"event": "response", "utc": now(), "sent_utc": start, **base, "response_id": f"{run.key}-{pid}-{attempt}",
                                 "truncation_status": src.status, "truncation_details": src.details, "raw_response": r.text,
                                 "refused": r.refused, "complete": r.complete, "finish_reason": r.finish_reason, "returned_model": r.returned_model,
                                 "latency_s": round(time.perf_counter() - clock, 3), "usage": r.usage, "cost_usd": None if cost is None else round(cost, 8),
                                 "service_tier": tier, "response_status": final, "reject_reason": reason, "provider_payload": r.payload})
                finally:
                    budget.finished()
                if failure is None:
                    if r.returned_model != m["returned_model"]:
                        return block(f"{m['model_version']}: the API answered as {r.returned_model!r}, but {m['returned_model']!r} was frozen. "
                                     "The answer is stored. Omid and Nima must decide before the run continues.")
                    if tier != TIER:
                        return block(wrong_tier(tier))
                    continue
                if failure.kind == "fatal":
                    return block(f"{m['model_version']}: {failure}")
                if failure.kind == "request_rejected":
                    return block(f"{protocol.describe(run)}, {pid}: the provider rejected the request: {failure}")
                if failure.retry_after is not None and failure.retry_after > limits["longest_wait_s"]:
                    return block(f"{m['model_version']}: the provider asks to wait {failure.retry_after:.0f} s: {failure}")
                if failure.kind == "rate_limit":
                    waits += 1
                    with guard:  # it was not processed, so it does not use up --max-requests
                        counter[0] -= 1
                    if waits > limits["rate_limit_waits"]:
                        why = "Flex has no free capacity" if getattr(failure, "no_capacity", False) else "the account is still rate limited"
                        return block(f"{why} after {waits - 1} waits. These attempts are not charged. Start again later. The Standard price is never used instead.")
                    pause = failure.retry_after if failure.retry_after is not None else min(300, 5 * 2 ** min(waits, 6))
                else:
                    steps, done = limits["backoff_s"], j.state(pid)
                    pause = failure.retry_after if failure.retry_after is not None else steps[min(done.failed_sends + done.unknown_sends, len(steps)) - 1]
                pause_for(pause * (1 + 0.2 * rng.random()))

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
                            print(f"{now()}  {done}/{len(tasks)} pairs in this session, {budget.spent():.2f} of {budget.limit:.2f} USD used or reserved, "
                                  f"{(took := time.perf_counter() - started) / 60:.1f} min, about {took / done * (len(tasks) - done) / 60:.0f} min left", flush=True)
            except BaseException:
                stop.set()  # finish the requests that are already sent, then leave
                raise
        write_json(ws.runs / stage / "last_session.json", {"ended_utc": now(), "requests": counter[0], "workers": workers, "service_tier": TIER, "blockers": blockers})
    if blockers:
        raise Stop("stopped; all finished work is saved.\n- " + "\n- ".join(dict.fromkeys(blockers)))
    return {**runner.status(ws, stage), "cost": cost_report(ws, stage)}


# ---------- cost so far ----------

def cost_report(ws: Workspace, stage: str = "primary") -> dict:
    """Real tokens and dollars so far, and a projection for the rest. No label is shown."""
    c, pairs = ws.config(), load_pairs()
    price, counts = c["model"]["price"], tokens.load(ws)
    path = ws.configs / "authorizations.json"
    limit = ((read_json(path) if path.exists() else {}).get(stage) or {}).get("max_usd")
    ids = list(pairs) if stage == "primary" else protocol.repeatability_pairs(ws, pairs)
    known, used, tiers, output, open_texts, no_capacity = 0.0, 0.0, {}, {k: [] for k in CONDITIONS}, [], 0
    for run, j in runner.open_journals(ws, stage).values():
        used += j.spent
        if j.path.exists():
            no_capacity += j.path.read_text(encoding="utf-8").count('"no_flex_capacity": true')
        for pid in ids:
            state = j.state(pid)
            for r in state.replies:
                known += r["cost_usd"] or 0
                tiers[str(r.get("service_tier"))] = tiers.get(str(r.get("service_tier")), 0) + 1
                if r["usage"].get("output_tokens") is not None:
                    output[run.condition].append(r["usage"]["output_tokens"])
            if state.status(c["retry"]) not in runner.DONE:
                open_texts.append((run.condition, rendered_hash(render(pairs[pid], run.condition, c["truncation"]["max_source_chars"], retry=bool(state.replies))[0])))
    every = [n for v in output.values() for n in v]
    out = {"authorized_usd": limit, "known_cost_usd": round(known, 4), "reserved_for_requests_with_unknown_cost_usd": round(max(0.0, used - known), 4),
           "answers_by_service_tier": tiers, "sends_without_flex_capacity": no_capacity, "open_predictions": len(open_texts),
           "mean_output_tokens_per_answer": round(sum(every) / len(every)) if every else None}
    if every and open_texts and all(h in counts for _, h in open_texts):
        mean = {k: sum(v) / len(v) if len(v) >= 5 else sum(every) / len(every) for k, v in output.items()}
        rest = sum(protocol.price_of(price, counts[h], mean[k]) for k, h in open_texts)
        out |= {"projected_cost_of_the_rest_usd": round(rest, 2), "projected_total_usd": round(used + rest, 2),
                "projection_fits_the_authorized_amount": None if limit is None else used + rest <= limit,
                "note": f"The projection uses the mean length of {len(every)} answers. It is uncertain while there are few answers and does not include retries."}
    return out


# ---------- command line ----------

def install() -> None:
    """Put the Flex versions into the shared runner. Only this process is affected."""
    runner.PROVIDERS = {"openai": FlexProvider}
    runner.execute, runner.probe, runner.count_tokens = execute, probe, count_tokens
    protocol.approval_problems, protocol.problems = approval_problems, problems


def main(argv=None) -> None:
    argv, ws = list(sys.argv[1:] if argv is None else argv), Workspace(PACKAGE)
    install()
    try:
        if argv[:1] in (["cost"], ["status"]):
            stage = "repeatability" if "repeatability" in argv else "primary"
            out = cost_report(ws, stage)
            print(json.dumps(out if argv[0] == "cost" else {**runner.status(ws, stage), "cost": out}, indent=2))
            return
        if argv == ["count-tokens", "--confirmed-free"]:
            write_json(_marker(ws), {"utc": now(), "statement": "a person looked at the usage page and found no charge for counting"})
            argv = ["count-tokens"]
    except Stop as e:
        raise SystemExit(runner.shown(f"STOPPED: {e}")) from None
    runner.main(argv)


if __name__ == "__main__":
    main()

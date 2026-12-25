"""Flex Processing with synthetic models and a local fake server. OpenAI is never contacted."""
from __future__ import annotations

import json
import socket
import threading
import time

import pytest

from src import export, flex, protocol, runner, tokens
from src.common import PACKAGE, Stop, Workspace, load_pairs, now, read_json, sha256_file, write_json
from src.merge import check_registrations
from src.providers import SendFailed
from src.runner import open_journals
from tests.synthetic import Model, authorize, checked, workspace
from tests.test_providers import MODEL, openai_body, server  # noqa: F401

PRICE = read_json(PACKAGE / "configs" / "provider.json")["price"]
LABEL = [{"type": "output_text", "text": '{"label": "Exact"}', "annotations": []}]


SHARED_EXECUTE = runner.execute  # before the Flex version is installed


class FlexModel(Model):
    tier: dict = {}  # request number -> returned tier

    def send(self, text):
        r = super().send(text)
        r.payload = {"synthetic": True, "service_tier": FlexModel.tier.get(len(Model.calls), "flex")}
        return r


FLEX = {"openai": FlexModel}


@pytest.fixture(autouse=True)
def installed():
    names = [(runner, n) for n in ("PROVIDERS", "execute", "probe", "count_tokens")] + [(protocol, n) for n in ("approval_problems", "problems")]
    before = [(m, n, getattr(m, n)) for m, n in names]
    flex.install()
    FlexModel.tier = {}
    yield
    for m, n, value in before:
        setattr(m, n, value)


def flex_workspace(root, frozen=True, limit=1e6, **choices) -> Workspace:
    ws = workspace(root, "openai", frozen=False, **choices)
    delivered = read_json(PACKAGE / "configs" / "provider.json")["execution"]
    write_json(ws.configs / "provider.json", ws.provider() | {"price": PRICE, "execution": delivered | {
        "agreed": {"Omid": "2000-01-01", "Nima": "2000-01-01"}, "code_sha256": sha256_file(PACKAGE / "src" / "flex.py")}})
    if frozen:
        checked(ws)
        path = ws.runs / "connectivity" / "probe_log.json"
        write_json(path, [e | {"provider_payload": {"service_tier": "flex"}} for e in read_json(path)])
        protocol.freeze(ws)
        authorize(ws, "primary", limit)
    return ws


def run(ws, **kw):
    return flex.execute(ws, "primary", providers=kw.pop("providers", FLEX), sleep=kw.pop("sleep", lambda s: None), **kw)


def events(ws, kind=None):
    out = [json.loads(x) for _, j in open_journals(ws, "primary").values() if j.path.exists() for x in j.path.read_text(encoding="utf-8").splitlines()]
    return sorted((e for e in out if kind in (None, e["event"])), key=lambda e: e["utc"])


def unavailable(**kw):
    e = SendFailed("rate_limit", "synthetic", 429, kw.get("after"))
    e.no_capacity, e.billed = True, False
    return e


# ---------- request and errors ----------

def adapter(timeout=10):
    return flex.FlexProvider(MODEL | {"base_url": MODEL["base_url"] + "/v1"}, timeout)


def test_only_the_tier_differs_from_the_shared_request(server):
    from src.providers import OpenAIProvider
    server.body = openai_body(LABEL, service_tier="flex")
    r = adapter().send("the text")
    OpenAIProvider(MODEL | {"base_url": MODEL["base_url"] + "/v1"}, 10).send("the text")
    mine, shared = (sent for _, sent in server.seen)
    assert mine.pop("service_tier") == "flex" and shared.pop("service_tier") == "default" and mine == shared
    assert flex.tier_of(r.payload) == "flex" and r.complete


@pytest.mark.parametrize("status,error,headers,kind,after,billed", [
    (429, {"code": "flex_unavailable"}, {"retry-after-ms": "1500", "retry-after": "9"}, "rate_limit", 1.5, False),
    (429, {"code": "flex_unavailable"}, {"retry-after": "9"}, "rate_limit", 9, False),
    (429, {"code": "flex_unavailable"}, {"retry-after-ms": "nonsense"}, "rate_limit", None, False),
    (429, {"code": "flex_unavailable"}, {"x-should-retry": "false"}, "fatal", None, False),
    (429, {"code": "rate_limit_exceeded"}, {}, "rate_limit", None, False),
    (429, {"code": "credit_balance_exhausted"}, {}, "fatal", None, False),
    (429, {"code": None, "type": "insufficient_quota"}, {}, "fatal", None, False),
    (429, {"code": "project_spend_limit_exceeded"}, {}, "fatal", None, False),
    (429, {"code": "api_key_spend_limit_exceeded"}, {}, "fatal", None, False),
    (400, {"code": "x", "param": "service_tier"}, {}, "fatal", None, False),
    (400, {"code": "x", "param": "input"}, {}, "request_rejected", None, False),
    (401, {"code": "invalid_api_key"}, {}, "fatal", None, False),
    (408, {"code": "x"}, {}, "retryable", None, True),
    (503, {"code": "server_is_overloaded"}, {"retry-after": "3"}, "retryable", 3, True)])
def test_errors_for_flex_and_for_a_prepaid_account(server, status, error, headers, kind, after, billed):
    server.status, server.headers_out = status, headers
    server.body = json.dumps({"error": {"message": f"wrong key sk-{'proj'}-abc***XYZ", "type": "x", "param": None} | error}).encode()
    with pytest.raises(SendFailed) as e:
        adapter().send("x")
    f = e.value
    assert (f.kind, f.status, f.retry_after, f.billed, f.no_capacity) == (kind, status, after, billed, error["code"] == "flex_unavailable")
    assert len(server.seen) == 1 and "sk-" not in str(f) and "XYZ" not in str(f)


def test_a_request_that_never_left_is_free_and_a_timeout_is_not(server):
    MODEL["base_url"] = "http://127.0.0.1:9"
    with pytest.raises(SendFailed) as e:
        adapter().send("x")
    assert (e.value.kind, e.value.billed) == ("retryable", False)
    with socket.socket() as silent:  # accepts the connection and never answers
        silent.bind(("127.0.0.1", 0))
        silent.listen()
        MODEL["base_url"] = f"http://127.0.0.1:{silent.getsockname()[1]}"
        with pytest.raises(SendFailed) as e:
            adapter(0.5).send("x")
    assert (e.value.kind, e.value.billed) == ("retryable", True)


def test_the_time_limit_is_long_enough_for_flex(server):
    c = Workspace().config()
    assert c["timeout_s"] >= 900  # the value in the Flex guide
    a = adapter(c["timeout_s"])
    assert a.client.timeout == c["timeout_s"] and a.client.max_retries == 0


# ---------- run ----------

def test_a_complete_run_has_582_flex_answers_at_flex_prices(tmp_path):
    ws = flex_workspace(tmp_path)
    Model.script = {4: unavailable(), 9: unavailable(after=2.0), 20: "not json", 30: SendFailed("retryable", "synthetic timeout")}
    out = run(ws)
    assert out["complete"] and len(Model.calls) == 582 + 4
    assert out["cost"]["answers_by_service_tier"] == {"flex": 583} and out["cost"]["sends_without_flex_capacity"] == 2
    for e in events(ws, "response"):
        assert e["cost_usd"] == pytest.approx(protocol.price_of(PRICE, e["usage"]["input_tokens"], e["usage"]["output_tokens"]), abs=1e-8)
    assert {e["requested_service_tier"] for e in events(ws, "send")} == {"flex"}
    assert out["cost"]["reserved_for_requests_with_unknown_cost_usd"] > 0  # the timeout may have been billed
    export.lock_stage_a(ws)
    assert export.package_predictions(ws)["predictions"] == 582


def test_the_order_and_the_texts_are_those_of_the_shared_runner(tmp_path):
    a = flex_workspace(tmp_path / "a")
    run(a, workers=1, max_requests=40)
    mine = list(Model.calls)
    b = workspace(tmp_path / "b", "openai", frozen=False)
    assert protocol.approval_problems(b)  # without the amendment nothing can be frozen here
    for name in ("approval_problems", "problems"):
        setattr(protocol, name, flex._shared[name])
    checked(b)
    protocol.freeze(b)
    authorize(b, "primary")
    SHARED_EXECUTE(b, "primary", workers=1, max_requests=40, providers={"openai": Model}, sleep=lambda s: None)
    assert Model.calls == mine and len(mine) == 40


def test_no_capacity_ends_the_session_without_cost_and_without_another_price(tmp_path):
    ws, waits = flex_workspace(tmp_path), []
    Model.script = {i: unavailable() for i in range(3, 100)}
    with pytest.raises(Stop, match="no free capacity after 20 waits.*Standard price is never used"):
        run(ws, workers=1, sleep=waits.append)
    assert len(Model.calls) == 2 + 21 and len(waits) == 20 and waits[1] > 1.5 * waits[0] and max(waits) <= 360
    s = runner.status(ws)
    assert s["usd_used_or_reserved"] == pytest.approx(flex.cost_report(ws)["known_cost_usd"], abs=1e-3)
    Model.script = {}
    assert run(ws)["complete"] and len(Model.calls) == 23 + 580  # nothing finished was sent again


@pytest.mark.parametrize("tier,factor", [("default", 2), ("priority", 4), (None, None), ("something", None)])
def test_another_returned_tier_stops_and_has_its_own_price(tmp_path, tier, factor):
    ws = flex_workspace(tmp_path)
    FlexModel.tier = {3: tier}
    with pytest.raises(Stop, match="instead of 'flex'"):
        run(ws, workers=1)
    last, = [e for e in events(ws, "response") if e["service_tier"] != "flex"]
    assert len(Model.calls) == 3 and last["service_tier"] == tier and last["response_status"] == "answered"
    if factor:
        assert last["cost_usd"] == pytest.approx(factor * protocol.price_of(PRICE, last["usage"]["input_tokens"], last["usage"]["output_tokens"]), abs=1e-8)
    else:
        assert last["cost_usd"] is None and flex.cost_report(ws)["reserved_for_requests_with_unknown_cost_usd"] > 0.009
    with pytest.raises(Stop, match="authorize the stage again"):  # not by starting again
        run(ws)
    assert len(Model.calls) == 3
    time.sleep(0.05)  # Windows clocks are coarse
    authorize(ws, "primary")
    assert run(ws)["complete"] and len(Model.calls) == 582  # the stored answer was kept


def test_account_out_of_credit_stops_at_once_and_resumes(tmp_path):
    ws = flex_workspace(tmp_path)
    e = SendFailed("fatal", "credit_balance_exhausted", 429)
    e.billed = False
    Model.script = {6: e}
    with pytest.raises(Stop, match="credit_balance_exhausted"):
        run(ws, workers=1)
    assert len(Model.calls) == 6 and flex.cost_report(ws)["open_predictions"] == 577
    assert flex.cost_report(ws)["reserved_for_requests_with_unknown_cost_usd"] == pytest.approx(0, abs=1e-6)
    assert run(ws)["complete"] and len(Model.calls) == 583


def test_ten_dollars_are_never_passed_and_a_higher_total_continues(tmp_path):
    """Long answers, so that 10 USD are not enough. Real reservations: 32,000 output tokens each."""
    class Long(FlexModel):
        def send(self, text):
            r = super().send(text)
            r.usage["output_tokens"] = 6000
            return r

    ws = flex_workspace(tmp_path, limit=10, max_output_tokens=32000)
    with pytest.raises(Stop, match="spending limit reached"):
        run(ws, workers=8, providers={"openai": Long})
    s, done = runner.status(ws), len(Model.calls)
    assert 9 < s["usd_used_or_reserved"] <= 10 and 100 < done < 582
    peak, spent, open_ = 0.0, 0.0, {}
    for e in events(ws):  # used plus reserved at every moment
        key = (e["pair_id"], e["rendered_input_hash"])
        if e["event"] == "send":
            open_[key] = e["reserved_usd"]
        else:
            open_.pop(key)
            spent += e["cost_usd"]
        peak = max(peak, spent + sum(open_.values()))
    assert peak <= 10 + 0.5  # events of one millisecond may be read in another order
    c = flex.cost_report(ws)
    assert c["projection_fits_the_authorized_amount"] is False and c["projected_total_usd"] > 10 and c["mean_output_tokens_per_answer"] == 6000
    with pytest.raises(Stop, match="spending limit reached"):
        run(ws, providers={"openai": Long})
    assert len(Model.calls) == done
    authorize(ws, "primary", 100)
    assert run(ws, providers={"openai": Long})["complete"] and len(Model.calls) == len(set(Model.calls)) == 582


def test_a_large_request_waits_for_the_running_ones(tmp_path):
    ws = flex_workspace(tmp_path)
    b = flex.FlexBudget(1.0, [j for _, j in open_journals(ws, "primary").values()])
    j, stop, order = b.journals[0], threading.Event(), []
    event = {"event": "send", "pair_id": "a", "reserved_usd": 0.6}
    assert b.reserve_or_wait(0.6, lambda: j.write(event), stop)
    t = threading.Thread(target=lambda: order.append(b.reserve_or_wait(0.6, lambda: j.write(event | {"pair_id": "b"}), stop)))
    t.start()
    time.sleep(0.2)
    assert not order  # it waits, although 1.2 USD would be too much
    j.write({"event": "response", "pair_id": "a", "cost_usd": 0.1, "response_status": "answered"})
    b.finished()
    t.join(5)
    assert order == [True] and b.spent() == pytest.approx(0.7)
    b.finished()
    with pytest.raises(Stop, match="spending limit reached"):
        b.reserve_or_wait(0.6, lambda: None, stop)


def test_a_stop_ends_a_long_pause(tmp_path):
    ws = flex_workspace(tmp_path)
    Model.script = {1: unavailable(after=600.0), 2: SendFailed("fatal", "synthetic", 401)}
    clock = time.perf_counter()
    with pytest.raises(Stop, match="synthetic"):
        flex.execute(ws, "primary", workers=2, providers=FLEX)
    assert time.perf_counter() - clock < 60


def test_max_requests_and_projection(tmp_path):
    ws = flex_workspace(tmp_path)
    Model.script = {2: unavailable()}
    out = run(ws, workers=1, max_requests=20)
    assert len(Model.calls) == 21 and out["cost"]["open_predictions"] == 562  # the refused request does not count
    c = out["cost"]
    assert c["projected_total_usd"] == pytest.approx(c["known_cost_usd"] + c["projected_cost_of_the_rest_usd"], abs=0.01)
    assert "label" not in json.dumps({k: v for k, v in c.items() if k != "note"}).lower()


# ---------- agreement and registration ----------

def test_the_delivered_package_needs_the_agreement_to_the_amendment():
    ws = Workspace()
    x = ws.provider()["execution"]
    assert x["code_sha256"] == sha256_file(PACKAGE / "src" / "flex.py") and x["service_tier"] == "flex"
    if any(x["agreed"].values()):
        pytest.skip("approved package")
    assert x["agreed"] == {"Omid": None, "Nima": None}
    with pytest.raises(Stop, match="before Omid and Nima have agreed"):
        protocol.authorize(ws, "connectivity", 1, ask=lambda _: "yes", terminal=True)
    with pytest.raises(Stop, match="date of agreement is missing for Omid and Nima"):
        protocol.freeze(ws)


@pytest.mark.parametrize("change,message", [({"agreed": {"Omid": "2000-01-01", "Nima": None}}, "missing for Nima"), ({"service_tier": "auto"}, "must be flex"),
                                            ({"code_sha256": "0"}, "not the version")])
def test_flex_settings_are_checked_before_freezing(tmp_path, change, message):
    ws = flex_workspace(tmp_path, frozen=False)
    p = ws.provider()
    write_json(ws.configs / "provider.json", p | {"execution": p["execution"] | change})
    with pytest.raises(Stop, match=message):
        protocol.freeze(ws)


def test_the_paid_check_must_answer_with_flex(tmp_path):
    ws = flex_workspace(tmp_path, frozen=False)
    checked(ws)
    with pytest.raises(Stop, match="connectivity check with service tier flex"):
        protocol.freeze(ws)
    authorize(ws, "connectivity", 1)
    FlexModel.tier = {1: "default"}
    with pytest.raises(Stop, match="'default' instead of 'flex'"):
        flex.probe(ws, FLEX)
    log = read_json(ws.runs / "connectivity" / "probe_log.json")[-1]
    assert log["usd_used_or_reserved"] == pytest.approx(2 * protocol.price_of(PRICE, log["usage"]["input_tokens"], log["usage"]["output_tokens"]))
    with pytest.raises(Stop, match="service tier flex"):
        protocol.freeze(ws)
    assert flex.probe(ws, FLEX)["service_tier"] == "flex"
    protocol.freeze(ws)


def test_the_registration_still_matches_a_member_without_flex(tmp_path):
    ws = flex_workspace(tmp_path / "omid")
    mine = read_json(ws.deliverables / "OMID_RQ1_REGISTRATION.json")
    for name in ("approval_problems", "problems"):
        setattr(protocol, name, flex._shared[name])
    nima = workspace(tmp_path / "nima", "anthropic")
    assert len(check_registrations({"openai": mine, "anthropic": read_json(nima.deliverables / "NIMA_RQ1_REGISTRATION.json")})) == 6


def test_one_text_is_counted_before_all_others(tmp_path):
    ws = flex_workspace(tmp_path, frozen=False)
    asked = []

    class Counts(FlexModel):
        def count_tokens(self, text):
            asked.append(len(text))
            return len(text) // 4

    for _ in range(2):
        with pytest.raises(Stop, match="--confirmed-free"):
            flex.count_tokens(ws, {"openai": Counts})
    assert len(asked) == 1 and 60_000 < asked[0] < 100_000
    write_json(flex._marker(ws), {"utc": now()})
    assert flex.count_tokens(ws, {"openai": Counts})["counted_now"] == 1163 and len(asked) == 1164
    assert not tokens.problems(ws, tokens.texts(ws, load_pairs()))


def test_next_leads_through_the_whole_workflow_with_flex(tmp_path):
    runner.PROVIDERS = FLEX
    ws = flex_workspace(tmp_path, frozen=False)
    with pytest.raises(Stop, match="--confirmed-free"):
        runner.next_steps(ws, 4)
    write_json(flex._marker(ws), {"utc": now()})
    assert "--stage connectivity" in runner.next_steps(ws, 4)["to_do"]
    authorize(ws, "connectivity", 1)
    assert runner.next_steps(ws, 4)["frozen"]
    assert "--stage primary" in runner.next_steps(ws, 4)["to_do"] and len(Model.calls) == 1
    authorize(ws, "primary", 50)
    done = runner.next_steps(ws, 4)
    assert done["stage_a"] == "finished" and done["predictions"] == 582 and len(Model.calls) == 583


def test_the_command_line_uses_flex(capsys):
    flex.main(["cost"])
    out = json.loads(capsys.readouterr().out)
    assert out["open_predictions"] == 582 - sum(out["answers_by_service_tier"].values()) or out["answers_by_service_tier"]
    assert runner.PROVIDERS == {"openai": flex.FlexProvider} and runner.execute is flex.execute

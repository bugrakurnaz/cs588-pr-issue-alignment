"""Runner, export, merge and Stage B, end to end with synthetic models. No provider is contacted."""
from __future__ import annotations

import json
import math
import zipfile

import numpy as np
import pandas as pd
import pytest

from src import export, protocol, tokens
from src.common import CLASSES, CONDITIONS, PACKAGE, Stop, load_pairs, read_json, sha256_file
from src.evaluate_rq2 import evaluate, mcnemar_exact
from src.merge import check_registrations, load_runs, merge, read_checked_zip
from src.providers import Reply, SendFailed
from src.runner import count_tokens, execute, next_steps, open_journals, probe, resolve, status, verify_model
from tests.synthetic import PROVIDERS, Model, answer, approve_repeatability, authorize, truth, workspace


def run(ws, **kw):
    return execute(ws, kw.pop("stage", "primary"), providers=PROVIDERS, sleep=lambda s: None, **kw)


def finish(ws, ids=None):
    """Primary run, optional repeatability, lock, archive."""
    assert run(ws)["complete"]
    calls = len(Model.calls)
    if ids:
        approve_repeatability(ws, ids)
        authorize(ws, "repeatability")
        assert run(ws, stage="repeatability")["complete"]
    export.lock_stage_a(ws)
    return export.package_predictions(ws), calls


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """Nima's side with failures and repeatability runs, locked and packed."""
    ws = workspace(tmp_path_factory.mktemp("nima"))
    Model.script = {5: "not json", 9: "REFUSED", 12: SendFailed("retryable", "synthetic timeout"), 20: SendFailed("rate_limit", "synthetic", 429, 1.0),
                    30: '{"label": "ABSTAIN"}'}
    with pytest.raises(Stop, match="not locked"):
        export.package_predictions(ws)
    ids = sorted(load_pairs())[::20]
    info, calls = finish(ws, ids)
    return ws, info, calls, list(Model.calls[:calls]), ids


@pytest.fixture(scope="module")
def other(tmp_path_factory, finished):
    """Omid's side, without failures."""
    ws = workspace(tmp_path_factory.mktemp("omid"), "openai")
    info, calls = finish(ws)
    return ws, info, calls


def test_582_requests_plus_retries(finished, other):
    ws, info, calls, sent, ids = finished
    assert calls == 582 + 3  # format retry, timeout, rate limit
    assert len(set(sent)) == 582 + 1  # the format retry is the only additional text
    assert other[2] == 582 and other[1]["predictions"] == info["predictions"] == 582
    report = read_json(ws.deliverables / "primary" / "validation_report.json")["runs"]
    total = {k: sum(r["outcomes"][k] for r in report.values()) for k in ("answered", "abstained", "rejected")}
    # Request 30 is a label-only object. In the decomposed condition it would be rejected and asked again.
    assert total["rejected"] == 1 and total["answered"] + total["abstained"] == 581
    assert all(r["rendered_inputs_verified"] == 194 for r in report.values())


def test_locked_stage_cannot_be_run_again_and_the_archive_is_not_replaced(finished):
    with pytest.raises(Stop, match="Stage A is locked"):
        run(finished[0])
    with pytest.raises(Stop, match="exists already"):
        export.package_predictions(finished[0])


def test_archive_has_what_was_asked_and_nothing_private(finished):
    ws, info, *_ = finished
    with zipfile.ZipFile(info["file"]) as z:
        names = {n.split("/", 1)[1] for n in z.namelist()}
        done = json.loads(z.read("NIMA_RQ1_CLAUDE_PREDICTIONS/completeness_report.json"))
    assert {"README.md", "SHA256SUMS", "NIMA_RQ1_REGISTRATION.json", "configs/protocol_lock.json", "configs/group_approval.json",
            "manifests/input_manifest.csv", "prompts/minimal.txt", "primary/validation_report.json", "logs/STAGE_A_LOCK.json",
            "logs/dry_run/rendered_inputs.csv"} - names <= {"logs/dry_run/rendered_inputs.csv"}
    assert sum(n.startswith("primary/predictions/") for n in names) == 3 == sum(n.startswith("primary/responses/") for n in names)
    assert sum(n.startswith("repeatability/predictions/") for n in names) == 15 and not any(".env" in n for n in names)
    assert done["complete"] and done["planned_predictions"] == done["prediction_records"] == 582
    assert (ws.deliverables / "NIMA_RQ1_CLAUDE_PREDICTIONS.zip.sha256").read_text(encoding="utf-8").split()[0] == info["sha256"]


def test_stop_and_resume_never_repeats_a_finished_request(tmp_path):
    ws = workspace(tmp_path)
    run(ws, max_requests=50)
    assert len(Model.calls) == 50
    j = next(iter(open_journals(ws, "primary").values()))[1]
    with open(j.path, "ab") as f:
        f.write(b'{"event": "resp')  # killed while writing
    run(ws, workers=8)
    assert len(Model.calls) == len(set(Model.calls)) == 582


def test_an_interrupted_send_is_kept_in_the_log_and_sent_again(tmp_path):
    ws = workspace(tmp_path)
    Model.script = {3: KeyboardInterrupt()}
    with pytest.raises(KeyboardInterrupt):
        run(ws, workers=1)
    assert not (ws.runs / "runner.lock").exists()
    assert run(ws)["complete"] and len(Model.calls) == 583


def test_second_runner_is_refused(tmp_path):
    ws = workspace(tmp_path)
    (ws.runs / "runner.lock").write_text("pid 1")
    with pytest.raises(Stop, match="another runner"):
        run(ws)


def test_no_call_without_authorization_or_above_the_limit(tmp_path):
    ws = workspace(tmp_path, limit=0.5)
    with pytest.raises(Stop, match="spending limit"):
        run(ws)
    assert 0 < len(Model.calls) < 582 and status(ws)["usd_used_or_reserved"] <= 0.5
    (tmp_path / "configs" / "authorizations.json").unlink()
    with pytest.raises(Stop, match="no authorization"):
        run(ws)


@pytest.mark.parametrize("error,message", [(SendFailed("fatal", "synthetic key", 401), "synthetic key"),
                                           (SendFailed("request_rejected", "too long", 400), "rejected the request"),
                                           (SendFailed("rate_limit", "synthetic", 429, 86400.0), "spending cap")])
def test_blockers_stop_the_run_and_keep_finished_work(tmp_path, error, message):
    ws = workspace(tmp_path)
    Model.script = {4: error}
    with pytest.raises(Stop, match=message):
        run(ws, workers=1)
    assert len(Model.calls) == 4 and sum(r["finished"] for r in status(ws)["runs"].values()) == 3
    with pytest.raises(Stop, match="not finished"):
        export.lock_stage_a(ws)


def test_failed_sends_need_a_person_and_never_become_a_label(tmp_path):
    ws, waits = workspace(tmp_path), []
    Model.script = {i: SendFailed("retryable", "synthetic outage", 503) for i in range(1, 6)}
    with pytest.raises(Stop, match="A person must decide"):
        execute(ws, "primary", workers=1, providers=PROVIDERS, sleep=waits.append)
    assert len(Model.calls) == 5 and all(b > 2 * a for a, b in zip(waits[:4], waits[1:4]))  # growing pauses
    key, pid = next((k, p) for k, (_, j) in open_journals(ws, "primary").items() for p, s in j.pairs.items() if s.failed_sends == 5)
    with pytest.raises(Stop, match="only for a request"):
        resolve(ws, "primary", key, pid, "not_sent", "r", "test")
    resolve(ws, "primary", key, pid, "no_response", "outage", "test")
    assert run(ws)["complete"]
    with pytest.raises(Stop, match="does not need"):
        resolve(ws, "primary", key, next(p for p in load_pairs() if p != pid), "send_again", "r", "test")
    export.lock_stage_a(ws)
    df = pd.read_csv(ws.deliverables / "primary" / "predictions" / f"{key}.csv", dtype=str, keep_default_na=False).set_index("pair_id")
    assert df.predicted_label[pid] == "ABSTAIN" and df.cost_usd[pid] == "" and df.cost_status[pid] == "unknown"


def test_unprocessed_request_is_recorded_as_not_sent(tmp_path):
    ws = workspace(tmp_path)
    Model.script = {1: SendFailed("request_rejected", "too long", 400)}
    with pytest.raises(Stop):
        run(ws, workers=1)
    key, pid = next((k, p) for k, (_, j) in open_journals(ws, "primary").items() for p in j.pairs)
    resolve(ws, "primary", key, pid, "not_sent", "does not fit", "test")
    assert run(ws)["complete"]
    export.lock_stage_a(ws)
    assert read_json(ws.deliverables / "primary" / "validation_report.json")["runs"][key]["outcomes"]["not_sent"] == 1


def test_another_returned_model_stops_the_run(tmp_path):
    ws = workspace(tmp_path)

    class Other(Model):
        def send(self, text):
            r = super().send(text)
            r.returned_model = "something-else"
            return r

    with pytest.raises(Stop, match="something-else"):
        execute(ws, "primary", workers=1, providers={"anthropic": Other}, sleep=lambda s: None)
    assert len(Model.calls) == 1


def test_free_checks_then_an_authorized_probe_without_benchmark_text(tmp_path):
    ws = workspace(tmp_path, frozen=False)
    assert verify_model(ws, PROVIDERS)["available"] == "synthetic-claude"
    counted = count_tokens(ws, PROVIDERS)
    assert counted["texts"] == counted["counted_now"] == 1164 and counted["longest_fits"] and count_tokens(ws, PROVIDERS)["counted_now"] == 0
    report = protocol.dry_run(ws)
    assert report["input_tokens_source"] == "counted by the provider" and report["input_tokens_low"] == counted["input_tokens_total"]
    with pytest.raises(Stop, match="no authorization"):
        probe(ws, PROVIDERS)
    assert not Model.calls
    authorize(ws, "connectivity", 1)
    assert probe(ws, PROVIDERS)["returned_model"] == "synthetic-claude" and len(Model.calls) == 1
    assert protocol.problems(ws) == []


def test_counting_can_be_interrupted_and_continued(tmp_path):
    ws = workspace(tmp_path, frozen=False)
    asked = []

    class Breaks(Model):
        def count_tokens(self, text):
            asked.append(text)
            if len(asked) == 100:
                raise SendFailed("fatal", "synthetic key", 401)
            return 7

    with pytest.raises(Stop, match="token counting failed"):
        count_tokens(ws, {"anthropic": Breaks})
    done = count_tokens(ws, {"anthropic": Breaks})
    assert done["counted_now"] == 1164 - 80


def test_the_spending_limit_uses_the_provider_count_and_not_the_characters(tmp_path):
    """The provider counts ten times as many tokens as the character estimate allows. The heuristic would let requests through."""
    ws = workspace(tmp_path, max_output_tokens=1024)
    rows = tokens.texts(ws, load_pairs())
    tokens.save(ws, rows, {r["rendered_input_hash"]: 500_000 for r in rows})
    m = ws.config()["model"]
    by_characters = protocol.reservation(m["price"], protocol.upper_input_tokens(min(r["rendered_chars"] for r in rows), ws.config()["estimate"]), 1024)
    by_count = protocol.reservation(m["price"], tokens.reserved_tokens(500_000, ws.config()["token_budget"]), 1024)
    assert by_characters < 0.1 < 2 < by_count
    authorize(ws, "primary", 2)
    with pytest.raises(Stop, match="not a message from the provider"):
        run(ws, workers=1)
    assert not Model.calls
    authorize(ws, "primary", 100)
    run(ws, max_requests=1)
    sent = [json.loads(x) for f in ws.runs.glob("primary/*/journal.jsonl") for x in f.read_text(encoding="utf-8").splitlines()]
    assert [e["reserved_usd"] for e in sent if e["event"] == "send"] == [by_count] and sent[0]["counted_input_tokens"] == 500_000


def test_a_format_retry_reserves_its_own_count(tmp_path):
    ws = workspace(tmp_path)
    rows = tokens.texts(ws, load_pairs())
    tokens.save(ws, rows, {r["rendered_input_hash"]: 1000 if r["kind"] == "first" else 2000 for r in rows})
    Model.script = {1: "not json"}
    run(ws, workers=1, max_requests=2)
    sent = [json.loads(x) for f in ws.runs.glob("primary/*/journal.jsonl") for x in f.read_text(encoding="utf-8").splitlines()]
    assert [(e["attempt"], e["counted_input_tokens"]) for e in sent if e["event"] == "send"] == [(1, 1000), (2, 2000)]


@pytest.mark.parametrize("tokens_counted,message", [(None, "no token count"), (899_000, "do not fit the context window")])
def test_no_request_is_sent_if_a_count_is_missing_or_too_high(tmp_path, tokens_counted, message):
    ws = workspace(tmp_path)
    rows = tokens.texts(ws, load_pairs())
    counts = {r["rendered_input_hash"]: r["rendered_chars"] // 4 for r in rows}
    if tokens_counted is None:
        del counts[rows[-1]["rendered_input_hash"]]
    else:
        counts[rows[-1]["rendered_input_hash"]] = tokens_counted
    tokens.save(ws, rows, counts)
    with pytest.raises(Stop, match=message):
        run(ws)
    assert not Model.calls


# ---------- final status, from the runner to the archive ----------

LOOKS_VALID = answer("Exact", True)  # accepted by the parser for all three prompts


def reply(text, reason, refused=False, complete=False):
    return Reply(text, None, reason, refused, {}, {"synthetic": True}, complete)


def test_declared_statuses_survive_to_the_archive(tmp_path):
    ws = workspace(tmp_path)
    Model.script = {1: reply(LOOKS_VALID, "refusal", refused=True),                                      # refusal with a valid label
                    2: reply(LOOKS_VALID, "max_tokens"), 3: reply(LOOKS_VALID, "max_tokens"),             # cut off twice
                    4: reply(LOOKS_VALID, "max_tokens"), 5: reply(LOOKS_VALID, "end_turn", complete=True),  # cut off, then valid
                    6: reply('{"label": "ABSTAIN"}', "refusal", refused=True),                           # refusal, not an abstention
                    7: reply('{"label": "ABSTAIN"}', "end_turn", complete=True),
                    8: "not json", 9: reply(LOOKS_VALID, "refusal", refused=True),                        # malformed, then refused
                    10: "", 11: "Exact, probably"}                                                        # empty, then malformed
    run(ws, workers=1, max_requests=11)
    assert run(ws)["complete"] and len(Model.calls) == 582 + 4
    export.lock_stage_a(ws)
    info = export.package_predictions(ws)
    files = read_checked_zip((ws.deliverables / "NIMA_RQ1_CLAUDE_PREDICTIONS.zip").read_bytes(), info["sha256"], "test")
    df = pd.concat(load_runs(files, "primary").values())
    assert df.response_status.value_counts().to_dict() == {"answered": 576, "refused": 3, "incomplete": 1, "abstained": 1, "rejected": 1}
    odd = df[df.response_status.isin(["refused", "incomplete", "rejected"])]
    assert set(odd.outcome) == {"rejected"} and set(odd.label) == {"ABSTAIN"}
    records = [json.loads(x) for n, d in files.items() if n.startswith("primary/responses/") for x in d.decode().split("\n") if x]
    assert sum(r["provider_text"] == LOOKS_VALID for r in records if r["response_status"] in ("refused", "incomplete")) == 5  # unchanged text
    assert all(r["raw_response"] == r["provider_text"] for r in records if r["complete"] and not r["refused"])

    # A delivery in which a refusal is relabelled as an answer is not accepted.
    name = next(n for n, d in files.items() if n.startswith("primary/responses/") and b'"response_status": "refused"' in d)
    files[name] = files[name].replace(b'"response_status": "refused"', b'"response_status": "answered"', 1)
    with pytest.raises(Stop, match="should be 'refused'"):
        load_runs(files, "primary")


def test_unavailable_model_is_never_replaced(tmp_path):
    ws = workspace(tmp_path, frozen=False)

    class Missing(Model):
        def describe_model(self):
            raise SendFailed("fatal", "HTTP 404", 404)

    with pytest.raises(Stop, match="Do not switch to another model"):
        verify_model(ws, {"anthropic": Missing})


def test_next_leads_through_the_whole_workflow(tmp_path, monkeypatch):
    monkeypatch.setattr("src.runner.PROVIDERS", PROVIDERS)
    ws = workspace(tmp_path, frozen=False)
    assert "--stage connectivity" in next_steps(ws, 4)["to_do"]
    authorize(ws, "connectivity", 1)
    step = next_steps(ws, 4)
    assert step["frozen"] and "registration" in step["to_do"]
    assert "--stage primary" in next_steps(ws, 4)["to_do"] and len(Model.calls) == 1
    authorize(ws, "primary")
    done = next_steps(ws, 4)
    assert done["stage_a"] == "finished" and done["predictions"] == 582 and len(Model.calls) == 583
    assert next_steps(ws, 4)["file"] == done["file"] and len(Model.calls) == 583


def test_repeatability_is_off_by_default(tmp_path):
    ws = workspace(tmp_path)
    with pytest.raises(Stop, match="optional and not approved"):
        authorize(ws, "repeatability")


def test_approved_repeatability_runs_after_the_lock_and_before_the_archive(tmp_path, monkeypatch):
    monkeypatch.setattr("src.runner.PROVIDERS", PROVIDERS)
    ws = workspace(tmp_path)
    ids = sorted(load_pairs())[:2]
    approve_repeatability(ws, ids)
    assert "--stage repeatability" in next_steps(ws, 4)["to_do"]
    assert ws.stage_a_lock.exists() and len(Model.calls) == 582
    authorize(ws, "repeatability")
    done = next_steps(ws, 4)
    assert done["repeatability"] == "complete" and done["predictions"] == 582 and len(Model.calls) == 582 + 2 * 3 * 5


# ---------- merge ----------

def registrations(finished, other):
    return {"anthropic": read_json(finished[0].deliverables / "NIMA_RQ1_REGISTRATION.json"),
            "openai": read_json(other[0].deliverables / "OMID_RQ1_REGISTRATION.json")}


@pytest.fixture(scope="module")
def merged(finished, other, tmp_path_factory):
    out = tmp_path_factory.mktemp("merged") / "MERGED_LLM_PREDICTIONS.zip"
    return out, merge(finished[1]["file"], finished[1]["sha256"], other[1]["file"], other[1]["sha256"], out, registrations(finished, other))


def test_merge_needs_no_model_call_and_has_1164_predictions(merged):
    before = len(Model.calls)
    out, info = merged
    with zipfile.ZipFile(out) as z, z.open("MERGED_LLM_PREDICTIONS/merged_predictions.csv") as f:
        df = pd.read_csv(f, dtype=str)
        report = json.loads(z.read("MERGED_LLM_PREDICTIONS/merge_report.json"))
    assert info["predictions"] == len(df) == 1164 and not df.duplicated(["model_version", "condition", "pair_id"]).any()
    assert report["identical_first_texts_across_providers"] == 582 and len(Model.calls) == before


@pytest.mark.parametrize("field,value", [("shared_protocol_sha256", "0"), ("group_approval_sha256", "0"), ("rendered_inputs_sha256", "0"),
                                         ("prompt_sha256", {}), ("data_sha256", {}), ("run_id", "r2")])
def test_registrations_that_differ_are_refused(finished, other, field, value):
    regs = registrations(finished, other)
    assert len(check_registrations(regs)) == 6
    regs["anthropic"] = regs["anthropic"] | {field: value}
    if field == "run_id":
        regs["anthropic"]["configurations"] = [c | {"run_id": "r2"} for c in regs["anthropic"]["configurations"]]
    with pytest.raises(Stop, match="did not freeze the same protocol"):
        check_registrations(regs)


def test_merge_refuses_changed_or_swapped_files(finished, other, tmp_path):
    n, o = finished[1], other[1]
    with pytest.raises(Stop, match="whose SHA-256 was registered"):
        merge(n["file"], "0" * 64, o["file"], o["sha256"], tmp_path / "m.zip")
    with pytest.raises(Stop):
        merge(o["file"], o["sha256"], n["file"], n["sha256"], tmp_path / "m.zip")
    regs = registrations(finished, other)
    regs["openai"] = regs["openai"] | {"frozen_utc": "another"}
    with pytest.raises(Stop, match="received before the runs"):
        merge(n["file"], n["sha256"], o["file"], o["sha256"], tmp_path / "m.zip", regs)
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(n["file"]) as z, zipfile.ZipFile(bad, "w") as w:
        for name in z.namelist():
            w.writestr(name, z.read(name) + (b" " if name.endswith("minimal.txt") else b""))
    with pytest.raises(Stop, match="SHA256SUMS"):
        merge(bad, sha256_file(bad), o["file"], o["sha256"], tmp_path / "m.zip")


# ---------- Stage B ----------

@pytest.fixture(scope="module")
def scored(finished, other, merged, tmp_path_factory):
    d, t = tmp_path_factory.mktemp("truth"), truth()
    pd.DataFrame({"pair_id": list(t), "label": list(t.values())}).to_csv(d / "labels.csv", index=False)
    pd.DataFrame({"pair_id": list(t), "group_id": [i - i % 2 if i < 10 else i for i in range(194)]}).to_csv(d / "groups.csv", index=False)
    pd.DataFrame({"pair_id": list(t)[:9]}).to_csv(d / "drop.csv", index=False)
    tables = evaluate(merged[0], merged[1]["sha256"], d / "labels.csv", d / "groups.csv", d / "out", {"flagged": d / "drop.csv"})
    return finished[0], other[0], d, t, tables


def test_scores_against_a_direct_calculation(scored):
    nima, omid, d, t, tables = scored
    m = tables["rq2_metrics"]
    assert len(m) == 24 and set(m.subset) == {"all_pairs", "common_full_input", "common_answered", "without_flagged"}
    assert set(m[m.subset == "common_answered"].n) == {192} and set(m[m.subset == "common_full_input"].n) == {194}
    for r in m[m.subset == "all_pairs"].itertuples():
        ws = nima if "claude" in r.model_version else omid
        p = pd.read_csv(ws.deliverables / "primary" / "predictions" / f"{r.model_version}__{r.condition}__r1.csv", dtype=str).set_index("pair_id").predicted_label
        f1 = []
        for c in CLASSES:
            tp = sum(t[i] == c == p[i] for i in t)
            f1.append(2 * tp / (sum(v == c for v in t.values()) + sum(p == c)))
        support = [sum(v == c for v in t.values()) for c in CLASSES]
        assert r.macro_f1 == pytest.approx(sum(f1) / 4) and r.accuracy == pytest.approx(np.mean([t[i] == p[i] for i in t]))
        assert r.weighted_f1 == pytest.approx(np.average(f1, weights=support))


def test_the_family_has_six_contrasts_and_common_subsets_have_no_tests(scored):
    c = scored[4]["rq2_prompt_comparisons"]
    assert set(c.subset) == {"all_pairs", "without_flagged"}
    c = c[c.subset == "all_pairs"]
    assert len(c) == 6 and c.part_of_h2.sum() == 4 and (c.family_size == 6).all()
    assert c.p_holm_mcnemar.min() == pytest.approx(min(1, 6 * c.p_mcnemar.min()))
    assert (c.primary_test == "macro_f1_permutation").all() and (c.p_holm_primary == c.p_holm_macro_f1_pair_level).all()


def test_exact_mcnemar():
    a, b = np.array([1] * 8 + [0] * 2 + [1], bool), np.array([0] * 8 + [1] * 2 + [1], bool)
    assert mcnemar_exact(a, b) == (8, 2, pytest.approx(2 * sum(math.comb(10, k) for k in range(3)) / 1024))
    assert mcnemar_exact(a, a)[2] == 1.0


def test_no_label_or_pair_id_leaves_stage_b(scored):
    out = scored[2] / "out"
    with zipfile.ZipFile(out / "RQ2_STAGE_B_RESULTS.zip") as z:
        files = {n: z.read(n) for n in z.namelist()}
    assert not any(b"tr-pr" in b for b in files.values())
    names = {n.split("/", 1)[1] for n in files}
    assert {"rq2_tables.tex", "rq2_macro_f1.pdf", "rq2_macro_f1_differences.png", "rq2_confusion_matrices.pdf", "evaluation_manifest.json"} <= names
    assert read_json(out / "evaluation_manifest.json")["repeatability"] == "incomplete"  # only one member repeated
    assert "SYNTHETIC" in (out / "rq2_tables.tex").read_text(encoding="utf-8")


def test_figures_and_tables_can_be_made_again_from_the_csv_files(scored, tmp_path):
    from src import report
    for f in (scored[2] / "out").glob("*.csv"):
        (tmp_path / f.name).write_bytes(f.read_bytes())
    report.build(tmp_path)
    assert (tmp_path / "rq2_tables.tex").read_bytes() == (scored[2] / "out" / "rq2_tables.tex").read_bytes()


def test_conditions_are_mixed_over_time(finished):
    ws = finished[0]
    events = [(e["utc"], r.condition) for r, j in open_journals(ws, "primary").values()
              for e in map(json.loads, filter(None, j.path.read_text(encoding="utf-8").split("\n"))) if e["event"] == "response"]
    first = [c for _, c in sorted(events)[:300]]
    assert all(first.count(c) > 60 for c in CONDITIONS)

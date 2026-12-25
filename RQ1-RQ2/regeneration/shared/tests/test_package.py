"""Inputs, prompts, renderer, parser and freezing."""
from __future__ import annotations

import json
import re
import socket
import subprocess
import sys

import pytest

from src import preflight, protocol, tokens
from src.common import (CLASSES, CONDITIONS, DATA_SHA256, PACKAGE, SOURCE_FIELDS, Stop, Workspace, load_env, load_manifest, load_pairs, read_json,
                        sha256_file, write_json, sha256_text, write_text)
from src.render import render, split_diff, template, truncate
from src.response_parser import parse_response
from src.runner import changed_files, next_steps
from src.status import IMPORTED_AS, final_status, text_for_importer
from tests.synthetic import answer, approve_repeatability, checked, workspace


@pytest.fixture(scope="module")
def pairs():
    return load_pairs()


def test_inputs_are_the_194_label_free_records(pairs):
    assert len(pairs) == 194
    allowed = {"pair_id", "repo", "pr_number", "issue_number", *SOURCE_FIELDS, "changed_paths"}
    assert all(set(r) == allowed for r in pairs.values())
    assert [m["pair_id"] for m in load_manifest()] == list(pairs)


def test_prompts_differ_only_where_they_should():
    minimal, rubric, decomposed = map(template, CONDITIONS)
    tail = minimal.split("{{INPUT}}")[1]
    assert rubric.split("{{INPUT}}")[1] == tail and decomposed.split("{{INPUT}}")[0] == rubric.split("{{INPUT}}")[0]
    assert all(c in t for c in CLASSES for t in (minimal, rubric, decomposed))
    assert "requirements_missing" not in minimal
    assert not any("ABSTAIN" in t.upper() for t in (minimal, rubric, decomposed))


def test_rendered_text_holds_every_field_and_no_identifier_of_ours(pairs):
    for r in list(pairs.values())[::10]:
        for c in CONDITIONS:
            text, src = render(r, c, None)
            assert src.status == "none" and all(r[f] in text for f in SOURCE_FIELDS)
            assert text == render(r, c, None)[0]
            assert r["pair_id"] not in text
            again = render(r, c, None, retry=True)[0]
            assert again.startswith(text) and again.endswith(template("format_retry"))


def test_splitting_the_diffs_loses_nothing(pairs):
    for r in pairs.values():
        assert "".join(h + "".join(hunks) for h, hunks in split_diff(r["diff"])) == r["diff"]


@pytest.mark.parametrize("budget", [50_000, 100_000, 200_000])
def test_truncation_keeps_the_texts_and_only_whole_hunks(pairs, budget):
    cut = 0
    for r in pairs.values():
        s = truncate(r, budget)
        total = sum(len(r[f]) for f in SOURCE_FIELDS)
        assert (s.status == "truncated") == (total > budget)
        if s.status == "none":
            continue
        cut += 1
        assert sum(map(len, s.fields.values())) <= budget and s == truncate(r, budget)
        assert all(s.fields[f] == r[f] for f in SOURCE_FIELDS if f != "diff")
        whole = {line.rstrip("\n") for head, hunks in split_diff(r["diff"]) for line in [head, *hunks]}
        text = re.sub(r"(?m)^\[\.\.\. \d+ (hunk|file)\(s\) .*\]\n", "", s.fields["diff"])
        parts = [x.rstrip("\n") for head, hunks in split_diff(text) for x in [head, *hunks]]
        assert parts and all(x in whole for x in parts)  # only complete headers and complete hunks
    assert cut == {50_000: 16, 100_000: 11, 200_000: 5}[budget]


def test_budget_that_cannot_hold_the_texts_stops(pairs):
    with pytest.raises(Stop, match="cannot hold"):
        for r in pairs.values():
            truncate(r, 5_000)


@pytest.mark.parametrize("label", CLASSES)
def test_requested_formats_are_read_by_the_parser(label):
    assert parse_response(answer(label, False), "json", False).label == label
    assert parse_response(answer(label, True), "json", True).label == label
    assert parse_response(answer(label, False), "json", True).reason == "missing_binary_decision"


def test_fields_requested_by_the_decomposed_prompt_are_the_parser_fields():
    line = next(x for x in template("decomposed").splitlines() if x.startswith('{"covered'))
    example = json.loads(line.replace("<true or false>", "true"))
    assert list(example) == ["covered_requirements", "missing_requirements", "unrelated_change_evidence", "requirements_missing",
                             "unrelated_changes", "label"]


def test_dry_run_makes_no_connection_and_loads_no_sdk(tmp_path):
    code = ("import socket, sys\n"
            "def no(*a, **k): raise SystemExit('network used')\n"
            "socket.socket.connect = no; socket.create_connection = no; socket.getaddrinfo = no\n"
            "from pathlib import Path\nfrom src import protocol\nfrom tests.synthetic import workspace\n"
            f"ws = workspace(Path({str(tmp_path)!r}), frozen=False)\nr = protocol.dry_run(ws)\n"
            "assert r['made_calls'] == 0 and r['requests'] == r['unique_texts'] == 582\n"
            "assert not {'openai', 'anthropic'} & set(sys.modules)\nprint(r['requests'])")
    out = subprocess.run([sys.executable, "-c", code], cwd=PACKAGE, capture_output=True, text=True)
    assert out.stdout.strip() == "582", out.stderr
    assert socket.socket.connect is not None


def test_shared_protocol_matches_the_files_and_the_texts():
    c, rows = Workspace().config(), protocol.rendered_rows(Workspace(), load_pairs())
    assert c["prompt_sha256"] == protocol.template_hashes() and c["dataset"]["pairs_inputs_sha256"] == DATA_SHA256["pairs_inputs.jsonl"]
    if c["truncation"]["max_source_chars"] is None:
        assert protocol.rendered_digest(rows) == c["rendered_inputs_sha256_untruncated"]
    for condition in CONDITIONS:
        assert sorted(r["pair_id"] for r in rows if r["condition"] == condition) == sorted(load_pairs())
    assert len(rows) == 582 == len({r["rendered_input_hash"] for r in rows})


def test_the_delivered_package_cannot_be_frozen_yet():
    ws = Workspace()
    if ws.lock_file.exists() or not protocol.approval_problems(ws):
        pytest.skip("the group approval is complete")
    with pytest.raises(Stop, match="approved_by needs the dates"):
        protocol.freeze(ws)


def test_delivered_model_assignment():
    ws, p = Workspace(), Workspace().provider()
    assert not [x for x in protocol.model_problems(ws) if "official" in x or "assigned" in x]
    if p["member"] == "Nima":
        m = ws.config()["model"]
        assert (m["provider"], m["model_version"], m["effort"], m["temperature"]) == ("anthropic", "claude-sonnet-5-6", "medium", "not_sent")
    else:
        m = ws.config()["model"]
        assert (p["member"], m["provider"], m["model_version"], m["effort"], m["temperature"]) == ("Omid", "openai", "gpt-6.1-sol", "medium", "not_sent")


def test_another_model_than_the_assigned_one_blocks(tmp_path):
    ws = workspace(tmp_path, frozen=False)
    write_json(ws.configs / "provider.json", ws.provider() | {"assigned_model": "something", "assigned_effort": "medium"})
    with pytest.raises(Stop, match="not the assigned one"):
        protocol.freeze(ws)


@pytest.mark.parametrize("choice,message", [({"truncation_max_source_chars": None}, "truncation_max_source_chars is open"),
                                            ({"rq2_primary_test": None}, "rq2_primary_test is open"), ({"max_output_tokens": None}, "max_output_tokens is open"),
                                            ({"openai": {"model_version": None, "effort": None, "max_input_tokens": None, "context_window": None}}, "openai.model_version is open"),
                                            ({"openai": {"model_version": "s", "effort": "low", "max_input_tokens": 128000, "context_window": 128000}}, "openai: the longest text may not fit")])
def test_open_shared_choices_block_both_members(tmp_path, choice, message):
    ws = workspace(tmp_path, frozen=False, **choice)
    checked(ws)
    with pytest.raises(Stop, match=message):
        protocol.freeze(ws)


def test_freezing_needs_the_model_check_and_the_connectivity_check(tmp_path):
    ws = workspace(tmp_path, frozen=False)
    with pytest.raises(Stop, match="has not been verified"):
        protocol.freeze(ws)
    checked(ws)
    protocol.freeze(ws)


@pytest.mark.parametrize("name", ["shared_protocol", "group_approval", "provider", "rq2_analysis"])
def test_later_changes_block(tmp_path, name):
    ws = workspace(tmp_path)
    f = ws.configs / f"{name}.json"
    write_json(f, read_json(f) | {"added": 1})
    with pytest.raises(Stop, match="changed after freezing"):
        protocol.require_frozen(ws)


def test_a_person_must_authorize_and_confirm_the_registration(tmp_path):
    ws = workspace(tmp_path)
    with pytest.raises(Stop, match="interactive terminal"):
        protocol.authorize(ws, "primary", 5, terminal=False)
    with pytest.raises(Stop, match="wait for the confirmation"):
        protocol.authorize(ws, "primary", 5, ask=lambda _: "no", terminal=True)
    with pytest.raises(Stop, match="not authorized"):
        protocol.authorize(ws, "primary", 5, ask=lambda _: "yes", terminal=True)


def test_nothing_paid_before_both_have_agreed(tmp_path):
    ws = workspace(tmp_path, frozen=False)
    a = read_json(ws.configs / "group_approval.json")
    a["approved_by"][1]["date"] = None
    write_json(ws.configs / "group_approval.json", a)
    for stage in ("connectivity", "primary"):
        with pytest.raises(Stop, match="before Omid and Nima have agreed"):
            protocol.authorize(ws, stage, 1, ask=lambda _: "yes", terminal=True)
    step = next_steps(ws, 4)
    assert "GROUP_APPROVAL_CHECKLIST" in step["to_do"] and any("dates" in d for d in step["details"])


def test_env_file_is_read_and_never_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("SYNTHETIC_A", "kept")
    monkeypatch.delenv("SYNTHETIC_B", raising=False)
    (tmp_path / ".env").write_text("# comment\nSYNTHETIC_A=other\nSYNTHETIC_B = 'value'\nSYNTHETIC_C=\n")
    load_env(tmp_path / ".env")
    import os
    assert os.environ["SYNTHETIC_A"] == "kept" and os.environ.pop("SYNTHETIC_B") == "value" and "SYNTHETIC_C" not in os.environ


def test_price_with_long_context_surcharge():
    p = {"input": 2.0, "cached_input": 0.1, "cache_write": 2.5, "output": 10.0, "long_context_above": 272000, "long_input_factor": 2, "long_output_factor": 1.5}
    assert protocol.price_of(p, 1000, 100) == pytest.approx(0.003)
    assert protocol.price_of(p, 300000, 1000) == pytest.approx(0.3 * 4 + 0.015)
    assert protocol.price_of(p, 1000, 0, cached=400) == pytest.approx((600 * 2 + 400 * 0.1) / 1e6)


@pytest.mark.parametrize("content,message", [
    ("pair_id,label\ntr-pr7018-is6589,x\n", "single column"), ("pair_id\nx\n", "unknown"),
    ("pair_id\ntr-pr7018-is6589\ntr-pr12953-is12950\n", "sorted")])
def test_repeatability_list_must_be_label_free(tmp_path, pairs, content, message):
    ws = workspace(tmp_path, frozen=False)
    with pytest.raises(Stop, match="optional and not approved"):
        protocol.repeatability_pairs(ws, pairs)
    approve_repeatability(ws, ["placeholder"])
    path = ws.configs / "repeatability_pairs.csv"
    path.write_text(content)
    with pytest.raises(Stop, match="not the approved list"):
        protocol.repeatability_pairs(ws, pairs)
    a = ws.configs / "repeatability_approval.json"
    write_json(a, read_json(a) | {"pair_list_sha256": sha256_file(path)})
    with pytest.raises(Stop, match=message):
        protocol.repeatability_pairs(ws, pairs)


def test_check_reports_changed_files_but_not_the_ones_that_are_filled_in(tmp_path, monkeypatch):
    monkeypatch.setattr("src.runner.PACKAGE", tmp_path)
    assert changed_files() == ["FILE_MANIFEST.csv is missing"]
    write_text(tmp_path / "FILE_MANIFEST.csv", "path,bytes,sha256\na.txt,1," + sha256_text("a") + "\nb.txt,1," + sha256_text("b")
               + "\nconfigs/group_approval.json,1,0\n")
    write_text(tmp_path / "a.txt", "a")
    write_text(tmp_path / "b.txt", "changed")
    assert changed_files() == ["b.txt"]


# ---------- token budget ----------

def counts_with(ws, change):
    """Stored counts, after ``change(row, tokens)``."""
    rows = tokens.texts(ws, load_pairs())
    tokens.save(ws, rows, {r["rendered_input_hash"]: change(r, r["rendered_chars"] // 4) for r in rows})
    return rows


def test_retries_have_their_own_counts():
    rows = tokens.texts(Workspace(), load_pairs())
    assert len(rows) == len({r["rendered_input_hash"] for r in rows}) == 1164
    first = {(r["condition"], r["pair_id"]): r["rendered_chars"] for r in rows if r["kind"] == "first"}
    extra = {r["rendered_chars"] - first[r["condition"], r["pair_id"]] for r in rows if r["kind"] == "format_retry"}
    assert extra == {len(template("format_retry"))}


def test_no_freezing_without_counts_or_with_a_text_that_is_too_long(tmp_path):
    ws = workspace(tmp_path, frozen=False)
    checked(ws)
    path = ws.runs / "connectivity" / "token_counts.csv"
    kept = path.read_text(encoding="utf-8")
    path.unlink()
    with pytest.raises(Stop, match="1164 of 1164 texts have no token count"):
        protocol.freeze(ws)
    path.write_text(kept[:kept.rindex("\n", 0, -1) + 1], encoding="utf-8")
    with pytest.raises(Stop, match="1 of 1164 texts have no token count"):
        protocol.freeze(ws)
    # The character estimate accepts every text, but the provider counts far more tokens for one of them.
    counts_with(ws, lambda r, n: 899_000 if r["pair_id"] == "tr-pr7018-is6589" and (r["condition"], r["kind"]) == ("rubric", "first") else n)
    with pytest.raises(Stop, match="tr-pr7018-is6589, rubric, first: 899000 input tokens plus 2000 output tokens do not fit"):
        protocol.freeze(ws)
    # Only the format retry is too long.
    counts_with(ws, lambda r, n: 900_001 if r["pair_id"] == "tr-pr7018-is6589" and (r["condition"], r["kind"]) == ("rubric", "format_retry") else n)
    with pytest.raises(Stop, match="format_retry: 900001 input tokens are more than the approved maximum"):
        protocol.freeze(ws)
    counts_with(ws, lambda r, n: n)
    protocol.freeze(ws)


def test_limits_at_the_boundary():
    choice = {"max_input_tokens": 922_000, "context_window": 1_050_000}
    assert tokens.limit_problem(922_000, choice, 128_000) is None
    assert "approved maximum" in tokens.limit_problem(922_001, choice, 1)
    assert "context window" in tokens.limit_problem(922_000, choice, 128_001)


@pytest.mark.parametrize("change", ["model", "effort", "truncation", "text"])
def test_old_counts_are_not_used_after_a_change(tmp_path, change, monkeypatch):
    ws = workspace(tmp_path, frozen=False)
    checked(ws)
    assert not tokens.problems(ws, tokens.texts(ws, load_pairs()))
    a = read_json(ws.configs / "group_approval.json")
    if change == "model":
        a["choices"]["anthropic"]["model_version"] = "synthetic-other"
    elif change == "effort":
        a["choices"]["anthropic"]["effort"] = "high"
    elif change == "truncation":
        a["choices"]["truncation_max_source_chars"] = 100_000
    write_json(ws.configs / "group_approval.json", a)
    pairs = load_pairs()
    if change == "text":
        pairs["tr-pr7018-is6589"]["issue_title"] += " "
    missing = {"model": 1164, "effort": 1164, "truncation": 11 * 6, "text": 6}[change]
    assert tokens.problems(ws, tokens.texts(ws, pairs))[0].startswith(f"{missing} of 1164 texts have no token count")


def test_reservation_covers_cache_writes_long_context_and_the_margin():
    p = {"input": 2.0, "cached_input": 0.1, "cache_write": 2.5, "output": 10.0, "long_context_above": 272000, "long_input_factor": 2, "long_output_factor": 1.5}
    assert protocol.reservation(p, 1000, 100) == pytest.approx((1000 * 2.5 + 100 * 10) / 1e6)
    assert protocol.reservation(p, 300_000, 1000) == pytest.approx((300_000 * 5 + 1000 * 15) / 1e6)
    rule = Workspace().config()["token_budget"]
    assert tokens.reserved_tokens(271_000, rule) > 272_000  # near the price limit, the higher price is reserved
    assert protocol.reservation(p, 200_000, 32_000) >= protocol.price_of(p, 200_000, 32_000, 50_000, 100_000)


def test_preflight_names_what_is_missing_and_uses_the_account_limits(tmp_path, monkeypatch):
    ws = workspace(tmp_path, frozen=False)
    monkeypatch.delenv("SYNTHETIC_KEY", raising=False)
    state = lambda r: {c["item"]: c["state"] for c in r["checklist"]}  # noqa: E731
    before = preflight.check(ws)
    assert not before["ready"] and state(before)["API key"] == state(before)["exact model"] == state(before)["longest input fits the model"] == "OPEN"
    checked(ws)
    monkeypatch.setenv("SYNTHETIC_KEY", "secret-value")
    after = preflight.check(ws, rpm=100, tpm=1_000_000)
    s = state(after)
    assert s["API key"] == s["exact model"] == s["longest input fits the model"] == s["input tokens per minute"] == "ok"
    assert s["API credit and billing limit"] == "YOU MUST CHECK" and "secret-value" not in json.dumps(after)
    assert state(preflight.check(ws, tpm=100_000))["input tokens per minute"] == "OPEN"  # one request is larger than a whole minute


# ---------- final status ----------

@pytest.mark.parametrize("text,refused,complete,status", [
    ('{"label": "Exact"}', False, True, "answered"), ('{"label": "Exact"}', True, True, "refused"), ('{"label": "Exact"}', True, False, "refused"),
    ('{"label": "Exact"}', False, False, "incomplete"), ('{"label": "ABSTAIN"}', False, True, "abstained"), ('{"label": "ABSTAIN"}', True, False, "refused"),
    ("", False, False, "incomplete"), ("", False, True, "rejected"), ("I cannot help", False, True, "rejected"), ("", True, False, "refused")])
def test_the_provider_status_comes_before_the_text(text, refused, complete, status):
    assert final_status(text, refused, complete, False)[0] == status
    sent = text_for_importer(text, refused, complete, "reason")
    assert parse_response(sent, "json", False).status == IMPORTED_AS[status]
    assert sent == text if complete and not refused else json.loads(sent)["provider_text"] == text

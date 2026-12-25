"""Fast tests of the released code and data. Run:  python -m pytest tests"""
from __future__ import annotations

import ast
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import llm_runs  # noqa: E402
from src.common.compare import same_csv  # noqa: E402
from src.common.inference import cell_indicators, holm, mcnemar_exact, permutation_test  # noqa: E402
from src.common.metrics import ABSTAIN, compute_metrics, macro_f1  # noqa: E402
from src.common.project import CLASSES, CONDITIONS, PROMPTS, PROVIDERS, sha256_file  # noqa: E402
from src.common.response_parser import parse_response  # noqa: E402


def random_labels(seed: int, n: int = 194):
    rng = np.random.default_rng(seed)
    return rng.choice(CLASSES, n, p=[0.68, 0.13, 0.17, 0.02]), rng.choice(CLASSES, n)


# ---------- metrics and tests ----------
@pytest.mark.parametrize("seed", range(5))
def test_macro_f1_equals_scikit_learn(seed):
    y, p = random_labels(seed)
    assert macro_f1(y, p) == pytest.approx(f1_score(y, p, labels=CLASSES, average="macro", zero_division=0))


def test_abstention_counts_as_wrong_and_belongs_to_no_class():
    m = compute_metrics(["Exact", "Missing"], [ABSTAIN, "Missing"])
    assert m["accuracy"] == 0.5 and m["n_uncovered"] == 1 and m["recall[Exact]"] == 0


@pytest.mark.parametrize("b,c", [(14, 7), (5, 11), (0, 0), (25, 6), (1, 7)])
def test_mcnemar_equals_the_exact_binomial_test(b, c):
    first = np.r_[np.ones(b, bool), np.zeros(c, bool), np.ones(10, bool)]
    second = np.r_[np.zeros(b, bool), np.ones(c, bool), np.ones(10, bool)]
    expected = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    assert mcnemar_exact(first, second) == (b, c, pytest.approx(expected))


def test_holm_known_example():
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_permutation_test_of_equal_systems_gives_one():
    y, p = random_labels(1)
    a = cell_indicators(y, p)
    assert permutation_test(a, a, 200, 1) == (0.0, 1.0)


# ---------- answers ----------
@pytest.mark.parametrize("text,status,label", [
    ('{"label": "Exact"}', "answered", "Exact"),
    ('```json\n{"label": "Missing and Tangling"}\n```', "answered", "Missing and Tangling"),
    ('{"label": "Exact", "label": "Missing"}', "rejected", ABSTAIN),
    ('{"requirements_missing": true, "unrelated_changes": false, "label": "Exact"}', "rejected", ABSTAIN),
    ("I think it is Exact", "rejected", ABSTAIN), ("", "rejected", ABSTAIN)])
def test_answers_are_never_repaired_or_guessed(text, status, label):
    p = parse_response(text, "json", require_decisions=False)
    assert (p.status, p.label) == (status, label)


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_archived_run(provider, condition):
    """Labels, sent texts and costs are derived again and equal the archive."""
    run = llm_runs.load_run(provider, condition)
    assert len(run) == run.pair_id.nunique() == 194 and set(run.outcome) == {"answered"}


def test_a_changed_input_is_noticed(monkeypatch):
    changed = {k: dict(v) for k, v in llm_runs.pairs().items()}
    changed["tr-pr598-is566"]["pr_title"] += " "
    monkeypatch.setattr(llm_runs, "pairs", lambda: changed)
    with pytest.raises(RuntimeError, match="differs from the text that was sent"):
        llm_runs.parse_run("gpt", "minimal")


def test_prompts_have_the_registered_hashes():
    registered = json.loads((ROOT / "configs/models/shared_protocol.json").read_text(encoding="utf-8"))["prompt_sha256"]
    assert {p.stem: sha256_file(p) for p in PROMPTS.glob("*.txt")} == registered
    for name in ("claude", "gpt"):
        assert json.loads((ROOT / f"documentation/records/{name}_registration.json").read_text(encoding="utf-8"))["prompt_sha256"] == registered


# ---------- comparison ----------
def test_the_comparison_finds_a_changed_number(tmp_path):
    old = ROOT / "verification/expected/results/rq1/llm/llm_metrics.csv"
    d = pd.read_csv(old)
    d.to_csv(tmp_path / "same.csv", index=False)
    d.loc[0, "macro_f1"] += 0.001
    d.to_csv(tmp_path / "other.csv", index=False)
    assert same_csv(tmp_path / "same.csv", old) == "" and "macro_f1" in same_csv(tmp_path / "other.csv", old)


# ---------- offline and safety ----------
def test_offline_mode_blocks_the_network_and_removes_keys():
    code = ("import os, socket\nfrom src.common.offline import enforce_offline\nprint(enforce_offline())\nassert 'OPENAI_API_KEY' not in os.environ\n"
            "for f in (lambda: socket.create_connection(('example.com', 443), 2), lambda: socket.socket().connect(('192.0.2.1', 443))):\n"
            "    try:\n        f()\n    except RuntimeError as e:\n        assert 'blocked' in str(e)\n    else:\n        raise SystemExit('not blocked')\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**os.environ, "OPENAI_API_KEY": "dummy", "PYTHONPATH": str(ROOT)}, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "OPENAI_API_KEY" in r.stdout and "dummy" not in r.stdout


def test_offline_code_imports_no_provider_or_http_client():
    banned = {"openai", "anthropic", "requests", "httpx", "urllib", "http", "aiohttp"}
    for f in [*(ROOT / "src").rglob("*.py"), *(ROOT / "scripts").glob("*.py"), *(ROOT / "verification").glob("*.py")]:
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            assert not {n.split(".")[0] for n in names} & banned, f


@pytest.mark.parametrize("provider", ["claude", "gpt"])
def test_the_paid_package_is_the_original_and_starts_nothing(provider, tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/prepare_regeneration.py"), "--provider", provider, "--out", str(tmp_path / "run")], capture_output=True, text=True)
    assert r.returncode == 0 and "identical to the original package" in r.stdout, r.stderr
    assert not (tmp_path / "run" / ".env").exists() and not (tmp_path / "run" / "runs").exists()


def test_manifest_lists_the_released_files():
    with open(ROOT / "ARTIFACT_MANIFEST.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    changed = [r["path"] for r in rows if not (ROOT / r["path"]).exists() or (not r["regenerated_by"] and sha256_file(ROOT / r["path"]) != r["sha256"])]
    assert rows and not changed

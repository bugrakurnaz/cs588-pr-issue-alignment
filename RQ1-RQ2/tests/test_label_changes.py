import json
import random
import sys
from itertools import product
from pathlib import Path
from statistics import median

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.compare import same_csv
from src.common.llm_runs import pairs
from src.common.project import CLASSES, CONDITIONS, RQ2_RESULTS
from src.rq2 import label_changes, label_changes_figure

STEPS = [("minimal", "rubric"), ("rubric", "decomposed"), ("minimal", "decomposed")]
MODELS = {"model-a": (0.62, 0.14, 0.11), "model-b": (0.58, 0.10, 0.13)}
NOT_ANSWERED = {("model-b", 5, "decomposed"), ("model-b", 9, "minimal"), ("model-b", 10, "minimal")}


def answer(label):
    evidence = {
        "covered_requirements": ["Adds `foo_bar` with {all} options"],
        "missing_requirements": ["No test for {edge} cases"] if "Missing" in label else [],
        "unrelated_change_evidence": ["src/a_b.py: renames ^"] if "Tangling" in label else [],
        "label": label,
    }
    text = json.dumps(evidence)
    return f"```json\n{text}\n```" if len(label) > 5 else text


def frame(given):
    return pd.DataFrame.from_dict(given, orient="index", columns=CONDITIONS)


def analyse(given, truth):
    answers = {m: {p: answer(row["decomposed"] or "Exact") for p, row in rows.items()} for m, rows in given.items()}
    return label_changes.analyse({m: frame(rows) for m, rows in given.items()}, answers, pd.Series(truth))


@pytest.fixture(scope="module")
def truth():
    rng = random.Random(7)
    return {pair_id: rng.choices(CLASSES, [10, 5, 3, 2])[0] for pair_id in pairs()}


@pytest.fixture(scope="module")
def given(truth):
    labels = {}
    for model, (correct, second, third) in MODELS.items():
        rng, labels[model] = random.Random(model), {}
        for i, (pair_id, right) in enumerate(truth.items()):
            row = [right if rng.random() < correct else rng.choice(CLASSES)]
            row.append(rng.choice(CLASSES) if rng.random() < second else row[0])
            row.append(rng.choice(CLASSES) if rng.random() < third else row[1])
            labels[model][pair_id] = {c: None if (model, i, c) in NOT_ANSWERED else x for c, x in zip(CONDITIONS, row)}
    return labels


@pytest.fixture(scope="module")
def tables(given, truth):
    return analyse(given, truth)


def complete(labels):
    return {p: row for p, row in labels.items() if None not in row.values()}


def changed(labels):
    return {p for p, row in complete(labels).items() if len(set(row.values())) > 1}


@pytest.mark.parametrize("model", MODELS)
def test_overview(tables, given, model):
    row, full = tables["overview"].set_index("model_version").loc[model], complete(given[model])
    kinds = [len(set(labels.values())) for labels in full.values()]
    assert (row.pairs, row.labelled_by_all_prompts) == (194, len(full))
    assert (row.stable, row.two_labels, row.three_labels) == (kinds.count(1), kinds.count(2), kinds.count(3))
    assert row.changed == len(changed(given[model])) == row.two_labels + row.three_labels > 0
    assert row.wilson_low < row.share_changed < row.wilson_high
    for condition in CONDITIONS:
        a, b = (other for other in CONDITIONS if other != condition)
        assert row[f"only_{condition}_differs"] == sum(x[a] == x[b] != x[condition] for x in full.values())


@pytest.mark.parametrize("model,step", list(product(MODELS, STEPS)))
def test_steps_and_moves(tables, given, truth, model, step):
    a, b = step
    row = tables["steps"].set_index(["model_version", "from_condition", "to_condition"]).loc[(model, a, b)]
    keys = ["model_version", "from_condition", "to_condition", "from_label", "to_label"]
    moves = tables["moves"].set_index(keys).pairs
    both = {p: (labels[a], labels[b]) for p, labels in given[model].items() if labels[a] and labels[b]}
    right = {p: (x == truth[p], y == truth[p]) for p, (x, y) in both.items()}
    flips = [(("Missing" in x) != ("Missing" in y), ("Tangling" in x) != ("Tangling" in y)) for x, y in both.values()]
    assert (row.pairs, row.changed) == (len(both), sum(x != y for x, y in both.values()))
    assert row.only_missing_decision == flips.count((True, False))
    assert row.only_unrelated_decision == flips.count((False, True))
    assert row.both_decisions == flips.count((True, True))
    assert row.wrong_to_correct == list(right.values()).count((False, True))
    assert row.correct_to_wrong == list(right.values()).count((True, False))
    assert row.changed_but_still_wrong == sum(both[p][0] != both[p][1] and not any(right[p]) for p in both)
    assert row.unchanged_correct == list(right.values()).count((True, True))
    assert row.unchanged_wrong == sum(both[p][0] == both[p][1] and not any(right[p]) for p in both)
    for x, y in product(CLASSES, CLASSES):
        assert moves[(model, a, b, x, y)] == list(both.values()).count((x, y))


@pytest.mark.parametrize("model", MODELS)
def test_classes_accuracy_and_sizes(tables, given, truth, model):
    moving, full = changed(given[model]), complete(given[model])
    classes = tables["classes"].set_index(["model_version", "true_label"])
    for label in CLASSES:
        ids = [p for p in full if truth[p] == label]
        assert tuple(classes.loc[(model, label)][["pairs", "changed"]]) == (len(ids), len(moving.intersection(ids)))
    accuracy = tables["accuracy"].set_index(["model_version", "group", "condition"])
    sizes = tables["sizes"].set_index(["model_version", "group"])
    for group, ids in (("stable", set(full) - moving), ("changed", moving)):
        for condition in CONDITIONS:
            right = sum(full[p][condition] == truth[p] for p in ids)
            row = accuracy.loc[(model, group, condition)]
            assert (row.pairs, row.correct, row.accuracy) == (len(ids), right, pytest.approx(right / len(ids)))
        assert sizes.loc[(model, group)].median_diff_characters == median(len(pairs()[p]["diff"]) for p in ids)


def test_both_models_together(tables, given):
    a, b = given.values()
    ids = set(complete(a)) & set(complete(b))
    x, y, row = changed(a) & ids, changed(b) & ids, tables["overlap"].iloc[0]
    assert (row.first_model, row.second_model, row.pairs) == (*MODELS, len(ids))
    assert (row.changed_in_both, row.stable_in_both) == (len(x & y), len(ids - x - y))
    assert (row.changed_in_first_only, row.changed_in_second_only) == (len(x - y), len(y - x))
    agreement = tables["agreement"].set_index("condition")
    for condition in CONDITIONS:
        both = [(a[p][condition], b[p][condition]) for p in a if a[p][condition] and b[p][condition]]
        same = sum(first == second for first, second in both) / len(both)
        first, second = zip(*both)
        chance = sum(first.count(label) * second.count(label) for label in CLASSES) / len(both) ** 2
        assert agreement.share[condition] == pytest.approx(same)
        assert agreement.kappa[condition] == pytest.approx((same - chance) / (1 - chance))


def test_list_of_changed_pairs(tables, given, truth):
    listed = tables["pairs"].set_index(["model_version", "pair_id"])
    assert set(listed.index) == {(model, p) for model in MODELS for p in changed(given[model])}
    words = {(1, 1): "correct at both ends", (0, 0): "wrong at both ends"}
    words |= {(1, 0): "correct to wrong", (0, 1): "wrong to correct"}
    for (model, pair_id), row in listed.iterrows():
        labels = given[model][pair_id]
        assert row.true_label == truth[pair_id] and dict(row[CONDITIONS]) == labels
        assert row.minimal_to_decomposed == words[tuple(labels[c] == truth[pair_id] for c in ("minimal", "decomposed"))]
        assert row.pr_url.endswith(f"/pull/{pairs()[pair_id]['pr_number']}")
        assert row.issue_url.endswith(f"/issues/{pairs()[pair_id]['issue_number']}")
        assert ("Missing: No test for {edge} cases" in row.reasons_with_decomposed) == (
            "Missing" in labels["decomposed"]
        )
        assert ("Unrelated: src/a_b.py" in row.reasons_with_decomposed) == ("Tangling" in labels["decomposed"])


def test_no_changed_pair_and_one_changed_pair(truth):
    given = {model: {p: dict.fromkeys(CONDITIONS, label) for p, label in truth.items()} for model in MODELS}
    none = analyse(given, truth)
    assert list(none["overview"].changed) == [0, 0] and none["pairs"].empty
    pair_id = next(p for p, label in truth.items() if label == "Exact")
    given["model-a"][pair_id]["rubric"] = "Missing"
    one = analyse(given, truth)
    assert list(one["overview"].changed) == [1, 0] and list(one["overview"].only_rubric_differs) == [1, 0]
    assert list(one["pairs"].pair_id) == [pair_id]
    assert one["pairs"].iloc[0].minimal_to_decomposed == "correct at both ends"
    assert one["pairs"].iloc[0].reasons_with_decomposed == "nothing missing, nothing unrelated"


def test_archived_answers_agree_with_the_prompt_comparisons():
    tables = label_changes.analyse(*label_changes.archived())
    assert dict(zip(tables["overview"].model_version, tables["overview"].changed)) == {
        "claude-sonnet-5-6": 29,
        "gpt-6.1-sol": 45,
    }
    tests = pd.read_csv(ROOT / "verification/expected/results/rq2/rq2_prompt_comparisons.csv")
    tests = tests[tests.subset == "all_pairs"].set_index(["model_version", "contrast"])
    assert len(tables["steps"]) == len(tests) == 6
    for row in tables["steps"].itertuples():
        other = tests.loc[(row.model_version, f"{row.to_condition} - {row.from_condition}")]
        assert (row.wrong_to_correct, row.correct_to_wrong) == (other.only_first_correct, other.only_second_correct)


def test_the_command_writes_the_released_files(tmp_path, monkeypatch):
    monkeypatch.setattr(label_changes, "RQ2_RESULTS", tmp_path)
    monkeypatch.setattr(label_changes_figure, "FIGURES", tmp_path)
    label_changes.main()
    released = sorted(RQ2_RESULTS.glob("rq2_label_changes_*.csv"))
    assert len(released) == 9 == len(list(tmp_path.glob("*.csv")))
    assert not [p.name for p in released if same_csv(tmp_path / p.name, p)]
    assert {p.name for p in tmp_path.glob("rq2_label_changes.*")} == {"rq2_label_changes.pdf", "rq2_label_changes.png"}

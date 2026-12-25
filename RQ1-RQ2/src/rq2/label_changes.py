import json
from itertools import product

import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score

from src.common.llm_runs import load_all, pairs, read_responses
from src.common.project import CLASSES, CONDITIONS, PROVIDERS, RQ2_RESULTS
from src.common.response_parser import IMPLIED
from src.rq1.splits import load_labels_and_groups
from src.rq2 import label_changes_figure

STEPS = [("minimal", "rubric"), ("rubric", "decomposed"), ("minimal", "decomposed")]
DECISIONS = {label: decisions for decisions, label in IMPLIED.items()}
REASONS = {"missing_requirements": "Missing", "unrelated_change_evidence": "Unrelated"}
EFFECTS = {
    (True, True): "correct at both ends",
    (True, False): "correct to wrong",
    (False, True): "wrong to correct",
    (False, False): "wrong at both ends",
}


def share_changed(k, n):
    interval = binomtest(k, n).proportion_ci(method="wilson")
    return {"share_changed": k / n, "wilson_low": interval.low, "wilson_high": interval.high}


def groups_of(labels):
    full = labels.dropna()
    changed = full.nunique(axis=1) > 1
    return {"stable": full.index[~changed], "changed": full.index[changed]}


def overview_rows(labels, truth):
    full = labels.dropna()
    kinds = full.nunique(axis=1)
    changed = int((kinds > 1).sum())
    row = {
        "pairs": len(labels),
        "labelled_by_all_prompts": len(full),
        "stable": len(full) - changed,
        "changed": changed,
        "two_labels": int((kinds == 2).sum()),
        "three_labels": int((kinds == 3).sum()),
        **share_changed(changed, len(full)),
    }
    for condition in CONDITIONS:
        first, second = (full[other] for other in CONDITIONS if other != condition)
        row[f"only_{condition}_differs"] = int(((first == second) & (full[condition] != first)).sum())
    return [row]


def step_rows(labels, truth):
    rows = []
    for a, b in STEPS:
        t = labels[[a, b]].dropna()
        y = truth.loc[t.index]
        before, after, same = t[a] == y, t[b] == y, t[a] == t[b]
        flips = [tuple(i != j for i, j in zip(DECISIONS[x], DECISIONS[z])) for x, z in t[~same].itertuples(index=False)]
        rows.append(
            {
                "from_condition": a,
                "to_condition": b,
                "pairs": len(t),
                "changed": len(flips),
                **share_changed(len(flips), len(t)),
                "only_missing_decision": flips.count((True, False)),
                "only_unrelated_decision": flips.count((False, True)),
                "both_decisions": flips.count((True, True)),
                "wrong_to_correct": int((~before & after).sum()),
                "correct_to_wrong": int((before & ~after).sum()),
                "changed_but_still_wrong": int((~same & ~before & ~after).sum()),
                "unchanged_correct": int((same & before).sum()),
                "unchanged_wrong": int((same & ~before).sum()),
            }
        )
    return rows


def move_rows(labels, truth):
    rows = []
    for (a, b), x, y in product(STEPS, CLASSES, CLASSES):
        moved = int(((labels[a] == x) & (labels[b] == y)).sum())
        rows.append({"from_condition": a, "to_condition": b, "from_label": x, "to_label": y, "pairs": moved})
    return rows


def class_rows(labels, truth):
    groups = groups_of(labels)
    count = {name: truth.loc[ids].value_counts().reindex(CLASSES, fill_value=0) for name, ids in groups.items()}
    total = count["stable"] + count["changed"]
    share = count["changed"] / total
    return [
        {"true_label": c, "pairs": int(total[c]), "changed": int(count["changed"][c]), "share_changed": share[c]}
        for c in CLASSES
    ]


def accuracy_rows(labels, truth):
    rows = []
    for (group, ids), condition in product(groups_of(labels).items(), CONDITIONS):
        right = labels.loc[ids, condition] == truth.loc[ids]
        row = {"group": group, "condition": condition, "pairs": len(ids)}
        rows.append(row | {"correct": int(right.sum()), "accuracy": right.mean()})
    return rows


def size_rows(labels, truth):
    sizes = {
        pair_id: {
            "median_diff_characters": len(pair["diff"]),
            "median_changed_files": len(pair["changed_paths"]),
            "median_issue_characters": len(pair["issue_title"]) + len(pair["issue_body"]),
        }
        for pair_id, pair in pairs().items()
    }
    size = pd.DataFrame.from_dict(sizes, orient="index")
    return [{"group": g, "pairs": len(ids), **size.loc[ids].median()} for g, ids in groups_of(labels).items()]


def reasons_in(answer):
    evidence = json.loads(answer[answer.index("{") : answer.rindex("}") + 1])
    found = [f"{title}: {item}" for key, title in REASONS.items() for item in evidence.get(key) or []]
    return "\n".join(found) or "nothing missing, nothing unrelated"


def pair_rows(labels, truth, answers):
    rows = []
    for pair_id in groups_of(labels)["changed"]:
        pair, given, right = pairs()[pair_id], labels.loc[pair_id], truth[pair_id]
        rows.append(
            {
                "pair_id": pair_id,
                "pr_url": f"https://github.com/{pair['repo']}/pull/{pair['pr_number']}",
                "issue_url": f"https://github.com/{pair['repo']}/issues/{pair['issue_number']}",
                "pr_title": pair["pr_title"].strip(),
                "issue_title": pair["issue_title"].strip(),
                "true_label": right,
                **given,
                "minimal_to_decomposed": EFFECTS[given["minimal"] == right, given["decomposed"] == right],
                "reasons_with_decomposed": reasons_in(answers[pair_id]),
            }
        )
    return rows


def overlap_row(first, second):
    ids = first.dropna().index.intersection(second.dropna().index)
    a, b = (ids.isin(groups_of(labels)["changed"]) for labels in (first, second))
    return {
        "pairs": len(ids),
        "changed_in_both": int((a & b).sum()),
        "changed_in_first_only": int((a & ~b).sum()),
        "changed_in_second_only": int((~a & b).sum()),
        "stable_in_both": int((~a & ~b).sum()),
        "expected_in_both_if_independent": a.sum() * b.sum() / len(ids),
    }


def agreement_rows(first, second):
    rows = []
    for condition in CONDITIONS:
        t = pd.DataFrame({"a": first[condition], "b": second[condition]}).dropna()
        same = t.a == t.b
        row = {"condition": condition, "pairs": len(t), "same_label": int(same.sum()), "share": same.mean()}
        rows.append(row | {"kappa": cohen_kappa_score(t.a, t.b, labels=CLASSES)})
    return rows


def analyse(labels, answers, truth):
    def table(rows, **more):
        return pd.DataFrame(
            [
                {"model_version": model, **row}
                for model, given in labels.items()
                for row in rows(given, truth, **{name: values[model] for name, values in more.items()})
            ]
        )

    models = dict(zip(("first_model", "second_model"), labels))
    return {
        "overview": table(overview_rows),
        "steps": table(step_rows),
        "moves": table(move_rows),
        "classes": table(class_rows),
        "accuracy": table(accuracy_rows),
        "sizes": table(size_rows),
        "pairs": table(pair_rows, answers=answers),
        "overlap": pd.DataFrame([{**models, **overlap_row(*labels.values())}]),
        "agreement": pd.DataFrame([{**models, **row} for row in agreement_rows(*labels.values())]),
    }


def archived():
    runs = load_all()
    labels = {
        model: run.pivot(index="pair_id", columns="condition", values="label")[CONDITIONS].where(
            lambda t: t.isin(CLASSES)
        )
        for model, run in runs.groupby("model_version", sort=False)
    }
    answers = {model: {} for model in labels}
    for provider in PROVIDERS:
        for answer in read_responses(provider, "decomposed"):
            answers[answer["model_version"]][answer["pair_id"]] = answer["raw_response"]
    ids, y, _ = load_labels_and_groups()
    return labels, answers, pd.Series(y, index=ids)


def main():
    tables = analyse(*archived())
    RQ2_RESULTS.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        path = RQ2_RESULTS / f"rq2_label_changes_{name}.csv"
        table.to_csv(path, index=False, lineterminator="\n", float_format="%.6f")
    label_changes_figure.draw(tables["moves"])
    columns = ["model_version", "from_condition", "to_condition", "changed", "correct_to_wrong", "wrong_to_correct"]
    print(tables["steps"][columns].to_string(index=False))


if __name__ == "__main__":
    main()

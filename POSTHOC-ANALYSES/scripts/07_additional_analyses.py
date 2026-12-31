"""Further post hoc analyses of the archived data. Nothing here was planned before the results were known.

1. Baseline repetitions: is the Tangling result of LR in the primary repetition typical?
2. Archived answers of the earlier models (Isik et al.) on the same 194 pairs, four answers per pair and prompt. Historical context only.
3. RQ3 with one rater for both groups: the archived Claude Sonnet 5.5 assessments. Exploratory.
4. RQ3 test outcomes, agent time and eligibility.
5. Flagged pairs and errors: flagged, false alarms, missed and wrong type.
6. Files changed by the human PR and by the GPT-6.1 Sol patch of the same issue.
"""
import argparse
import csv
import json
import os
import re
import zipfile
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score, f1_score

from common import CLASSES, CONDITIONS, DIMENSIONS, MODELS, PKG, folder, llm, reference, save, systems

RQ3 = folder("--rq3", "RQ3_PACKAGE", "data/labels")
p = argparse.ArgumentParser(add_help=False)
p.add_argument("--original")
ORIGINAL = p.parse_known_args()[0].original or os.environ.get("ORIGINAL_ZIP")
y, _ = reference()
S = systems(y.index)
f = lambda t, q, **k: f1_score(t, q, zero_division=0, **k)  # noqa: E731
dim = lambda s, d: s.isin(DIMENSIONS[d])  # noqa: E731
macro = lambda q, t=None: f(y.label if t is None else t, q, average="macro", labels=CLASSES)  # noqa: E731
name = lambda v: {"Tangling + Missing": "Missing and Tangling"}.get(v, v)  # noqa: E731

# 1
rows = []
for b, title in (("tfidf_logreg", "TF-IDF + LR"), ("tfidf_linsvm", "TF-IDF + SVM")):
    for i in range(10):
        q = pd.read_csv(PKG / f"predictions/baselines/{b}/oof_repeat{i}.csv").set_index("pair_id").predicted_label.reindex(y.index)
        rows.append(dict(system=title, repetition=i, primary=i == 0, macro_f1=macro(q), f1_class_missing=f(y.label == "Missing", q == "Missing"), f1_class_tangling=f(y.label == "Tangling", q == "Tangling"),
                         f1_missing_dimension=f(dim(y.label, "missing"), dim(q, "missing")), f1_tangling_dimension=f(dim(y.label, "tangling"), dim(q, "tangling"))))
r = save(rows, "baseline_repetitions_by_class.csv")
lr = r[r.system == "TF-IDF + LR"]
rows = []
for s in list(S)[3:]:
    for m, v in (("macro_f1", macro(S[s])), ("f1_class_tangling", f(y.label == "Tangling", S[s] == "Tangling")), ("f1_tangling_dimension", f(dim(y.label, "tangling"), dim(S[s], "tangling"))),
                 ("f1_missing_dimension", f(dim(y.label, "missing"), dim(S[s], "missing")))):
        rows.append(dict(system=s, metric=m, value=v, lr_primary=lr[m].iloc[0], lr_mean=lr[m].mean(), lr_sd=lr[m].std(), lr_min=lr[m].min(), lr_max=lr[m].max(), lr_repetitions_below_model=int((lr[m] < v).sum())))
print(save(rows, "llm_against_lr_repetitions.csv").round(3).to_string(index=False))

# 2
if ORIGINAL:
    z = zipfile.ZipFile(ORIGINAL)
    # the rows of the archived answers follow the rows of the original spreadsheet, and so does the released labels file
    order = json.loads(json.dumps(list(pd.read_csv(PKG / "data/processed/labels.csv").pair_id)))
    truth = y.label.reindex(order)

    def parse(text):
        hit = re.match(r"[\W_]*(?:label\W+)?(missing and tangling|exact|missing|tangling)\b", text, re.I)
        return hit and next(c for c in CLASSES if c.lower() == hit.group(1).lower())
    rows, detail = [], []
    for file, title in (("Meta-Llama-405B", "Llama-3.1-405B"), ("Meta-Llama-70B", "Llama-3.1-70B"), ("gpt4o", "GPT-4o"), ("gpt4o-mini", "GPT-4o mini")):
        data = json.loads(z.read(f"final_rep_pack/model_outputs/{file}-responses-with-predictions.json"))
        for prompt, runs in data.items():
            A = pd.DataFrame({k: pd.Series({x["index"]: parse(x["response"]) for x in v}) for k, v in runs.items() if k.startswith("iteration")})
            final = A.apply(lambda a: Counter(a.dropna()).most_common(1)[0][0], axis=1)  # majority of four, first seen wins a tie, as in the original study
            t = truth.iloc[A.index]
            t.index = A.index
            single = [macro(A[c].fillna("none"), t) for c in A]
            rows.append(dict(model=title, prompt=prompt, pairs=len(A), macro_f1_majority=macro(final, t), accuracy_majority=(final == t).mean(), f1_missing=f(t == "Missing", final == "Missing"), f1_tangling=f(t == "Tangling", final == "Tangling"),
                             misaligned_f1=f(t != "Exact", final != "Exact"), macro_f1_single_min=min(single), macro_f1_single_max=max(single), macro_f1_single_sd=float(np.std(single, ddof=1)),
                             pairs_with_changing_label=int((A.nunique(axis=1) > 1).sum()), unreadable_answers=int(A.isna().sum().sum())))
    print(save(rows, "historical_models_same_pairs.csv").round(3).to_string(index=False))

# 3
a = pd.read_csv(RQ3 / "results/automated-assessments.csv", encoding="utf-8-sig")
cond = {c: ("human" if "human" in c else "sol" if "sol" in c else "oss") for c in a.condition.unique()}
auto = a.assign(c=a.condition.map(cond)).pivot(index="case_id", columns="c", values="label").map(name)
table = pd.read_csv(RQ3 / "data/labels/paired-labels.csv", encoding="utf-8-sig").set_index("case_id")
manual = pd.DataFrame(dict(human=table.human_pr_final_label.map(name), sol=table.generated_pr_final_label.map(name)))
rng = np.random.default_rng(5892)
idx = rng.integers(0, 60, (10_000, 60))
rows = []
for source, L in (("human annotators (two teams)", manual), ("Claude Sonnet 5.5 (one rater)", auto.reindex(manual.index))):
    for end, hit in (("Exact", lambda s: s == "Exact"), ("any tangling", lambda s: s.str.contains("Tangling"))):
        h, s = hit(L.human).to_numpy(), hit(L.sol).to_numpy()
        d = s.astype(int) - h
        g, l = int((d > 0).sum()), int((d < 0).sum())
        lo, hi = np.percentile(100 * d[idx].mean(1), [2.5, 97.5])
        rows.append(dict(rater=source, outcome=end, human_prs=int(h.sum()), ai_prs=int(s.sum()), difference_pp=100 * d.mean(), ci_low=lo, ci_high=hi, only_ai=g, only_human=l, p_mcnemar=binomtest(g, g + l).pvalue))
t = pd.DataFrame(rows)
t["p_holm_within_rater"] = [min(1, max(2 * min(q), max(q)) if v == max(q) else 2 * v) for q in [list(t.p_mcnemar[i:i + 2]) for i in (0, 2)] for v in q]
print(save(t, "rq3_common_rater.csv").round(4).to_string(index=False))
rows = []
for g, title in (("human", "human-written PRs (labels of the original study)"), ("sol", "AI-generated PRs (labels of our team)")):
    m, q = manual[g], auto[g].reindex(manual.index)
    rows.append(dict(prs=title, cases=60, equal_labels=int((m == q).sum()), cohen_kappa=cohen_kappa_score(m, q), exact_manual=int((m == "Exact").sum()), exact_automated=int((q == "Exact").sum()),
                     exact_manual_but_not_automated=int(((m == "Exact") & (q != "Exact")).sum()), exact_automated_but_not_manual=int(((m != "Exact") & (q == "Exact")).sum())))
print(save(rows, "rq3_automated_against_manual.csv").round(3).to_string(index=False))

# 4
g = pd.read_csv(RQ3 / "results/generation-cases.csv", dtype=str, keep_default_na=False)
rows, times = [], []
for c, x in g.groupby("condition"):
    rec = x[x.regression_status == "checks_recorded"]
    same = rec.baseline_test_returncode == rec.candidate_test_returncode
    rows.append(dict(condition=c, tasks=len(x), nonempty=int((x.nonempty_patch == "True").sum()), with_matching_tests=len(rec), pass_before_and_after=int(((rec.baseline_test_returncode == "0") & (rec.candidate_test_returncode == "0")).sum()),
                     test_failures_before_and_after=int(((rec.baseline_test_returncode == "1") & same).sum()), not_runnable_before_and_after=int((~rec.baseline_test_returncode.isin(["0", "1"]) & same).sum()), exit_status_changed=int((~same).sum()),
                     no_matching_tests=int((x.regression_status == "no_matching_existing_tests").sum()), empty_patch=int((x.regression_status == "empty_patch").sum()), core_import_failures=int((x.import_returncode != "0").sum())))
    for k in ("cli_elapsed_seconds", "commands", "total_reported_tokens"):
        v = pd.to_numeric(x[k], errors="coerce").dropna()
        times.append(dict(condition=c, quantity=k, n=len(v), median=v.median(), q1=v.quantile(.25), q3=v.quantile(.75), maximum=v.max()))
print(save(rows, "rq3_test_outcomes.csv").T.to_string(), "\n", save(times, "rq3_agent_resources.csv").to_string(index=False))
frame = json.loads((RQ3 / "data/cohort/frame-audit.json").read_text(encoding="utf-8"))["records"]
out = [dict(pr=q["pr_id"], issue=q["issue_id"], label=q["final_label"], reason=q["eligibility_reason"]) for q in frame if not q["eligible"]]
print(save(out, "rq3_excluded_pairs.csv").to_string(index=False))

# 5
rows = []
for s, q in S.items():
    bad, flag = y.label != "Exact", q != "Exact"
    rows.append(dict(system=s, flagged=int(flag.sum()), false_alarms=int((flag & ~bad).sum()), misaligned_found=int((flag & bad).sum()), of_these_wrong_type=int((flag & bad & (q != y.label)).sum()), misaligned_missed=int((bad & ~flag).sum()),
                     wrong_labels=int((q != y.label).sum()), precision=(flag & bad).sum() / max(flag.sum(), 1), recall=(flag & bad).sum() / bad.sum()))
print(save(rows, "review_workload.csv").round(3).to_string(index=False))

# 6
diffs = {r["pair_id"]: next(v for k, v in r.items() if "diff" in k) for r in map(json.loads, (PKG / "data/processed/pairs_inputs.jsonl").read_text(encoding="utf-8").splitlines())}
files = lambda d: set(re.findall(r"^diff --git a/(\S+)", d, re.M))  # noqa: E731
rows = []
for c, q in table.iterrows():
    h = files(diffs[f"tr-pr{q.original_pr_id}-is{q.issue_id}"])
    s = files((RQ3 / f"data/generation/sol/{c}/implementation.patch").read_text(encoding="utf-8", errors="replace"))
    tests = {x for x in s if re.search(r"(^|/)tests?(/|_)", x)}
    rows.append(dict(case_id=c, human_label=manual.human[c], ai_label=manual.sol[c], human_files=len(h), ai_files=len(s), in_both=len(h & s), only_ai_not_test=len(s - h - tests), only_ai_test=len((s - h) & tests)))
t = save(rows, "rq3_changed_files.csv")
print(t[t.ai_label.str.contains("Tangling")].to_string(index=False), "\n", t[["human_files", "ai_files"]].describe().round(1).to_string())

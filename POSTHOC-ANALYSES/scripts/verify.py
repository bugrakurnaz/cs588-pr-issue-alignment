"""Independent check. Reads the raw answers and the original spreadsheet, shares no code with the other scripts, and uses scikit-learn.

    python scripts/verify.py --rq12 ../RQ1-RQ2 --rq3 ../RQ3
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, precision_score, recall_score

a = argparse.ArgumentParser()
a.add_argument("--rq12", required=True, type=Path)
a.add_argument("--rq3", required=True, type=Path)
a = a.parse_args()
OUT = Path(os.environ.get("POSTHOC_OUT", Path(__file__).resolve().parents[1] / "reproduced")) / "results"
read = lambda n: pd.read_csv(OUT / n)  # noqa: E731
C = ["Exact", "Missing", "Tangling", "Missing and Tangling"]
fails, n = [], 0


def same(what, x, z, tol=2e-6):
    global n
    n += 1
    if not (abs(float(x) - float(z)) <= tol):
        fails.append(f"{what}: {x} against {z}")


truth = {}
for r in openpyxl.load_workbook(a.rq12 / "data/original/Transformer_Labels.xlsx")["PR Issue Pairs"].iter_rows(min_row=2, max_row=195, values_only=True):
    p, i = str(r[0]).strip(), str(r[1]).strip()
    p, i = (i, p) if p in {"20055", "29475", "22222"} else (p, i)
    truth[f"tr-pr{p}-is{i}"] = str(r[9]).strip().capitalize().replace("tangling", "Tangling")
ids = list(truth)
t = np.array([truth[k] for k in ids])
P, use = {}, {}
for f, name in (("majority", "Majority class"), ("tfidf_logreg", "TF-IDF + LR"), ("tfidf_linsvm", "TF-IDF + SVM")):
    P[name] = pd.read_csv(a.rq12 / f"predictions/baselines/{f}/oof_repeat0.csv").set_index("pair_id").predicted_label[ids].to_numpy()
for f, name in (("claude", "Claude Sonnet 5.6"), ("gpt", "GPT-6.1 Sol")):
    for c in ("minimal", "rubric", "decomposed"):
        rec = [json.loads(x) for x in open(a.rq12 / f"predictions/{f}/{c}/responses.jsonl", encoding="utf-8") if x.strip()]
        lab = {r["pair_id"]: re.search(r'"label"\s*:\s*"([^"]+)"\s*}\s*$', r["raw_response"]).group(1) for r in rec}
        P[f"{name}, {c}"], use[name, c] = np.array([lab[k] for k in ids]), rec

m, wide, cls = read("dimension_metrics.csv").set_index(["dimension", "system"]), read("metrics_all_systems.csv").set_index("system"), read("per_class_all_systems.csv").set_index(["system", "label"])
ci = read("dimension_confidence_intervals.csv").set_index(["dimension", "system", "bootstrap", "metric"])
rng = np.random.default_rng(777)  # another seed: the limits must agree up to the simulation error
strata = [np.flatnonzero(t == c) for c in C]
idx = np.concatenate([s[rng.integers(0, len(s), (4000, len(s)))] for s in strata], 1)
worst = 0
for s, p in P.items():
    for d, word in (("missing", "Missing"), ("tangling", "Tangling")):
        y, q = np.array([word in x for x in t]), np.array([word in x for x in p])
        k = dict(zero_division=0)
        got = m.loc[(d, s)]
        for key, v in dict(precision=precision_score(y, q, **k), recall=recall_score(y, q, **k), f1=f1_score(y, q, **k), macro_f1=f1_score(y, q, average="macro", **k), accuracy=accuracy_score(y, q),
                           balanced_accuracy=balanced_accuracy_score(y, q), tn=confusion_matrix(y, q)[0, 0], fp=confusion_matrix(y, q)[0, 1], fn=confusion_matrix(y, q)[1, 0], tp=confusion_matrix(y, q)[1, 1]).items():
            same(f"{s} {d} {key}", got[key], v)
        Y, Q = y[idx], q[idx]
        den = Y.sum(1) + Q.sum(1)
        lim = np.percentile(2 * (Y & Q).sum(1) / den, [2.5, 97.5])
        c = ci.loc[(d, s, "pair_stratified", "f1")]
        worst = max(worst, abs(lim[0] - c.ci_low), abs(lim[1] - c.ci_high))
    k = dict(labels=C, zero_division=0)
    for key, v in dict(macro_f1=f1_score(t, p, average="macro", **k), weighted_f1=f1_score(t, p, average="weighted", **k), accuracy=accuracy_score(t, p), balanced_accuracy=balanced_accuracy_score(t, p),
                       misaligned_f1=f1_score(t != "Exact", p != "Exact", zero_division=0)).items():
        same(f"{s} {key}", wide.loc[s, key], v)
    for c, v in zip(C, f1_score(t, p, average=None, **k)):
        same(f"{s} F1 {c}", cls.loc[(s, c), "f1"], v)
n += 1
if worst > 0.02:
    fails.append(f"bootstrap limits differ by {worst}")

ch, cost, tests = read("prompt_changes.csv").set_index(["model", "first", "second"]), read("cost_and_latency.csv").set_index(["model", "condition"]), read("prompt_tests_consolidated.csv")
raw_p = []
for name, version in (("Claude Sonnet 5.6", "claude-sonnet-5-6"), ("GPT-6.1 Sol", "gpt-6.1-sol")):
    p = [P[f"{name}, {c}"] for c in ("minimal", "rubric", "decomposed")]
    same(f"{name} changed pairs", ch.loc[(name, "any", "any"), "changed"], sum(len(set(x)) > 1 for x in zip(*p)))
    vote = np.array([max(x, key=lambda k: (x.count(k), -x.index(k))) for x in map(list, zip(*p))])
    mv = read("prompt_majority_vote.csv").set_index("model").loc[name]
    same("majority vote macro-F1", mv.macro_f1, f1_score(t, vote, average="macro", labels=C, zero_division=0)), same("majority vote accuracy", mv.accuracy, accuracy_score(t, vote))
    for x, z, one, two in ((0, 1, "minimal", "rubric"), (0, 2, "minimal", "decomposed"), (1, 2, "rubric", "decomposed")):
        lost, won = int(((p[x] == t) & (p[z] != t)).sum()), int(((p[x] != t) & (p[z] == t)).sum())
        r = ch.loc[(name, one, two)]
        same("correct to incorrect", r.correct_to_incorrect, lost), same("incorrect to correct", r.incorrect_to_correct, won)
        same("between incorrect", r.between_incorrect, ((p[x] != p[z]) & (p[x] != t) & (p[z] != t)).sum())
        e = tests[(tests.model == version) & (tests.contrast == f"{two} - {one}")].iloc[0]
        q = binomtest(won, won + lost).pvalue
        raw_p.append((q, e.p_mcnemar_holm))
        same("McNemar", e.p_mcnemar, q)
        same("macro-F1 difference", e.macro_f1_difference, f1_score(t, p[z], average="macro", labels=C, zero_division=0) - f1_score(t, p[x], average="macro", labels=C, zero_division=0))
    for c in ("minimal", "rubric", "decomposed"):
        rec, r = use[name, c], cost.loc[(name, c)]
        price = (2, 10) if name.startswith("Claude") else (1, 5)  # USD for one million input and output tokens
        same("cost", r.cost_total_usd, sum(x["usage"]["input_tokens"] * price[0] + x["usage"]["output_tokens"] * price[1] for x in rec) / 1e6, 0.02)
        same("median latency", r.latency_median_s, np.median([x["latency_s"] for x in rec]))
        same("reasoning tokens", r.reasoning_tokens_total, sum(x["usage"]["reasoning_tokens"] for x in rec))
level = 0
for k, (q, h) in enumerate(sorted(raw_p)):
    level = max(level, min(1, (6 - k) * q))
    same("McNemar Holm", h, level)

v = json.loads((a.rq3 / "data/labels/initial-votes.json").read_text(encoding="utf-8"))["cases"]
codes = sorted({x[f"label_{i}"] for x in v for i in (1, 2)})
M = np.zeros((4, 4))  # coincidence matrix of Krippendorff's alpha, two votes per case
for x in v:
    i, j = codes.index(x["label_1"]), codes.index(x["label_2"])
    M[i, j] += 1
    M[j, i] += 1
N = M.sum()
alpha = 1 - (N - np.trace(M)) / ((N * N - (M.sum(0) ** 2).sum()) / (N - 1))
g = read("rq3_rater_agreement.csv").query("decision == 'four labels'").set_index("coefficient").estimate
chance = read("rq3_rater_agreement.csv").query("decision == 'four labels'").set_index("coefficient").chance_agreement
same("chance agreement of alpha", chance["krippendorff_alpha"], sum(k * (k - 1) for k in M.sum(0)) / (N * (N - 1)))
same("chance agreement of AC1", chance["gwet_ac1"], sum(k / N * (1 - k / N) for k in M.sum(0)) / 3)
same("Krippendorff alpha", g["krippendorff_alpha"], alpha), same("raw agreement", g["agreement"], 47 / 60)
same("Fleiss kappa", g["fleiss_kappa"], cohen_kappa_score([x["label_1"] for x in v] + [x["label_2"] for x in v], [x["label_2"] for x in v] + [x["label_1"] for x in v]))

# Robustness checks: another seed for the permutations, and direct counts for the rest
post, lr = read("dimension_tests_posthoc.csv").query("unit == 'pair' and metric == 'f1'").set_index(["dimension", "system"]), P["TF-IDF + LR"]
ps = []
for d, word in (("missing", "Missing"), ("tangling", "Tangling")):
    y, q0 = np.array([word in x for x in t]), np.array([word in x for x in lr])
    for s in [s for s in P if s.startswith(("Claude", "GPT"))]:
        q1 = np.array([word in x for x in P[s]])
        gap = lambda u, w: 2 * (u & y).sum(-1) / (u.sum(-1) + y.sum()) - 2 * (w & y).sum(-1) / (w.sum(-1) + y.sum())  # noqa: E731
        flip = rng.random((8000, len(t))) < 0.5
        pv = np.mean(np.abs(gap(np.where(flip, q0, q1), np.where(flip, q1, q0))) >= abs(gap(q1, q0)) - 1e-12)
        same(f"permutation p {d} {s}", post.loc[(d, s), "p"], pv, 0.025)
        ps.append((post.loc[(d, s), "p"], post.loc[(d, s), "p_holm"]))
level = 0
for k, (q, h) in enumerate(sorted(ps)):
    level = max(level, min(1, (12 - k) * q))
    same("permutation Holm", h, level, 1e-4)
fa = read("prompt_false_alarm_tests_posthoc.csv").set_index(["model", "contrast"])
for name in ("Claude Sonnet 5.6", "GPT-6.1 Sol"):
    for one, two in (("minimal", "rubric"), ("minimal", "decomposed"), ("rubric", "decomposed")):
        e = t == "Exact"
        new, gone = int((e & (P[f"{name}, {one}"] == "Exact") & (P[f"{name}, {two}"] != "Exact")).sum()), int((e & (P[f"{name}, {one}"] != "Exact") & (P[f"{name}, {two}"] == "Exact")).sum())
        same("false alarm McNemar", fa.loc[(name, f"{two} - {one}"), "p_mcnemar"], binomtest(new, new + gone).pvalue)
adj = read("rq3_adjudication_sensitivity.csv").set_index("outcome")
pl = pd.read_csv(a.rq3 / "data/labels/paired-labels.csv", encoding="utf-8-sig").set_index("case_id")
for end, hit in (("Exact", lambda s: s == "Exact"), ("any tangling", lambda s: "Tangling" in s)):
    h = pl.human_pr_final_label.map(hit)
    low, high = (100 * (sum(f(hit(x["label_1"]), hit(x["label_2"])) for x in v) - h.sum()) / 60 for f in (min, max))
    same("lowest resolution", adj.loc[end, "all_resolutions_min_pp"], low), same("highest resolution", adj.loc[end, "all_resolutions_max_pp"], high)
    pairs = [(hit(x["label_1"]), h[x["case_id"]]) for x in v if x["label_1"] == x["label_2"]]
    g, l = sum(x and not z for x, z in pairs), sum(z and not x for x, z in pairs)
    same("agreed cases p", adj.loc[end, "agreed_p"], binomtest(g, g + l).pvalue)
# Shares over the resolutions, without enumerating them: count the combinations by their four discordant numbers
state = {(0, 0, 0, 0): 1}  # (AI only, human only) for Exact, then for any tangling
for x in v:
    options, new = (["label_1"] if x["label_1"] == x["label_2"] else ["label_1", "label_2"]), {}
    hu = pl.human_pr_final_label[x["case_id"]]
    for s, ways in state.items():
        for o in options:
            u = x[o]
            step = (u == "Exact" != hu, hu == "Exact" != u, "Tangling" in u and "Tangling" not in hu, "Tangling" in hu and "Tangling" not in u)
            k = tuple(i + int(j) for i, j in zip(s, step))
            new[k] = new.get(k, 0) + ways
    state = new
total = sum(state.values())
same("number of resolutions", total, 8192)
raw, joint = [0, 0], [0, 0]
for (g1, l1, g2, l2), ways in state.items():
    q = [binomtest(g, g + l).pvalue if g + l else 1 for g, l in ((g1, l1), (g2, l2))]
    small = min(q)
    for i in (0, 1):
        raw[i] += ways * (q[i] < .05)
        joint[i] += ways * ((2 * small < .05) if q[i] == small else (max(2 * small, q[i]) < .05))
for i, end in enumerate(("Exact", "any tangling")):
    same("share of resolutions, unadjusted", adj.loc[end, "share_of_resolutions_p_below_005"], raw[i] / total)
    same("share of resolutions, Holm", adj.loc[end, "share_of_resolutions_p_holm_below_005"], joint[i] / total)

# Votes behind the agreement coefficients
problem = [x for x in v if (x["label_1"], x["label_2"]) != ("Exact", "Exact")]
table = read("rq3_vote_table.csv").set_index("first vote")
same("both votes Exact", table.loc["Exact", "Exact"], 60 - len(problem)), same("cases with a non-Exact vote", 16, len(problem))
same("agreement on a non-Exact label", sum(table.loc[c, c] for c in C[1:]), sum(x["label_1"] == x["label_2"] for x in problem))

# No pair of the class Missing and Tangling is found, so every resample gives an F1 of 0 and the bootstrap interval has no width
for s in P:
    hits = (t == C[3]) & (P[s] == C[3])
    same(f"{s} correct Missing and Tangling", hits.sum(), 0)

# LR repetitions, one rater for both groups, flagged pairs, changed files
reps = read("baseline_repetitions_by_class.csv").query("system == 'TF-IDF + LR'").set_index("repetition")
gain = read("llm_against_lr_repetitions.csv").set_index(["system", "metric"])
tang = []
for k in range(10):
    q = pd.read_csv(a.rq12 / f"predictions/baselines/tfidf_logreg/oof_repeat{k}.csv").set_index("pair_id").predicted_label.reindex(ids).to_numpy()
    tang.append(f1_score(t, q, average=None, labels=C, zero_division=0)[2])
    same("LR repetition macro-F1", reps.macro_f1[k], f1_score(t, q, average="macro", labels=C, zero_division=0)), same("LR repetition Tangling", reps.f1_class_tangling[k], tang[-1])
work = read("review_workload.csv").set_index("system")
for s in [s for s in P if s.startswith(("Claude", "GPT"))]:
    same("LR repetitions below", gain.loc[(s, "f1_class_tangling"), "lr_repetitions_below_model"], sum(x < f1_score(t, P[s], average=None, labels=C, zero_division=0)[2] for x in tang))
for s in P:
    m = confusion_matrix(t != "Exact", P[s] != "Exact")
    for k, x in zip(("false_alarms", "misaligned_missed", "misaligned_found"), (m[0, 1], m[1, 0], m[1, 1])):
        same(f"workload {k}", work.loc[s, k], x)
    same("wrong labels", work.loc[s, "wrong_labels"], (t != P[s]).sum())
au = pd.read_csv(a.rq3 / "results/automated-assessments.csv", encoding="utf-8-sig")
side = {w: au[au.condition.str.contains(w)].set_index("case_id").label for w in ("human", "sol")}
one = read("rq3_common_rater.csv").query("rater.str.startswith('Claude')").set_index("outcome")
for end, hit in (("Exact", lambda s: s == "Exact"), ("any tangling", lambda s: "Tangling" in s)):
    g = sum(hit(side["sol"][c]) and not hit(side["human"][c]) for c in pl.index)
    l = sum(hit(side["human"][c]) and not hit(side["sol"][c]) for c in pl.index)
    same("common rater difference", one.difference_pp[end], 100 * (g - l) / 60), same("common rater p", one.p_mcnemar[end], binomtest(g, g + l).pvalue)
same("automated equal human PRs", read("rq3_automated_against_manual.csv").equal_labels[0], sum(side["human"][c] == pl.human_pr_final_label[c] for c in pl.index))
z = read("rq3_changed_files.csv").set_index("case_id")
own = set(re.findall(r"^\+\+\+ b/(\S+)", (a.rq3 / "data/generation/sol/C026/implementation.patch").read_text(encoding="utf-8"), re.M))
theirs = next(json.loads(x) for x in open(a.rq12 / "data/processed/pairs_inputs.jsonl", encoding="utf-8") if '"tr-pr20043-is19959"' in x)
theirs = set(re.findall(r"^\+\+\+ b/(\S+)", next(w for k, w in theirs.items() if "diff" in k), re.M))
same("C026 files in both", z.in_both["C026"], len(own & theirs)), same("C026 human files", z.human_files["C026"], len(theirs)), same("C026 agent files", z.ai_files["C026"], len(own))
print(f"{n - len(fails)} of {n} checks passed. Largest difference of a bootstrap limit with another seed: {worst:.3f}")
print("\n".join(fails))
raise SystemExit(bool(fails))

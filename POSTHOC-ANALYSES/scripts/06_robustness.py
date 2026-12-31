"""Does the reading of the results survive dependencies, class imbalance and multiple comparisons?

Post hoc. The tests are a check on the wording of the paper and not confirmatory evidence.
Family 1: six configurations against TF-IDF + LR on two dimensions (12 comparisons), paired permutation of the two systems' answers,
          by pair and by whole dependency group, for F1 and for balanced accuracy. Holm within each metric and level.
Family 2: false alarms on the 132 Exact pairs, six prompt contrasts, exact McNemar with Holm.
RQ3:      the primary comparison under every possible decision of the 13 disagreements, and without them. For every combination of
          decisions, the p-values of the two outcomes are adjusted together with Holm, as in the primary analysis.
"""
import json
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from common import CONDITIONS, DIMENSIONS, MODELS, folder, llm, reference, save, systems

N, SEED = 20_000, 5891
RQ3 = folder("--rq3", "RQ3_PACKAGE", "data/labels")


def holm(p):
    """Holm-adjusted p-values of one family."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    out = np.empty(len(p))
    out[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    return out


y, group = reference()
S = systems(y.index)
LR = S["TF-IDF + LR"]
units = {"pair": np.arange(len(y)), "dependency_group": pd.factorize(group)[0]}
rng = np.random.default_rng(SEED)
swap = {u: rng.random((N, c.max() + 1)) < 0.5 for u, c in units.items()}


def stats(pos, n_pos, n_neg, tp, fp):
    return dict(f1=2 * tp / (n_pos + tp + fp), balanced_accuracy=(tp / n_pos + 1 - fp / n_neg) / 2)


rows = []
for dim, positive in DIMENSIONS.items():
    t = y.label.isin(positive).to_numpy()
    b = LR.isin(positive).to_numpy()
    for m in MODELS.values():
        for c in CONDITIONS:
            a = S[f"{m}, {c}"].isin(positive).to_numpy()
            for u, code in units.items():
                s = swap[u][:, code]
                x, z = np.where(s, b, a), np.where(s, a, b)
                f = lambda q: stats(t, t.sum(), (~t).sum(), (q & t).sum(-1), (q & ~t).sum(-1))  # noqa: E731
                obs, nul = (f(a), f(b)), (f(x), f(z))
                for k in ("f1", "balanced_accuracy"):
                    d = obs[0][k] - obs[1][k]
                    p = (1 + (np.abs(nul[0][k] - nul[1][k]) >= abs(d) - 1e-12).sum()) / (N + 1)
                    rows.append(dict(dimension=dim, system=f"{m}, {c}", baseline="TF-IDF + LR", unit=u, metric=k, difference=d, p=p))
d = pd.DataFrame(rows)
d["p_holm"] = d.groupby(["unit", "metric"]).p.transform(holm)
d["family_size"] = 12
print(save(d, "dimension_tests_posthoc.csv").round(4).to_string(index=False))

rows, exact = [], y.label.eq("Exact").to_numpy()
for k, m in MODELS.items():
    P = {c: llm(k, c).label.reindex(y.index).ne("Exact").to_numpy()[exact] for c in CONDITIONS}
    for a, b in (("rubric", "minimal"), ("decomposed", "minimal"), ("decomposed", "rubric")):
        new, gone = int((P[a] & ~P[b]).sum()), int((~P[a] & P[b]).sum())
        rows.append(dict(model=m, contrast=f"{a} - {b}", false_alarms_first=int(P[a].sum()), false_alarms_second=int(P[b].sum()), new=new, removed=gone, p_mcnemar=binomtest(new, new + gone).pvalue))
d = pd.DataFrame(rows)
d["p_holm"] = holm(d.p_mcnemar)
print(save(d, "prompt_false_alarm_tests_posthoc.csv").round(4).to_string(index=False))

name = lambda v: {"Tangling + Missing": "Missing and Tangling"}.get(v, v)  # noqa: E731
votes = {c["case_id"]: (name(c["label_1"]), name(c["label_2"])) for c in json.loads((RQ3 / "data/labels/initial-votes.json").read_text(encoding="utf-8"))["cases"]}
table = pd.read_csv(RQ3 / "data/labels/paired-labels.csv", encoding="utf-8-sig").set_index("case_id")
human = next(c for c in table if "human" in c.lower() and "label" in c.lower())
ai = table.generated_pr_final_label.map(name)
hum = table[human].map(name)
split = [c for c, (a, b) in votes.items() if a != b]
assert len(split) == 13
ENDPOINTS = {"Exact": lambda s: s == "Exact", "any tangling": lambda s: "Tangling" in s}
rows, every = [], {}
for end, hit in ENDPOINTS.items():
    h = hum.map(hit)

    def compare(labels, keep=None):
        a, b = labels.map(hit), h
        if keep is not None:
            a, b = a[keep], b[keep]
        g, l = int((a & ~b).sum()), int((~a & b).sum())
        return 100 * (a.mean() - b.mean()), (binomtest(g, g + l).pvalue if g + l else 1.0)
    base = compare(ai)
    res = []
    for pick in product((0, 1), repeat=13):
        L = ai.copy()
        for c, i in zip(split, pick):
            L[c] = votes[c][i]
        res.append(compare(L))
    res = every[end] = np.array(res)  # the same order of combinations for both outcomes
    out = compare(ai, [c for c in ai.index if c not in split])
    rows.append(dict(outcome=end, difference_pp=base[0], p_mcnemar=base[1], all_resolutions_min_pp=res[:, 0].min(), all_resolutions_max_pp=res[:, 0].max(), smallest_p=res[:, 1].min(), largest_p=res[:, 1].max(),
                     share_of_resolutions_p_below_005=(res[:, 1] < .05).mean(), agreed_cases_only=47, agreed_difference_pp=out[0], agreed_p=out[1]))
joint = np.array([holm(p) for p in zip(*(every[end][:, 1] for end in ENDPOINTS))])
d = pd.DataFrame(rows)
at = d.columns.get_loc("share_of_resolutions_p_below_005") + 1
d.insert(at, "share_of_resolutions_p_holm_below_005", (joint < .05).mean(0))
print(save(d, "rq3_adjudication_sensitivity.csv").T.to_string())

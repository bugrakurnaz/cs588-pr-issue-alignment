"""Chance-corrected agreement of the four RQ3 reviewers, from the 120 initial votes in the RQ3 directory of the group repository.

Each of the 60 cases has two votes, and each of the six reviewer pairs shares ten cases. No single pair of raters covers the sample, so
one Cohen's kappa for all cases does not apply. Krippendorff's alpha (nominal) allows different raters per case and is the main
coefficient here. Gwet's AC1 is added because Exact dominates: the chance agreement is then high for alpha and low for AC1, although both start from
the same observed agreement. Neither coefficient measures the agreement on non-Exact labels, which rq3_vote_table.csv shows.
Fleiss' kappa is added for comparison. Intervals: 10,000 bootstrap resamples of the cases. Reviewer names are not used, only the letters A to D.
"""
import json
import re
from itertools import combinations

import numpy as np
import openpyxl
import pandas as pd

from common import CLASSES, RESAMPLES, folder, percentile_ci, save

RQ3 = folder("--rq3", "RQ3_PACKAGE", "data/labels")
OLD = {"Tangling + Missing": "Missing and Tangling"}
label = lambda v: OLD.get(v, v)  # noqa: E731
votes = json.loads((RQ3 / "data/labels/initial-votes.json").read_text(encoding="utf-8"))["cases"]
final = pd.read_csv(RQ3 / "data/labels/paired-labels.csv", encoding="utf-8-sig").set_index("case_id").generated_pr_final_label.map(label)
decisions = json.loads((RQ3 / "data/labels/adjudications.json").read_text(encoding="utf-8"))["decisions"]

book = {}
for q in "ABCD":  # the structured votes must equal the workbooks that the reviewers filled in
    for r in openpyxl.load_workbook(RQ3 / f"data/labels/reviewers/initial/REVIEWER_{q}.xlsx")["Votes"].iter_rows(values_only=True):
        if len(r) < 5 or not (isinstance(r[1], str) and re.fullmatch(r"C\d{3}", r[1])):
            continue
        book[r[1], q] = label(r[4])
v = pd.DataFrame([dict(case=c["case_id"], r1=c["reviewer_1"], r2=c["reviewer_2"], a=label(c["label_1"]), b=label(c["label_2"])) for c in votes])
assert len(book) == 120 and all(book[r.case, r.r1] == r.a and book[r.case, r.r2] == r.b for r in v.itertuples())
assert all(final[r.case] == r.a for r in v.itertuples() if r.a == r.b)


def coefficients(codes, k, weights=None):
    """Agreement, alpha, AC1 and Fleiss for two votes per case, and the chance agreement of each coefficient. weights: resamples x cases."""
    w = np.ones((1, len(codes))) if weights is None else weights
    n = w.sum(1)
    po = w @ (codes[:, 0] == codes[:, 1]) / n
    share = np.stack([w @ (codes == c).sum(1) for c in range(k)], 1) / (2 * n)[:, None]
    pe = (share ** 2).sum(1)
    observed, expected = 1 - po, (1 - pe) * 2 * n / (2 * n - 1)
    ac = (share * (1 - share)).sum(1) / (k - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return dict(agreement=po, krippendorff_alpha=1 - observed / expected, gwet_ac1=(po - ac) / (1 - ac), fleiss_kappa=(po - pe) / (1 - pe)), dict(krippendorff_alpha=1 - expected, gwet_ac1=ac, fleiss_kappa=pe)


W = np.random.default_rng(5890).multinomial(len(v), np.full(len(v), 1 / len(v)), size=RESAMPLES).astype(float)
rows = []
for name, code, k in (("four labels", lambda s: CLASSES.index(s), 4), ("Exact or not", lambda s: int(s == "Exact"), 2),
                      ("requirement missing", lambda s: int("Missing" in s), 2), ("unrelated change", lambda s: int("Tangling" in s), 2)):
    codes = np.array([[code(r.a), code(r.b)] for r in v.itertuples()])
    (point, chance), (boot, _) = coefficients(codes, k), coefficients(codes, k, W)
    for m in point:
        ok = np.isfinite(boot[m])
        lo, hi = percentile_ci(boot[m][ok])
        rows.append(dict(decision=name, cases=60, agreeing_cases=int((codes[:, 0] == codes[:, 1]).sum()), coefficient=m, chance_agreement=float(chance[m][0]) if m in chance else None, estimate=float(point[m][0]), ci_low=lo, ci_high=hi, undefined_resamples=int((~ok).sum())))
print(save(rows, "rq3_rater_agreement.csv").to_string(index=False))

pairs = []
for a, b in combinations("ABCD", 2):
    x = v[(v.r1 == a) & (v.r2 == b)]
    pairs.append(dict(reviewers=f"{a} and {b}", shared_cases=len(x), agreeing=int((x.a == x.b).sum())))
print(save(pairs, "rq3_agreement_by_reviewer_pair.csv").to_string(index=False))
save(pd.crosstab(v.a, v.b).reindex(index=CLASSES, columns=CLASSES, fill_value=0).rename_axis("first vote").reset_index(), "rq3_vote_table.csv")

rows = []
for d in decisions:
    votes_by = {k.split()[-1]: label(x) for k, x in d["original_votes"].items()}
    own = votes_by.get("D")  # the adjudicator is reviewer D
    rows.append(dict(case_id=d["case_id"], votes=" / ".join(f"{q}: {x}" for q, x in sorted(votes_by.items())), final_label=label(d["final_label"]), adjudicator_voted_before=own is not None,
                     adjudicator_kept_own_vote="" if own is None else own == label(d["final_label"]), final_is_one_of_the_votes=label(d["final_label"]) in votes_by.values(), rationale_recorded=d["rationale_recorded"]))
print(save(rows, "rq3_adjudications.csv").to_string(index=False))

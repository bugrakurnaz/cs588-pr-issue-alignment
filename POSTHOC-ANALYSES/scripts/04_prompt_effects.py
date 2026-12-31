"""What changes between the prompts: labels, correctness, the two decisions, false alarms, and the registered tests in one table.

The tests are not repeated with new choices: the values come from the archived rq2_prompt_comparisons.csv, which
scripts/reproduce_rq2.py of the package calculates again. Only the counts by decision are new (post hoc, descriptive).
"""
from collections import Counter
from itertools import product

import pandas as pd
from sklearn.metrics import f1_score

from common import CLASSES, CONDITIONS, DIMENSIONS, MODELS, PKG, llm, reference, save

y, _ = reference()
L = {(m, c): llm(m, c).label.reindex(y.index) for m, c in product(MODELS, CONDITIONS)}
STEPS = [("minimal", "rubric"), ("rubric", "decomposed"), ("minimal", "decomposed")]
counts, moves, decisions, alarms = [], [], [], []
for m, name in MODELS.items():
    changed = pd.concat([L[m, c] for c in CONDITIONS], axis=1).nunique(axis=1) > 1
    counts.append(dict(model=name, first="any", second="any", changed=int(changed.sum())))
    for a, b in STEPS:
        x, z = L[m, a], L[m, b]
        cx, cz = x == y.label, z == y.label
        counts.append(dict(model=name, first=a, second=b, changed=int((x != z).sum()), correct_to_incorrect=int((cx & ~cz).sum()), incorrect_to_correct=int((~cx & cz).sum()),
                           between_incorrect=int(((x != z) & ~cx & ~cz).sum()), correct_with_both=int((cx & cz).sum())))
        moves += [dict(model=name, first=a, second=b, truth=t, from_label=p, to_label=q, pairs=n) for t, p, q in product(CLASSES, CLASSES, CLASSES)
                  if (n := int(((y.label == t) & (x == p) & (z == q)).sum())) and p != q]
        for dim, positive in DIMENSIONS.items():
            t, p, q = (s.isin(positive) for s in (y.label, x, z))
            decisions.append(dict(model=name, first=a, second=b, dimension=dim, changed=int((p != q).sum()), new_false_alarm=int((~t & ~p & q).sum()), false_alarm_removed=int((~t & p & ~q).sum()),
                                  new_hit=int((t & ~p & q).sum()), hit_lost=int((t & p & ~q).sum()), flagged_first=int(p.sum()), flagged_second=int(q.sum())))
        e = y.label == "Exact"
        alarms.append(dict(model=name, first=a, second=b, exact_pairs=int(e.sum()), false_alarms_first=int((e & (x != "Exact")).sum()), false_alarms_second=int((e & (z != "Exact")).sum()),
                           new=int((e & (x == "Exact") & (z != "Exact")).sum()), removed=int((e & (x != "Exact") & (z == "Exact")).sum()), in_both=int((e & (x != "Exact") & (z != "Exact")).sum())))
print(save(counts, "prompt_changes.csv").to_string(index=False))
save(moves, "prompt_label_transitions.csv")
print(save(decisions, "prompt_decision_changes.csv").to_string(index=False))
print(save(alarms, "prompt_false_alarms.csv").to_string(index=False))

# One label per pair by majority over the three prompts. If all three differ, the label of the minimal prompt is used.
# This is not a repetition of the same prompt, so it says nothing about the variability of the answers.
votes = []
for m, name in MODELS.items():
    three = list(zip(*(L[m, c] for c in CONDITIONS)))
    v = pd.Series([Counter(x).most_common(1)[0][0] if len(set(x)) < 3 else x[0] for x in three], index=y.index)
    votes.append(dict(model=name, macro_f1=f1_score(y.label, v, average="macro", labels=CLASSES, zero_division=0), accuracy=(v == y.label).mean(), false_alarms=int(((y.label == "Exact") & (v != "Exact")).sum()),
                      pairs_with_three_labels=sum(len(set(x)) == 3 for x in three), macro_f1_minimal=f1_score(y.label, L[m, "minimal"], average="macro", labels=CLASSES, zero_division=0)))
print(save(votes, "prompt_majority_vote.csv").to_string(index=False))

old = pd.read_csv(PKG / "results/rq2/rq2_prompt_comparisons.csv").query("subset == 'all_pairs'")
table = pd.DataFrame(dict(model=old.model_version, contrast=old.contrast, tests_h2=old.part_of_h2, macro_f1_difference=old.macro_f1_difference, ci_low=old.macro_f1_ci_low, ci_high=old.macro_f1_ci_high,
                          p_permutation=old.p_macro_f1_pair_level, p_permutation_holm=old.p_holm_macro_f1_pair_level, p_permutation_holm_groups=old.p_holm_macro_f1_group_level,
                          accuracy_difference=old.accuracy_difference, only_first_correct=old.only_first_correct, only_second_correct=old.only_second_correct,
                          p_mcnemar=old.p_mcnemar, p_mcnemar_holm=old.p_holm_mcnemar))
print(save(table, "prompt_tests_consolidated.csv").to_string(index=False))

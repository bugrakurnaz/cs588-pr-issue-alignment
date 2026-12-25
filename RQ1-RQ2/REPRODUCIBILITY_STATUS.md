# Reproducibility status and limitations

As of 25 December 2026. This directory covers RQ1 and RQ2. RQ3 has its own directory in the repository.

## 1. Status

| Part | Status | Evidence |
|---|---|---|
| Dataset: 194 pairs, labels, 189 dependency groups, folds, removal sets | Reproduced | Rebuilt from the two original files, identical |
| Model answers: 1,164 | Verified | Every sent text rebuilt and equal to its logged hash. Labels and costs derived again and equal |
| RQ1: baselines, six configurations, 18 comparisons, intervals, sensitivity | Reproduced | `scripts/reproduce_rq1.py` |
| RQ1: training of the baselines | Reproduced | Primary run, both sensitivity runs and 2 of 21 removal sets trained again, with identical predictions |
| RQ2: six contrasts, permutation and McNemar tests, Holm, false alarms | Reproduced | `scripts/reproduce_rq2.py` |
| RQ2: labels that change with the prompt (29 of 194 pairs for Claude, 45 for GPT) | Reproduced | `scripts/reproduce_rq2.py`, `tests/test_label_changes.py` |
| Second calculation | Passed | 43 checks with separate code, `verification/independent_check.py` |
| New answers from Claude or GPT | Not identical by nature | Hosted models are not deterministic, see `regeneration/README.md` |

"Reproduced" means equal to the archived results in `verification/expected/`, and for the label changes equal to the released files in `results/rq2/`. The numbers of the tables and figures in the final manuscript are not assigned yet in `documentation/MANUSCRIPT_ARTIFACT_MAPPING.csv`.

## 2. Procedural deviations

**The Claude run started before the agreed steps were finished** (D-2026-12-23-NIMA-START). The deviation has four parts:

1. Both approval dates in `group_approval.json` were empty when the run started.
2. The registrations of the two runs had not been compared before.
3. The preflight command was not run.
4. A coding agent wrote the start script and prepared the run, against the instructions of the execution package.

A later audit found identical texts, prompts, model settings and code, and one answer for each of the 582 requests. It cannot prove which script ran, and the times come from the runner's own computer. All four authors accepted the deviation on 23 December 2026, before scoring, as reported by one of them. The note written at the start, the script and both registrations are in `documentation/records/`.

**GPT requests used Flex processing instead of the Standard tier.** This was decided for cost before any answer existed. `documentation/records/gpt_flex_amendment.md` and `experiment_protocol_v1.1.md` still say that they are not approved, because they were not changed afterwards. The dates of agreement are in `configs/models/gpt.json`. Latency and cost of the two models are not comparable.

**The primary test for H2 is a paired permutation test on macro-F1.** An earlier plan used the exact McNemar test. The change was made before the runs and accepted before scoring. McNemar is complementary.

**Added after the plan, before scoring:** the analysis without the nine pairs that contain later text. The 20 random removal controls are exploratory.

## 3. Planned, but not done

| Plan | State |
|---|---|
| External dataset of 60 pairs from a second repository | Never collected, so **H1 was not tested**. The results hold for the 194 pairs only |
| Two open models with up to 8 billion parameters for RQ1 and RQ2 | Not run |
| Repeated runs on 20% of the pairs | Not run. All intervals and tests are conditional on one answer per pair and prompt, and label changes between prompts can also reflect variation between answers |

## 4. Limits of data and models

* The models may have seen the public labels during training.
* Nine pairs contain text that was written after the PR was opened. They were flagged and tested separately. Other texts could not be restored to their state at that time.
* Only four pairs are *Missing and Tangling*. No system classified one of them correctly.
* The two original annotators agree in 84.0% of the pairs (kappa 0.64). Some of their notes refer to later events.
* The decomposed prompt asks for evidence and two binary decisions, and the other two ask for the label only. The contrasts therefore change the instruction and the answer format together. Both models got the same three prompts.
* No text was truncated, and no temperature was sent.
* The archived results in `verification/expected/` come from the same project. Only `independent_check.py` uses separate code.
* The code was copied from the project repository into this structure. Imports and paths changed, and internal approval gates were removed.
* Some configurations and records name files of the original project, such as `reports/DECISION_LOG.md`. They are quoted unchanged, and these files are not included.

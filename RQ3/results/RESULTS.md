# Reproduced RQ3 results

Primary alignment labels are human-reviewed. Automated-rater results are a separate exploratory analysis.

## Primary four-class distribution

| Label | Human | Sol |
| --- | ---: | ---: |
| Exact | 41 (68.3%) | 48 (80.0%) |
| Tangling | 10 (16.7%) | 3 (5.0%) |
| Missing | 8 (13.3%) | 7 (11.7%) |
| Tangling + Missing | 1 (1.7%) | 2 (3.3%) |

## Primary paired comparisons

| Outcome | AI minus human (pp) | Pooled 95% CI (pp) | Exact McNemar p | Holm p |
| --- | ---: | --- | ---: | ---: |
| exact | +11.7 | [-3.3, 26.7] | 0.1892 | 0.3785 |
| any_tangling | -10.0 | [-23.3, 3.3] | 0.2101 | 0.3785 |

Neither primary test is significant. This is not evidence of equivalence, functional correctness or a causal model advantage.

## Stratified paired bootstrap

- exact: 95% CI [1.7, 21.7] pp.
- any_tangling: 95% CI [-16.7, -3.3] pp.

These intervals condition on the original human-label composition; uncertainty is sensitive to resampling assumptions. The singleton combined stratum cannot estimate within-stratum variation.

## Saved generation evidence

| Condition | Tasks | Nonempty | No patch | Interrupted |
| --- | ---: | ---: | ---: | ---: |
| sol | 60 | 60 | 0 | 0 |
| oss | 60 | 30 | 30 | 2 |

Generation outcomes include runtime effects. Two OSS attempts were interrupted; the tool-format validation adapter changed after the first three tasks. A nonempty patch is not a solved-issue count.

## Exploratory Claude assessments

| Label/outcome | Human | Sol | OSS |
| --- | ---: | ---: | ---: |
| Exact | 26 | 42 | 4 |
| Tangling | 20 | 10 | 2 |
| Missing | 10 | 6 | 4 |
| Tangling + Missing | 4 | 2 | 20 |
| No generated patch | 0 | 0 | 30 |

All-task denominator: 60 per condition. 150 nonempty patches were assessed. Claude agrees with primary human Sol labels on 40/60 cases. Automated judgments are not ground truth.

No model calls, Docker execution, network access, or annotation changes are performed by this reproduction command.

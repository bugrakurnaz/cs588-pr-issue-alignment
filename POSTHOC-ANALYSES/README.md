# Post Hoc Analyses for RQ1, RQ2 and RQ3

This directory contains supplementary analyses for RQ1, RQ2 and RQ3, based on the archived predictions, votes and logs in [RQ1-RQ2](../RQ1-RQ2) and [RQ3](../RQ3). The original packages remain unchanged.

## Structure

| Path | Content |
|---|---|
| `scripts/` | Seven analyses, one figure, an independent check, and `run_all.py` |
| `results/` | Archived results (32 CSV files) |
| `figures/` | Confusion matrices (Figure 4 of the paper) |
| `reproduced/` | Written by `run_all.py`, not tracked by Git |

## Reproduce

Requires Python 3.13 and the dependencies listed in `requirements.txt`. Once installed, the analyses run offline without a GPU or API key. Tested on Linux.

```bash
cd POSTHOC-ANALYSES
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run_all.py
```

The run takes about 30 seconds. Use `--rq12 PATH` and `--rq3 PATH` if the two packages are not next to this directory. Run it on a clean checkout: `01_integrity.py` compares RQ1-RQ2 with its manifest, and `RQ1-RQ2/scripts/reproduce_all.py` draws the figures there again, which can change their bytes.

### Data of the original study

One result, `historical_models_same_pairs.csv`, needs the replication package of Işık et al. It is not redistributed here. Download `27896433.zip` (6.8 MB) from <https://doi.org/10.6084/m9.figshare.27896433.v1> and run:

```bash
python scripts/run_all.py --original PATH/27896433.zip
```

The file used here has the SHA-256 `19b0ca8af4f0e1ff774ad70927aa83ae007bfcbfe40458e6c1f7a231b7ee46a4`.

## Expected output

```text
450 of 450 checks passed.
32 result files equal the archived ones, 0 differ
```

Without `--original`, 31 files are compared and `historical_models_same_pairs.csv` is listed as not reproduced. The exit code is 0 if nothing failed, otherwise 1. `verify.py` reads the raw answers, shares no code with the other scripts, and uses another random seed for the bootstrap and the permutations.

Last verified on 31 December 2026: fresh clone of the repository (commit `818cbd9`), new virtual environment, Python 3.13 on Linux, network blocked, no API keys. Both runs, with and without `--original`, ended with exit code 0. The integrity checks of RQ1-RQ2 and RQ3 also pass with this directory added.

## Results and paper

| Paper | Script | Files in `results/` |
|---|---|---|
| Table 1, metrics of all systems and F1 per decision; Section 5.1.4 | `02_alignment_decisions.py` | `metrics_all_systems.csv`, `per_class_all_systems.csv`, `dimension_*.csv` |
| Figure 4 | `02`, `08_figure.py` | `confusion_matrices_all_systems.csv` |
| Table 3, flagged pairs and errors | `07_additional_analyses.py` | `review_workload.csv` |
| Table 3, cost and latency | `03_cost_and_latency.py` | `cost_and_latency.csv` |
| Table 4 | `04_prompt_effects.py` | `prompt_tests_consolidated.csv` (values of the registered analysis in RQ1-RQ2) |
| Table 5; Section 5.2.1 | `04_prompt_effects.py` | `prompt_changes.csv`, `prompt_false_alarms.csv`, `prompt_decision_changes.csv`, `prompt_label_transitions.csv`, `prompt_majority_vote.csv` |
| Sections 5.1.2 and 7.4, earlier models | `07_additional_analyses.py` | `historical_models_same_pairs.csv` |
| Section 5.1.4, ten baseline repetitions | `07_additional_analyses.py` | `baseline_repetitions_by_class.csv`, `llm_against_lr_repetitions.csv` |
| Sections 5.1.4 and 5.2.1, post hoc tests | `06_robustness.py` | `dimension_tests_posthoc.csv`, `prompt_false_alarm_tests_posthoc.csv` |
| Section 5.3, tests and session limits | `07_additional_analyses.py` | `rq3_test_outcomes.csv`, `rq3_agent_resources.csv` |
| Section 4.7, exclusions | `07_additional_analyses.py` | `rq3_excluded_pairs.csv` |
| Section 5.3.1, agreement and adjudication | `05_rq3_agreement.py`, `06_robustness.py` | `rq3_rater_agreement.csv`, `rq3_agreement_by_reviewer_pair.csv`, `rq3_vote_table.csv`, `rq3_adjudications.csv`, `rq3_adjudication_sensitivity.csv` |
| Section 5.3.2, common automated rater | `07_additional_analyses.py` | `rq3_common_rater.csv`, `rq3_automated_against_manual.csv` |
| Section 6.3, case C026 | `07_additional_analyses.py` | `rq3_changed_files.csv` |

Tables 2, 6, 7 and 8 and the registered tests come from the existing packages: `RQ1-RQ2/results/` and `RQ3/results/`.

## Prompts and agent instructions

The paper refers to these files instead of printing them. They are already part of the repository.

- Classification prompts: [`RQ1-RQ2/configs/prompts/`](../RQ1-RQ2/configs/prompts) (`minimal.txt`, `rubric.txt`, `decomposed.txt`)
- Instructions of the coding agent for each case: `RQ3/data/generation/sol/<case>/system.txt`

## Limits

- These analyses are post hoc and do not replace the registered comparisons.
- `rq3_adjudication_sensitivity.csv` covers all 8,192 possible resolutions of the 13 disagreements. The shares in it are not probabilities. For `share_of_resolutions_p_holm_below_005`, the p-values of the two outcomes are adjusted together with Holm's method in each resolution. The paper reports the unadjusted shares.
- False alarms and new errors are defined relative to the human reference labels. The reasons given by the models were not checked.
- No system finds any of the four Missing and Tangling pairs. The F1 of this class is therefore 0 in every bootstrap resample, and the interval has no width although the true value is uncertain. The exact binomial (Clopper-Pearson) 95% interval for a recall of 0 of 4 is 0 to 0.60.
- The results of the earlier models use other prompts, inputs and response handling. They are context, not a controlled comparison.

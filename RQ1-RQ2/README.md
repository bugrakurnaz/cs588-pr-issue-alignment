# PR–Issue Alignment Validator: RQ1 and RQ2

CS 588 (Data Science for Software Engineering), Group 6, Bilkent University: Nima Bagherzadeh, Omid Feizi, Mahsa Nasiri, Muammer Buğra Kurnaz.

This directory reproduces the results of RQ1 and RQ2 offline, without an API key. The two questions share the same dataset, model answers and evaluation code. RQ3 is in a separate directory of this repository.

## Overview

A pull request (PR) can do what its linked issue asks (*Exact*), leave something out (*Missing*), add unrelated changes (*Tangling*), or both (*Missing and Tangling*).

| | Question | Data |
|---|---|---|
| RQ1 | How accurately do language models classify linked PR–issue pairs into the four classes? | 194 labelled pairs from Hugging Face Transformers, three baselines, Claude Sonnet 5.6 and GPT-6.1 Sol with three prompts each |
| RQ2 | For a fixed model and input, how much do a minimal, a rubric-guided and a decomposed evidence prompt change performance? | The same 1,164 model answers |

## Structure

| Folder | Content |
|---|---|
| `data/` | Original files, processed pairs with labels and folds |
| `configs/` | Prompts as sent, model settings, evaluation rules |
| `predictions/` | Raw answers and labels of both models, predictions of the baselines |
| `src/`, `scripts/`, `tests/` | Analysis code, commands to run, tests |
| `results/`, `tables/`, `figures/` | Outputs, written again by the scripts |
| `verification/` | Archived results for comparison, independent check |
| `regeneration/` | Optional and paid: runner for new model answers |
| `documentation/` | Mapping of tables and figures, records of the original runs |

[DATA_AVAILABILITY.md](DATA_AVAILABILITY.md) describes sources, licenses, files and columns. `ARTIFACT_MANIFEST.csv` lists every file with its SHA-256.

## Setup

Python 3.13 and about 400 MB for the packages. No GPU and no API key. Tested on Linux only.

Linux or macOS:

```bash
cd RQ1-RQ2
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
cd RQ1-RQ2
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks the activation script, use `.\.venv\Scripts\python.exe` instead of `python`.

## Reproduce the results

```bash
python scripts/reproduce_all.py
```

This takes about one minute. It calculates all metrics, tests, tables and figures again from the archived answers, and compares them with the archived results. Network connections are blocked and API keys are removed from the environment, so it cannot cause costs.

| Command | Content |
|---|---|
| `python scripts/reproduce_rq1.py` | Dataset checks, baselines, six model configurations, 18 comparisons, sensitivity |
| `python scripts/reproduce_rq2.py` | Six prompt contrasts, label changes, false alarms, API usage and cost |
| `python scripts/prepare_dataset.py` | Rebuild pairs, folds and removal sets, and compare them |
| `python scripts/retrain_baselines.py primary --jobs 4` | Train the baselines again and compare every prediction (about 5 minutes) |
| `python -m pytest tests` | Tests |
| `python scripts/build_manifest.py --check` | File integrity |

`retrain_baselines.py` also accepts `masked_ids`, `filtered_corpus` (about 5 minutes each) and `removal_control` (one to two hours).

## Expected output

`reproduce_all.py` ends with:

```text
RESULT
  RQ1                reproduced, no failed check
  RQ2                reproduced, no failed check
  Independent check  reproduced, no failed check
```

The exit code is 0 if nothing failed, otherwise 1.

| System | Macro-F1 |
|---|---|
| Claude Sonnet 5.6: minimal, rubric, decomposed | 0.430, 0.421, 0.399 |
| GPT-6.1 Sol: minimal, rubric, decomposed | 0.374, 0.358, 0.331 |
| TF-IDF with logistic regression, with linear SVM | 0.368, 0.263 |
| Majority class | 0.202 |

Another version of matplotlib can change the bytes of the figures, but not the numbers.

## RQ2: Effect of the prompt

Both models labelled the same 194 pairs once with each prompt. The issue, the PR text, and the complete diff were identical; only the instructions changed.

| Prompt | Instructions |
|---|---|
| [minimal](configs/prompts/minimal.txt) | The task and the names of the four labels |
| [rubric](configs/prompts/rubric.txt) | Adds definitions of the labels and rules for borderline cases |
| [decomposed](configs/prompts/decomposed.txt) | Same rubric, but the model first lists its evidence and decides separately about missing requirements and unrelated changes |

```bash
python scripts/reproduce_rq2.py
```

This command calculates the scores, the six prompt contrasts, the false alarms, and the API cost, and finds the pairs whose label changes with the prompt. It reads the stored answers in `predictions/claude/` and `predictions/gpt/`, and writes to `results/rq2/`, `tables/rq2/`, and `figures/rq2/`.

Labels that changed with the prompt, out of 194:

| Change of prompt | Claude Sonnet 5.6 | GPT-6.1 Sol |
|---|---|---|
| minimal to rubric | 21 (10 became wrong, 5 became correct) | 33 (19 became wrong, 8 became correct) |
| rubric to decomposed | 10 (7 became wrong, 1 became correct) | 18 (10 became wrong, 2 became correct) |
| minimal to decomposed | 27 (15 became wrong, 4 became correct) | 41 (25 became wrong, 6 became correct) |

The other changed labels were wrong with both prompts. None of the six differences in macro-F1 is significant ([rq2_prompt_comparisons.csv](results/rq2/rq2_prompt_comparisons.csv)). Each prompt was run only once per pair, so the changes can also reflect normal variation between answers. They cannot be attributed to the prompt alone.

[rq2_label_changes_pairs.csv](results/rq2/rq2_label_changes_pairs.csv) lists all changed pairs (29 for Claude, 45 for GPT) with links, labels, and the reasons given with the decomposed prompt. [rq2_label_changes.pdf](figures/rq2/rq2_label_changes.pdf) shows which labels changed into which.

## Tables and figures

[documentation/MANUSCRIPT_ARTIFACT_MAPPING.csv](documentation/MANUSCRIPT_ARTIFACT_MAPPING.csv) gives the source files, script, command, output and status of each table and figure. Tables are identified by their LaTeX labels.

## New model answers (optional, paid)

A new run costs about 5 USD (GPT) or 17 USD (Claude) at the prices of December 2026 and starts only after you type an authorization with a spending limit. Hosted models are not deterministic, so new answers will differ. See [regeneration/README.md](regeneration/README.md).

## Limitations

The external dataset for H1 was never collected, so H1 was not tested. All intervals and tests depend on one answer per pair and prompt. [REPRODUCIBILITY_STATUS.md](REPRODUCIBILITY_STATUS.md) lists all limitations and procedural deviations.

## Citation and license

Cite this package with [CITATION.cff](CITATION.cff), and the original dataset: A. T. Işık, H. K. Çağlar, E. Tüzün, "Enhancing Pull Request Reviews: Leveraging Large Language Models to Detect Inconsistencies Between Issues and Pull Requests", Forge 2025, doi:10.1109/Forge66646.2025.00027; data: doi:10.6084/m9.figshare.27896433.v1.

The authors have not chosen a license for their own code yet. The dataset has a CC BY 4.0 license, and Transformers code in the diffs is under Apache-2.0.

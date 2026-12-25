# Data availability

## Third-party material

| Material | Files | Source | License |
|---|---|---|---|
| Labels of 194 PR–issue pairs with annotator notes | `data/original/Transformer_Labels.xlsx` | Işık, Çağlar and Tüzün, figshare, doi:10.6084/m9.figshare.27896433.v1 | CC BY 4.0, see below |
| Issue texts, PR texts and diffs of these pairs | `data/original/prefetched_data.pkl.gz` | same archive | same; the diffs are code of Hugging Face Transformers (Apache-2.0) |

`data/processed/` is derived from the first two files. We changed the format, corrected three swapped PR and issue numbers that the original authors had documented, and added groups, folds and flags. We did not change a text or a final label.

**License of the dataset.** The [DOI record](https://api.datacite.org/dois/10.6084/m9.figshare.27896433.v1) gives CC BY 4.0. We keep the attribution above and name our changes, as this license requires.

## Downloading the original files yourself

1. Download both files from the figshare record, or directly:
   * <https://ndownloader.figshare.com/files/51036572> as `Transformer_Labels.xlsx`
   * <https://ndownloader.figshare.com/files/51036581> as `prefetched_data.pkl.gz`
2. Put them into `data/original/`.
3. Rebuild with `python -m src.rq1.build_dataset data/processed`, then check with `python scripts/prepare_dataset.py`.

The builder stops if a file has another SHA-256:

```text
754ad4e89b834e97aa255a1f56f535aadfe8c25289b7b54dcb0b2ac11c53d880  Transformer_Labels.xlsx
ce3ca6129c9e057b950c56afe4cc0f2083e861712bc01a1604330c1ea1fc261e  prefetched_data.pkl.gz
```

The pickle is read with an allow-list (`src/common/safe_unpickle.py`), so it cannot run code.

## Our material

| Material | Available here | Not here |
|---|---|---|
| Model answers | All 1,164 raw answers, tokens, latency, cost and settings | Provider message ids, encrypted reasoning and billing fields. See "Model answers" below |
| Baseline predictions | All runs | Inner-fold scores of the 21 removal sets (written again by `retrain_baselines.py removal_control`) |

## Personal data

The issue and PR texts are public GitHub posts. They contain user names and, in a few places, local paths or e-mail addresses that their authors posted. We left them unchanged, because the models saw exactly these texts and every input is checked by hash.

## Model answers

`predictions/<claude|gpt>/<minimal|rubric|decomposed>/` has two files.

**`responses.jsonl`**: one record per request, 194 per file. Taken from the locked archives of 23 December 2026. The values are unchanged, but some fields were left out:

| Left out | Reason |
|---|---|
| `rendered_input` (text that was sent) | It repeats the dataset six times. `src/common/llm_runs.py` builds it again from prompt and pair, and its SHA-256 equals `rendered_input_hash` for all 1,164 requests |
| `provider_text` | Identical to `raw_response` in all records |
| `provider_payload` | Provider message ids, encrypted reasoning, reasoning signatures, billing and account-related fields. The useful settings were copied to the top level: `service_tier`, and for GPT also `reasoning_effort`, `max_output_tokens`, `truncation` and `temperature_reported` (the default that the API reported; we did not send one) |

Claude's payload does not report the effort. The value `medium` comes from the frozen configuration (`configs/models/claude.json`, `documentation/records/claude_registration.json`).

**`predictions.csv`**: the labels derived from the raw answers with the strict parser. It is compared with a fresh derivation in every run.

`predictions/original_hashes.json` has the SHA-256 of the two locked archives, of each original response file and of each released one. The hashes of the original files are also in `documentation/records/*_stage_a_lock.json`, which was written when the predictions were locked before scoring. The authors keep the originals.

## Files and columns

`pair_id` is `tr-pr<PR number>-is<issue number>` and links all RQ1 and RQ2 files.

| File | Columns or fields |
|---|---|
| `data/processed/pairs_inputs.jsonl` | `pair_id`, `repo`, `pr_number`, `issue_number`, `issue_title`, `issue_body`, `pr_title`, `pr_body`, `diff`, `changed_paths`. The models got the five text fields only |
| `data/processed/labels.csv` | `label` (final label of the original study, our reference), `label_binary`, `requirements_missing`, `unrelated_changes`, `annotator1_label`, `annotator2_label`, `annotators_agree` |
| `data/processed/annotation_notes.csv` | Notes of the original annotators. Never a model input |
| `data/processed/metadata.csv` | `merge_status`, `group_id` (pairs that share a PR or an issue), sizes and flags. `historical_prompt23_skipped` marks two pairs that the original study left out |
| `data/processed/splits/`, `splits_filtered/` | Outer and inner folds for ten repeats, with all pairs and without the nine flagged pairs. `outer_fold` is the fold in which a pair is tested |
| `data/processed/flags/temporal_leakage_evidence.csv` | The nine pairs with text from after the PR was opened, with evidence |
| `data/processed/flags/external_sampling_rule_flags.csv` | Pairs that would break the sampling rules planned for the external dataset |
| `data/processed/removal_sets/` | The flagged set and 20 random sets of nine pairs, with seeds |
| `predictions/baselines/<system>/oof_repeat<r>.csv` | Out-of-fold predictions. Repeat 0 is the primary run |
| `predictions/sensitivity/`, `predictions/robustness/` | The same for masked numbers, the filtered corpus and the removal sets |
| `predictions/<claude,gpt>/<prompt>/` | See "Model answers" above |

Result files: `macro_f1` is the mean F1 of the four classes. `misalignment_*` treats every label except Exact as positive. `p_holm_*` is adjusted within the family. `pair_*` uses pairs and `group_*` uses dependency groups as the unit. `without_later_text` is the subset of 185 pairs.

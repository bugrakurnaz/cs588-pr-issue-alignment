# RQ3 protocol and interpretation

## Cohort and primary labels

The sample is proportional stratified random sampling without replacement from 186 eligible pairs in the original 194-pair Transformers corpus. Seed: **20261127**. Quotas: **41 Exact, 10 Tangling, 8 Missing, 1 Missing and Tangling**. The selected IDs are frozen, not selected according to generated patch quality. Eligibility decisions and known development exposure are preserved in the cohort metadata.

The original human-PR labels come from the prior study's final human annotation column J, not that study's model predictions. Identifier reversals in the original workbook are corrected using the frozen mapping. Four reviewers each labeled 30 Sol candidates; each candidate received two votes. The 47 original agreements remain unchanged, and the 13 disagreements use explicit final adjudications. Initial and final records are separate. No missing rationales are fabricated.

## Generation

Both generation conditions use the Codex framework and frozen issue/system texts, a historical source snapshot, Docker tools and fixed limits. The snapshot is reconstructed from the recorded parent of the first available human-PR commit. Its source is exported into a fresh one-commit repository without upstream history or remotes. The model receives issue title/body and eligible earlier issue comments; human PR descriptions, reviews, code changes and labels are withheld.

Task containers run as the non-root `agent` user, with no network or host bind mounts. They expose source editing and focused test execution through a restricted command gateway. Model-provider network access occurs outside that task container. Dependencies are prepared before inference; model-side installation, downloading weights and weakening tests are prohibited by the study prompt.

| Setting | Value |
| --- | --- |
| Command requests | 40; a request can contain multiple shell operations |
| Timeout per command | 90 seconds |
| Task budget | 900 seconds from the first command; checked before subsequent commands |
| Agent-session deadline | 1,100 seconds from process launch |
| Generation effort | Low |
| Concurrency | One case at a time |
| Cooling | 180 seconds between cases |
| Task runtime | Python 3.8, CPU PyTorch 2.2.2, historical dependency overlays |

Sol uses the hosted `gpt-6.1-sol` model. OSS uses local quantized `gpt-oss:20b` through Ollama, a **65,536-token context window**, and a pinned model digest recorded in `data/protocol/oss-campaign.json`. Backend adapters translate tool serialization and ordered message roles; the two backends are not identical configurations.

The first three OSS attempts used the original transport. Two attempts were interrupted by backend errors and remain outcomes. Later attempts used v1.1 validation feedback for malformed JSON tool calls: invalid calls received a non-executing format error, without command repair or issue-specific hints. Original and revised adapter source is included. The later corrected-environment repeats are excluded from this package's study results.

Patches, tool-command evidence, available original-test checks and method audits are saved for all attempts. A nonempty patch or a successful `finish` call does not establish a solved issue. Eight primary untouched core imports failed; CPU/offline/historical-dependency constraints limited validation. Saved regression checks cover at most three existing test modules, not the full test suite.

## Primary statistics

Two paired outcomes: **Exact** and **any tangling** (Tangling plus Missing and Tangling). Differences are **AI minus human** in percentage points. Missing-only patches do not count as tangling.

Use 10,000 issue-level paired percentile-bootstrap resamples, seed **20261220**, with linear interpolation for quantiles. Human/AI pairs stay together. The same sampled indices are used for both endpoints. Tests are two-sided exact binomial McNemar tests, with Holm adjustment across the two RQ3 endpoints only. Intervals are pointwise, not multiplicity-adjusted simultaneous intervals.

The stratified bootstrap is a separate sensitivity analysis: sample within the fixed original human-label strata, retaining 41/10/8/1 cases. Its narrower intervals condition on that class mixture; the singleton combined stratum cannot estimate within-stratum variation. Do not select a resampling method solely because it supports a preferred conclusion. Neither primary test is significant; non-significance is not equivalence.

## Exploratory automated assessment

Claude Sonnet 5.5 (`claude-sonnet-5-5`), medium effort, assesses the same 60 issues in each of three conditions. The 180 records contain **150 nonempty candidates** and **30 no-patch outcomes**. Only nonempty candidates receive an alignment label. No-patch outcomes are not relabeled Missing.

Each model-facing packet contains the issue, complete normalized diff, and deterministic historical code context. Pre-change files up to 240 lines are supplied in full; longer files use every changed old-file hunk with 40 surrounding lines on each side, merging overlaps. The original fallback for a file without an old-file hunk supplies its first 80 lines. Exact packet contents and hashes are authoritative. Six human diffs required their actual before-file context rather than the generation snapshot's before-files.

Generator identities and reference labels are withheld from the rater. Packet order uses seed **20261221**. A dedicated isolated CLI process has no model tools, browser, MCP integrations or project-file access; packet text is supplied explicitly. One successful assessment response exists per nonempty packet. Formatting/parser handling and the executed source are retained in the archived harness; a new rater run must not use the existing labels as guidance.

All exploratory table percentages use **60 tasks per condition**, including the OSS no-patch outcomes. Reporting 4/30 Exact among nonempty OSS patches answers a different question from 4/60 among all tasks and must be explicitly named. Claude agrees with the primary human Sol labels on 40/60 cases; these judgments are not interchangeable or established ground truth.

## Limits on interpretation

- One public repository, one frozen cohort and one generation attempt per condition/case. Provider training-data exposure cannot be excluded.
- Human PRs and Sol patches were annotated by different teams. Scope judgments can differ; in C026 both human and AI patches propagate a guarded embedding resize to other task families, despite their recorded Exact/Tangling labels. This case does not establish a uniquely broader AI change footprint. Labels are preserved, not silently corrected.
- The source/text reconstruction is retrospective. Eligible comment dates do not establish the historical version of every issue body, and some human before-file contexts differ from the generation snapshot.
- OSS outcomes reflect model behavior and the recorded runtime/transport differences, including two interrupted attempts. They are not an isolated measure of model coding ability.
- Alignment concerns documented issue scope. It is not proof of correctness, security, maintainability or production readiness. Saved test outcomes are limited execution evidence.
- Provider/model versions and stochastic inference can change new generated patches. This package reproduces the analyses over saved artifacts; a fresh inference run is a new experiment.

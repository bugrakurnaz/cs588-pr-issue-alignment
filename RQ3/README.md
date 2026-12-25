# RQ3 replication package

This folder reproduces the paper's comparison of human-written and GPT 6.1 Sol patches for 60 Transformers issues, plus the exploratory Claude Sonnet 5.5 assessment of human, Sol and GPT-OSS-20b patches. RQ1/RQ2 belong in the team's other replication folders.

## Reproduce the reported analyses

Requires **Python 3.11+**, with its standard library only. Run from this folder:

```sh
python3 scripts/reproduce.py
python3 scripts/verify_package.py --relocated
python3 scripts/build_review_materials.py
```

The first command checks the frozen sample, original reviewer workbooks and final decisions, recomputes the primary paired statistics and stratified bootstrap, summarizes saved generation checks, and reconstructs the exploratory label table. Read `generated/analysis/RESULTS.md`. A precomputed copy is included at [results/RESULTS.md](results/RESULTS.md). The third command creates readable issue/diff pages at `generated/review-materials/index.html`.

**These commands use no network, Docker, credentials or model inference.** Original inputs and expected results remain unchanged. Reproduction outputs go into the ignored `generated/` folder. The relocation check copies the package to a temporary folder with spaces in its name and runs analysis with network sockets blocked.

## Included study

| Evidence | Scope |
| --- | --- |
| Frozen sampling frame | 194 original pairs; 186 eligible; 60 selected with seed 20261127 |
| Primary labels | Original study's final human labels and the project's final Sol labels |
| Reviewer evidence | Four original 30-case workbooks; 120 votes; 47 initial agreements; 13 adjudications; final Reviewer D workbook |
| Sol generation | All 60 original attempts, including prompts, patches, execution metadata, tool-command evidence and saved test checks |
| OSS generation | All 60 original attempts; 30 nonempty and 30 no-patch outcomes; no replacement by later repeats |
| Exploratory assessment | 180 mapped records; 150 blinded nonempty packets and assessments; 30 separately recorded no-patch outcomes |
| Original execution code | Codex/Docker harness, Ollama adapter versions, dependency selection, source preparation and Claude packet/parser code |

The primary final-label distribution is Human **41/10/8/1** and Sol **48/3/7/2**, in Exact/Tangling/Missing/combined order. The automated-rater distributions are Human **26/20/10/4**, Sol **42/10/6/2**, and OSS **4/2/4/20**, plus **30 OSS no-patch outcomes**. These are separate analyses; alignment is not proof of functional correctness.

## Fresh experiments are opt-in

`scripts/rerun_generation.py` and `scripts/rerun_judge.py` default to **plan-only**. Real execution requires `--execute`, compatible external runtimes, the operator's own authentication, and a fresh output directory. No account credentials, model weights, Docker images, provider system prompts or machine-specific account configuration are distributed.

See [REPRODUCING.md](REPRODUCING.md) for source restoration, environment reconstruction and fresh inference. Exact regeneration of stochastic model outputs is not promised. Provider/model availability and runtime changes can prevent or change new experiments; the saved-result analysis remains reproducible offline.

## Package guide

- [PROTOCOL.md](PROTOCOL.md): study procedure and known limitations.
- [REPRODUCING.md](REPRODUCING.md): runnable commands and environment requirements.
- `inventory.json`: measured file inventory.
- [validation/VERIFICATION.md](validation/VERIFICATION.md): verification scope and limitations.
- [NOTICE](NOTICE): attribution and third-party materials.
- `CHECKSUMS.json`: SHA-256 for all distributed files except itself.
- `provenance/export-manifest.json`: source/export hashes and documented transformations.

No manuscript sources, paper-writing notes, author conversations, account files, full Git histories or proposal Git bundles are included. The machine-readable adjudication export contains decisions and original votes, without conversational instructions. All original research artifacts remain in their source location; this is a separate curated export.

## Artifact map

## Data

| Path | Purpose |
| --- | --- |
| `data/cohort/frame-audit.json` | 194-pair frame and eligibility decisions; sampling reproduction uses the 186 eligible records |
| `data/cohort/selected-60.json` | Authoritative frozen sample, seed, proportional quotas, identifier corrections and relevant development provenance |
| `data/cohort/case-map.json` | Public C001–C060 IDs mapped to historical issue/PR pair IDs |
| `data/cohort/cases/` | Per-case metadata and exact issue input used for generation |
| `data/cohort/source-snapshots.json` | Pinned upstream commits, archive URLs/SHA-256 and initial source-tree IDs |
| `data/labels/original-human-labels.xlsx` | Original study workbook; the analysis uses `PR Issue Pairs`, column J (`Final Label`), not old AI predictions |
| `data/labels/reviewers/initial/` | Original independently completed A/B/C/D workbooks, 30 cases each |
| `data/labels/reviewers/final/REVIEWER_D.xlsx` | Preserved final D workbook; initial votes remain separate |
| `data/labels/initial-votes.json` | Structured paired votes; cross-checked against the four original workbooks |
| `data/labels/adjudications.json` | Thirteen explicit final decisions, initial votes and anonymous adjudicator identity; no discussion text or invented rationale |
| `data/labels/paired-labels.csv` | All 60 human/Sol final labels, issue/PR IDs and original human-label cell provenance |
| `data/labels/annotation-inputs.json` | Original four-class review guide, allocation and workbook-input specification |
| `data/generation/sol/Cxxx/` | Original primary attempt artifacts for every selected issue |
| `data/generation/oss/Cxxx/` | Original OSS attempt artifacts, including empty patches and interrupted outcomes |
| `data/human-prs/Cxxx.diff` | Frozen net human-PR diffs; adjacent source records retain retrieval URL/date/hash |
| `data/judge/prompt.txt` | Exact automated-rater prompt, including the historical-context policy |
| `data/judge/manifest.json` | Frozen 180-record condition mapping, shuffle seed, model/effort and packet/source hashes |
| `data/judge/packets/` | 150 exact blinded model inputs: issue, complete normalized diff and historical source context |
| `data/judge/results/` | 150 labeled outcomes and 30 no-patch records, with saved assessment evidence/limitations |
| `data/judge/responses/` | Final Claude response and usage/timing fields; account/session identifiers omitted |
| `data/judge/human-context/` | Six human-diff before-context overrides and source/hash evidence |
| `data/protocol/` | Frozen execution limits, OSS model digest/CLI hash, runtime package freeze and OSS tool schema |

Per-attempt evidence includes the issue, effective study prompt, configuration, patch, summary, baseline import, independent original-test checks, syntax/whitespace checks, tool-command ledger, source/network isolation metadata, method audit, invocation timing and usage-only CLI events. Optional records such as `finish.json` exist only when actually recorded. An empty `.patch` is an intentional preserved outcome, not a missing export.

The model-facing `packets/` have neutral IDs. Condition mappings and reference labels are stored separately and must never be sent to a fresh automated rater. Human/AI identities on generated inspection pages are intentionally visible; those pages are not blinded inputs.

## Code and reference outputs

- `scripts/reproduce.py`: portable sampling, vote/label joins, paired tests/bootstrap, generation summaries and automated-rater tables.
- `scripts/workbook.py`: standard-library XLSX reader adapted from the original workbook auditor.
- `scripts/verify_package.py`: whole-folder hashes, exclusion/credential checks, workbook archive inspection, Python syntax checks and relocated offline reproduction.
- `scripts/prepare_workspace.py`: pinned source download/extraction, source-tree verification and fresh one-commit repository construction; optional archived Sol/OSS patch application.
- `scripts/build_review_materials.py`: offline readable issue/diff pages.
- `scripts/rerun_generation.py`: opt-in fresh model experiments using an execution copy of the original harness.
- `scripts/rerun_judge.py`: opt-in, tool-free, file-isolated replay of the frozen blinded packets.
- `archive/original-harness/`: unchanged source files implementing the historical experiment; not a folder to execute blindly in place.
- `archive/transport-versions/`: original v1, error-capture revision and v1.1 validation-feedback adapter, with source commits and checksums.
- `expected/`: frozen reference results used to detect changes in regenerated statistics.
- `results/`: precomputed output tables, JSON and CSV generated by the portable reproduction command.
- `validation/`: recorded smoke/integrity checks and a separate-agent review when available; see the review's status rather than assuming completion.
- `provenance/`: file-level source/export hashes and transformations. A transformed export preserves the research values but is not claimed to be byte-identical.

## Deliberate exclusions

No old Qwen/native-Ollama pilots, quality-selected repeats, failed toy diagnostics, earlier exploratory sampling alternatives, private editorial/annotation conversations, paper sources/backups/slides, auth/config directories, model weights, full source caches, Docker image tarballs, provider internal prompts or full proposal bundles. These exclusions keep this folder focused on the reported RQ3 evidence and avoid distributing credentials that can appear in unrelated upstream Git history.

Absolute project paths in metadata are replaced with `${ORIGINAL_PROJECT_ROOT}`; original account-home paths use `${ORIGINAL_HOME}`. Raw issue/diff/packet contents are retained where needed for source hashes. This does not claim to anonymize the public upstream issue authors or repositories.

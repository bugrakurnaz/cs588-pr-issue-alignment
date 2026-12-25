# Reproduction instructions

## 1. Offline analysis: no account or model required

Use Python **3.11 or newer**, with no external Python packages:

```sh
python3 scripts/reproduce.py
python3 scripts/verify_package.py --relocated
python3 scripts/smoke.py
python3 scripts/build_review_materials.py
```

These commands never run model inference or candidate code. Expected outputs:

- `generated/analysis/sampling.json`: exact frozen IDs/quotas reproduced from the 186-case frame.
- `generated/analysis/annotation.json`: 120 initial votes, four reviewers, 47 agreements, 13 final decisions.
- `generated/analysis/primary-paired.json`: +11.7 pp Exact and −10.0 pp any tangling; pooled intervals include zero; Holm p = 0.3785 for both endpoints.
- `generated/analysis/stratified-paired.json`: Exact CI [+1.7,+21.7] pp and any-tangling CI [−16.7,−3.3] pp.
- `generated/analysis/generation.json` and `generation-cases.csv`: saved patch/test/runtime evidence for all 120 generation attempts.
- `generated/analysis/exploratory.json` and `automated-assessments.csv`: all 180 mapped outcomes, 150 assessments and 40/60 Sol human/Claude agreement.
- `generated/analysis/RESULTS.md`: report-ready tables generated from those observations.
- `generated/review-materials/index.html`: 60 readable same-issue comparisons; does not display reference labels.

The bootstrap seed is fixed, so reported numeric values are reproduced from the saved data. Reproduction does not alter human labels or ask a new model to relabel them. `expected/` contains frozen reference JSON, not inputs substituting for computation.

## 2. Restore pinned source and inspect a saved patch

Requires Git. The helper verifies archive SHA-256 and the original Git tree, creates one local commit without upstream history/remotes, and applies an archived patch without executing candidate code:

```sh
python3 scripts/prepare_workspace.py --case C026 --fetch --apply sol --output generated/source/C026-sol
```

`--fetch` explicitly authorizes downloading that source archive. To work offline, pass `--archive /path/to/the/pinned.tar.gz` instead. Use `--apply oss` for an OSS patch, or omit `--apply` for a pristine historical source tree. Empty patches remain empty outcomes. Existing output directories are refused.

To smoke-test restoration using a local C026 tarball:

```sh
python3 scripts/smoke.py --archive /path/to/the/pinned-C026.tar.gz
```

Fresh full source trees can contain unrelated upstream test fixtures. They remain under ignored `generated/`; do not commit them or their Git objects. Human PR diffs and six before-context overrides are included for inspection. They are never supplied to the generation model.

## 3. Runtime reconstruction

Saved generation runtime: Linux amd64, Python 3.8, CPU PyTorch 2.2.2, pytest 7.4.4, with per-case tokenizer/release-family dependency overlays. The original container image ID is:

```text
sha256:0954eb3d9712909cca07991adaec51b54879366f0a174e19f8d8e3d343b94390
```

The Docker image is not bundled in Git. Original base/task Dockerfiles, pinned requirements, patch utility and runtime package freeze are included. A compatible reconstruction can be built from this folder:

```sh
docker build --platform linux/amd64 -t cs588-mbart-pilot:20261116 archive/original-harness/agent-environment
docker build --platform linux/amd64 -t rq3-runtime-rebuilt archive/original-harness/agent-environment/campaign-v2
```

A rebuilt image is **not guaranteed to have the original image digest**: OS base images, package repositories and build tooling can change. The runner requires explicit `--image rq3-runtime-rebuilt --allow-runtime-drift` to use a reconstruction, and records that difference. Original per-case package choices and import/test limitations remain in the evidence; do not silently replace reported outcomes after repairing a runtime.

Model weights and proprietary CLIs must be obtained separately under their terms. The original OSS digest and its campaign's Codex binary SHA-256 are in `data/protocol/oss-campaign.json`; a separate Sol CLI binary digest was not archived. Do not treat the OSS binary hash as proof of the earlier Sol runtime's identity. Check the model digest returned by Ollama's `/api/tags`; do not assume a mutable model tag still identifies the same weights. The original code uses Codex CLI features, Code Mode/MCP interfaces and, for OSS, the Codex `node_repl` runtime. A current generic CLI release may not expose those exact interfaces.

## 4. Fresh coding-agent inference: explicit and potentially costly

Inspect a plan first; this makes no network requests:

```sh
python3 scripts/rerun_generation.py --case C026 --model sol
python3 scripts/rerun_generation.py --case C026 --model oss
```

For actual hosted generation, supply compatible authenticated Codex and Docker runtimes, then a fresh output directory:

```sh
python3 scripts/rerun_generation.py --case C026 --model sol --codex /path/to/codex --allow-runtime-drift --execute --output generated/new-sol-run
```

The default checks the original image identity and, for OSS, its recorded CLI binary hash. Sol reruns require `--allow-runtime-drift` because the historical CLI binary identity cannot be verified. If the original image is also unavailable, explicitly select the reconstructed image:

```sh
python3 scripts/rerun_generation.py --case C026 --model sol --codex /path/to/codex --image rq3-runtime-rebuilt --allow-runtime-drift --execute --output generated/new-sol-reconstructed
```

For OSS, an installed Ollama model with the recorded digest and a compatible Codex node runtime are also required:

```sh
python3 scripts/rerun_generation.py --case C026 --model oss --codex /path/to/codex --ollama /path/to/ollama --node-repl /path/to/node_repl --execute --output generated/new-oss-run
```

The Ollama service on localhost:11434 must be available and have no other loaded model. The original backend helper starts experiment-owned loopback services on ports 11435/11436, restricts parallelism to one, and unloads/stops its services afterward. Do not use those ports for unrelated processes during a rerun.

The runner stages an execution copy of the archived source, restores only the case's historical source into the Docker workspace, and preserves original task instructions and limits. Local executable/image paths are adjusted only in that copy. Unused import-time pilot lookup is removed from the post-run finalizer; the original archived source stays unchanged. All adaptations are logged alongside fresh results.

Use `--case all` only when intentionally authorizing a new full 60-case experiment. It runs sequentially with 180-second cooling breaks. Launcher, backend or method-audit failures stop the rerun after preserving the attempt; candidate test failures remain saved outcomes. No quality-selected retries are made. A rerun is a **new stochastic experiment** and cannot recreate historical interruptions or guarantee identical patches. Original recorded results are never overwritten or pooled with new outcomes.

These paid/local inference commands were **not executed while assembling this package**. Planning, source restoration, patch applicability, code syntax and offline analysis were smoke-tested. Live compatibility depends on available model access, the original private-distribution CLI interfaces and runtime versions. Consult `PROTOCOL.md` before comparing new outcomes with the frozen experiment.

## 5. Fresh blinded automated assessment

Planning uses no account access:

```sh
python3 scripts/rerun_judge.py --packet all
```

Actual replay uses the original macOS file-isolation mechanism and a compatible authenticated Claude CLI:

```sh
python3 scripts/rerun_judge.py --packet P002 --claude /path/to/claude --execute --output generated/new-judge-run
```

The runner passes only a frozen blinded packet and the archived prompt. It disables tools, browser, MCP integrations, project settings and session persistence, and verifies that reference-label reads are denied before each request. Generator mappings and human labels are not sent. It uses `claude-sonnet-5-5` with medium effort and the recorded per-request nominal CLI budget cap. Authentication remains in the operator's account/keychain; no credentials belong in this folder.

`--packet all --execute` submits **150** nonempty packets; it can consume account quota. Empty cases are never sent. Usage-limit/error outcomes stop the runner without retries. Fresh responses and parsed assessments go to the new output directory and are not substituted for original results. The original parser retains the last complete assessment JSON within one response; it does not choose a label across separate attempts.

There is no unisolated fallback on other operating systems. The archived original code and exact frozen packets are included so an alternative isolated runtime can be implemented transparently if needed; it must be reported as a changed execution configuration.

## 6. Integrity and Git

Run `python3 scripts/verify_package.py --relocated` after copying/cloning this folder. If an intentional maintained-package change is made, inspect it first, then regenerate `CHECKSUMS.json` using `--seal`; do not use resealing to conceal unexplained artifact drift. Checksum verification covers research artifacts, code and documentation; `generated/` and Git metadata are excluded.

Only this curated folder belongs in the new repository. Its `.gitignore` keeps caches, source trees, environments, credentials and binary bundles out. No remote upload is performed by any reproduction script.

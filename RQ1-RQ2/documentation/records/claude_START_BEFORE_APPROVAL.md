# This run started before the group approval was complete

Written by the start script for Omid, 2026-12-23T02:08:18.842+00:00.

- Package: `RQ2_NIMA_ANTHROPIC_EXECUTION_FINAL`, the review package. No file in `src/`, `prompts/` or `data/` was changed.
- Nima decided on 2026-12-23 to start the Claude part without waiting for the approved package. Omid had not confirmed this.
- `configs/group_approval.json` is unchanged. Both dates in `approved_by` are empty.

## What the start script did differently

1. It left out one check: the two approval dates. All other checks of the package ran.
2. It did not ask whether Omid has confirmed that both registrations match. `configs/authorizations.json` therefore says
   `"registration_sent_confirmed": false`.
3. After a lost connection it waited for the network before the next request. After temporary provider errors it started the
   package's own runner again. Every request and every failure is in the journals.

The requests are those of the package: same texts, model, effort and limits. The script is `logs/start_claude_run.py`.

## What this means for the merge

`src/merge.py` compares `group_approval_sha256` and `code_sha256`. If the approved package has another approval file or other
code, the merge stops. Omid then decides: accept this run as a recorded deviation, or ask Nima to repeat it.

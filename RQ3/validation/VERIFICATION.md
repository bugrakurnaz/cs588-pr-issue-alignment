# RQ3 package verification

**PASS for offline reproduction of the saved study results.** A separate agent independently checked the exported package, without model calls, Docker, network access or account files. The original research files were not modified.

Verified:

- The 60-case cohort, 120 initial votes, 47 initial agreements and 13 adjudications; final D workbook labels agree with the final paired table.
- Primary Human/Sol distributions: 41/10/8/1 and 48/3/7/2, in Exact/Tangling/Missing/combined order.
- Both paired tables, exact two-sided McNemar tests, Holm correction, pooled bootstrap intervals and stratified sensitivity intervals, calculated independently from data.
- All 180 exploratory mappings, 150 packet/source hashes, 150 assessments, 30 separate no-patch outcomes and 40/60 Sol human/Claude agreement.
- All 150 normalized packet patches preserve their source diff's ordered added/deleted lines; model-facing packets contain no generator mappings/reference labels.
- Original-harness hashes required by the judge manifest, exported-file provenance hashes, reviewer workbook structure and privacy/exclusion checks.
- Relocated offline reproduction with network sockets blocked; generation/judge plan modes and readable review-page generation.

The assembler also smoke-tested C026's pinned source restoration and patch application, changed-file syntax, and both generation conditions' execution-copy staging/runtime imports. These checks started no model or Docker container and executed no candidate code.

Re-run:

```sh
python3 validation/independent_verify.py
python3 scripts/reproduce.py
python3 scripts/verify_package.py --relocated
```

**Limits:** Live model inference was not tested. Fresh runs require compatible external CLIs, model access, Docker/runtime dependencies and (for the original judge isolation) macOS. Stochastic regeneration need not match historical patches. Pattern scans are safeguards, not proof against every conceivable secret. Verification checks artifact/procedure consistency; it does not rejudge semantic alignment or establish code correctness.

Only replication instructions, protocol, results, attribution and this factual verification summary are distributed. No internal review correspondence, manuscript sources or author conversations are included.

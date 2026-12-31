# PR-Issue Alignment: Replication Materials

Replication materials for the CS588 Group 6 project on pull-request-issue alignment.

## Available packages

- [RQ1 and RQ2 - Classification and prompt comparison](RQ1-RQ2/README.md): the original 194-pair Transformers dataset, conventional baseline predictions, 1,164 saved model responses, three prompt conditions, analysis code, results, tables, figures, and verification instructions. These questions share one package and dataset.
- [RQ3 - Human-written and AI-generated PRs](RQ3/README.md): the primary 60-issue comparison and exploratory automated assessment of human, GPT 6.1 Sol and GPT-OSS-20b patches. Includes saved artifacts, prompts, analysis code, and verification instructions.

- [Post hoc analyses](POSTHOC-ANALYSES/README.md): supplementary statistical analyses for RQ1, RQ2 and RQ3.

## Reproduction

Follow the README within each folder. RQ1-RQ2 uses Python 3.13 and pinned dependencies; RQ3 saved-result analysis uses Python 3.11+ and the standard library. Use separate environments for the two packages.

Saved-result reproduction runs offline without API keys. Optional fresh model inference requires external runtimes, account access, and explicit execution; it may incur charges and will not necessarily produce identical responses.

Credentials, manuscript sources, and private project conversations are excluded. Original experimental protocols and run provenance are retained. The RQ1-RQ2 package also contains automatically generated LaTeX table exports; these are result artifacts, not manuscript sources.

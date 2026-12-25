# Optional and paid: new model answers

You do not need this for the results of the study. Use it only to repeat the experiment itself.

## What a new run can and cannot show

* **Statistical reproducibility** (`scripts/reproduce_all.py`): same answers, same calculations, same numbers. This package gives you that.
* **Experimental regeneration** (this folder): same inputs, prompts and settings, but new answers. Hosted models are not deterministic, and a provider can change or remove a model. Expect other labels for some pairs and slightly different scores.

Do not overwrite `predictions/` with new answers.

## Settings of the original runs

| | Claude Sonnet 5.6 | GPT-6.1 Sol |
|---|---|---|
| Model id | `claude-sonnet-5-6` | `gpt-6.1-sol` |
| API | Anthropic Messages | OpenAI Responses |
| Service tier | Standard | Flex (`service_tier="flex"`), never Standard as a fallback |
| Reasoning effort | medium | medium |
| Output limit | 32,000 tokens with reasoning | 32,000 tokens with reasoning |
| Temperature, system prompt, tools | Not sent, none, none | Not sent, none, none |
| Truncation | None | None |
| Requests | 582 (194 pairs x 3 prompts) | 582 |
| Date | 23 December 2026 | 23 December 2026 |
| Input / output tokens | 7,642,102 / 183,103 | 4,736,713 / 48,425 |
| List price per million tokens | 2 USD in, 10 USD out | 1 USD in, 5 USD out |
| Cost at list price | 17.12 USD | 4.98 USD |
| Access date and price source | `configs/models/claude.json` | `configs/models/gpt.json` |
| Environment variable | `ANTHROPIC_API_KEY` | `OPENAI_API_KEY` |

Prices, tiers and model access can change. Check them with the provider before you start. Input tokens differ because each provider counts tokens in its own way. The texts were identical.

## Steps

1. Build the runner in a folder **outside** this repository, because the labels are here:

   ```bash
   python scripts/prepare_regeneration.py --provider gpt --out ../gpt-run
   ```

   The files are checked against the original manifest. Nothing is sent.
2. In the new folder, run `./launch.sh test` and `./launch.sh dry-run` (Windows: `.\launch.bat test`). This is free. The first start creates a separate environment with pinned and hashed packages.
3. Copy `.env.example` to `.env` in that folder and enter your key. Never share this file. Set a spending limit at the provider too.
4. Run `./launch.sh` again and again. It does the next allowed step and names your next task: check the model, count the tokens, send a small paid connection test, and freeze the settings.
5. `./launch.sh authorize --stage primary --max-usd AMOUNT` asks you to type a sentence with the amount and your name. **Without this, no benchmark request is sent.**
6. `./launch.sh run --max-requests 30` sends a first part, `./launch.sh cost` shows the projection, and `./launch.sh` sends the rest.

The runner is the code of the original runs, so its messages name two of the authors and mention files and steps of our group, such as an exchange of registrations. You can ignore them. The approval file records our decision of 2026. It does not authorize your spending, and step 5 does.

`original_manifest.csv` lists all files of the original package with their SHA-256. The preparation script checks every released file against it. Internal guides and report templates are not released. One test that needed them was removed from `tests/test_pipeline.py`. All code that sends requests is unchanged.

## Rate limits and interruptions

* Every answer is written to a journal at once. Stop with Ctrl+C and start the same command again. Finished requests are not sent or paid twice.
* After a rate limit the runner waits as long as the provider asks, or otherwise with growing pauses, and then tries again. Use fewer `--workers` if this happens often.
* Without Flex capacity, a request is not charged and is sent again after a pause, up to 20 times.
* An unreadable answer gets one format retry. A refusal or an unfinished answer is never counted as a classification.
* Before each request, the program reserves its highest possible cost and stops at your limit. This is a local limit, not a billing limit.

Our runs needed no retry, had no failed request, and took about 7 minutes (Claude) and 9 minutes (GPT) between the first and the last record. Your account limits can make this much longer.

## Evaluating a new run

The archive from step 6 has the same record format with more fields. To score it with this code, make a copy of the repository, replace the `responses.jsonl` files there (add `service_tier` at the top level of each record), delete the `predictions.csv` files and write them again with `src.common.llm_runs.parse_run`. The comparison with the archive will then report differences, which is correct.

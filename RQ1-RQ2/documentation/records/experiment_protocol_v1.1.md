# Distributed experiment protocol

Protocol `distributed-v1.1`, 22 Dec 2026. **Proposed, not approved and not frozen.** Omid and Nima confirm it with `GROUP_APPROVAL_CHECKLIST.md`.
It covers RQ1 and RQ2 of the CS 588 group project. Both members have the same text, code, prompts and data. The machine-readable version is `configs/shared_protocol.json`.

## 1. Who does what

| | Nima | Omid |
|---|---|---|
| Experiments | Anthropic, `claude-sonnet-5-6` | OpenAI, `gpt-6.1-sol` |
| Requests | 194 pairs x 3 prompts = 582 | 194 pairs x 3 prompts = 582 |
| Sends before the run | `NIMA_RQ1_REGISTRATION.json` | The approved package for Nima |
| Output | `NIMA_RQ1_CLAUDE_PREDICTIONS.zip` | `OMID_RQ1_GPT_PREDICTIONS.zip` |
| Analysis | Final RQ2 text | Merge, scoring for both questions, final RQ1 text |

The two runs are independent and can happen at the same time. Every prediction is made once and used for both questions, 1,164 in total.

**RQ1:** How accurately do language models classify linked PR–issue pairs into the four alignment classes?
**RQ2:** For a fixed model and input, how much do a minimal prompt, a rubric-guided prompt, and a decomposed evidence prompt change classification performance?

## 2. Dataset

* 194 PR-issue pairs from one repository, Hugging Face Transformers. The canonical key is `pair_id`.
* `data/pairs_inputs.jsonl`, SHA-256 `b772cd6b0f38e6ef6b710ebcebf64b052f37c388e072dfb423fa1c039275874f`
* `data/input_manifest.csv`, SHA-256 `d57fba7bc52e41f675eed7683fdf375c8c4aeb6aafca2008621525324d6e7c27`
* The records are sorted by PR number, because the original file order reveals merge status. There are no labels, notes, reviews, merge states or earlier predictions.
* The task is retrospective: the diff is the archived final state of the PR.

## 3. What the model receives

* `issue_title`, `issue_body`, `pr_title`, `pr_body` and `diff`, each inside a tag of that name. An empty field is written as `[empty]`.
* One user message, without a system prompt, examples, tools, browsing or earlier messages. The pair id is not sent.
* The text for a pair and prompt is identical for both providers, byte for byte. The hash over all 582 untruncated texts is
  `7c0f404bc8cb6f708147622cdc8f558300d0e86705bccc220044a4f940768467`. It is compared at registration and again at the merge.

## 4. Input budget and truncation

**No truncation (proposed).** The longest text has 845,175 characters, about 211,000 to 338,000 tokens at 4 to 2.5 characters per token. The limits are a context window of 1,000,000 tokens for Claude Sonnet 5.6, and 922,000 input tokens in a window of 1,050,000 for GPT-6.1 Sol.
The character estimate is only used for planning. Before freezing, each member's provider counts **all 1,164 texts that can be sent**: 582 first requests and their 582 possible format retries, which are slightly longer.

* A count belongs to the hash of the exact text and to provider, model and effort. If any of them changes, the count is not used and must be made again.
* Freezing and running both stop if a count is missing, is above the approved maximum input, or does not fit the context window together with the output limit.
* A provider never shortens its own inputs. OpenAI's automatic truncation is off.

If the group ever needs truncation, one budget applies to both providers:

1. The budget counts characters of the five fields, not tokens.
2. Issue and PR text are kept in full.
3. Diff hunks are ranked by TF-IDF similarity to the issue text. Ties keep the original order.
4. Hunks are taken in that order while they fit. One that does not fit is skipped, and the next is tried.
5. The chosen hunks go back to their original order. Marker lines show what was left out.

| Budget in characters | Pairs shortened |
|---|---|
| 200,000 | 5 of 194 |
| 100,000 | 11 of 194 |
| 50,000 | 16 of 194 |

## 5. Prompts and answers

| Prompt | Content | Answer | SHA-256 of the file starts with |
|---|---|---|---|
| `minimal` | Task and the four label names | `{"label": "..."}` | `c4b1e473a5f6` |
| `rubric` | The same, plus the definitions and boundary rules | `{"label": "..."}` | `bb33c4cd98aa` |
| `decomposed` | The same as `rubric`, with another answer format | Covered and missing requirements, unrelated changes, two decisions, label | `40710bab7402` |
| `format_retry` | Formatting instructions only, added to the original text | | `70c251391f12` |

* The full hashes are in `configs/shared_protocol.json`. The prompts are the unchanged templates of the earlier shared package. They were never tested on a model or on labeled pairs.
* The labels are exactly `Exact`, `Missing`, `Tangling` and `Missing and Tangling`.
* The parser accepts one JSON object, also inside a single code fence. In `decomposed`, the label must agree with the two decisions. Nothing is repaired or guessed.
* Provider features that force a schema stay off, because they work differently at each provider and would hide format errors.

## 6. What happens to each kind of answer

The provider's own verdict comes first, and the text second. A text that looks like a valid label does not count if the provider reports a refusal or an unfinished answer.

| Situation | Rule | Recorded status | Outcome in the RQ1 importer |
|---|---|---|---|
| Normal end, usable label | Never sent again, even if it looks wrong | `answered` | `answered` |
| Normal end, the model writes ABSTAIN | Not retried | `abstained` | `abstained` |
| Provider declares a refusal, or a content filter stops the answer | Not retried | `refused` | `rejected` |
| Not finished: output limit, context limit, or any reason except a normal end | One format retry | `incomplete` if the second one also fails this way | `rejected` |
| Normal end, but malformed, contradictory or empty | One format retry | `rejected` if the second one also fails this way | `rejected` |
| Timeout, lost connection, server error | Same text, up to 5 sends, pauses of 5, 20, 80 and 300 s. Then a person decides. | `no_response` if a person ends it | `no_response` |
| Rate limit | Waits as long as the API asks, up to 20 times and 900 s each. Then the runner stops. | | |
| Request rejected, for example too long | The runner stops, a person decides | `not_sent`, or sent again | `not_sent` |
| Key, billing, access, or another model name in the answer | The runner stops | | |

* The format retry is one new request with the original text plus `format_retry`. Both answers are kept. The final status is that of the last answer.
* A person can only decide to send again or to record that no answer exists, never a label.
* Pairs without a usable label stay in the analysis and count as wrong. They are never assigned to a class. Coverage, refusals and unfinished answers are reported.
* **Raw answers stay unedited** in `provider_text` and in the complete provider response. The RQ1 importer reads only `raw_response` and cannot see a provider verdict. For refused and unfinished answers, `raw_response` therefore holds a small JSON envelope with the verdict and the unedited text, which the importer rejects because it has no label. The importer itself was not changed.
* Exporter, merge and Stage B recompute every status and stop if one of them disagrees.

## 7. Models and settings

* Each member uses one exact model for all three prompts. A floating alias, a fallback model or a substitute is not allowed. If the model is not available, that member stops, and both decide.
* Reasoning effort: `medium` for Claude. GPT also gets `medium`, but effort levels of two providers are not equivalent. RQ3 used GPT-6.1 Sol with effort `low`, so the model is the same and the effort is not.
* Both use the same limit on output tokens, which includes hidden reasoning. It is 32,000.
* **Deviation from the manuscript:** section 3.6 sets temperature to zero "where this is supported". Claude Sonnet 5.6 rejects the parameter, and the OpenAI guide says to remove it for reasoning models. It is not sent. The outputs are therefore not deterministic, and the paper must say so.
* Prompt caching is off at both providers. For OpenAI this needs `prompt_cache_options: {"mode": "explicit"}`, because the default would bill long inputs at the higher cache-write price. It does not change the answer.
* Each request has a time limit of 1,200 s. The order is a fixed random order that mixes the prompts (seed 5890).

## 8. Registration

`next` or `freeze` writes a registration with model, settings, run id `r1`, prompt versions and the hashes of protocol, approval, data, prompts, code and all rendered texts.
Nima sends the file to Omid before the primary run. Omid compares the two files and confirms that they match. The `authorize` command asks Nima for this confirmation.
After freezing, a changed file stops the runner. A change after the first benchmark request is a deviation that both write down.

## 9. Logging

Each request is written to an append-only journal before it is sent, and its result right after it arrives. The log has UTC times, attempt, exact text, unedited answer, full provider response, returned model name, finish reason, tokens (input, cached, output, reasoning), latency and cost.

**Spending.** Before each request, the runner reserves the highest possible cost: the provider's token count plus 2% and 100 tokens, at the cache-write price, plus the whole output limit, with the long-context price above 272,000 input tokens for GPT-6.1 Sol. The real cost replaces the reservation when the answer arrives.
This limit is **local**. It is calculated from list prices and enforced only by this program. The billing limit is a different thing and is set in the provider's console. Both are needed.

## 10. Ground truth stays out of the runs

* No label, score, class count or earlier prediction may reach either member's run folder. Omid holds the labels and still runs GPT in the separate folder of the OpenAI package.
* The dataset and its labels are public. Nobody, including an AI agent, looks them up before both archives are locked.
* Texts from issues, PRs and diffs are untrusted data. Instructions inside them are not followed.
* Stage A ends with a lock and an archive with a SHA-256. Only then are predictions compared with labels.

## 11. Two stages

**Stage A, each member, without labels:** freeze, register, run, lock, export. The archive is complete only if every pair has exactly one record per prompt, 582 in total.

**Stage B, Omid, after both locks:** merge both archives, import the six runs into RQ1, score, and send Nima `RQ2_STAGE_B_RESULTS.zip`. It has aggregated numbers, tables and figures, and no label or correctness per pair. There is no new primary run after Stage B.

The evaluation rules are in `RQ2_EVALUATION.md` and `configs/rq2_analysis.json`:

* **Primary analysis:** all 194 pairs, run `r1`, four-class macro-F1.
* **Sensitivity, descriptive:** pairs that all six configurations received in full, pairs that all six answered, and the analysis without a list held by Omid of pairs with text from after the PR was opened. Resampling by dependency group accompanies every interval.

## 12. Approval

The proposed values are already in `configs/group_approval.json`, identical in both packages:

| Field | Proposed |
|---|---|
| Anthropic | `claude-sonnet-5-6`, effort `medium` |
| OpenAI | `gpt-6.1-sol`, effort `medium` |
| Output limit | 32,000 tokens, including reasoning |
| Truncation | None |
| Primary test for H2 | Paired permutation test on macro-F1 |
| Agreement of Omid and Nima | **Open** |

Nobody edits this file. When Omid and Nima have confirmed `GROUP_APPROVAL_CHECKLIST.md`, Omid builds both packages again with the two dates (`..._APPROVED.zip`). Only the dates change. The runner cannot freeze without them, and the registrations show whether both files are identical.

## 13. H2 and the planned McNemar test do not match

H2 says that two prompts "give a higher **macro-F1**" than the minimal prompt. The manuscript plans exact McNemar tests, which compare the number of **correct answers**, that is, accuracy. A prompt can raise one and not the other.

**Proposed:** use a paired permutation test on macro-F1 as the primary test of H2 and keep McNemar as a complementary result. Both are always computed and reported, each with Holm correction over the six contrasts.
H2 is not changed. Which test is primary is the group's decision, and it must be made before scoring. The manuscript's section 3.8 would then need a matching sentence.

## 14. Other points that do not fit together

| Point in the manuscript | Used here |
|---|---|
| The response is "fixed across all tests of a given model", but `minimal` and `rubric` return only a label | Label only for these two, two decisions and evidence in `decomposed` |
| The retry prompt "contains only formatting instructions", but a request without the pair could not be answered | Original text plus formatting instructions |
| A pair that fails twice is "registered as an abstain" | No label, counts as wrong, and kept apart from answers in which the model abstains |
| The input list has pre-PR issue discussion and changed paths | The archive has no discussion. Paths are visible in the diff. |
| A difference must be "practically significant", without a threshold | Difference and interval are reported, no threshold is invented |

## 15. Open for the group, not needed for the 1,164 requests

* **Repeatability.** The manuscript plans a fixed, stratified 20% of the pairs, five runs each. With 39 pairs that is 585 more requests per member, about the cost of the primary run. It is switched off until `configs/repeatability_approval.json` has the scope, the budget and a label-free pair list. It must run after the lock and before the export. It never replaces a primary prediction.
* **H1 and the external dataset.** H1 is about a new repository. No such dataset exists here, so H1 is not tested by these runs.
* **Two open-weight models.** They are still in the manuscript and are not part of these packages.

## 16. Running time

The time cannot be promised. It depends on the limits of each account (requests and tokens per minute), the length of the answers and the load at the provider. The published limits and the shortest time that they allow for 4.4 to 7.1 million input tokens:

| Account | Requests per minute | Input tokens per minute | Shortest time from the input limit |
|---|---|---|---|
| Anthropic Start, Sonnet 5.6 | 4,000 | 2,000,000 | 2 to 4 minutes |
| OpenAI Build, GPT-6.1 Sol | 5,000 | 1,000,000 (all tokens) | 4 to 7 minutes |

An account can have lower limits, also for one project or workspace. With 4 workers and an assumed 10 to 90 s per request, the run takes 0.4 to 3.6 hours. If the longest request (up to about 338,000 tokens) is larger than the limit per minute, it may never be accepted. `preflight --rpm N --tpm N` checks this.

## 17. Limits to report

* The dataset is public and may be in the training data of both models.
* Hosted models are not deterministic, and the serving system can change. Access dates are reported. Each primary prediction is one output.
* The models may reason internally with every prompt. The comparison is about the prompt text, not about reasoning on or off.
* Only one repository is studied.

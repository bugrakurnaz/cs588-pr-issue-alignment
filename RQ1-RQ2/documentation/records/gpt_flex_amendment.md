# Protocol amendment A1: Flex Processing for the OpenAI run

22 Dec 2026, proposed by Omid before any model output existed. **Not approved yet.** It changes protocol `distributed-v1.1` in one point.

## The change

The 582 OpenAI requests are sent with `service_tier: "flex"` instead of `"default"`. The reason is cost: Flex costs half of the Standard price.

## What stays the same

* Model `gpt-6.1-sol`, effort `medium`, output limit 32,000 tokens, no truncation, no temperature parameter
* 194 pairs, three prompts, identical texts for both providers, 582 primary predictions, order of the requests
* Rules for refusals, unfinished answers, format retries, failed sends and rate limits
* Merge, RQ1 import, metrics and the tests for RQ2
* **Everything in Nima's Anthropic run**

## Effect on the study

* Flex is another processing class of the same model name. I found no statement by OpenAI that its answers are different, and also none that they are the same. It cannot be tested without paid calls.
* The two providers are then served differently. RQ2 compares prompts within one model, so all three prompts get the same treatment.
* Response times of the two providers are not comparable. Flex can wait for capacity.
* The run can take several sessions and days. The three prompts are mixed in time, so a change at the provider does not affect only one of them.
* If the budget is used up, the run pauses. No scoring is allowed before all 582 records exist.
* OpenAI is winding down the Flex beta without naming a date. A change to Standard during the run would be a new decision by both, written down as a deviation.

Suggested sentence for the paper: "GPT-6.1 Sol was accessed through the OpenAI Responses API with Flex Processing (`service_tier=flex`)."

## Which shared files change

| File | Change |
|---|---|
| `configs/shared_protocol.json`, `configs/rq2_analysis.json`, prompts, data | None |
| All code whose hash is in both registrations | None, byte-identical in both packages |
| `configs/group_approval.json` | None for Flex. It still needs the two dates for the checklist, as before. |
| `DISTRIBUTED_EXPERIMENT_PROTOCOL_FINAL.md`, `GROUP_APPROVAL_CHECKLIST.md` | None. The GPT cost in part B of the checklist (11 to 40 USD) is the Standard price. |
| Nima's package and registration | None. The approved ZIP for Nima is the same with or without Flex. |
| `configs/provider.json` of Omid | Flex price, service tier, two dates for this amendment, hash of the Flex code |
| `src/flex.py`, launchers and guides of Omid | New or changed, only in Omid's package |

The registrations still match, because they compare only the shared files. Omid's registration has the hash of `provider.json`, so Flex is fixed before the first request.

## Agreement

Nima has the checklist, but this amendment is newer. An earlier yes to the checklist does not cover it. Both dates are needed, and the program checks them. Nobody's agreement has been entered.

| | Agreed on (date) |
|---|---|
| Omid | |
| Nima | |

If Nima does not agree, build Omid's package without Flex: `--openai standard`.

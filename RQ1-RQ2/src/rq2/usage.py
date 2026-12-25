"""API usage and cost of the two model runs, summed from the archived response records.

``python -m src.rq2.usage``    writes results/rq2/api_usage.csv

The cost of every request is calculated from its token counts and the recorded list price. ``src/common/llm_runs.py`` compares
it with the cost logged during the run. These are list prices, not invoices.
"""
from __future__ import annotations

import pandas as pd

from src.common.llm_runs import cost_usd, read_responses
from src.common.project import CONDITIONS, PROVIDERS, RQ2_RESULTS


def table() -> pd.DataFrame:
    rows = []
    for provider in PROVIDERS:
        parts = {c: read_responses(provider, c) for c in CONDITIONS}
        parts["all"] = [r for c in CONDITIONS for r in parts[c]]
        for condition, records in parts.items():
            rows.append({"provider": provider, "model_version": records[0]["model_version"], "condition": condition, "requests": len(records),
                         "answered": sum(r["response_status"] == "answered" for r in records), "retries": sum(r["attempt"] > 1 for r in records),
                         "service_tier": "; ".join(sorted({r["service_tier"] for r in records})),
                         **{k: sum(r["usage"][k] for r in records) for k in ("input_tokens", "output_tokens", "reasoning_tokens")},
                         "cost_usd": round(sum(cost_usd(provider, r["usage"], r["service_tier"]) for r in records), 6),
                         "first_request_utc": min(r["utc"] for r in records), "last_request_utc": max(r["utc"] for r in records)})
    return pd.DataFrame(rows)


def main() -> None:
    RQ2_RESULTS.mkdir(parents=True, exist_ok=True)
    t = table()
    t.to_csv(RQ2_RESULTS / "api_usage.csv", index=False, lineterminator="\n", float_format="%.6f")
    print(t[["provider", "condition", "requests", "input_tokens", "output_tokens", "reasoning_tokens", "cost_usd"]].to_string(index=False))


if __name__ == "__main__":
    main()

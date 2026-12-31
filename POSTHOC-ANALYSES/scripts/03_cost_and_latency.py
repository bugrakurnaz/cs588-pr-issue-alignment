"""Recorded cost, latency and tokens. List prices from the token counts, not invoices. The two providers used different service tiers."""
import numpy as np

from common import CONDITIONS, MODELS, llm, responses, save

rows = []
for m, name in MODELS.items():
    for c in CONDITIONS:
        t, raw = llm(m, c), list(responses(m, c).values())
        u = {k: np.array([r["usage"][k] for r in raw]) for k in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens")}
        lat, cost = np.array([r["latency_s"] for r in raw]), np.array([r["cost_usd"] for r in raw])
        q = lambda x: dict(zip(("median", "q1", "q3"), np.percentile(x, [50, 25, 75])))  # noqa: E731
        rows.append(dict(model=name, condition=c, service_tier="/".join(sorted({r["service_tier"] for r in raw})), requests=len(raw), coverage=(t.outcome == "answered").mean(),
                         failures=int((t.outcome != "answered").sum()), retries=int((t.n_attempts > 1).sum()), cost_total_usd=cost.sum(), cost_per_prediction_usd=cost.mean(),
                         **{f"latency_{k}_s": v for k, v in q(lat).items()}, latency_max_s=lat.max(), input_tokens_total=int(u["input_tokens"].sum()), cached_input_tokens_total=int(u["cached_input_tokens"].sum()),
                         output_tokens_total=int(u["output_tokens"].sum()), reasoning_tokens_total=int(u["reasoning_tokens"].sum()),
                         **{f"{k}_median": np.median(u[k]) for k in ("input_tokens", "output_tokens", "reasoning_tokens")}, answers_without_reasoning=int((u["reasoning_tokens"] == 0).sum()),
                         first_request_utc=min(r["utc"] for r in raw), last_request_utc=max(r["utc"] for r in raw)))
print(save(rows, "cost_and_latency.csv").T.to_string())

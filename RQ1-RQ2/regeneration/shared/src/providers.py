"""One request, one answer. Each adapter sends a single user message and returns a ``Reply``.

Every request is independent: no system prompt, no earlier messages, no tools, no browsing, no retrieval, no
fallback model and no automatic SDK retries. The SDKs are imported only when a real call is made.

Requests go to the official address of the provider. A changed address in the environment is ignored.
"""
from __future__ import annotations

import os

from dataclasses import dataclass, field


@dataclass
class Reply:
    text: str                       # unedited text of the answer; "" if the model returned none
    returned_model: str | None
    finish_reason: str | None
    refused: bool = False
    usage: dict = field(default_factory=dict)  # input_tokens, cached_input_tokens, cache_write_tokens, output_tokens, reasoning_tokens
    payload: dict = field(default_factory=dict)  # the complete response object of the provider
    complete: bool = False          # True only if the provider reported a normal end


class SendFailed(Exception):
    """Nothing usable came back. ``kind`` is retryable, rate_limit, request_rejected or fatal."""

    def __init__(self, kind: str, message: str, status: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.kind, self.status, self.retry_after = kind, status, retry_after


def _translate(sdk, e: Exception) -> SendFailed:
    """Both SDKs use the same class names for errors."""
    # A connection that breaks in the middle of a stream raises an error of the HTTP library, not of the SDK.
    if isinstance(e, sdk.APIConnectionError) or type(e).__module__.split(".")[0] in ("httpx", "httpx2", "httpcore", "httpcore2"):
        return SendFailed("retryable", f"{type(e).__name__}: {e}")
    if not isinstance(e, sdk.APIStatusError):
        return SendFailed("fatal", f"{type(e).__name__}: {e}")
    status, after = e.status_code, None
    try:
        after = float(e.response.headers.get("retry-after"))
    except (TypeError, ValueError):
        pass
    code = str(getattr(e, "code", "") or "")
    if status == 429 and code == "insufficient_quota":
        kind = "fatal"
    elif status == 429:
        kind = "rate_limit"
    elif status in (408, 409) or status >= 500 or status < 400:  # below 400: an error event inside a stream
        kind = "retryable"
    elif status in (400, 413, 422):
        kind = "request_rejected"
    else:
        kind = "fatal"  # key, billing, permission or unknown model
    return SendFailed(kind, f"HTTP {status} {code}: {e}"[:2000], status, after)


def _key(name: str) -> str:
    key = os.environ.get(name, "").strip()
    if not key:
        raise SendFailed("fatal", f"{name} is not set. Put it in the file .env or in an environment variable. Never paste it into a chat.")
    return key


class OpenAIProvider:
    """OpenAI Responses API."""

    ADDRESS = "https://api.openai.com/v1"

    def __init__(self, model: dict, timeout_s: float):
        import openai
        self.sdk, self.model = openai, model
        self.client = openai.OpenAI(api_key=_key("OPENAI_API_KEY"), base_url=model.get("base_url") or self.ADDRESS, max_retries=0, timeout=timeout_s)

    def send(self, text: str) -> Reply:
        m = self.model
        extra = {} if m["temperature"] == "not_sent" else {"temperature": m["temperature"]}
        try:
            r = self.client.responses.create(model=m["model_version"], input=text, reasoning={"effort": m["effort"]},
                                             max_output_tokens=m["max_output_tokens"], store=False, truncation="disabled",
                                             prompt_cache_options={"mode": "explicit"},  # without breakpoints: no cache, no cache-write price
                                             service_tier="default", **extra)
        except Exception as e:
            raise _translate(self.sdk, e) from None
        payload = r.model_dump(mode="json")
        if r.status not in ("completed", "incomplete"):
            raise SendFailed("retryable", f"response status {r.status}: {payload.get('error')}")
        refused, parts, complete = False, [], r.status == "completed"
        for item in payload["output"]:
            if item.get("type") == "message" and item.get("status") not in ("completed", None):
                complete = False
            for c in item.get("content") or [] if item.get("type") == "message" else []:
                if c.get("type") == "refusal":
                    refused = True
                    parts.append(c.get("refusal") or "")
                elif c.get("type") == "output_text":
                    parts.append(c.get("text") or "")
        reason = r.status if r.status == "completed" else f"incomplete:{(payload.get('incomplete_details') or {}).get('reason')}"
        refused |= reason == "incomplete:content_filter"
        u = payload.get("usage") or {}
        din, dout = u.get("input_tokens_details") or {}, u.get("output_tokens_details") or {}
        usage = {"input_tokens": u.get("input_tokens"), "cached_input_tokens": din.get("cached_tokens"),
                 "cache_write_tokens": din.get("cache_write_tokens"), "output_tokens": u.get("output_tokens"),
                 "reasoning_tokens": dout.get("reasoning_tokens")}
        return Reply("".join(parts), payload.get("model"), reason, refused, usage, payload, complete)

    def count_tokens(self, text: str) -> int:
        try:
            return self.client.responses.input_tokens.count(model=self.model["model_version"], input=text, truncation="disabled",
                                                            reasoning={"effort": self.model["effort"]}).input_tokens
        except Exception as e:
            raise _translate(self.sdk, e) from None

    def describe_model(self) -> tuple[dict, list[str]]:
        """(what the API says about the model, problems). The API does not report limits or effort levels."""
        try:
            info = self.client.models.retrieve(self.model["model_version"]).model_dump(mode="json")
        except Exception as e:
            raise _translate(self.sdk, e) from None
        return info, [] if info.get("id") == self.model["model_version"] else [f"the API describes {info.get('id')!r} instead"]


class AnthropicProvider:
    """Anthropic Messages API. Streaming only avoids HTTP timeouts; the complete answer is used.

    Claude Sonnet 5.6 always thinks (adaptive). It rejects temperature, top_p, top_k, prefill, thinking budgets and
    ``thinking: disabled``. None of them is sent. Effort is always sent, because the default differs between models.
    """

    ADDRESS = "https://api.anthropic.com"

    def __init__(self, model: dict, timeout_s: float):
        import anthropic
        self.sdk, self.model = anthropic, model
        self.client = anthropic.Anthropic(api_key=_key("ANTHROPIC_API_KEY"), base_url=model.get("base_url") or self.ADDRESS, max_retries=0,
                                          timeout=timeout_s)

    def send(self, text: str) -> Reply:
        m = self.model
        extra = {} if m["temperature"] == "not_sent" else {"extra_body": {"temperature": m["temperature"]}}
        try:
            # The `fallbacks` parameter is left out on purpose: it would let another model answer.
            with self.client.messages.stream(model=m["model_version"], max_tokens=m["max_output_tokens"],
                                             messages=[{"role": "user", "content": text}], thinking={"type": "adaptive"},
                                             output_config={"effort": m["effort"]}, **extra) as stream:
                r = stream.get_final_message()
        except Exception as e:
            raise _translate(self.sdk, e) from None
        payload = r.model_dump(mode="json")
        u = payload.get("usage") or {}
        cached, written = u.get("cache_read_input_tokens") or 0, u.get("cache_creation_input_tokens") or 0
        plain = u.get("input_tokens")
        usage = {"input_tokens": None if plain is None else plain + cached + written, "cached_input_tokens": cached,
                 "cache_write_tokens": written, "output_tokens": u.get("output_tokens"),
                 "reasoning_tokens": (u.get("output_tokens_details") or {}).get("thinking_tokens")}
        text_out = "".join(b.get("text") or "" for b in payload["content"] if b.get("type") == "text")
        return Reply(text_out, payload.get("model"), payload.get("stop_reason"), payload.get("stop_reason") == "refusal", usage, payload,
                     payload.get("stop_reason") == "end_turn")

    def count_tokens(self, text: str) -> int:
        try:
            return self.client.messages.count_tokens(model=self.model["model_version"], thinking={"type": "adaptive"},
                                                     output_config={"effort": self.model["effort"]},
                                                     messages=[{"role": "user", "content": text}]).input_tokens
        except Exception as e:
            raise _translate(self.sdk, e) from None

    def describe_model(self) -> tuple[dict, list[str]]:
        """(what the API says about the model, problems)."""
        m = self.model
        try:
            info = self.client.models.retrieve(m["model_version"]).model_dump(mode="json")
        except Exception as e:
            raise _translate(self.sdk, e) from None
        found, caps = [], info.get("capabilities") or {}
        if info.get("id") != m["model_version"]:
            found.append(f"the API describes {info.get('id')!r} instead")
        if info.get("lifecycle") == "retired":
            found.append("the model is retired")
        if ((caps.get("effort") or {}).get(m["effort"]) or {}).get("supported") is False:
            found.append(f"effort {m['effort']!r} is not supported")
        if (info.get("max_input_tokens") or m["max_input_tokens"]) < m["max_input_tokens"]:
            found.append(f"the API reports a maximum input of {info['max_input_tokens']} tokens, less than the approved {m['max_input_tokens']}")
        if m["max_output_tokens"] and (info.get("max_tokens") or m["max_output_tokens"]) < m["max_output_tokens"]:
            found.append(f"the API reports a maximum output of {info['max_tokens']} tokens, less than the approved {m['max_output_tokens']}")
        return info, found


PROVIDERS = {"openai": OpenAIProvider, "anthropic": AnthropicProvider}

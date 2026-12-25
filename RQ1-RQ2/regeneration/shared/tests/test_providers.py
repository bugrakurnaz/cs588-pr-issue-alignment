"""The two adapters against a local fake server. Checks what is sent and how answers and errors are read. No real API is used."""
from __future__ import annotations

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from src.providers import AnthropicProvider, OpenAIProvider, SendFailed

MODEL = {"model_version": "synthetic-model", "effort": "medium", "max_output_tokens": 1000, "max_input_tokens": 900000, "temperature": "not_sent"}


class Server(BaseHTTPRequestHandler):
    seen: list = []
    status, headers_out, body = 200, {}, b""

    def do_POST(self):
        Server.seen.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
        self.send_response(Server.status)
        for k, v in {"Content-Type": "application/json", "Content-Length": str(len(Server.body)), **Server.headers_out}.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(Server.body)

    def do_GET(self):
        Server.seen.append((self.path, None))
        self.send_response(Server.status)
        for k, v in {"Content-Type": "application/json", "Content-Length": str(len(Server.body)), **Server.headers_out}.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(Server.body)

    def log_message(self, *a):
        pass


ADAPTERS = []  # filled below with the adapters whose SDK is installed


@pytest.fixture()
def server(monkeypatch):
    s = HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{s.server_port}"
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic")
    Server.seen, Server.status, Server.headers_out = [], 200, {}
    MODEL["base_url"] = url
    yield Server
    s.shutdown()
    s.server_close()


def oai(timeout=10):
    pytest.importorskip("openai", reason="not the provider of this package")
    return OpenAIProvider(MODEL | {"base_url": MODEL["base_url"] + "/v1"}, timeout)


def ant(timeout=10):
    pytest.importorskip("anthropic", reason="not the provider of this package")
    return AnthropicProvider(MODEL, timeout)


ADAPTERS += [f for f, name in ((oai, "openai"), (ant, "anthropic")) if importlib.util.find_spec(name)]


def openai_body(content, status="completed", **extra):
    return json.dumps({"id": "r", "object": "response", "created_at": 0, "model": "synthetic-model-returned", "status": status,
                       "output": [{"type": "reasoning", "id": "x", "summary": []},
                                  {"type": "message", "id": "m", "role": "assistant", "status": "completed", "content": content}],
                       "parallel_tool_calls": False, "tool_choice": "auto", "tools": [],
                       "usage": {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 0}, "output_tokens": 30,
                                 "output_tokens_details": {"reasoning_tokens": 20}, "total_tokens": 130}, **extra}).encode()


def anthropic_body(blocks, stop="end_turn"):
    events = [{"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": "synthetic-model-returned", "content": [],
                                                    "stop_reason": None, "stop_sequence": None,
                                                    "usage": {"input_tokens": 60, "cache_read_input_tokens": 40, "cache_creation_input_tokens": 0, "output_tokens": 1}}}]
    for i, text in enumerate(blocks):
        events += [{"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}},
                   {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": text}},
                   {"type": "content_block_stop", "index": i}]
    events += [{"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 30}}, {"type": "message_stop"}]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def test_openai_request_and_answer(server):
    server.body = openai_body([{"type": "output_text", "text": '{"label": "Exact"}', "annotations": []}])
    r = oai().send("the text")
    (path, sent), = server.seen
    assert path == "/v1/responses" and sent["input"] == "the text" and sent["model"] == "synthetic-model"
    assert sent["store"] is False and sent["truncation"] == "disabled" and sent["reasoning"] == {"effort": "medium"}
    assert sent["prompt_cache_options"] == {"mode": "explicit"} and "prompt_cache_breakpoint" not in json.dumps(sent)  # caching is off
    assert not {"tools", "instructions", "previous_response_id", "conversation", "temperature"} & set(sent)
    assert (r.text, r.returned_model, r.finish_reason, r.refused) == ('{"label": "Exact"}', "synthetic-model-returned", "completed", False)
    assert r.usage == {"input_tokens": 100, "cached_input_tokens": 40, "cache_write_tokens": 0, "output_tokens": 30, "reasoning_tokens": 20}


def test_openai_refusal_and_cut_answer(server):
    server.body = openai_body([{"type": "refusal", "refusal": "no"}])
    r = oai().send("x")
    assert r.refused and r.text == "no"
    server.body = openai_body([], "incomplete", incomplete_details={"reason": "max_output_tokens"})
    r = oai().send("x")
    assert not r.refused and not r.complete and r.text == "" and r.finish_reason == "incomplete:max_output_tokens"


ANSWER = {"type": "output_text", "text": '{"label": "Exact"}', "annotations": []}


def test_openai_status_is_read_next_to_a_text_that_looks_valid(server):
    server.body = openai_body([ANSWER])
    r = oai().send("x")
    assert r.complete and not r.refused
    for reason in ("max_output_tokens", "reasoning_deadline_exceeded"):
        server.body = openai_body([ANSWER], "incomplete", incomplete_details={"reason": reason})
        r = oai().send("x")
        assert (r.text, r.complete, r.refused) == (ANSWER["text"], False, False)
    server.body = openai_body([ANSWER], "incomplete", incomplete_details={"reason": "content_filter"})
    assert oai().send("x").refused
    server.body = openai_body([ANSWER, {"type": "refusal", "refusal": "no"}])
    assert oai().send("x").refused
    server.body = openai_body([ANSWER]).replace(b'"role": "assistant", "status": "completed"', b'"role": "assistant", "status": "incomplete"')
    assert not oai().send("x").complete


@pytest.mark.parametrize("stop,complete,refused", [("end_turn", True, False), ("max_tokens", False, False), ("model_context_window_exceeded", False, False),
                                                   ("refusal", False, True), ("pause_turn", False, False), ("something_new", False, False)])
def test_anthropic_status_is_read_next_to_a_text_that_looks_valid(server, stop, complete, refused):
    server.headers_out, server.body = {"Content-Type": "text/event-stream"}, anthropic_body(['{"label": "Exact"}'], stop)
    r = ant().send("x")
    assert (r.text, r.finish_reason, r.complete, r.refused) == ('{"label": "Exact"}', stop, complete, refused)


def test_anthropic_request_and_answer(server):
    server.headers_out, server.body = {"Content-Type": "text/event-stream"}, anthropic_body(['{"label": ', '"Exact"}'])
    r = ant().send("the text")
    (path, sent), = server.seen
    assert path.startswith("/v1/messages") and sent["messages"] == [{"role": "user", "content": "the text"}]
    assert sent["output_config"] == {"effort": "medium"} and sent["max_tokens"] == 1000 and sent["thinking"] == {"type": "adaptive"}
    assert set(sent) == {"model", "max_tokens", "messages", "output_config", "thinking", "stream"}  # no sampling, tools, system prompt or fallbacks
    assert (r.text, r.returned_model, r.finish_reason, r.refused) == ('{"label": "Exact"}', "synthetic-model-returned", "end_turn", False)
    assert r.usage["input_tokens"] == 100 and r.usage["cached_input_tokens"] == 40 and r.usage["output_tokens"] == 30
    server.body = anthropic_body([], "refusal")
    r = ant().send("x")
    assert r.refused and r.text == ""


@pytest.mark.parametrize("adapter", [oai, ant])
@pytest.mark.parametrize("status,kind", [(400, "request_rejected"), (401, "fatal"), (404, "fatal"), (402, "fatal"), (429, "rate_limit"), (500, "retryable"), (529, "retryable")])
def test_errors_are_sorted_and_the_sdk_does_not_retry(server, adapter, status, kind):
    server.status, server.headers_out = status, {"retry-after": "7"}
    server.body = json.dumps({"type": "error", "error": {"type": "synthetic", "message": "synthetic"}}).encode()
    with pytest.raises(SendFailed) as e:
        adapter().send("x")
    assert (e.value.kind, e.value.status, e.value.retry_after, len(server.seen)) == (kind, status, 7.0, 1)


def test_openai_empty_quota_is_a_blocker(server):
    server.status, server.body = 429, json.dumps({"error": {"code": "insufficient_quota", "message": "synthetic", "type": "x"}}).encode()
    with pytest.raises(SendFailed) as e:
        oai().send("x")
    assert e.value.kind == "fatal"


def test_lost_connection_can_be_retried(server):
    MODEL["base_url"] = "http://127.0.0.1:9"
    for adapter in ADAPTERS:
        with pytest.raises(SendFailed) as e:
            adapter(5).send("x")
        assert e.value.kind == "retryable"


def test_token_counting(server):
    for adapter in ADAPTERS:
        server.body = b'{"object": "response.input_tokens", "input_tokens": 12}'
        server.seen = []
        assert adapter().count_tokens("x") == 12
        (path, sent), = server.seen
        assert sent["model"] == "synthetic-model" and (sent.get("output_config") or sent["reasoning"]) == {"effort": "medium"}
        assert path.split("?")[0] in ("/v1/responses/input_tokens", "/v1/messages/count_tokens")


def test_model_check_asks_for_exactly_one_model(server):
    for adapter in ADAPTERS:
        server.seen, server.status = [], 200
        server.body = json.dumps({"id": "synthetic-model", "type": "model", "object": "model", "created": 0, "owned_by": "x", "max_input_tokens": 1000000,
                                  "max_tokens": 128000, "capabilities": {"effort": {"supported": True, "medium": {"supported": True}}}}).encode()
        info, found = adapter().describe_model()
        assert info["id"] == "synthetic-model" and not found and [p.split("?")[0] for p, _ in server.seen] == ["/v1/models/synthetic-model"]
        server.body = server.body.replace(b"synthetic-model", b"another-model")
        assert "another-model" in adapter().describe_model()[1][0]
        server.status = 404
        with pytest.raises(SendFailed) as e:
            adapter().describe_model()
        assert e.value.kind == "fatal" and len(server.seen) == 3


def test_model_check_reads_limits_and_effort(server):
    ant()
    server.body = json.dumps({"id": "synthetic-model", "type": "model", "max_input_tokens": 200000, "max_tokens": 500, "lifecycle": "retired",
                              "capabilities": {"effort": {"supported": True, "medium": {"supported": False}}}}).encode()
    assert len(ant().describe_model()[1]) == 4


def test_only_the_official_address_is_used(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic")
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic")
    model = {k: v for k, v in MODEL.items() if k != "base_url"}
    for cls, name in ((AnthropicProvider, "anthropic"), (OpenAIProvider, "openai")):
        if importlib.util.find_spec(name):
            assert str(cls(model, 5).client.base_url).startswith(cls.ADDRESS)
            monkeypatch.delenv(f"{name.upper()}_API_KEY")
            with pytest.raises(SendFailed, match="is not set"):
                cls(model, 5)


def test_a_stream_that_breaks_or_reports_an_error_can_be_retried(server):
    whole = anthropic_body(['{"label": "Exact"}'])
    server.headers_out = {"Content-Type": "text/event-stream", "Content-Length": str(len(whole))}
    server.body = whole[:len(whole) // 2]  # the connection closes too early
    with pytest.raises(SendFailed) as e:
        ant(5).send("x")
    assert e.value.kind == "retryable"
    server.headers_out = {"Content-Type": "text/event-stream"}
    server.body = b'event: error\ndata: {"type": "error", "error": {"type": "overloaded_error", "message": "synthetic"}}\n\n'
    with pytest.raises(SendFailed) as e:
        ant(5).send("x")
    assert e.value.kind == "retryable"

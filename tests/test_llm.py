"""The cloud (OpenAI-compatible) provider, tested against a tiny fake server so no API key is needed."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from repolens import config, llm


class FakeOpenAI(BaseHTTPRequestHandler):
    seen = []          # every request body, so tests can check what we sent
    mode = "normal"    # "normal" | "rate_limited" | "bad_key" | "tool_use_failed"

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOpenAI.seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})

        if FakeOpenAI.mode == "rate_limited":
            return self._reply(429, {"error": {"message": "slow down"}})
        if FakeOpenAI.mode == "bad_key":
            return self._reply(401, {"error": {"message": "invalid key"}})
        if FakeOpenAI.mode == "tool_use_failed":
            return self._reply(400, {"error": {"message": "Tool choice is none, but model called a tool",
                                               "type": "invalid_request_error", "code": "tool_use_failed"}})

        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for word in ["It ", "is ", "here ", "[a.py:1-2]."]:
                chunk = {"choices": [{"delta": {"content": word}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b'data: {"choices": [], "usage": {"total_tokens": 9}}\n\n')
            self.wfile.write(b"data: [DONE]\n\n")
            return

        already_used_a_tool = any(message["role"] == "tool" for message in body["messages"])
        if body.get("tools") and not already_used_a_tool:
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_abc", "type": "function",
                "function": {"name": "grep", "arguments": json.dumps({"pattern": "load_config"})}}]}
        else:
            message = {"role": "assistant", "content": "Found it [pkg/core.py:4-7]."}
        self._reply(200, {"choices": [{"message": message}]})

    def _reply(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def cloud(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    FakeOpenAI.seen = []
    FakeOpenAI.mode = "normal"
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(config, "LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setattr(config, "LLM_API_KEY", "test-key")
    monkeypatch.setattr(config, "LLM_MODEL", "test-model")
    yield FakeOpenAI
    server.shutdown()


TOOLS = [{"type": "function", "function": {"name": "grep", "description": "search", "parameters": {
    "type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}}}]


def test_chat_returns_tool_calls_in_our_format(cloud):
    reply = llm.chat([{"role": "user", "content": "where is config loaded?"}], tools=TOOLS)
    assert reply["content"] == ""
    assert reply["tool_calls"] == [{"id": "call_abc", "function": {"name": "grep",
                                                                 "arguments": {"pattern": "load_config"}}}]
    sent = cloud.seen[0]
    assert sent["path"] == "/v1/chat/completions"
    assert sent["auth"] == "Bearer test-key"
    assert sent["body"]["model"] == "test-model" and sent["body"]["tool_choice"] == "auto"


def test_tool_results_are_translated_to_openai_format(cloud):
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_abc", "function": {"name": "grep", "arguments": {"pattern": "x"}}}]},
        {"role": "tool", "tool_call_id": "call_abc", "tool_name": "grep", "content": "pkg/core.py:4: def load"},
    ]
    reply = llm.chat(messages, tools=TOOLS)
    assert reply["content"] == "Found it [pkg/core.py:4-7]." and reply["tool_calls"] == []

    sent_messages = cloud.seen[0]["body"]["messages"]
    assistant, tool = sent_messages[1], sent_messages[2]
    assert assistant["tool_calls"][0]["type"] == "function"
    assert assistant["tool_calls"][0]["function"]["arguments"] == '{"pattern": "x"}'   # a JSON string, not a dict
    assert tool == {"role": "tool", "tool_call_id": "call_abc", "content": "pkg/core.py:4: def load"}


def test_stream_yields_text_and_skips_usage_chunk(cloud):
    pieces = list(llm.chat_stream([{"role": "user", "content": "q"}]))
    assert "".join(pieces) == "It is here [a.py:1-2]."


def test_errors_become_readable_messages(cloud):
    cloud.mode = "rate_limited"
    with pytest.raises(RuntimeError, match="rate limit"):
        llm.chat([{"role": "user", "content": "q"}])
    with pytest.raises(RuntimeError, match="rate limit"):
        list(llm.chat_stream([{"role": "user", "content": "q"}]))

    cloud.mode = "bad_key"
    with pytest.raises(RuntimeError, match="rejected the API key"):
        llm.chat([{"role": "user", "content": "q"}])


def test_rejected_tool_call_has_its_own_error_type(cloud):
    # groq does this when the model calls a tool in a request that offered none
    cloud.mode = "tool_use_failed"
    with pytest.raises(llm.ToolCallRejected, match="rejected a tool call"):
        llm.chat([{"role": "user", "content": "q"}])


def test_missing_key_is_caught_before_any_request(cloud, monkeypatch):
    monkeypatch.setattr(config, "LLM_API_KEY", "")
    with pytest.raises(RuntimeError, match="isn't set up"):
        llm.chat([{"role": "user", "content": "q"}])
    assert cloud.seen == []
    assert llm.status()["reachable"] is False


def test_status_for_cloud_provider(cloud):
    assert llm.status() == {"provider": "127.0.0.1", "local": False, "reachable": True,
                            "model": "test-model", "model_installed": True}


def test_prompt_respects_the_size_budget(monkeypatch):
    monkeypatch.setattr(config, "PROMPT_MAX_CHARS", 900)
    monkeypatch.setattr(config, "PROMPT_SNIPPET_CHARS", 300)
    hits = [{"file_path": f"f{i}.py", "start_line": 1, "end_line": 50, "symbol": f"fn{i}", "code": "x = 1\n" * 200}
            for i in range(8)]
    prompt = llm.build_prompt("q", hits)
    assert "[f0.py:1-50]" in prompt and "[f1.py:1-50]" in prompt
    assert "[f7.py:1-50]" not in prompt        # lowest-ranked snippets dropped
    assert "... (cut)" in prompt               # long snippets trimmed
    assert len(prompt) < 1500

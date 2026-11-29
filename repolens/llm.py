"""Talk to the LLM. Two providers behind the same three functions (chat, chat_stream, status):

  ollama   local model through Ollama (default, free, private)
  openai   any "OpenAI-compatible" cloud API: Groq, Google Gemini, OpenRouter...
           (they all copied OpenAI's /chat/completions format, so one piece of code covers them)

pick with REPOLENS_LLM_PROVIDER. for a cloud provider also set
REPOLENS_LLM_BASE_URL, REPOLENS_LLM_API_KEY and REPOLENS_LLM_MODEL.

the rest of the code only ever sees ONE message format (ours, below), and this file translates:
  assistant asking for tools: {"role": "assistant", "content": "", "tool_calls": [
                                  {"id": "call_1", "function": {"name": "grep", "arguments": {"pattern": "x"}}}]}
  a tool's result:            {"role": "tool", "tool_call_id": "call_1", "tool_name": "grep", "content": "..."}
"""

import json
from urllib.parse import urlparse

import requests

from repolens import config

SYSTEM_PROMPT = """You are RepoLens, an assistant that answers questions about a code repository.
Rules:
- Answer ONLY from the code snippets provided. If they don't contain the answer, say so.
- Cite every claim with the snippet's citation in square brackets, like [src/app/auth.py:12-40].
- Be concise. Prefer pointing to the exact function over long explanations."""


class ToolCallRejected(RuntimeError):
    """the provider threw away the model's reply because of a tool call it didn't accept.
    e.g. groq answers 400 "tool_use_failed" when the model writes a broken tool call, or calls a tool
    in a request that didn't offer any. the agent catches this and recovers instead of showing an error"""


def _provider():
    provider = config.LLM_PROVIDER
    if provider not in ("ollama", "openai"):
        raise RuntimeError(f"unknown REPOLENS_LLM_PROVIDER '{provider}', use 'ollama' or 'openai'")
    return provider


# ---------------------------------------------------------------- public: chat / stream / status

def chat(messages, tools=None, model=None, timeout=300):
    """one round trip. returns the assistant message in our format
        ({"role": "assistant", "content": "...", "tool_calls": [...]})"""
    if _provider() == "openai":
        return _openai_chat(messages, tools, model, timeout)
    return _ollama_chat(messages, tools, model, timeout)


def chat_stream(messages, model=None, timeout=300):
    """same as chat() but yields the answer piece by piece as the model writes it"""
    if _provider() == "openai":
        yield from _openai_stream(messages, model, timeout)
    else:
        yield from _ollama_stream(messages, model, timeout)


def status():
    """for /api/health: can we expect answers to work right now?"""
    if config.LLM_PROVIDER == "openai":
        configured = bool(config.LLM_API_KEY and config.LLM_MODEL)
        return {
            "provider": urlparse(config.LLM_BASE_URL).hostname or "cloud",
            "local": False,
            "reachable": configured,
            "model": config.LLM_MODEL,
            "model_installed": configured,
        }

    wanted = config.OLLAMA_MODEL
    try:
        response = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=1.5)
        response.raise_for_status()
        installed = [entry.get("name", "") for entry in response.json().get("models", [])]
    except (requests.RequestException, ValueError):
        return {"provider": "ollama", "local": True, "reachable": False, "model": wanted, "model_installed": False}
    has_model = any(name == wanted or name.split(":")[0] == wanted for name in installed)
    return {"provider": "ollama", "local": True, "reachable": True, "model": wanted, "model_installed": has_model}


# ---------------------------------------------------------------- ollama

def _ollama_messages(messages):
    """our format -> ollama's (it has no tool-call ids, and names the result field tool_name)"""
    converted = []
    for message in messages:
        if message["role"] == "assistant" and message.get("tool_calls"):
            calls = [{"function": {"name": call["function"]["name"], "arguments": call["function"]["arguments"]}}
                     for call in message["tool_calls"]]
            converted.append({"role": "assistant", "content": message.get("content", ""), "tool_calls": calls})
        elif message["role"] == "tool":
            converted.append({"role": "tool", "tool_name": message.get("tool_name", ""),
                              "content": message["content"]})
        else:
            converted.append({"role": message["role"], "content": message.get("content", "")})
    return converted


def _ollama_request(messages, tools, model, timeout, stream):
    chosen_model = model or config.OLLAMA_MODEL
    request_body = {
        "model": chosen_model,
        "messages": _ollama_messages(messages),
        "stream": stream,
        # num_ctx matters: ollama's default window is small and silently cuts off long prompts
        "options": {"temperature": 0.1, "num_ctx": config.OLLAMA_NUM_CTX},
    }
    if tools:
        request_body["tools"] = tools
    try:
        response = requests.post(f"{config.OLLAMA_URL}/api/chat", json=request_body, timeout=timeout, stream=stream)
    except requests.ConnectionError:
        raise RuntimeError(
            f"can't reach Ollama at {config.OLLAMA_URL}. start it with `ollama serve` "
            f"and pull the model with `ollama pull {chosen_model}`"
        )
    if response.status_code == 404:
        raise RuntimeError(f"Ollama doesn't have the model '{chosen_model}'. run `ollama pull {chosen_model}`")
    response.raise_for_status()
    return response


def _ollama_chat(messages, tools, model, timeout):
    reply = _ollama_request(messages, tools, model, timeout, stream=False).json()["message"]
    tool_calls = []
    for index, raw_call in enumerate(reply.get("tool_calls") or []):
        function_part = raw_call.get("function", raw_call)
        tool_calls.append({
            "id": f"call_{index + 1}",
            "function": {"name": function_part.get("name", ""), "arguments": function_part.get("arguments", {})},
        })
    return {"role": "assistant", "content": reply.get("content") or "", "tool_calls": tool_calls}


def _ollama_stream(messages, model, timeout):
    """ollama streams one JSON object per line: {"message": {"content": "Red"}, "done": false}"""
    response = _ollama_request(messages, None, model, timeout, stream=True)
    for raw_line in response.iter_lines():
        if not raw_line:
            continue
        piece = json.loads(raw_line)
        if piece.get("error"):
            raise RuntimeError(f"Ollama error: {piece['error']}")
        text = piece.get("message", {}).get("content", "")
        if text:
            yield text
        if piece.get("done"):
            break


# ---------------------------------------------------------------- openai-compatible (groq, gemini, ...)

def _openai_messages(messages):
    """our format -> openai's (arguments must be a JSON *string*, results point back with tool_call_id)"""
    converted = []
    for message in messages:
        if message["role"] == "assistant" and message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                calls.append({
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["function"]["name"],
                                 "arguments": json.dumps(call["function"]["arguments"])},
                })
            converted.append({"role": "assistant", "content": message.get("content") or None, "tool_calls": calls})
        elif message["role"] == "tool":
            converted.append({"role": "tool", "tool_call_id": message["tool_call_id"], "content": message["content"]})
        else:
            converted.append({"role": message["role"], "content": message.get("content", "")})
    return converted


def _openai_request(messages, tools, model, timeout, stream):
    chosen_model = model or config.LLM_MODEL
    if not config.LLM_API_KEY or not chosen_model:
        raise RuntimeError("the cloud model isn't set up: REPOLENS_LLM_API_KEY and REPOLENS_LLM_MODEL are needed")

    host = urlparse(config.LLM_BASE_URL).hostname or "the model provider"
    request_body = {
        "model": chosen_model,
        "messages": _openai_messages(messages),
        "temperature": 0.1,
        "max_tokens": config.LLM_MAX_TOKENS,
        "stream": stream,
    }
    if tools:
        request_body["tools"] = tools
        request_body["tool_choice"] = "auto"

    url = config.LLM_BASE_URL.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {config.LLM_API_KEY}", "Content-Type": "application/json"}
    try:
        response = requests.post(url, json=request_body, headers=headers, timeout=timeout, stream=stream)
    except requests.ConnectionError:
        raise RuntimeError(f"can't reach {host}. check the server's internet access and REPOLENS_LLM_BASE_URL")

    if response.status_code == 429:
        raise RuntimeError("The free model is at its rate limit right now. Wait a minute and ask again.")
    if response.status_code in (401, 403):
        raise RuntimeError(f"{host} rejected the API key (REPOLENS_LLM_API_KEY).")
    if response.status_code == 404:
        raise RuntimeError(f"{host} doesn't know the model '{chosen_model}' (REPOLENS_LLM_MODEL).")
    if response.status_code == 400 and "tool_use_failed" in response.text:
        raise ToolCallRejected(f"{host} rejected a tool call the model wrote. Ask again, or use Ask mode.")
    if response.status_code >= 400:
        detail = response.text[:200].replace("\n", " ")
        raise RuntimeError(f"{host} answered with an error ({response.status_code}): {detail}")
    return response


def _openai_chat(messages, tools, model, timeout):
    body = _openai_request(messages, tools, model, timeout, stream=False).json()
    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError("the model sent back an empty reply")
    reply = choices[0].get("message", {})

    tool_calls = []
    for index, raw_call in enumerate(reply.get("tool_calls") or []):
        function_part = raw_call.get("function", {})
        raw_arguments = function_part.get("arguments") or "{}"
        try:
            arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
        except json.JSONDecodeError:
            arguments = {}  # model wrote broken JSON -> the tool will answer "bad arguments" and it can retry
        tool_calls.append({
            "id": raw_call.get("id") or f"call_{index + 1}",
            "function": {"name": function_part.get("name", ""), "arguments": arguments if isinstance(arguments, dict) else {}},
        })
    return {"role": "assistant", "content": reply.get("content") or "", "tool_calls": tool_calls}


def _openai_stream(messages, model, timeout):
    """openai-style streaming is Server-Sent Events, one line per piece:
        data: {"choices": [{"delta": {"content": "Red"}}]}
        data: [DONE]"""
    response = _openai_request(messages, None, model, timeout, stream=True)
    for raw_line in response.iter_lines():
        if not raw_line:
            continue
        line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
        if not line.startswith("data:"):
            continue
        data = line[len("data:"):].strip()
        if data == "[DONE]":
            break
        try:
            piece = json.loads(data)
        except json.JSONDecodeError:
            continue
        if piece.get("error"):
            message = piece["error"].get("message", "unknown error") if isinstance(piece["error"], dict) else piece["error"]
            raise RuntimeError(f"model error: {message}")
        choices = piece.get("choices") or []
        if not choices:
            continue  # some providers send a last chunk with only token usage
        text = choices[0].get("delta", {}).get("content")
        if text:
            yield text


# ---------------------------------------------------------------- prompts for single-shot ask

def build_prompt(question, hits):
    """put the retrieved code into the prompt, best hit first.
        there's a size budget: a local 7B model has a small context window and free cloud tiers count
        tokens per minute, so we cut each snippet and drop the lowest-ranked ones if it gets too long"""
    snippet_blocks = []
    used_chars = 0
    for hit in hits:
        citation = f"{hit['file_path']}:{hit['start_line']}-{hit['end_line']}"
        label = hit.get("symbol") or ""
        code = hit["code"]
        if len(code) > config.PROMPT_SNIPPET_CHARS:
            code = code[:config.PROMPT_SNIPPET_CHARS] + "\n... (cut)"
        block = f"[{citation}] {label}\n```\n{code}\n```"
        if snippet_blocks and used_chars + len(block) > config.PROMPT_MAX_CHARS:
            break
        snippet_blocks.append(block)
        used_chars += len(block)
    all_snippets = "\n\n".join(snippet_blocks)
    return f"Code snippets:\n\n{all_snippets}\n\nQuestion: {question}\nAnswer (with citations):"


def ask_messages(question, hits):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(question, hits)},
    ]


def answer_once(question, hits, model=None):
    """single-shot RAG: one retrieval, one LLM call"""
    reply = chat(ask_messages(question, hits), model=model)
    return reply.get("content", "")


ask_ollama = answer_once  # old name, still used by the CLI and the eval

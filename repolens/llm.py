"""Talk to the LLM. Ollama for now; later add Groq / Gemini behind the same chat() function."""

import json

import requests

from repolens import config

SYSTEM_PROMPT = """You are RepoLens, an assistant that answers questions about a code repository.
Rules:
- Answer ONLY from the code snippets provided. If they don't contain the answer, say so.
- Cite every claim with the snippet's citation in square brackets, like [src/app/auth.py:12-40].
- Be concise. Prefer pointing to the exact function over long explanations."""


def chat(messages, tools=None, model=None, timeout=300):
    """one round trip to Ollama. returns the assistant message dict
        ({"role": "assistant", "content": "...", "tool_calls": [...] maybe})"""
    chosen_model = model or config.OLLAMA_MODEL
    request_body = {
        "model": chosen_model,
        "messages": messages,
        "stream": False,
        # num_ctx matters: ollama's default window is small and silently cuts off long prompts
        "options": {"temperature": 0.1, "num_ctx": config.OLLAMA_NUM_CTX},
    }
    if tools:
        request_body["tools"] = tools

    try:
        response = requests.post(f"{config.OLLAMA_URL}/api/chat", json=request_body, timeout=timeout)
    except requests.ConnectionError:
        raise RuntimeError(
            f"can't reach Ollama at {config.OLLAMA_URL}. start it with `ollama serve` "
            f"and pull the model with `ollama pull {chosen_model}`"
        )
    response.raise_for_status()
    return response.json()["message"]


def chat_stream(messages, model=None, timeout=300):
    """same as chat() but yields the answer piece by piece as the model writes it.
        ollama streams one JSON object per line: {"message": {"content": "Red"}, "done": false}"""
    chosen_model = model or config.OLLAMA_MODEL
    request_body = {
        "model": chosen_model,
        "messages": messages,
        "stream": True,
        "options": {"temperature": 0.1, "num_ctx": config.OLLAMA_NUM_CTX},
    }
    try:
        response = requests.post(f"{config.OLLAMA_URL}/api/chat", json=request_body, timeout=timeout, stream=True)
    except requests.ConnectionError:
        raise RuntimeError(
            f"can't reach Ollama at {config.OLLAMA_URL}. start it with `ollama serve` "
            f"and pull the model with `ollama pull {chosen_model}`"
        )
    if response.status_code == 404:
        raise RuntimeError(f"Ollama doesn't have the model '{chosen_model}'. run `ollama pull {chosen_model}`")
    response.raise_for_status()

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


def ask_messages(question, hits):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(question, hits)},
    ]


def build_prompt(question, hits):
    snippet_blocks = []
    for hit in hits:
        citation = f"{hit['file_path']}:{hit['start_line']}-{hit['end_line']}"
        label = hit.get("symbol") or ""
        block = f"[{citation}] {label}\n```\n{hit['code']}\n```"
        snippet_blocks.append(block)
    all_snippets = "\n\n".join(snippet_blocks)
    return f"Code snippets:\n\n{all_snippets}\n\nQuestion: {question}\nAnswer (with citations):"


def ask_ollama(question, hits, model=None):
    """single-shot RAG: one retrieval, one LLM call"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(question, hits)},
    ]
    reply = chat(messages, model=model)
    return reply.get("content", "")

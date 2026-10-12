"""Talk to the LLM. Ollama for now; later add Groq / Gemini behind the same function."""

import requests

from repolens import config

SYSTEM_PROMPT = """You are RepoLens, an assistant that answers questions about a code repository.
Rules:
- Answer ONLY from the code snippets provided. If they don't contain the answer, say so.
- Cite every claim with the snippet's citation in square brackets, like [src/app/auth.py:12-40].
- Be concise. Prefer pointing to the exact function over long explanations."""


def build_prompt(question, hits):
    snippet_blocks = []
    for hit in hits:
        citation = f"{hit['file_path']}:{hit['start_line']}-{hit['end_line']}"
        label = hit.get("symbol") or ""
        block = f"[{citation}] {label}\n```\n{hit['code']}\n```"
        snippet_blocks.append(block)
    all_snippets = "\n\n".join(snippet_blocks)
    return f"Code snippets:\n\n{all_snippets}\n\nQuestion: {question}\nAnswer (with citations):"


def ask_ollama(question, hits, model=None, timeout=180):
    chosen_model = model or config.OLLAMA_MODEL
    user_prompt = build_prompt(question, hits)
    request_body = {
        "model": chosen_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {"temperature": 0.1},
    }
    try:
        response = requests.post(f"{config.OLLAMA_URL}/api/chat", json=request_body, timeout=timeout)
    except requests.ConnectionError:
        raise RuntimeError(
            f"can't reach Ollama at {config.OLLAMA_URL}. start it with `ollama serve` "
            f"and pull the model with `ollama pull {chosen_model}`"
        )
    response.raise_for_status()
    response_json = response.json()
    return response_json["message"]["content"]

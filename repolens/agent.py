"""Agent mode: the LLM drives the search itself, one tool call at a time.

`ask`   = retrieve once -> answer. if the first retrieval misses, the answer is stuck with it.
`agent` = think -> call a tool -> read the result -> call another tool ... -> answer.
          it can read a whole function after a search hit, grep for an exact name,
          or look up who calls something, until it's confident.

analogy: `ask` is handing someone 8 printed pages and asking a question.
         `agent` is handing them the whole repo plus a search box and letting them dig.

tools the model can call:
  search_code(query)                       hybrid retrieval over the index (same as `search`)
  read_file(path, start_line, end_line)    exact lines, with line numbers
  grep(pattern)                            regex over all indexed files
  find_references(symbol)                  where a function/class is used, with the enclosing function
  call_graph(symbol, direction)            callers or callees from the call graph built at index time
  list_files(prefix)                       what files exist

uses Ollama's tool calling (qwen2.5-coder supports it), so it's still free and local.
"""

import json
import re
import time

from repolens import bm25, config, graph, store
from repolens.chunker import SUPPORTED_EXTENSIONS
from repolens.indexer import load_manifest
from repolens.llm import ToolCallRejected
from repolens.repo import iter_source_files, parse_repo_url, repo_id

AGENT_SYSTEM_PROMPT = """You are RepoLens Agent. You answer questions about the GitHub repository {repo} by exploring its code with tools.

How to work:
1. Start with search_code using the key ideas of the question.
2. When a result looks relevant, use read_file to see the full function (search results only show the first lines).
3. For "who calls X" / "what does X call" questions, use call_graph first; find_references also catches non-call uses. For exact strings (error messages, env var names, constants), use grep.
4. Stop as soon as you have enough evidence. Don't call the same tool with the same arguments twice.

Final answer rules:
- Answer in a few sentences, based ONLY on code you actually saw in tool results.
- Cite every claim as [path:start-end] using the real line numbers from the tool results, e.g. [src/app/auth.py:12-40].
- If you couldn't find it, say so instead of guessing."""

FORCE_ANSWER_PROMPT = ("You have used all your tool calls. Write the final answer now, using only what you found, "
                       "with [path:start-end] citations.")

# used for the last call when the agent runs out of steps. no mention of tools on purpose (see _final_messages)
FINAL_SYSTEM_PROMPT = """You are RepoLens. You answer a question about the GitHub repository {repo} from research notes.

Rules:
- Answer in a few sentences, based ONLY on the notes below.
- Cite every claim as [path:start-end] using the real line numbers from the notes, e.g. [src/app/auth.py:12-40].
- If the notes don't contain the answer, say so instead of guessing.
- Write plain text. You cannot look anything else up."""

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Semantic + keyword search over the repository. Returns the best matching functions/classes "
                           "with file path, line range and their first lines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "what you are looking for, in words or identifiers"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines of a file (with line numbers). Use it to see a whole function after a search hit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "file path exactly as shown in results"},
                    "start_line": {"type": "integer", "description": "first line, 1-based"},
                    "end_line": {"type": "integer", "description": "last line (at most 150 lines are returned)"},
                },
                "required": ["path", "start_line", "end_line"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Regex search over all indexed source files. Good for exact names, strings and constants.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Python regular expression"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_references",
            "description": "Find where a function, method or class is used (calls and references, not the definition). "
                           "Each result shows the function it appears in.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "name like 'resolve_redirects' or 'Session.send'"},
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "call_graph",
            "description": "Look up the call graph: which functions call a function (callers), or which functions "
                           "it calls (callees). Returns each with file path and line range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "name like 'resolve_redirects' or 'Session.send'"},
                    "direction": {"type": "string", "enum": ["callers", "callees"],
                                  "description": "callers = who calls it, callees = what it calls"},
                },
                "required": ["symbol", "direction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List indexed source files, optionally only those starting with a path prefix.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prefix": {"type": "string", "description": "path prefix like 'src/requests/' (optional)"},
                },
                "required": [],
            },
        },
    },
]

TOOL_NAMES = {schema["function"]["name"] for schema in TOOL_SCHEMAS}
MAX_READ_LINES = 150
MAX_GREP_RESULTS = 30


class RepoTools:
    """the actual implementations behind the tool schemas, scoped to one indexed repo"""

    def __init__(self, url, strategy="ast", mode=None, rerank_model=None):
        owner, name = parse_repo_url(url)
        self.url = url
        self.repo_name = f"{owner}/{name}"
        self.strategy = strategy
        self.mode = mode or config.DEFAULT_MODE
        self.rerank_model = rerank_model

        collection = store.collection_name(repo_id(owner, name), strategy)
        if collection not in load_manifest():
            raise RuntimeError(f"{self.repo_name} isn't indexed with strategy '{strategy}' yet. run `index` first")

        self.repo_path = config.repos_dir() / owner / name
        if not self.repo_path.exists():
            raise RuntimeError(f"no local checkout at {self.repo_path}. run `index` first")

        # only files we indexed, so the agent can't wander into tests or read random paths
        self.files = [relative for _, relative in iter_source_files(self.repo_path, set(SUPPORTED_EXTENSIONS))]
        self.file_set = set(self.files)
        self._file_lines_cache = {}

        # call graph (indexes from before week 3 don't have one -> the tool says so)
        self.graph = graph.load(collection) if graph.exists(collection) else None

        # function/method ranges per file, so find_references can say which function a line is in
        self.symbol_ranges = {}
        for payload in bm25.load(collection).payloads:
            if payload["kind"] not in ("function", "method"):
                continue
            symbol = re.sub(r" \(part \d+\)$", "", payload["symbol"])
            self.symbol_ranges.setdefault(payload["file_path"], []).append(
                (payload["start_line"], payload["end_line"], symbol))

    # ------------------------------------------------------------ helpers

    def _lines(self, relative_path):
        if relative_path not in self._file_lines_cache:
            full_path = self.repo_path / relative_path
            text = full_path.read_text(encoding="utf-8", errors="replace")
            self._file_lines_cache[relative_path] = text.split("\n")
        return self._file_lines_cache[relative_path]

    def _enclosing_symbol(self, relative_path, line_number):
        best = None
        for start, end, symbol in self.symbol_ranges.get(relative_path, []):
            if start <= line_number <= end:
                span = end - start
                if best is None or span < best[0]:
                    best = (span, symbol)  # smallest range wins (method beats nothing)
        return best[1] if best else "<module level>"

    # ------------------------------------------------------------ tools
    # each returns (text_for_the_model, locations_seen) - locations are used by the eval

    def search_code(self, query, top_k=6):
        from repolens.retriever import retrieve
        hits = retrieve(self.url, query, strategy=self.strategy, mode=self.mode, top_k=top_k,
                        rerank_model=self.rerank_model)
        if not hits:
            return "no results", []
        blocks = []
        locations = []
        for rank, hit in enumerate(hits, start=1):
            first_lines = "\n".join("    " + line for line in hit["code"].split("\n")[:6])
            blocks.append(f"{rank}. {hit['file_path']}:{hit['start_line']}-{hit['end_line']}  "
                          f"{hit.get('symbol', '')}\n{first_lines}")
            locations.append((hit["file_path"], hit["start_line"], hit["end_line"]))
        return "\n\n".join(blocks), locations

    def read_file(self, path, start_line=1, end_line=None):
        path = str(path).strip().lstrip("./")
        if path not in self.file_set:
            close_matches = [f for f in self.files if f.endswith(path) or path.endswith(f)]
            if len(close_matches) == 1:
                path = close_matches[0]
            else:
                return f"error: '{path}' is not an indexed file. use list_files or a path from search results", []

        lines = self._lines(path)
        start_line = max(1, int(start_line or 1))
        end_line = int(end_line) if end_line else start_line + MAX_READ_LINES - 1
        end_line = min(end_line, len(lines), start_line + MAX_READ_LINES - 1)
        if start_line > len(lines):
            return f"error: {path} only has {len(lines)} lines", []

        numbered = [f"{n:>5}  {lines[n - 1]}" for n in range(start_line, end_line + 1)]
        header = f"{path}:{start_line}-{end_line} (file has {len(lines)} lines)"
        return header + "\n" + "\n".join(numbered), [(path, start_line, end_line)]

    def grep(self, pattern):
        try:
            regex = re.compile(pattern)
        except re.error:
            regex = re.compile(re.escape(pattern))  # model sent something like "foo(" -> search it literally

        matches = []
        for relative_path in self.files:
            for line_number, line in enumerate(self._lines(relative_path), start=1):
                if regex.search(line):
                    matches.append(f"{relative_path}:{line_number}: {line.strip()[:160]}")
                    if len(matches) >= MAX_GREP_RESULTS:
                        matches.append(f"... (stopped at {MAX_GREP_RESULTS} matches, use a narrower pattern)")
                        return "\n".join(matches), []
        return ("\n".join(matches) if matches else f"no matches for {pattern!r}"), []

    def find_references(self, symbol):
        name = str(symbol).split(".")[-1].strip().strip("()")
        if not name:
            return "error: give a function or class name", []
        name_regex = re.compile(rf"\b{re.escape(name)}\b")
        definition_regex = re.compile(rf"^\s*(async\s+)?(def|class)\s+{re.escape(name)}\b")

        results = []
        locations = []
        for relative_path in self.files:
            for line_number, line in enumerate(self._lines(relative_path), start=1):
                if not name_regex.search(line) or definition_regex.search(line):
                    continue
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                enclosing = self._enclosing_symbol(relative_path, line_number)
                results.append(f"{relative_path}:{line_number}  in {enclosing}:  {stripped[:140]}")
                for start, end, sym in self.symbol_ranges.get(relative_path, []):
                    if sym == enclosing:
                        locations.append((relative_path, start, end))
                if len(results) >= MAX_GREP_RESULTS:
                    results.append("... (more results cut off)")
                    return "\n".join(results), locations
        if not results:
            return f"no references to {name!r} found (outside its definition)", []
        return "\n".join(results), locations

    def call_graph(self, symbol, direction="callers"):
        if self.graph is None:
            return "error: no call graph for this repo, use find_references instead", []
        if direction not in ("callers", "callees"):
            return "error: direction must be 'callers' or 'callees'", []
        targets = self.graph.find(str(symbol))
        if not targets:
            return f"no function named {symbol!r} in the call graph. try search_code to find the right name", []

        blocks = []
        locations = []
        for head_id in targets[:3]:
            target = self.graph.node_info(head_id)
            if direction == "callers":
                related_ids = self.graph.callers(head_id)
            else:
                related_ids = self.graph.callees(head_id)
            lines = [f"{target['symbol']} ({target['file_path']}:{target['start_line']}-{target['end_line']}) "
                     f"{direction}:"]
            if not related_ids:
                lines.append("  (none found - calls through variables or other files can be missed, "
                             "try find_references)")
            for related_id in related_ids:
                info = self.graph.node_info(related_id)
                lines.append(f"  {info['file_path']}:{info['start_line']}-{info['end_line']}  {info['symbol']}")
                locations.append((info["file_path"], info["start_line"], info["end_line"]))
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks), locations

    def list_files(self, prefix=""):
        prefix = str(prefix or "").strip().lstrip("./")
        chosen = [f for f in self.files if f.startswith(prefix)]
        if not chosen:
            return f"no indexed files start with {prefix!r}", []
        listing = chosen[:200]
        extra = f"\n... and {len(chosen) - 200} more" if len(chosen) > 200 else ""
        return "\n".join(listing) + extra, []

    def run(self, tool_name, arguments):
        """call a tool by name, never raise - errors go back to the model as text so it can recover"""
        if tool_name not in TOOL_NAMES:
            return f"error: unknown tool '{tool_name}'. available: {sorted(TOOL_NAMES)}", []
        tool_function = getattr(self, tool_name)
        try:
            text, locations = tool_function(**arguments)
        except TypeError as error:
            return f"error: bad arguments for {tool_name}: {error}", []
        except Exception as error:  # anything else (index being rebuilt, file vanished...) -> tell the model
            return f"error: {error}", []
        if len(text) > config.AGENT_TOOL_RESULT_CHARS:
            text = text[:config.AGENT_TOOL_RESULT_CHARS] + "\n... (truncated)"
        return text, locations


# ---------------------------------------------------------------- parsing the model's tool calls

def _parse_arguments(raw_arguments):
    if isinstance(raw_arguments, dict):
        return raw_arguments
    if isinstance(raw_arguments, str):
        try:
            parsed = json.loads(raw_arguments)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def extract_tool_calls(reply):
    """returns [(tool_name, arguments_dict), ...]

    normal case: ollama puts them in reply["tool_calls"].
    fallback: small models sometimes write the call as JSON in the text instead, like
      {"name": "search_code", "arguments": {"query": "redirects"}}
    so we try to fish that out too."""
    calls = []
    for raw_call in reply.get("tool_calls") or []:
        function_part = raw_call.get("function", raw_call)
        tool_name = function_part.get("name", "")
        calls.append((tool_name, _parse_arguments(function_part.get("arguments", {}))))
    if calls:
        return calls

    content = (reply.get("content") or "").strip()
    if "{" not in content:
        return []
    cleaned = re.sub(r"^```(?:json)?|```$", "", content, flags=re.MULTILINE).strip()
    candidate_texts = [cleaned]
    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidate_texts.append(cleaned[first_brace:last_brace + 1])

    for candidate in candidate_texts:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        objects = parsed if isinstance(parsed, list) else [parsed]
        for obj in objects:
            if isinstance(obj, dict) and obj.get("name") in TOOL_NAMES:
                raw_arguments = obj.get("arguments", obj.get("parameters", {}))
                calls.append((obj["name"], _parse_arguments(raw_arguments)))
        if calls:
            return calls
    return []


# ---------------------------------------------------------------- running out of steps

def _final_messages(repo_name, question, findings):
    """the conversation for the last "just answer now" call, rewritten as plain text.

    why not reuse the real history: it is full of tool calls, and a model that has been calling tools for
    4 rounds often tries to call one more. this request offers no tools, so groq then throws the whole
    reply away (400 tool_use_failed) and the user gets an error instead of an answer.
    notes in plain text + a prompt that never mentions tools makes that much less likely"""
    note_blocks = []
    for tool_name, arguments, result_text in findings:
        arguments_text = json.dumps(arguments, sort_keys=True)
        note_blocks.append(f"### {tool_name} {arguments_text}\n{result_text}")
    notes = "\n\n".join(note_blocks)

    user_text = f"Question: {question}\n\nResearch notes:\n\n{notes}\n\n{FORCE_ANSWER_PROMPT}"
    return [
        {"role": "system", "content": FINAL_SYSTEM_PROMPT.format(repo=repo_name)},
        {"role": "user", "content": user_text},
    ]


def _fallback_answer(all_locations):
    """last resort when the model can't produce a final answer: point at the code it looked at"""
    unique_citations = []
    for path, start_line, end_line in all_locations:
        citation = f"[{path}:{start_line}-{end_line}]"
        if citation not in unique_citations:
            unique_citations.append(citation)

    text = "I ran out of steps before I could write an answer."
    if unique_citations:
        text += " The most relevant code I looked at: " + ", ".join(unique_citations[:5]) + "."
    text += " Try Ask mode, or a more specific question."
    return text


# ---------------------------------------------------------------- the loop

def run_agent(url, question, max_steps=None, model=None, strategy="ast", mode=None, rerank_model=None,
              on_step=None, chat_fn=None):
    """returns {"answer": str, "steps": [...], "seconds": float, "locations": [...]}"""
    if chat_fn is None:
        from repolens.llm import chat as chat_fn
    max_steps = max_steps or config.AGENT_MAX_STEPS
    started_at = time.perf_counter()

    tools = RepoTools(url, strategy=strategy, mode=mode, rerank_model=rerank_model)
    messages = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT.format(repo=tools.repo_name)},
        {"role": "user", "content": question},
    ]
    steps = []
    findings = []       # (tool_name, arguments, full result text), for the final answer if we run out of steps
    all_locations = []
    seen_calls = set()
    answer = None

    for step_number in range(1, max_steps + 1):
        try:
            reply = chat_fn(messages, tools=TOOL_SCHEMAS, model=model)
        except ToolCallRejected:
            if not steps:
                raise       # nothing found yet, so there is nothing to answer from
            break           # the model wrote a broken tool call -> answer from what we already have
        tool_calls = extract_tool_calls(reply)
        if not tool_calls:
            answer = reply.get("content", "").strip()
            break

        # did the model use real tool calling, or did it write the call as JSON text (small models do that)?
        native_calls = reply.get("tool_calls") or []
        if native_calls:
            messages.append({"role": "assistant", "content": reply.get("content", ""), "tool_calls": native_calls})
        else:
            messages.append({"role": "assistant", "content": reply.get("content", "")})

        for call_index, (tool_name, arguments) in enumerate(tool_calls):
            call_key = (tool_name, json.dumps(arguments, sort_keys=True))
            if call_key in seen_calls:
                result_text, locations = "you already made this exact call, use the earlier result", []
            else:
                seen_calls.add(call_key)
                result_text, locations = tools.run(tool_name, arguments)
                findings.append((tool_name, arguments, result_text))

            all_locations.extend(locations)
            step_record = {"step": step_number, "tool": tool_name, "arguments": arguments,
                           "result_preview": result_text[:300], "locations": locations}
            steps.append(step_record)
            if on_step:
                on_step(step_record)

            if native_calls:
                call_id = native_calls[call_index].get("id", f"call_{call_index + 1}")
                messages.append({"role": "tool", "tool_call_id": call_id, "tool_name": tool_name,
                                 "content": result_text})
            else:
                # no real tool call to answer, so hand the result back as a normal message
                messages.append({"role": "user", "content": f"Result of {tool_name}:\n{result_text}"})

    if answer is None:
        # out of steps -> one last call without tools so it has to answer
        final_messages = _final_messages(tools.repo_name, question, findings)
        try:
            reply = chat_fn(final_messages, tools=None, model=model)
            answer = reply.get("content", "").strip()
        except ToolCallRejected:
            answer = ""
        if not answer:
            answer = _fallback_answer(all_locations)

    return {
        "answer": answer,
        "steps": steps,
        "locations": all_locations,
        "seconds": time.perf_counter() - started_at,
    }

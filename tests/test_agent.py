import json

import pytest

from repolens import bm25, config, graph, store
from repolens.agent import RepoTools, extract_tool_calls, run_agent
from repolens.chunker import chunk_file

CORE = '''import os


def load_config(path):
    """Read settings from a file."""
    with open(path) as f:
        return parse_settings(f.read())


def parse_settings(text):
    settings = {}
    for line in text.splitlines():
        key, _, value = line.partition("=")
        settings[key.strip()] = value.strip()
    return settings


class App:
    def start(self):
        cfg = load_config(os.environ.get("APP_CONFIG", "app.cfg"))
        return cfg
'''


@pytest.fixture
def demo_repo(tmp_path):
    """a tiny fake 'indexed' repo: checkout + manifest + bm25 index (no qdrant / embeddings needed)"""
    original_dir = config.DATA_DIR
    config.use_data_dir(tmp_path)

    repo_dir = config.repos_dir() / "acme" / "demo" / "pkg"
    repo_dir.mkdir(parents=True)
    (repo_dir / "core.py").write_text(CORE)

    collection = store.collection_name("acme__demo", "ast")
    chunks = chunk_file(CORE, "pkg/core.py")
    bm25.build_and_save(collection, [store.chunk_payload(c) for c in chunks])
    bm25.forget(collection)
    graph.build(collection, chunks)
    manifest = {collection: {"repo": "acme/demo", "strategy": "ast", "embed_model": "hashing",
                             "commit": "abc123", "files": 1, "chunks": len(chunks), "index_seconds": 0}}
    config.manifest_path().write_text(json.dumps(manifest))

    yield "acme/demo"
    bm25.forget(collection)
    graph.forget(collection)
    config.use_data_dir(original_dir)


def test_tools_read_grep_references_list(demo_repo):
    tools = RepoTools(demo_repo)

    text, locations = tools.run("read_file", {"path": "pkg/core.py", "start_line": 4, "end_line": 7})
    assert "def load_config(path):" in text and "    4  " in text
    assert locations == [("pkg/core.py", 4, 7)]

    text, _ = tools.run("grep", {"pattern": "APP_CONFIG"})
    assert "pkg/core.py:20:" in text

    text, locations = tools.run("find_references", {"symbol": "load_config"})
    assert "in App.start" in text            # knows which method the call is in
    assert "def load_config" not in text     # definition excluded
    assert ("pkg/core.py", 19, 21) in locations

    text, _ = tools.run("list_files", {"prefix": "pkg"})
    assert text == "pkg/core.py"


def test_call_graph_tool(demo_repo):
    tools = RepoTools(demo_repo)

    text, locations = tools.run("call_graph", {"symbol": "load_config", "direction": "callers"})
    assert "App.start" in text
    assert ("pkg/core.py", 19, 21) in locations

    text, _ = tools.run("call_graph", {"symbol": "load_config", "direction": "callees"})
    assert "parse_settings" in text

    assert tools.run("call_graph", {"symbol": "nope", "direction": "callers"})[0].startswith("no function named")
    assert tools.run("call_graph", {"symbol": "load_config", "direction": "up"})[0].startswith("error")


def test_tools_never_raise_and_block_bad_paths(demo_repo):
    tools = RepoTools(demo_repo)
    assert tools.run("read_file", {"path": "../../etc/passwd", "start_line": 1, "end_line": 3})[0].startswith("error")
    assert tools.run("read_file", {"path": "core.py", "start_line": 1, "end_line": 2})[0].startswith("pkg/core.py")
    assert tools.run("nope", {})[0].startswith("error: unknown tool")
    assert tools.run("grep", {"pattern": "parse_settings("})[0].count("pkg/core.py") == 2  # bad regex -> literal
    assert tools.run("find_references", {"wrong_arg": 1})[0].startswith("error: bad arguments")


def test_extract_tool_calls_native_and_text_fallback():
    native = {"content": "", "tool_calls": [{"function": {"name": "grep", "arguments": {"pattern": "x"}}}]}
    assert extract_tool_calls(native) == [("grep", {"pattern": "x"})]

    as_string = {"tool_calls": [{"function": {"name": "grep", "arguments": '{"pattern": "y"}'}}]}
    assert extract_tool_calls(as_string) == [("grep", {"pattern": "y"})]

    in_text = {"content": '```json\n{"name": "search_code", "arguments": {"query": "config"}}\n```'}
    assert extract_tool_calls(in_text) == [("search_code", {"query": "config"})]

    plain_answer = {"content": "It's in load_config [pkg/core.py:4-7]."}
    assert extract_tool_calls(plain_answer) == []


def test_agent_loop_with_scripted_llm(demo_repo):
    script = [
        {"content": "", "tool_calls": [{"function": {"name": "find_references",
                                                     "arguments": {"symbol": "load_config"}}}]},
        {"content": "", "tool_calls": [{"function": {"name": "read_file",
                                                     "arguments": {"path": "pkg/core.py", "start_line": 4,
                                                                   "end_line": 7}}}]},
        {"content": "App.start calls it [pkg/core.py:19-21]; it reads the file [pkg/core.py:4-7]."},
    ]
    seen_messages = []

    def fake_chat(messages, tools=None, model=None):
        seen_messages.append(list(messages))
        return script[len(seen_messages) - 1]

    result = run_agent(demo_repo, "who loads the config?", chat_fn=fake_chat)
    assert [s["tool"] for s in result["steps"]] == ["find_references", "read_file"]
    assert "[pkg/core.py:19-21]" in result["answer"]
    # tool results were fed back to the model
    last_call = seen_messages[-1]
    assert last_call[-1]["role"] == "tool" and "def load_config" in last_call[-1]["content"]


def test_agent_forces_answer_after_max_steps(demo_repo):
    calls = []

    def stubborn_chat(messages, tools=None, model=None):
        calls.append(tools)
        if tools is None:
            return {"content": "best guess [pkg/core.py:4-7]"}
        return {"content": "", "tool_calls": [{"function": {"name": "grep", "arguments": {"pattern": "def"}}}]}

    result = run_agent(demo_repo, "q", max_steps=3, chat_fn=stubborn_chat)
    assert len(result["steps"]) == 3
    assert calls[-1] is None                       # final call had no tools
    assert result["steps"][1]["result_preview"].startswith("you already made this exact call")
    assert result["answer"] == "best guess [pkg/core.py:4-7]"


def test_final_answer_call_gets_plain_text_notes(demo_repo):
    seen = []

    def stubborn_chat(messages, tools=None, model=None):
        seen.append((tools, list(messages)))
        if tools is None:
            return {"content": "best guess [pkg/core.py:4-7]"}
        return {"content": "", "tool_calls": [{"id": "call_1", "function": {"name": "grep",
                                                                            "arguments": {"pattern": "def load"}}}]}

    run_agent(demo_repo, "where is config loaded?", max_steps=2, chat_fn=stubborn_chat)
    final_tools, final_messages = seen[-1]
    assert final_tools is None
    # no tool-call history in the last request, only plain text (groq rejects the reply otherwise)
    assert [m["role"] for m in final_messages] == ["system", "user"]
    assert not any(m.get("tool_calls") for m in final_messages)
    assert "tool" not in final_messages[0]["content"].lower()
    assert "where is config loaded?" in final_messages[1]["content"]
    assert "def load_config" in final_messages[1]["content"]


def test_agent_recovers_when_the_provider_rejects_a_tool_call(demo_repo):
    from repolens.llm import ToolCallRejected

    calls = []

    def flaky_chat(messages, tools=None, model=None):
        calls.append(tools)
        if len(calls) == 1:
            return {"content": "", "tool_calls": [{"function": {"name": "call_graph",
                                                                "arguments": {"symbol": "load_config"}}}]}
        raise ToolCallRejected("provider rejected a tool call")

    result = run_agent(demo_repo, "who loads the config?", max_steps=4, chat_fn=flaky_chat)
    # step 2 blew up -> it went straight to the final call, that blew up too -> fallback text, not an exception
    assert len(calls) == 3 and calls[-1] is None
    assert len(result["steps"]) == 1
    assert result["answer"].startswith("I ran out of steps")
    assert "[pkg/core.py:" in result["answer"]


def test_agent_still_raises_if_the_first_call_is_rejected(demo_repo):
    from repolens.llm import ToolCallRejected

    def broken_chat(messages, tools=None, model=None):
        raise ToolCallRejected("provider rejected a tool call")

    with pytest.raises(ToolCallRejected):
        run_agent(demo_repo, "q", chat_fn=broken_chat)

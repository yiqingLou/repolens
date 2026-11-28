"""Call graph: who calls what, stored in SQLite (one .sqlite file per collection).

why: vector search and BM25 only look at text. "who calls resolve_proxies?" is about structure,
and the answer (the callers) often never says "resolve proxies" in a way search would rank high.
with the graph we can just look it up.

how it's built (at index time, from the chunker's call lists):
  1. every function/method chunk is a node. long functions split into parts count as ONE node
     (the "head" = part 1), so the graph doesn't care about our chunking.
  2. each call name gets resolved to node(s):
       self.send / this.send -> a method `send` in the same class, else same file, else anywhere
       send                  -> a `send` defined in the same file, else anywhere if there are <= 3 of them
     more than 3 candidates (think `get`, `__init__`) = too ambiguous, we skip it rather than add junk edges.
  3. edges go in a `calls` table: (caller_id, callee_name, callee_id)

tables:
  symbols(chunk_id, head_id, symbol, name, parent_class, file_path, start_line, end_line, kind)
  calls(caller_id, callee_name, callee_id)   callee_id is NULL when we couldn't resolve it
"""

import re
import sqlite3

from repolens import config

MAX_CANDIDATES = 3
RECEIVER_PREFIXES = ("self.", "cls.", "this.")
NODE_KINDS = ("function", "method")


def _graph_path(collection):
    return config.graph_dir() / f"{collection}.sqlite"


def base_symbol(symbol):
    """'Session.send (part 2)' -> 'Session.send'"""
    return re.sub(r" \(part \d+\)$", "", symbol)


def short_name(symbol):
    """'Session.send' -> 'send', 'res.send' -> 'send', 'parse' -> 'parse'"""
    return base_symbol(symbol).split(".")[-1]


def build(collection, chunks):
    """build + save the graph for one collection. returns (node_count, resolved_edge_count)"""
    path = _graph_path(collection)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()

    # 1) nodes. head = the first part of a split function
    head_for_function = {}     # (file, base symbol) -> head chunk
    chunk_to_head = {}
    for chunk in sorted(chunks, key=lambda c: (c.file_path, c.start_line)):
        if chunk.kind not in NODE_KINDS:
            continue
        key = (chunk.file_path, base_symbol(chunk.symbol))
        if key not in head_for_function:
            head_for_function[key] = chunk
        chunk_to_head[chunk.chunk_id] = head_for_function[key]

    heads = list(head_for_function.values())
    by_name = {}
    for head in heads:
        by_name.setdefault(short_name(head.symbol), []).append(head)

    # 2) resolve every call of every head
    edge_rows = []
    for head in heads:
        for call in head.calls:
            for callee in _resolve(call, head, by_name):
                if callee.chunk_id != head.chunk_id:  # skip recursion, it's not interesting
                    edge_rows.append((head.chunk_id, call, callee.chunk_id))
            if not _resolve(call, head, by_name):
                edge_rows.append((head.chunk_id, call, None))

    # 3) save
    connection = sqlite3.connect(path)
    connection.execute("""CREATE TABLE symbols (
        chunk_id TEXT PRIMARY KEY, head_id TEXT, symbol TEXT, name TEXT, parent_class TEXT,
        file_path TEXT, start_line INTEGER, end_line INTEGER, kind TEXT)""")
    connection.execute("CREATE TABLE calls (caller_id TEXT, callee_name TEXT, callee_id TEXT)")
    symbol_rows = []
    for chunk_id, head in chunk_to_head.items():
        symbol_rows.append((chunk_id, head.chunk_id, base_symbol(head.symbol), short_name(head.symbol),
                            head.parent_class, head.file_path, head.start_line, head.end_line, head.kind))
    connection.executemany("INSERT INTO symbols VALUES (?,?,?,?,?,?,?,?,?)", symbol_rows)
    connection.executemany("INSERT INTO calls VALUES (?,?,?)", list(dict.fromkeys(edge_rows)))
    connection.execute("CREATE INDEX idx_symbols_name ON symbols(name)")
    connection.execute("CREATE INDEX idx_symbols_head ON symbols(head_id)")
    connection.execute("CREATE INDEX idx_calls_caller ON calls(caller_id)")
    connection.execute("CREATE INDEX idx_calls_callee ON calls(callee_id)")
    connection.commit()
    connection.close()

    resolved_edges = sum(1 for row in set(edge_rows) if row[2] is not None)
    return len(heads), resolved_edges


def _owner(chunk):
    """the 'class' a function belongs to: its real class, or for js like `res.send = function`, 'res'"""
    if chunk.parent_class:
        return chunk.parent_class
    symbol = base_symbol(chunk.symbol)
    if "." in symbol:
        return symbol.rsplit(".", 1)[0]
    return ""


def _resolve(call, caller, by_name):
    """call string -> list of head chunks it most likely means (empty = unknown / too ambiguous)

    three kinds of call strings come from the chunker:
      "self.send" / "this.send"  method on the same object
      ".copy"                    method on some other object (type unknown)
      "parse"                    plain function call"""
    called_on_self = call.startswith(RECEIVER_PREFIXES)
    called_on_other_object = call.startswith(".")
    name = call.split(".")[-1]
    candidates = by_name.get(name, [])
    if not candidates:
        return []

    if called_on_self:
        caller_owner = _owner(caller)
        same_owner = [c for c in candidates if caller_owner and _owner(c) == caller_owner]
        if same_owner:
            return same_owner

    same_file = [c for c in candidates if c.file_path == caller.file_path]

    if called_on_other_object:
        # x.copy() could be any of 5 copy methods -> only link when there's exactly one
        # (one in this file wins, otherwise exactly one in the whole repo)
        if len(same_file) == 1:
            return same_file
        if not same_file and len(candidates) == 1:
            return candidates
        return []

    if same_file:
        return same_file

    if len(candidates) <= MAX_CANDIDATES:
        return candidates
    return []


class CallGraph:
    """read side. all methods take/return HEAD chunk ids"""

    def __init__(self, collection):
        path = _graph_path(collection)
        if not path.exists():
            raise RuntimeError(f"no call graph for {collection}. re-run `index` (needs the ast strategy)")
        self.connection = sqlite3.connect(path, check_same_thread=False)

    def head_of(self, chunk_id):
        row = self.connection.execute("SELECT head_id FROM symbols WHERE chunk_id = ?", (chunk_id,)).fetchone()
        return row[0] if row else None

    def node_info(self, head_id):
        row = self.connection.execute(
            "SELECT symbol, file_path, start_line, end_line, kind FROM symbols WHERE chunk_id = ?",
            (head_id,)).fetchone()
        if row is None:
            return None
        return {"chunk_id": head_id, "symbol": row[0], "file_path": row[1], "start_line": row[2],
                "end_line": row[3], "kind": row[4]}

    def callers(self, head_id, limit=20):
        rows = self.connection.execute(
            "SELECT DISTINCT caller_id FROM calls WHERE callee_id = ? LIMIT ?", (head_id, limit)).fetchall()
        return [row[0] for row in rows]

    def callees(self, head_id, limit=20):
        rows = self.connection.execute(
            "SELECT DISTINCT callee_id FROM calls WHERE caller_id = ? AND callee_id IS NOT NULL LIMIT ?",
            (head_id, limit)).fetchall()
        return [row[0] for row in rows]

    def neighbors(self, head_id, limit_each=3):
        return self.callers(head_id, limit_each) + self.callees(head_id, limit_each)

    def find(self, name_or_symbol):
        """'resolve_proxies' or 'SessionRedirectMixin.rebuild_proxies' -> head ids"""
        cleaned = name_or_symbol.strip().strip("`'\"()")
        if not cleaned:
            return []
        if "." in cleaned:
            rows = self.connection.execute(
                "SELECT DISTINCT head_id FROM symbols WHERE symbol = ? OR symbol LIKE ?",
                (cleaned, f"%.{cleaned}")).fetchall()
            if rows:
                return [row[0] for row in rows]
            cleaned = cleaned.split(".")[-1]
        rows = self.connection.execute("SELECT DISTINCT head_id FROM symbols WHERE name = ?", (cleaned,)).fetchall()
        return [row[0] for row in rows]

    def known_names(self):
        rows = self.connection.execute("SELECT DISTINCT name FROM symbols").fetchall()
        return {row[0] for row in rows}

    def stats(self):
        node_count = self.connection.execute("SELECT COUNT(DISTINCT head_id) FROM symbols").fetchone()[0]
        edge_count = self.connection.execute(
            "SELECT COUNT(*) FROM calls WHERE callee_id IS NOT NULL").fetchone()[0]
        return {"nodes": node_count, "edges": edge_count}


_loaded = {}


def load(collection):
    cache_key = str(_graph_path(collection))
    if cache_key not in _loaded:
        _loaded[cache_key] = CallGraph(collection)
    return _loaded[cache_key]


def forget(collection):
    graph = _loaded.pop(str(_graph_path(collection)), None)
    if graph is not None:
        graph.connection.close()


def exists(collection):
    return _graph_path(collection).exists()

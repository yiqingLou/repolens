"""Split source files into chunks.

Two chunkers so we can compare them in evals:
  - ast   : tree-sitter, one chunk per function / method / class header (the real one)
  - fixed : every N chars with overlap (baseline A, dumb on purpose)
"""

import hashlib
from dataclasses import dataclass, field

import tree_sitter_python
from tree_sitter import Language, Parser

from repolens import config

PY_LANGUAGE = Language(tree_sitter_python.language())

# file extension -> language name. only python for week 1, js/ts come in week 3
SUPPORTED_EXTENSIONS = {".py": "python"}


@dataclass
class Chunk:
    file_path: str          # relative path inside the repo, e.g. "src/requests/sessions.py"
    start_line: int         # 1-based, inclusive
    end_line: int           # 1-based, inclusive
    code: str
    kind: str               # "function" | "method" | "class" | "module" | "fixed"
    symbol: str = ""        # e.g. "Session.request"
    signature: str = ""     # first line(s) of the def
    docstring: str = ""
    parent_class: str = ""
    chunk_id: str = field(default="")

    def __post_init__(self):
        if not self.chunk_id:
            raw_key = f"{self.file_path}:{self.start_line}-{self.end_line}:{self.symbol}"
            self.chunk_id = hashlib.md5(raw_key.encode()).hexdigest()

    def embedding_text(self):
        """what we actually embed: a small context header + the code.
        the header helps a lot - the model sees the file path and class even if the code doesn't say it"""
        header_lines = [f"# file: {self.file_path}"]
        if self.parent_class:
            header_lines.append(f"# class: {self.parent_class}")
        if self.symbol:
            header_lines.append(f"# {self.kind}: {self.symbol}")
        header = "\n".join(header_lines)
        return header + "\n" + self.code

    def citation(self):
        return f"{self.file_path}:{self.start_line}-{self.end_line}"


# ---------------------------------------------------------------- helpers

def _node_text(node, source_bytes):
    return source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _get_name(node, source_bytes):
    name_node = node.child_by_field_name("name")
    if name_node is None:
        return ""
    return _node_text(name_node, source_bytes)


def _unwrap_decorated(node):
    """@decorator\\ndef f(): ... -> the def node inside (but we keep the decorator lines in the chunk)"""
    if node.type == "decorated_definition":
        inner = node.child_by_field_name("definition")
        if inner is not None:
            return inner
    return node


def _get_docstring(def_node, source_bytes):
    body = def_node.child_by_field_name("body")
    if body is None or body.named_child_count == 0:
        return ""
    first_statement = body.named_children[0]
    if first_statement.type != "expression_statement" or first_statement.named_child_count == 0:
        return ""
    maybe_string = first_statement.named_children[0]
    if maybe_string.type != "string":
        return ""
    raw_docstring = _node_text(maybe_string, source_bytes)
    cleaned_docstring = raw_docstring.strip("\"' \n")
    return cleaned_docstring[:300]


def _get_signature(def_node, source_bytes):
    """everything from 'def'/'class' up to the colon before the body"""
    body = def_node.child_by_field_name("body")
    if body is None:
        return _node_text(def_node, source_bytes).split("\n")[0]
    signature_bytes = source_bytes[def_node.start_byte:body.start_byte]
    signature = signature_bytes.decode("utf-8", errors="replace").strip()
    return " ".join(signature.split())  # squash multi-line signatures into one line


def _split_long_chunk(chunk, source_lines):
    """functions longer than MAX_CHUNK_LINES get cut into windows.
        each window keeps the signature on top so it still makes sense alone"""
    total_lines = chunk.end_line - chunk.start_line + 1
    if total_lines <= config.MAX_CHUNK_LINES:
        return [chunk]

    pieces = []
    window_size = config.MAX_CHUNK_LINES
    window_start = chunk.start_line
    part_number = 1
    while window_start <= chunk.end_line:
        window_end = min(window_start + window_size - 1, chunk.end_line)
        window_code = "\n".join(source_lines[window_start - 1:window_end])
        if part_number > 1:
            # remind the reader which function this piece belongs to
            window_code = f"# (continued) {chunk.signature}\n" + window_code

        piece = Chunk(
            file_path=chunk.file_path,
            start_line=window_start,
            end_line=window_end,
            code=window_code,
            kind=chunk.kind,
            symbol=f"{chunk.symbol} (part {part_number})",
            signature=chunk.signature,
            docstring=chunk.docstring,
            parent_class=chunk.parent_class,
        )
        pieces.append(piece)
        window_start = window_end + 1
        part_number += 1
    return pieces


# ---------------------------------------------------------------- ast chunker

def chunk_python_ast(source_text, file_path):
    source_bytes = source_text.encode("utf-8")
    source_lines = source_text.split("\n")
    parser = Parser(PY_LANGUAGE)
    tree = parser.parse(source_bytes)
    root = tree.root_node

    chunks = []
    module_buffer = []  # top-level stuff that isn't a def/class (imports, constants...)

    def flush_module_buffer():
        if not module_buffer:
            return
        start_line = module_buffer[0].start_point[0] + 1
        end_line = module_buffer[-1].end_point[0] + 1
        code = "\n".join(source_lines[start_line - 1:end_line])
        if code.strip():
            module_chunk = Chunk(
                file_path=file_path, start_line=start_line, end_line=end_line,
                code=code, kind="module", symbol=f"<module {file_path}>",
            )
            chunks.extend(_split_long_chunk(module_chunk, source_lines))
        module_buffer.clear()

    for top_node in root.named_children:
        def_node = _unwrap_decorated(top_node)

        if def_node.type == "function_definition":
            flush_module_buffer()
            function_name = _get_name(def_node, source_bytes)
            function_chunk = Chunk(
                file_path=file_path,
                start_line=top_node.start_point[0] + 1,  # top_node so decorators are included
                end_line=top_node.end_point[0] + 1,
                code=_node_text(top_node, source_bytes),
                kind="function",
                symbol=function_name,
                signature=_get_signature(def_node, source_bytes),
                docstring=_get_docstring(def_node, source_bytes),
            )
            chunks.extend(_split_long_chunk(function_chunk, source_lines))

        elif def_node.type == "class_definition":
            flush_module_buffer()
            chunks.extend(_chunk_class(top_node, def_node, source_bytes, source_lines, file_path))

        else:
            module_buffer.append(top_node)

    flush_module_buffer()
    return chunks


def _chunk_class(outer_node, class_node, source_bytes, source_lines, file_path):
    """one chunk for the class header (signature + docstring + class attrs),
        then one chunk per method"""
    class_name = _get_name(class_node, source_bytes)
    class_signature = _get_signature(class_node, source_bytes)
    class_docstring = _get_docstring(class_node, source_bytes)
    body = class_node.child_by_field_name("body")

    chunks = []
    method_nodes = []
    if body is not None:
        for child in body.named_children:
            inner = _unwrap_decorated(child)
            if inner.type == "function_definition":
                method_nodes.append(child)

    # class header = from 'class' line until right before the first method
    header_start = outer_node.start_point[0] + 1
    if method_nodes:
        header_end = method_nodes[0].start_point[0]  # line before first method (1-based math works out)
    else:
        header_end = outer_node.end_point[0] + 1
    header_end = max(header_end, header_start)

    method_names = [_get_name(_unwrap_decorated(m), source_bytes) for m in method_nodes]
    header_code = "\n".join(source_lines[header_start - 1:header_end])
    if method_names:
        # list the methods so "what does class X do" queries can hit the header
        header_code += "\n    # methods: " + ", ".join(method_names)

    header_chunk = Chunk(
        file_path=file_path, start_line=header_start, end_line=header_end,
        code=header_code, kind="class", symbol=class_name,
        signature=class_signature, docstring=class_docstring,
    )
    chunks.extend(_split_long_chunk(header_chunk, source_lines))

    for method_outer in method_nodes:
        method_def = _unwrap_decorated(method_outer)
        method_name = _get_name(method_def, source_bytes)
        method_chunk = Chunk(
            file_path=file_path,
            start_line=method_outer.start_point[0] + 1,
            end_line=method_outer.end_point[0] + 1,
            code=_node_text(method_outer, source_bytes),
            kind="method",
            symbol=f"{class_name}.{method_name}",
            signature=_get_signature(method_def, source_bytes),
            docstring=_get_docstring(method_def, source_bytes),
            parent_class=class_name,
        )
        chunks.extend(_split_long_chunk(method_chunk, source_lines))

    return chunks


# ---------------------------------------------------------------- fixed-size baseline

def chunk_fixed(source_text, file_path):
    """baseline A: cut every FIXED_CHUNK_CHARS chars with some overlap, no idea about code structure"""
    chunks = []
    chunk_size = config.FIXED_CHUNK_CHARS
    step = chunk_size - config.FIXED_CHUNK_OVERLAP
    text_length = len(source_text)

    start_char = 0
    while start_char < text_length:
        end_char = min(start_char + chunk_size, text_length)
        piece = source_text[start_char:end_char]
        if piece.strip():
            start_line = source_text.count("\n", 0, start_char) + 1
            end_line = start_line + piece.count("\n")
            chunks.append(Chunk(
                file_path=file_path, start_line=start_line, end_line=end_line,
                code=piece, kind="fixed", symbol="",
            ))
        if end_char == text_length:
            break
        start_char += step
    return chunks


# ---------------------------------------------------------------- entry point

def chunk_file(source_text, file_path, strategy="ast"):
    if strategy == "fixed":
        return chunk_fixed(source_text, file_path)

    extension = "." + file_path.rsplit(".", 1)[-1] if "." in file_path else ""
    language = SUPPORTED_EXTENSIONS.get(extension)
    if language == "python":
        try:
            return chunk_python_ast(source_text, file_path)
        except Exception as error:  # parser blew up on weird file -> fall back, don't crash the whole index
            print(f"[chunker] ast failed on {file_path} ({error}), using fixed chunks")
            return chunk_fixed(source_text, file_path)

    return chunk_fixed(source_text, file_path)

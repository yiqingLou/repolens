"""Split source files into chunks.

Two chunkers so we can compare them in evals:
  - ast   : tree-sitter, one chunk per function / method / class header (the real one)
  - fixed : every N chars with overlap (baseline A, dumb on purpose)

languages with an ast chunker: Python, JavaScript (.js .jsx .mjs .cjs), TypeScript (.ts .tsx)

while walking the syntax tree we also write down every call inside each function
(`self.send(...)` -> "self.send", `parse(x)` -> "parse"). the call graph is built from that.
"""

import hashlib
from dataclasses import dataclass, field

import tree_sitter_javascript
import tree_sitter_python
import tree_sitter_typescript
from tree_sitter import Language, Parser

from repolens import config

LANGUAGES = {
    "python": Language(tree_sitter_python.language()),
    "javascript": Language(tree_sitter_javascript.language()),
    "typescript": Language(tree_sitter_typescript.language_typescript()),
    "tsx": Language(tree_sitter_typescript.language_tsx()),
}

# file extension -> language name
SUPPORTED_EXTENSIONS = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
}


def language_for(file_path):
    if "." not in file_path:
        return None
    extension = "." + file_path.rsplit(".", 1)[-1].lower()
    return SUPPORTED_EXTENSIONS.get(extension)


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
    calls: list = field(default_factory=list)   # names called inside, e.g. ["self.send", "merge_setting"]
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


# ---------------------------------------------------------------- shared helpers

def _node_text(node, source_bytes):
    return source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _get_name(node, source_bytes):
    name_node = node.child_by_field_name("name")
    if name_node is None:
        return ""
    return _node_text(name_node, source_bytes)


def _signature_until_body(def_node, source_bytes):
    """everything from the start of the definition up to its body, squashed onto one line"""
    body = def_node.child_by_field_name("body")
    if body is None:
        return _node_text(def_node, source_bytes).split("\n")[0].strip()
    signature_bytes = source_bytes[def_node.start_byte:body.start_byte]
    signature = signature_bytes.decode("utf-8", errors="replace").strip()
    return " ".join(signature.split())


def _split_long_chunk(chunk, source_lines, comment_prefix="#"):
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
            window_code = f"{comment_prefix} (continued) {chunk.signature}\n" + window_code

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
            # every part gets the full call list - the graph treats the parts as one function anyway
            calls=list(chunk.calls),
        )
        pieces.append(piece)
        window_start = window_end + 1
        part_number += 1
    return pieces


def _collect_calls(node, source_bytes, call_type, receiver_words):
    """walk everything under `node` and list what gets called.
        foo(...)        -> "foo"
        self.foo(...)   -> "self.foo"   (python)   this.foo(...) -> "this.foo" (js)
        obj.foo(...)    -> ".foo"       (we don't know obj's type; the dot marks "method on something")
        new Foo(...)    -> "Foo"        (js)"""
    found = []
    seen = set()
    stack = [node]
    while stack:
        current = stack.pop()
        name = ""
        if current.type in (call_type, "new_expression"):
            function_node = current.child_by_field_name("function") or current.child_by_field_name("constructor")
            if function_node is not None:
                name = _call_target_name(function_node, source_bytes, receiver_words)
        if name and name not in seen:
            seen.add(name)
            found.append(name)
        stack.extend(reversed(current.children))
    return found


def _call_target_name(function_node, source_bytes, receiver_words):
    if function_node.type == "identifier":
        return _node_text(function_node, source_bytes)

    if function_node.type in ("attribute", "member_expression"):
        # python attribute: object + attribute, js member_expression: object + property
        object_node = function_node.child_by_field_name("object")
        member_node = function_node.child_by_field_name("attribute") or function_node.child_by_field_name("property")
        if member_node is None:
            return ""
        member_name = _node_text(member_node, source_bytes)
        if object_node is not None and _node_text(object_node, source_bytes) in receiver_words:
            return f"{_node_text(object_node, source_bytes)}.{member_name}"
        return "." + member_name
    return ""


# ---------------------------------------------------------------- python

PY_RECEIVERS = {"self", "cls"}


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


def chunk_python_ast(source_text, file_path):
    source_bytes = source_text.encode("utf-8")
    source_lines = source_text.split("\n")
    parser = Parser(LANGUAGES["python"])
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
            module_calls = []
            for buffered_node in module_buffer:
                module_calls.extend(_collect_calls(buffered_node, source_bytes, "call", PY_RECEIVERS))
            module_chunk = Chunk(
                file_path=file_path, start_line=start_line, end_line=end_line,
                code=code, kind="module", symbol=f"<module {file_path}>",
                calls=list(dict.fromkeys(module_calls)),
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
                signature=_signature_until_body(def_node, source_bytes),
                docstring=_get_docstring(def_node, source_bytes),
                calls=_collect_calls(def_node, source_bytes, "call", PY_RECEIVERS),
            )
            chunks.extend(_split_long_chunk(function_chunk, source_lines))

        elif def_node.type == "class_definition":
            flush_module_buffer()
            chunks.extend(_chunk_python_class(top_node, def_node, source_bytes, source_lines, file_path))

        else:
            module_buffer.append(top_node)

    flush_module_buffer()
    return chunks


def _chunk_python_class(outer_node, class_node, source_bytes, source_lines, file_path):
    """one chunk for the class header (signature + docstring + class attrs),
        then one chunk per method"""
    class_name = _get_name(class_node, source_bytes)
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
        signature=_signature_until_body(class_node, source_bytes),
        docstring=_get_docstring(class_node, source_bytes),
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
            signature=_signature_until_body(method_def, source_bytes),
            docstring=_get_docstring(method_def, source_bytes),
            parent_class=class_name,
            calls=_collect_calls(method_def, source_bytes, "call", PY_RECEIVERS),
        )
        chunks.extend(_split_long_chunk(method_chunk, source_lines))

    return chunks


# ---------------------------------------------------------------- javascript / typescript

JS_RECEIVERS = {"this"}
JS_FUNCTION_VALUES = {"arrow_function", "function_expression", "function", "generator_function"}
JS_CLASS_TYPES = {"class_declaration", "abstract_class_declaration", "class"}
JS_FUNCTION_DECLARATIONS = {"function_declaration", "generator_function_declaration"}
JS_TYPE_DECLARATIONS = {"interface_declaration", "type_alias_declaration", "enum_declaration"}


def _leading_jsdoc_start(node, source_bytes):
    """if a /** ... */ comment sits right above `node`, return the line it starts on (1-based), else None.
        JSDoc is JS's docstring, so we want it inside the chunk"""
    previous = node.prev_sibling
    if previous is None or previous.type != "comment":
        return None
    comment_text = _node_text(previous, source_bytes)
    if not comment_text.startswith("/**"):
        return None
    gap_in_lines = node.start_point[0] - previous.end_point[0]
    if gap_in_lines > 2:  # allow one blank line between the comment and the code (express does that)
        return None
    return previous.start_point[0] + 1


def _jsdoc_summary(node, source_bytes):
    previous = node.prev_sibling
    if previous is None or previous.type != "comment":
        return ""
    comment_text = _node_text(previous, source_bytes)
    if not comment_text.startswith("/**"):
        return ""
    cleaned_lines = [line.strip().lstrip("/*").strip() for line in comment_text.split("\n")]
    return " ".join(line for line in cleaned_lines if line)[:300]


def _function_value_of(declaration_node):
    """const foo = () => {...}  /  let bar = function () {...}  -> (name, function node) pairs"""
    results = []
    for declarator in declaration_node.named_children:
        if declarator.type != "variable_declarator":
            continue
        value_node = declarator.child_by_field_name("value")
        name_node = declarator.child_by_field_name("name")
        if value_node is not None and name_node is not None and value_node.type in JS_FUNCTION_VALUES:
            results.append((name_node, value_node))
    return results


def _assigned_function(statement_node, source_bytes):
    """express style: `res.send = function send(body) {...}` / `exports.foo = () => ...`
        -> (symbol name like 'res.send', function node) or None"""
    if statement_node.type != "expression_statement" or statement_node.named_child_count == 0:
        return None
    expression = statement_node.named_children[0]
    if expression.type != "assignment_expression":
        return None
    left_node = expression.child_by_field_name("left")
    right_node = expression.child_by_field_name("right")
    # chained: `res.set = res.header = function header(...)` -> keep going right until the function
    while right_node is not None and right_node.type == "assignment_expression":
        right_node = right_node.child_by_field_name("right")
    if left_node is None or right_node is None or right_node.type not in JS_FUNCTION_VALUES:
        return None
    left_text = _node_text(left_node, source_bytes)
    if left_text.startswith("module.exports"):
        left_text = left_text.replace("module.exports", "exports", 1)
    return left_text, right_node


def _called_with_function(statement_node, source_bytes):
    """`defineGetter(req, 'protocol', function protocol() {...})` / `app.get('/users', (req, res) => {...})`
        -> (symbol like 'req.protocol' or "app.get('/users')", function node) or None"""
    if statement_node.type != "expression_statement" or statement_node.named_child_count == 0:
        return None
    call_node = statement_node.named_children[0]
    if call_node.type != "call_expression":
        return None
    arguments_node = call_node.child_by_field_name("arguments")
    callee_node = call_node.child_by_field_name("function")
    if arguments_node is None or callee_node is None:
        return None
    arguments = arguments_node.named_children
    function_arguments = [arg for arg in arguments if arg.type in JS_FUNCTION_VALUES]
    if not function_arguments:
        return None
    function_node = function_arguments[-1]

    string_arguments = [arg for arg in arguments if arg.type == "string"]
    callee_text = _node_text(callee_node, source_bytes)
    if (len(arguments) >= 3 and arguments[0].type == "identifier" and arguments[1].type == "string"):
        # defineGetter(obj, 'name', fn) style -> obj.name
        property_name = _node_text(arguments[1], source_bytes).strip("'\"`")
        symbol = f"{_node_text(arguments[0], source_bytes)}.{property_name}"
    elif string_arguments:
        symbol = f"{callee_text}({_node_text(string_arguments[0], source_bytes)})"
    else:
        symbol = _get_name(function_node, source_bytes) or callee_text
    return symbol, function_node


def _exported_declaration(top_node):
    if top_node.type != "export_statement":
        return top_node
    declaration = top_node.child_by_field_name("declaration")
    if declaration is None:
        for child in top_node.named_children:
            if child.type in JS_FUNCTION_DECLARATIONS | JS_CLASS_TYPES | {"lexical_declaration"}:
                return child
        return top_node
    return declaration


def _is_chunked_js_node(top_node, source_bytes):
    """will this top-level node become its own chunk (vs. going into the module buffer)?"""
    inner_node = _exported_declaration(top_node)
    if inner_node.type in JS_FUNCTION_DECLARATIONS | JS_CLASS_TYPES | JS_TYPE_DECLARATIONS:
        return True
    if inner_node.type in ("lexical_declaration", "variable_declaration") and _function_value_of(inner_node):
        return True
    if _assigned_function(top_node, source_bytes) is not None:
        return True
    return _called_with_function(top_node, source_bytes) is not None


def chunk_js_ast(source_text, file_path, language):
    source_bytes = source_text.encode("utf-8")
    source_lines = source_text.split("\n")
    parser = Parser(LANGUAGES[language])
    tree = parser.parse(source_bytes)
    root = tree.root_node

    chunks = []
    module_buffer = []

    def make_function_chunk(outer_node, function_node, symbol, kind="function", parent_class=""):
        start_line = outer_node.start_point[0] + 1
        jsdoc_start = _leading_jsdoc_start(outer_node, source_bytes)
        if jsdoc_start is not None:
            start_line = jsdoc_start
        end_line = outer_node.end_point[0] + 1
        function_chunk = Chunk(
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            code="\n".join(source_lines[start_line - 1:end_line]),
            kind=kind,
            symbol=symbol,
            signature=_signature_until_body(function_node, source_bytes),
            docstring=_jsdoc_summary(outer_node, source_bytes),
            parent_class=parent_class,
            calls=_collect_calls(function_node, source_bytes, "call_expression", JS_RECEIVERS),
        )
        return _split_long_chunk(function_chunk, source_lines, comment_prefix="//")

    def flush_module_buffer():
        if not module_buffer:
            return
        start_line = module_buffer[0].start_point[0] + 1
        end_line = module_buffer[-1].end_point[0] + 1
        code = "\n".join(source_lines[start_line - 1:end_line])
        if code.strip():
            module_calls = []
            for buffered_node in module_buffer:
                module_calls.extend(_collect_calls(buffered_node, source_bytes, "call_expression", JS_RECEIVERS))
            module_chunk = Chunk(
                file_path=file_path, start_line=start_line, end_line=end_line,
                code=code, kind="module", symbol=f"<module {file_path}>",
                calls=list(dict.fromkeys(module_calls)),
            )
            chunks.extend(_split_long_chunk(module_chunk, source_lines, comment_prefix="//"))
        module_buffer.clear()

    for top_node in root.named_children:
        # a JSDoc comment right above a function belongs to that function's chunk,
        # so take it back out of the module buffer (otherwise it shows up twice)
        if (module_buffer and module_buffer[-1].type == "comment"
                and _leading_jsdoc_start(top_node, source_bytes) is not None
                and top_node.type != "comment"):
            jsdoc_node = module_buffer.pop()
            if not _is_chunked_js_node(top_node, source_bytes):
                module_buffer.append(jsdoc_node)  # plain statement -> keep comment with it

        # `export function x` / `export default class Y` -> look at what's being exported
        inner_node = _exported_declaration(top_node)

        if inner_node.type in JS_FUNCTION_DECLARATIONS:
            flush_module_buffer()
            name = _get_name(inner_node, source_bytes) or "default"
            chunks.extend(make_function_chunk(top_node, inner_node, name))

        elif inner_node.type in JS_CLASS_TYPES:
            flush_module_buffer()
            chunks.extend(_chunk_js_class(top_node, inner_node, source_bytes, source_lines, file_path,
                                          make_function_chunk))

        elif inner_node.type in ("lexical_declaration", "variable_declaration") and _function_value_of(inner_node):
            flush_module_buffer()
            for name_node, function_node in _function_value_of(inner_node):
                chunks.extend(make_function_chunk(top_node, function_node, _node_text(name_node, source_bytes)))

        elif _assigned_function(top_node, source_bytes) is not None:
            flush_module_buffer()
            symbol, function_node = _assigned_function(top_node, source_bytes)
            chunks.extend(make_function_chunk(top_node, function_node, symbol))

        elif _called_with_function(top_node, source_bytes) is not None:
            flush_module_buffer()
            symbol, function_node = _called_with_function(top_node, source_bytes)
            chunks.extend(make_function_chunk(top_node, function_node, symbol))

        elif inner_node.type in JS_TYPE_DECLARATIONS:
            # interfaces / types / enums: their own chunk, people do search for them
            flush_module_buffer()
            start_line = top_node.start_point[0] + 1
            jsdoc_start = _leading_jsdoc_start(top_node, source_bytes)
            if jsdoc_start is not None:
                start_line = jsdoc_start
            end_line = top_node.end_point[0] + 1
            type_chunk = Chunk(
                file_path=file_path, start_line=start_line, end_line=end_line,
                code="\n".join(source_lines[start_line - 1:end_line]),
                kind="type", symbol=_get_name(inner_node, source_bytes),
                docstring=_jsdoc_summary(top_node, source_bytes),
            )
            chunks.extend(_split_long_chunk(type_chunk, source_lines, comment_prefix="//"))

        else:
            module_buffer.append(top_node)

    flush_module_buffer()
    return chunks


def _chunk_js_class(outer_node, class_node, source_bytes, source_lines, file_path, make_function_chunk):
    class_name = _get_name(class_node, source_bytes) or "default"
    body = class_node.child_by_field_name("body")

    # methods + arrow-function fields (`handler = () => {...}` is a method in TS land)
    member_entries = []
    if body is not None:
        for member in body.named_children:
            if member.type == "method_definition":
                member_entries.append((member, member, _get_name(member, source_bytes)))
            elif member.type in ("public_field_definition", "field_definition"):
                value_node = member.child_by_field_name("value")
                name_node = member.child_by_field_name("name") or member.child_by_field_name("property")
                if value_node is not None and name_node is not None and value_node.type in JS_FUNCTION_VALUES:
                    member_entries.append((member, value_node, _node_text(name_node, source_bytes)))

    header_start = outer_node.start_point[0] + 1
    jsdoc_start = _leading_jsdoc_start(outer_node, source_bytes)
    if jsdoc_start is not None:
        header_start = jsdoc_start
    if member_entries:
        first_member = member_entries[0][0]
        first_member_line = first_member.start_point[0] + 1
        member_jsdoc = _leading_jsdoc_start(first_member, source_bytes)
        if member_jsdoc is not None:
            first_member_line = member_jsdoc
        header_end = first_member_line - 1
    else:
        header_end = outer_node.end_point[0] + 1
    header_end = max(header_end, header_start)

    header_code = "\n".join(source_lines[header_start - 1:header_end])
    method_names = [entry[2] for entry in member_entries]
    if method_names:
        header_code += "\n  // methods: " + ", ".join(method_names)

    chunks = []
    header_chunk = Chunk(
        file_path=file_path, start_line=header_start, end_line=header_end,
        code=header_code, kind="class", symbol=class_name,
        signature=_signature_until_body(class_node, source_bytes),
        docstring=_jsdoc_summary(outer_node, source_bytes),
    )
    chunks.extend(_split_long_chunk(header_chunk, source_lines, comment_prefix="//"))

    for member_node, function_node, member_name in member_entries:
        chunks.extend(make_function_chunk(member_node, function_node, f"{class_name}.{member_name}",
                                          kind="method", parent_class=class_name))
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

    language = language_for(file_path)
    try:
        if language == "python":
            return chunk_python_ast(source_text, file_path)
        if language in ("javascript", "typescript", "tsx"):
            return chunk_js_ast(source_text, file_path, language)
    except Exception as error:  # parser blew up on weird file -> fall back, don't crash the whole index
        print(f"[chunker] ast failed on {file_path} ({error}), using fixed chunks")
        return chunk_fixed(source_text, file_path)

    return chunk_fixed(source_text, file_path)

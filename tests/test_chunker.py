from repolens import config
from repolens.chunker import chunk_file, chunk_fixed, chunk_python_ast

SAMPLE = '''import os

TIMEOUT = 30


def helper(x):
    """Double it."""
    return x * 2


@dataclass
class Session:
    """Holds cookies."""

    max_redirects = 30

    def __init__(self):
        self.cookies = {}

    @property
    def is_open(self):
        return True

    def send(self, request):
        return helper(request)
'''


def test_ast_chunks_have_right_symbols():
    chunks = chunk_python_ast(SAMPLE, "pkg/sessions.py")
    symbols = [c.symbol for c in chunks]
    assert "helper" in symbols
    assert "Session" in symbols
    assert "Session.__init__" in symbols
    assert "Session.is_open" in symbols
    assert "Session.send" in symbols
    assert any(c.kind == "module" for c in chunks)


def test_ast_line_numbers_point_at_real_code():
    lines = SAMPLE.split("\n")
    chunks = chunk_python_ast(SAMPLE, "pkg/sessions.py")
    for chunk in chunks:
        if chunk.kind in ("function", "method"):
            first_line = lines[chunk.start_line - 1].strip()
            # decorators are kept on top of the function
            assert first_line.startswith("def ") or first_line.startswith("@")


def test_decorator_included_and_docstring_found():
    chunks = chunk_python_ast(SAMPLE, "pkg/sessions.py")
    by_symbol = {c.symbol: c for c in chunks}
    assert "@property" in by_symbol["Session.is_open"].code
    assert by_symbol["helper"].docstring == "Double it."
    assert by_symbol["Session"].docstring == "Holds cookies."
    assert by_symbol["Session.send"].parent_class == "Session"


def test_class_header_lists_methods_and_skips_method_bodies():
    chunks = chunk_python_ast(SAMPLE, "pkg/sessions.py")
    header = next(c for c in chunks if c.symbol == "Session")
    assert "max_redirects" in header.code
    assert "self.cookies" not in header.code
    assert "send" in header.code  # from the "# methods:" line


def test_long_function_gets_split_with_signature():
    body = "\n".join(f"    x{i} = {i}" for i in range(config.MAX_CHUNK_LINES * 2))
    source = f"def big():\n{body}\n"
    chunks = chunk_python_ast(source, "big.py")
    assert len(chunks) >= 2
    assert "(continued) def big()" in chunks[1].code
    assert chunks[0].start_line == 1


def test_fixed_chunker_covers_the_whole_file():
    source = "\n".join(f"line_{i} = {i}" for i in range(500))
    chunks = chunk_fixed(source, "f.py")
    assert chunks[0].start_line == 1
    assert chunks[-1].end_line == 500
    assert all(c.kind == "fixed" for c in chunks)


def test_syntax_error_does_not_crash():
    broken = "def oops(:\n    pass\n"
    chunks = chunk_file(broken, "broken.py")
    assert len(chunks) >= 1

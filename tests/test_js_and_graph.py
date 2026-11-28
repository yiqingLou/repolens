import json

import pytest

from repolens import config, graph
from repolens.chunker import chunk_file, language_for
from repolens.repo import is_generated_file, is_test_file
from repolens.retriever import code_like_names, detect_relation

EXPRESS_STYLE = '''var res = Object.create(http.ServerResponse.prototype);

/**
 * Send a response.
 * @public
 */

res.send = function send(body) {
  this.set('Content-Type', 'text/html');
  return this.end(body);
};

res.set = res.header = function header(field, val) {
  this.setHeader(field, val);
  return this;
};

function createApplication() {
  var app = function (req, res) { app.handle(req, res); };
  return app;
}

module.exports = createApplication;
'''

HONO_STYLE = '''import { compose } from './compose'

export interface Env {
  Bindings?: object
}

type Handler = (c: Context) => Response

/** The main app. */
export class Hono {
  router: Router
  routes: Route[] = []

  get(path: string, handler: Handler) {
    return this.addRoute('GET', path, handler)
  }

  private addRoute(method: string, path: string, handler: Handler) {
    this.routes.push({ method, path, handler })
    return this
  }

  fetch = (request: Request) => {
    return this.dispatch(request)
  }

  private dispatch(request: Request) {
    return compose(this.routes)(request)
  }
}

export const cors = (options?: CorsOptions) => {
  return async function corsMiddleware(c, next) {
    await next()
  }
}
'''


# ---------------------------------------------------------------- chunker

def test_language_detection():
    assert language_for("lib/response.js") == "javascript"
    assert language_for("src/hono.ts") == "typescript"
    assert language_for("src/jsx/dom.tsx") == "tsx"
    assert language_for("README.md") is None


def test_express_style_assignments_become_functions():
    chunks = chunk_file(EXPRESS_STYLE, "lib/response.js")
    by_symbol = {c.symbol: c for c in chunks}
    assert "res.send" in by_symbol and "res.set" in by_symbol and "createApplication" in by_symbol

    send = by_symbol["res.send"]
    assert send.code.startswith("/**")             # JSDoc pulled in even with a blank line between
    assert send.docstring.startswith("Send a response")
    assert send.calls == ["this.set", "this.end"]

    # the JSDoc isn't duplicated in a module chunk
    module_chunks = [c for c in chunks if c.kind == "module"]
    assert all("Send a response" not in c.code for c in module_chunks)


def test_functions_passed_to_calls_become_chunks():
    source = '''defineGetter(req, 'protocol', function protocol() {
  return this.connection.encrypted ? 'https' : 'http';
});

app.get('/users', function (req, res) {
  res.send(listUsers());
});
'''
    symbols = [c.symbol for c in chunk_file(source, "lib/request.js")]
    assert symbols == ["req.protocol", "app.get('/users')"]


def test_typescript_class_methods_types_and_arrow_exports():
    chunks = chunk_file(HONO_STYLE, "src/hono.ts")
    by_symbol = {c.symbol: c for c in chunks}
    assert by_symbol["Env"].kind == "type" and by_symbol["Handler"].kind == "type"
    assert by_symbol["Hono"].kind == "class"
    assert "methods: get, addRoute, fetch, dispatch" in by_symbol["Hono"].code
    assert by_symbol["Hono.fetch"].kind == "method"          # arrow-function field counts as a method
    assert by_symbol["Hono.get"].calls == ["this.addRoute"]
    assert by_symbol["Hono.dispatch"].calls == ["compose"]    # compose(...)(request): the inner call
    assert by_symbol["cors"].kind == "function"
    assert by_symbol["Hono"].code.startswith("/** The main app. */")


def test_js_test_and_generated_files_are_skipped():
    assert is_test_file(("src", "context.test.ts"))
    assert is_test_file(("lib", "app.spec.js"))
    assert is_test_file(("src", "__tests__", "x.ts"))
    assert not is_test_file(("src", "context.ts"))
    assert is_generated_file("jquery.min.js") and is_generated_file("types.d.ts")
    assert not is_generated_file("index.ts")


# ---------------------------------------------------------------- call graph

PY_SOURCE = '''
def resolve_proxies(request, proxies):
    return should_bypass(request)


def should_bypass(request):
    return False


class Session:
    def send(self, request):
        proxies = resolve_proxies(request, {})
        return self.adapter_send(request)

    def adapter_send(self, request):
        return request.copy()


class Redirects:
    def rebuild(self, req):
        return resolve_proxies(req, None)

    def copy(self):
        return 1


class Other:
    def copy(self):
        return 2
'''


@pytest.fixture
def py_graph(tmp_path):
    original_dir = config.DATA_DIR
    config.use_data_dir(tmp_path)
    chunks = chunk_file(PY_SOURCE, "pkg/core.py")
    graph.build("demo__ast", chunks)
    yield graph.load("demo__ast")
    graph.forget("demo__ast")
    config.use_data_dir(original_dir)


def _symbols(call_graph, ids):
    return sorted(call_graph.node_info(i)["symbol"] for i in ids)


def test_graph_callers_and_callees(py_graph):
    target = py_graph.find("resolve_proxies")
    assert len(target) == 1
    assert _symbols(py_graph, py_graph.callers(target[0])) == ["Redirects.rebuild", "Session.send"]
    assert _symbols(py_graph, py_graph.callees(target[0])) == ["should_bypass"]

    send = py_graph.find("Session.send")[0]
    assert _symbols(py_graph, py_graph.callees(send)) == ["Session.adapter_send", "resolve_proxies"]


def test_graph_skips_ambiguous_method_calls(py_graph):
    # request.copy() could be Redirects.copy or Other.copy -> no edge rather than a wrong one
    adapter_send = py_graph.find("adapter_send")[0]
    assert py_graph.callees(adapter_send) == []


# ---------------------------------------------------------------- relationship questions

def test_detect_relation():
    assert detect_relation("Which functions call resolve_proxies?") == "callers"
    assert detect_relation("who calls res.send in express?") == "callers"
    assert detect_relation("Where is merge_setting used?") == "callers"
    assert detect_relation("Which helper methods does BaseClient._build_redirect_request call?") == "callees"
    assert detect_relation("What does merge_environment_settings call?") == "callees"
    assert detect_relation("How are redirects resolved?") is None


def test_code_like_names():
    names = code_like_names("Which helpers does BaseClient._build_redirect_request call, and is `send` one?")
    assert names[0] == "BaseClient._build_redirect_request"
    assert "send" in names                       # backticked counts
    assert "helpers" not in names                # plain words don't
    assert code_like_names("who calls parseBody() or getCookie?") == ["parseBody", "getCookie"]

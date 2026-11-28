from fastapi.testclient import TestClient

from repolens import config, server
from repolens.ratelimit import SlidingWindowLimiter


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_sliding_window_allows_then_blocks_then_recovers():
    clock = FakeClock()
    limiter = SlidingWindowLimiter(clock=clock)

    assert limiter.check("ip1", limit=2, window_seconds=60) == (True, 0)
    clock.now += 10
    assert limiter.check("ip1", limit=2, window_seconds=60) == (True, 0)

    allowed, retry_after = limiter.check("ip1", limit=2, window_seconds=60)
    assert allowed is False
    assert 50 <= retry_after <= 51             # the first request leaves the window in 50 s

    assert limiter.check("ip2", limit=2, window_seconds=60) == (True, 0)   # other visitors aren't affected

    clock.now += 51                            # first request is now older than 60 s
    assert limiter.check("ip1", limit=2, window_seconds=60) == (True, 0)


def test_cost_spends_several_slots_at_once():
    limiter = SlidingWindowLimiter(clock=FakeClock())
    assert limiter.check("shared", limit=10, window_seconds=60, cost=5)[0] is True
    assert limiter.check("shared", limit=10, window_seconds=60, cost=5)[0] is True
    assert limiter.check("shared", limit=10, window_seconds=60, cost=1)[0] is False


def test_forget_old_keys():
    clock = FakeClock()
    limiter = SlidingWindowLimiter(clock=clock)
    limiter.check("old", 5, 60)
    clock.now += 100000
    limiter.check("new", 5, 60)
    limiter.forget_old_keys()
    assert set(limiter.events) == {"new"}


def _fresh_client(monkeypatch, **settings):
    for name, value in settings.items():
        monkeypatch.setattr(config, name, value)
    monkeypatch.setattr(server, "limiter", SlidingWindowLimiter())
    return TestClient(server.app)


def test_search_is_limited_per_visitor(monkeypatch):
    client = _fresh_client(monkeypatch, RATE_LIMIT_ENABLED=True, SEARCH_PER_MINUTE=2, TRUST_PROXY=True)
    body = {"repo": "acme/nothing", "question": "x"}

    def search_as(ip):
        return client.post("/api/search", json=body, headers={"X-Forwarded-For": f"{ip}, 10.0.0.1"})

    assert search_as("1.1.1.1").status_code == 404      # not indexed, but it got past the limiter
    assert search_as("1.1.1.1").status_code == 404
    blocked = search_as("1.1.1.1")
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1
    assert "Wait a minute" in blocked.json()["detail"]
    assert search_as("2.2.2.2").status_code == 404      # a different visitor is fine


def test_forwarded_header_is_ignored_without_trust_proxy(monkeypatch):
    client = _fresh_client(monkeypatch, RATE_LIMIT_ENABLED=True, SEARCH_PER_MINUTE=1, TRUST_PROXY=False)
    body = {"repo": "acme/nothing", "question": "x"}
    assert client.post("/api/search", json=body, headers={"X-Forwarded-For": "1.1.1.1"}).status_code == 404
    # faking a new IP in the header must NOT reset the limit
    assert client.post("/api/search", json=body, headers={"X-Forwarded-For": "9.9.9.9"}).status_code == 429


def test_shared_daily_llm_budget_counts_agent_as_more(monkeypatch):
    client = _fresh_client(monkeypatch, RATE_LIMIT_ENABLED=True, LLM_CALLS_PER_DAY=6, AGENT_COST=5,
                           ASK_PER_MINUTE=100, ASK_PER_DAY=100)
    agent_body = {"repo": "acme/nothing", "question": "x"}
    assert client.post("/api/agent", json=agent_body).status_code == 404   # spends 5 of 6
    assert client.post("/api/ask", json=agent_body).status_code == 404     # spends 1 of 6
    out_of_budget = client.post("/api/ask", json=agent_body)
    assert out_of_budget.status_code == 429
    assert "quota for today" in out_of_budget.json()["detail"]


def test_feature_flags(monkeypatch):
    client = _fresh_client(monkeypatch, ALLOW_ADD_REPOS=False, ALLOW_AGENT=False)
    assert client.get("/api/health").json()["features"] == {"add_repos": False, "agent": False, "search": "full"}
    assert client.post("/api/repos", json={"repo": "psf/requests"}).status_code == 403
    assert client.post("/api/agent", json={"repo": "psf/requests", "question": "x"}).status_code == 403


def test_limits_are_off_by_default(monkeypatch):
    client = _fresh_client(monkeypatch, SEARCH_PER_MINUTE=1)
    body = {"repo": "acme/nothing", "question": "x"}
    for _ in range(5):
        assert client.post("/api/search", json=body).status_code == 404

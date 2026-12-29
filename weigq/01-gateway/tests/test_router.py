from app.config import ModelConfig
from app.routing.router import ModelRouter


def make_model(mid: str, priority: int = 10, caps=None, concurrency: int = 10) -> ModelConfig:
    return ModelConfig(
        id=mid, base_url="http://localhost", model=mid,
        priority=priority, capabilities=caps or ["chat"],
        limits={"concurrency": concurrency},
    )


def test_capability_table_auto_built():
    r = ModelRouter([make_model("a", caps=["chat"]), make_model("b", caps=["chat", "vision"])], {})
    assert r.capability_table["vision"] == ["b"]
    assert set(r.capability_table["chat"]) == {"a", "b"}


def test_candidates_filter_capability():
    r = ModelRouter([make_model("a"), make_model("b", caps=["vision"])], {})
    assert [m.id for m in r.candidates("vision")] == ["b"]


def test_circuit_breaker_opens_after_failures():
    r = ModelRouter([make_model("a", priority=10), make_model("b", priority=5)],
                    {"failure_threshold": 2, "cooldown_seconds": 60})
    assert [m.id for m in r.candidates("chat")] == ["a", "b"]
    r.record_failure("a")
    r.record_failure("a")
    assert [m.id for m in r.candidates("chat")] == ["b"]


def test_success_resets_health():
    r = ModelRouter([make_model("a")], {"failure_threshold": 2})
    r.record_failure("a")
    r.record_success("a", 120.0)
    snap = r.snapshot()["models"]["a"]
    assert snap["failures"] == 0
    assert snap["healthy"] is True
    assert snap["latency_ms"] == 120.0


def test_load_affects_score():
    r = ModelRouter([make_model("a"), make_model("b")], {"failure_threshold": 3})
    r.acquire("a"); r.acquire("a")
    # a 负载更高，理应排在 b 后面
    order = [m.id for m in r.candidates("chat")]
    assert order[0] == "b"

"""端到端冒烟：mock-local 模型 + 完整 complete 链路。"""
from __future__ import annotations

import pytest

from app.config import GatewayConfig, ModelConfig, StorageConfig, TracingConfig
from app.persistence.store import init_store
from app.service import GatewayService
from app.schemas import ChatCompletionRequest


@pytest.fixture
def cfg(tmp_path):
    return GatewayConfig(
        storage=StorageConfig(backend="sqlite", sqlite_url=f"sqlite+aiosqlite:///{tmp_path}/t.db"),
        tracing=TracingConfig(enabled=False),
        models=[ModelConfig(
            id="mock-local", type="llm", provider="mock", base_url="http://x",
            model="mock-local", capabilities=["chat"], priority=10,
        )],
        routing={"failure_threshold": 2},
        retry={"max_attempts": 1},
        prompts={"dir": "config/prompts", "default_template": "system_default",
                 "templates": {"system_default": {"file": "system_default.j2",
                                                  "variables": {"assistant_name": "X", "company": "Y"}}}},
    )


@pytest.mark.asyncio
async def test_complete_returns_choice(cfg, tmp_path):
    store = init_store(cfg)
    await store.init()
    svc = GatewayService(cfg)
    req = ChatCompletionRequest(model="mock-local", messages=[{"role": "user", "content": "你好"}])
    normalized = svc.normalize_chat(req)
    result, model_used = await svc.complete(normalized)
    assert model_used == "mock-local"
    assert "choices" in result
    assert "[mock]" in result["choices"][0]["message"]["content"]

    # 校验请求已落库
    rec = await store.get_request(normalized.request_id)
    assert rec is not None
    assert rec["status"] == "success"
    await store.close()


@pytest.mark.asyncio
async def test_stream_emits_events(cfg):
    store = init_store(cfg)
    await store.init()
    svc = GatewayService(cfg)
    req = ChatCompletionRequest(model="mock-local", messages=[{"role": "user", "content": "abc"}])
    normalized = svc.normalize_chat(req)
    normalized.stream = True
    task_id = await svc.stream(normalized)
    assert task_id.startswith("resp_")

    events = []
    async for seq, item in svc.tasks.subscribe(task_id):
        events.append(item)
    kinds = [e["event"] for e in events]
    assert "route.chosen" in kinds
    assert "response.output_text.delta" in kinds
    assert "response.completed" in kinds or "response.failed" in kinds
    await store.close()

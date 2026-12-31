"""网关最小集成测试：健康检查、模型路由与备用链、流式切换、用量统计。"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.adapters import AdapterError, BaseAdapter, ChatRequest, ChatResponse, StreamChunk, Usage
from app.adapters.gemini import GeminiAdapter
from app.adapters.openai import OpenAIAdapter
from app.config import ModelConfig, ProviderConfig, Settings
from app.main import app
from app.service import gateway as gateway_module
from app.service.gateway import Gateway
from app.service.router import Router
from app.service.usage import UsageMeter


class FakeAdapter(BaseAdapter):
    """可控的假上游：fail=True 时模拟持续不可用。"""

    name = "fake"
    default_base_url = "http://fake"

    def __init__(self, fail: bool = False, text: str = "回答") -> None:
        super().__init__()
        self.fail = fail
        self.text = text

    def payload(self, request):
        return {}

    def parse_response(self, data, request):
        return data

    async def complete(self, request):
        if self.fail:
            raise AdapterError(503, "upstream_unavailable", "上游不可用", retryable=True)
        return ChatResponse(content=self.text, usage=Usage(prompt_tokens=2, completion_tokens=1))

    async def stream(self, request):
        if self.fail:
            raise AdapterError(503, "upstream_unavailable", "上游不可用", retryable=True)
        yield StreamChunk(kind="content", data=self.text)
        yield StreamChunk(kind="finish", data="stop")
        yield StreamChunk(kind="usage", data=Usage(prompt_tokens=2, completion_tokens=1))


def make_settings() -> Settings:
    return Settings(
        providers={
            "primary": ProviderConfig(name="primary", adapter="ollama"),
            "backup": ProviderConfig(name="backup", adapter="ollama"),
        },
        models={
            "main": ModelConfig(name="main", provider="primary", model="m1"),
            "spare": ModelConfig(name="spare", provider="backup", model="m2"),
        },
        fallbacks={"main": ["spare"]},
        timeout=1.0,
    )


@pytest.fixture()
def client(monkeypatch):
    # 用 monkeypatch 换掉模块级单例，路由拿到的就是这份假配置与假适配器
    gateway = Gateway(make_settings())
    gateway.meter = UsageMeter()
    gateway._adapters["primary"] = FakeAdapter(fail=True)
    gateway._adapters["backup"] = FakeAdapter(text="备用回答")
    monkeypatch.setattr(gateway_module, "_gateway", gateway)
    with TestClient(app) as test_client:
        yield test_client


def sse_frames(text: str) -> list[dict]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ") and line[6:] != "[DONE]"]


def test_health(client):
    # 契约：健康检查不探上游、不读模型配置，进程活着就必须回 ok。
    # 因此这里不注入任何可控上游也能跑，天然不需要真实供应商。
    assert client.get("/health").json() == {"status": "ok"}


def test_router_candidates():
    # 契约：候选顺序固定为"主模型在前、备用链按配置顺序在后"，未配后备就只有自己。
    # 顺序错了会直接影响切换结果，所以只测 Router 这一层，不必碰网络。
    router = Router(make_settings())
    assert [item.name for item in router.candidates("main")] == ["main", "spare"]
    assert [item.name for item in router.candidates("spare")] == ["spare"]


def test_stream_failover_to_backup_model(client):
    # 契约：主模型抛出可重试错误且还没吐出任何增量时，应静默切到备用模型继续出流。
    # 真供应商无法稳定复现"第一条就 503"，所以只能注入确定性失败的假适配器。
    response = client.post(
        "/v1/chat/completions",
        json={"model": "main", "messages": [{"role": "user", "content": "hi"}]},
    )
    frames = sse_frames(response.text)
    assert response.status_code == 200
    assert "".join(f["choices"][0]["delta"].get("content", "") for f in frames if f["choices"]) == "备用回答"
    assert frames[-1]["usage"]["total_tokens"] == 3


def test_complete_failover_to_backup_model(client):
    # 契约：非流式同样走备用链，且切换对客户端完全透明（200 + 备用模型的内容）。
    # 用假适配器才能保证"主模型必失败"，否则用例结果取决于外部服务状态。
    response = client.post(
        "/v1/chat/completions",
        json={"model": "main", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "备用回答"


def test_unknown_model_returns_404(client):
    # 契约：未登记的模型名要在建流之前就返回 404 + model_not_found，不能给 200 空流。
    # 这属于纯本地校验，与上游无关，正是测试不该依赖真实供应商的原因。
    response = client.post(
        "/v1/chat/completions",
        json={"model": "missing", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"


def test_stream_usage_emitted_once():
    # 契约：一个 chunk 同时带 choices 与 usage 时，也只能产出一条 usage 增量。
    # 重复产出会让下游按累加统计的 Token / 成本直接翻倍，所以必须锁在适配器这一层。
    adapter = OpenAIAdapter(api_key="k")
    chunk = {
        "choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }
    kinds = [item.kind for item in adapter.parse_stream_chunk("", chunk, {})]
    assert kinds.count("usage") == 1
    # 纯 usage 尾块（choices 为空）仍要正常产出一次，不能被顺手删掉。
    tail = [
        item.kind
        for item in adapter.parse_stream_chunk(
            "", {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}, {}
        )
    ]
    assert tail == ["usage"]


def test_gemini_tool_choice_maps_to_tool_config():
    # 契约：OpenAI 的 tool_choice 必须翻译成 Gemini 的 toolConfig，否则调用方的约束被静默忽略。
    # 三种取值不一样，只能靠断言具体 mode 来防止映射写反（ANY 与 NONE 写反后果最严重）。
    tools = (
        {
            "type": "function",
            "function": {"name": "get_weather", "description": "查天气", "parameters": {"type": "object"}},
        },
    )
    adapter = GeminiAdapter(api_key="k")

    def mode_of(choice):
        request = ChatRequest(
            model="gemini-2.0-flash",
            messages=({"role": "user", "content": "hi"},),
            tools=tools,
            tool_choice=choice,
        )
        return adapter.payload(request).get("toolConfig", {}).get("functionCallingConfig", {}).get("mode")

    assert mode_of("auto") == "AUTO"
    assert mode_of("required") == "ANY"
    assert mode_of("none") == "NONE"
    # 未知取值与未指定都不下发，由 Gemini 走默认 AUTO；没有工具时也不该带 toolConfig。
    assert mode_of("bogus") is None
    assert mode_of(None) is None
    no_tools = ChatRequest(
        model="gemini-2.0-flash",
        messages=({"role": "user", "content": "hi"},),
        tool_choice="required",
    )
    assert adapter.payload(no_tools).get("toolConfig") is None

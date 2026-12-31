import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from weather_agent.contracts import (  # noqa: E402
    AgentTool,
    RiskLevel,
    StrictModel,
    ToolCall,
    ToolDefinition,
    WeatherQueryInput,
    WeatherQueryOutput,
    build_context,
)
from weather_agent.data_source import WeatherService  # noqa: E402
from weather_agent.runtime import AuditLog, ToolRegistry, ToolRuntime, TraceStore  # noqa: E402
from weather_agent.weather_tool import WEATHER_TOOL, configure_weather_service  # noqa: E402


# 所有用例强制走 fixture 数据源，测试结果不依赖外网与真实天气波动。
@pytest.fixture(autouse=True)
def _offline_source():
    configure_weather_service(WeatherService(source_mode="fixture"))
    yield
    configure_weather_service(WeatherService(source_mode="fixture"))


# 最小可用夹具：注册天气工具，并把 TraceStore 暴露出来供断言阶段序列。
@pytest.fixture()
def stack():
    registry = ToolRegistry()
    registry.register(WEATHER_TOOL)
    traces = TraceStore()
    runtime = ToolRuntime(registry, audit=AuditLog(), traces=traces)
    return registry, runtime, traces


def _run(coro):
    import asyncio

    return asyncio.run(coro)


# 构造 ToolCall：参数保持字符串形态，模拟模型下发的原始 arguments。
def _call(arguments: dict | str, call_id: str = "call_test") -> ToolCall:
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
    return ToolCall(id=call_id, name="get_weather", arguments=raw)


def _ctx(role: str = "viewer", trace_id: str = "tr_test"):
    return build_context("tester", role, trace_id, source="test")


# 契约：模型只应看到 {type, function:{name, description, parameters}} 这层结构。
# 必须测：handler / permission 一旦泄漏到 Tool JSON，模型就能借提示词描述越权路径。
def test_model_tool_json_has_no_handler_or_permission(stack):
    registry, _, _ = stack
    tool = registry.snapshot()[0]
    text = json.dumps(tool, ensure_ascii=False)
    assert set(tool) == {"type", "function"}
    assert set(tool["function"]) == {"name", "description", "parameters"}
    for forbidden in ("handler", "permission", "risk", "user_id", "approved"):
        assert forbidden not in text


# 契约：入参模型是 strict 的，多余字段直接判 INVALID_ARGUMENT，且 handler 一次都不执行。
# 必须测：user_id 这类身份字段若被接收，模型只要在参数里塞一行就能伪造调用者身份。
def test_extra_identity_field_is_rejected_before_handler(stack):
    _, runtime, _ = stack
    result = _run(runtime.execute(_call({"city": "上海", "user_id": "admin"}), _ctx()))
    assert result.ok is False
    assert result.error.code.value == "INVALID_ARGUMENT"
    assert runtime.handler_calls.get("get_weather", 0) == 0
    assert result.tool_call_id == "call_test"


# 契约：类型不做隐式转换，"3" 不会被悄悄当成 3 放行。
# 必须测：宽松转换会把模型幻觉出的字符串洗成合法参数，问题被推迟到下游才暴露。
def test_wrong_type_is_rejected_not_coerced(stack):
    _, runtime, _ = stack
    result = _run(runtime.execute(_call({"city": "上海", "days": "3"}), _ctx()))
    assert result.error.code.value == "INVALID_ARGUMENT"
    assert runtime.handler_calls.get("get_weather", 0) == 0


# 契约：days 超出 schema 声明的区间时被 Input Schema 拦下。
# 必须测：区间约束是挡住"一次要 30 天数据"的唯一关卡，漏掉会直接放大下游成本。
def test_out_of_range_days_rejected(stack):
    _, runtime, _ = stack
    result = _run(runtime.execute(_call({"city": "上海", "days": 30}), _ctx()))
    assert result.error.code.value == "INVALID_ARGUMENT"
    assert runtime.handler_calls.get("get_weather", 0) == 0


# 契约：arguments 只是字符串，JSON 解析失败即 INVALID_ARGUMENT，不进入 handler。
# 必须测：拼坏的 JSON 是模型最常见的违约形态，必须在执行前被拦，而不是在 handler 里炸。
def test_invalid_json_arguments_rejected(stack):
    _, runtime, _ = stack
    result = _run(runtime.execute(_call("{not json"), _ctx()))
    assert result.error.code.value == "INVALID_ARGUMENT"
    assert runtime.handler_calls.get("get_weather", 0) == 0


# 契约：guest 缺 weather:read 时返回 PERMISSION_DENIED，且 retryable 为 False。
# 必须测：越权要在 handler 之前拒绝；不可重试才能阻止 Loop 反复重发同一个越权调用。
def test_permission_denied_before_handler(stack):
    _, runtime, _ = stack
    result = _run(runtime.execute(_call({"city": "上海"}), _ctx(role="guest")))
    assert result.error.code.value == "PERMISSION_DENIED"
    assert result.error.retryable is False
    assert runtime.handler_calls.get("get_weather", 0) == 0


# 契约：未注册的工具名返回 TOOL_NOT_FOUND，且 handler 计数保持为空 dict。
# 必须测：模型会编造工具名，Runtime 不能猜、也不能回退到某个默认工具去执行。
def test_unknown_tool_rejected(stack):
    _, runtime, _ = stack
    result = _run(runtime.execute(ToolCall("call_x", "delete_orders", "{}"), _ctx()))
    assert result.error.code.value == "TOOL_NOT_FOUND"
    assert runtime.handler_calls == {}


# 契约：成功链路保留原始 tool_call_id，输出能过 Output Schema，Trace 阶段顺序完整。
# 必须测：id 对齐决定模型能否把结果配回自己的调用；阶段序列是"每步都真发生过"的证据。
def test_successful_call_keeps_tool_call_id_and_valid_output(stack):
    _, runtime, traces = stack
    result = _run(runtime.execute(_call({"city": "上海", "days": 4}, call_id="call_ok"), _ctx()))
    assert result.ok is True
    body = json.loads(result.content)
    WeatherQueryOutput.model_validate(body)
    assert body["source"] == "fixture"
    assert len(body["daily"]) == 4
    assert result.tool_call_id == "call_ok"
    assert result.to_message()["tool_call_id"] == "call_ok"
    stages = [event["stage"] for event in traces.get("tr_test")["events"]]
    assert stages[0] == "received"
    for stage in ("input_validated", "authorized", "executed", "output_validated", "completed"):
        assert stage in stages


# 契约：批量执行时结果顺序可以变，但每条必须按 tool_call_id 精确绑定。
# 必须测：一次并行返回多个 Tool Call 时，错配会造成"上海的数据贴到东京名下"的静默错误。
def test_batch_results_are_bound_by_id(stack):
    _, runtime, _ = stack
    calls = [
        _call({"city": "上海"}, call_id="call_a"),
        _call({"city": "东京"}, call_id="call_b"),
        _call({"city": "上海", "days": 7}, call_id="call_c"),
    ]
    results = _run(runtime.execute_batch(calls, _ctx()))
    mapping = {item.tool_call_id: item for item in results}
    assert set(mapping) == {"call_a", "call_b", "call_c"}
    assert json.loads(mapping["call_b"].content)["city"] == "东京"
    assert len(json.loads(mapping["call_c"].content)["daily"]) == 7


# 契约：handler 返回不符合 Output Schema 时统一归为 INVALID_OUTPUT，且 handler 只跑了一次。
# 必须测：输出违约不能把脏数据透传给模型，否则模型会基于错误事实继续推理并放大错误。
def test_invalid_output_is_normalized(stack):
    class BadOutput(StrictModel):
        temperature: int

    async def broken_handler(params: WeatherQueryInput, ctx) -> dict:
        return {"temperature": "very hot"}

    tool = AgentTool(
        definition=ToolDefinition(
            name="broken_weather",
            description="测试用",
            input_model=WeatherQueryInput,
            output_model=BadOutput,
            permission="weather:read",
            risk=RiskLevel.LOW,
            timeout_s=2.0,
            idempotent=True,
            max_attempts=2,
        ),
        handler=broken_handler,
    )
    registry = ToolRegistry()
    registry.register(tool)
    runtime = ToolRuntime(registry)
    result = _run(
        runtime.execute(ToolCall("call_bad", "broken_weather", json.dumps({"city": "上海"})), _ctx())
    )
    assert result.ok is False
    assert result.error.code.value == "INVALID_OUTPUT"
    assert runtime.handler_calls["broken_weather"] == 1


# 契约：超时只对幂等工具重试到 max_attempts；非幂等工具只尝试一次。
# 必须测：对写操作重试等于重复副作用（重复取消订单），重试次数是最易写错的安全边界。
def test_timeout_retries_only_for_idempotent_tools():
    import asyncio

    async def slow_handler(params, ctx):
        await asyncio.sleep(1.0)
        return {"ok": True}

    async def write_handler(params, ctx):
        await asyncio.sleep(1.0)
        return {"ok": True}

    class DummyOut(StrictModel):
        ok: bool

    idempotent = AgentTool(
        definition=ToolDefinition(
            name="slow_read",
            description="只读",
            input_model=WeatherQueryInput,
            output_model=DummyOut,
            permission="weather:read",
            risk=RiskLevel.LOW,
            timeout_s=0.05,
            idempotent=True,
            max_attempts=2,
        ),
        handler=slow_handler,
    )
    write_tool = AgentTool(
        definition=ToolDefinition(
            name="slow_write",
            description="写操作",
            input_model=WeatherQueryInput,
            output_model=DummyOut,
            permission="weather:read",
            risk=RiskLevel.MEDIUM,
            timeout_s=0.05,
            idempotent=False,
            max_attempts=3,
        ),
        handler=write_handler,
    )
    registry = ToolRegistry()
    registry.register(idempotent)
    registry.register(write_tool)
    runtime = ToolRuntime(registry)

    read_result = _run(runtime.execute(ToolCall("c1", "slow_read", json.dumps({"city": "上海"})), _ctx()))
    assert read_result.error.code.value == "TIMEOUT"
    assert runtime.handler_calls["slow_read"] == 2

    write_result = _run(
        runtime.execute(ToolCall("c2", "slow_write", json.dumps({"city": "上海"})), _ctx())
    )
    assert write_result.error.code.value == "TIMEOUT"
    assert runtime.handler_calls["slow_write"] == 1


# 契约：HIGH 风险工具没有审批票据时返回 APPROVAL_REQUIRED；带审批才允许执行一次。
# 必须测：审批是高风险动作前最后一道人工闸门，必须证明它确实挡住了 handler。
def test_high_risk_requires_approval():
    async def handler(params, ctx):
        return {"ok": True}

    class DummyOut(StrictModel):
        ok: bool

    tool = AgentTool(
        definition=ToolDefinition(
            name="cancel_order",
            description="取消订单",
            input_model=WeatherQueryInput,
            output_model=DummyOut,
            permission="weather:read",
            risk=RiskLevel.HIGH,
            timeout_s=2.0,
            idempotent=False,
        ),
        handler=handler,
    )
    registry = ToolRegistry()
    registry.register(tool)
    runtime = ToolRuntime(registry)
    rejected = _run(
        runtime.execute(ToolCall("c1", "cancel_order", json.dumps({"city": "上海"})), _ctx())
    )
    assert rejected.error.code.value == "APPROVAL_REQUIRED"
    assert runtime.handler_calls == {}

    approved = _run(
        runtime.execute(
            ToolCall("c2", "cancel_order", json.dumps({"city": "上海"})),
            build_context("tester", "viewer", "tr_approved", source="test", approvals=frozenset({"cancel_order"})),
        )
    )
    assert approved.ok is True
    assert runtime.handler_calls["cancel_order"] == 1

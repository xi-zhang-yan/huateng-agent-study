"""流式链路测试：模型增量 → Loop 事件 → 工具执行结果。"""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from weather_agent.agent_loop import AgentLoop, LLMSettings  # noqa: E402
from weather_agent.contracts import build_context  # noqa: E402
from weather_agent.data_source import WeatherService  # noqa: E402
from weather_agent.llm_client import _iter_sse_events  # noqa: E402
from weather_agent.runtime import ToolRegistry, ToolRuntime  # noqa: E402
from weather_agent.weather_tool import WEATHER_TOOL, configure_weather_service  # noqa: E402


class ScriptedBackend:
    """按脚本吐出增量事件的假后端，用来验证 Loop 的流式编排。"""

    def __init__(self, scripts: list[list[dict]]) -> None:
        self.scripts = scripts
        self.index = 0

    def stream(self, messages, tools):
        events = self.scripts[self.index]
        self.index += 1

        async def gen():
            for event in events:
                yield event

        return gen()

    async def complete(self, messages, tools):  # pragma: no cover - 本测试不用
        raise AssertionError("流式路径不应调用 complete")


# 把异步生成器收敛成列表，方便按顺序断言事件序列。
async def _collect(agen) -> list[dict]:
    return [event async for event in agen]


async def _lines(items: list[str]):
    for item in items:
        yield item


# 契约：一次工具调用流式产出 turn → delta → tool_call → final，且答疑文本被完整拼接。
# 必须测：事件顺序是前端唯一依据，顺序错乱会让对话气泡与工具卡片错位或漏更新。
def test_agent_stream_emits_delta_tool_call_and_final():
    configure_weather_service(WeatherService(source_mode="fixture"))
    registry = ToolRegistry()
    registry.register(WEATHER_TOOL)
    runtime = ToolRuntime(registry)
    # 两段脚本对应两轮：先决定调用工具，拿到 Tool Result 后再分片输出答案。
    backend = ScriptedBackend(
        [
            [
                {"kind": "content", "data": "我查一下。"},
                {
                    "kind": "tool_call",
                    "data": {
                        "index": 0,
                        "id": "call_a",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city":"上海"}'},
                    },
                },
                {"kind": "finish", "data": "tool_calls"},
            ],
            [
                {"kind": "content", "data": "明天"},
                {"kind": "content", "data": "有小雨，记得带伞。"},
                {"kind": "finish", "data": "stop"},
            ],
        ]
    )
    loop = AgentLoop(
        runtime,
        registry,
        LLMSettings("http://fake", "key", "fake-model"),
        backend=backend,
    )
    ctx = build_context("tester", "viewer", "tr_stream", source="test")
    events = asyncio.run(_collect(loop.stream("上海天气", ctx)))

    assert events[0] == {"type": "turn", "turn": 1}
    kinds = [event["type"] for event in events]
    assert kinds.count("delta") == 3
    assert "tool_call" in kinds
    assert events[-1]["type"] == "final"

    tool_event = next(event for event in events if event["type"] == "tool_call")
    assert tool_event["tool_call_id"] == "call_a"
    assert tool_event["ok"] is True
    assert tool_event["result"]["city"] == "上海"
    assert runtime.handler_calls["get_weather"] == 1

    final = events[-1]
    assert final["answer"] == "明天有小雨，记得带伞。"
    assert final["turns"] == 2
    assert final["trace_id"] == "tr_stream"


# 契约：后端流中途抛错时转成 type=error 且 code=LLM_REQUEST_FAILED 的事件，而不是冒泡异常。
# 必须测：流式路径已经没有异常出口，错误若不转事件，前端会永远停在"思考中"。
def test_agent_stream_reports_llm_error_as_event():
    registry = ToolRegistry()
    registry.register(WEATHER_TOOL)
    runtime = ToolRuntime(registry)

    def boom(messages, tools):
        async def gen():
            yield {"kind": "content", "data": "x"}
            raise RuntimeError("网关错误 upstream_unavailable：模型不可用")

        return gen()

    backend = ScriptedBackend([])
    backend.stream = boom  # type: ignore[method-assign]
    loop = AgentLoop(
        runtime,
        registry,
        LLMSettings("http://fake", "key", "fake-model"),
        backend=backend,
    )
    events = asyncio.run(
        _collect(loop.stream("上海天气", build_context("tester", "viewer", "tr_err")))
    )
    assert events[-1]["type"] == "error"
    assert events[-1]["code"] == "LLM_REQUEST_FAILED"


# 契约：SSE 解析层把 delta 归类成 reasoning / content / tool_call / finish 四种事件。
# 必须测：reasoning_content 与 content 混为一谈，会把模型思维链当正文吐给用户。
def test_sse_events_keep_reasoning_content_and_tool_calls():
    frames = [
        "data: " + json.dumps({"choices": [{"delta": {"reasoning_content": "想想"}}]}),
        "data: " + json.dumps({"choices": [{"delta": {"content": "上海"}}]}),
        "data: "
        + json.dumps(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "function": {"name": "get_weather", "arguments": "{}"},
                                }
                            ]
                        }
                    }
                ]
            }
        ),
        "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
        "data: [DONE]",
    ]
    events = asyncio.run(_collect(_iter_sse_events(_lines(frames))))
    assert [event["kind"] for event in events] == [
        "reasoning",
        "content",
        "tool_call",
        "finish",
    ]
    assert events[2]["data"]["function"]["name"] == "get_weather"

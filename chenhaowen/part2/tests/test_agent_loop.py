import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from weather_agent.agent_loop import AgentLoop, LLMNotConfigured, LLMSettings  # noqa: E402
from weather_agent.contracts import build_context  # noqa: E402
from weather_agent.data_source import WeatherService  # noqa: E402
from weather_agent.llm_client import GatewayChatClient  # noqa: E402
from weather_agent.runtime import ToolRegistry, ToolRuntime  # noqa: E402
from weather_agent.weather_tool import WEATHER_TOOL, configure_weather_service  # noqa: E402


@pytest.fixture(autouse=True)
def _fixture_source():
    configure_weather_service(WeatherService(source_mode="fixture"))


# 组装 Loop 夹具：注册天气工具；LLMSettings 指向假地址，真实模型调用会被各用例替换掉。
def _stack():
    registry = ToolRegistry()
    registry.register(WEATHER_TOOL)
    runtime = ToolRuntime(registry)
    loop = AgentLoop(runtime, registry, LLMSettings("http://fake", "test-key", "fake-model"))
    return registry, runtime, loop


# 契约：Tool Result 以 role=tool 回写对话，且 tool_call_id 与模型给出的 call_A 完全一致。
# 必须测：id 对不上时协议会报错或模型把结果当成别人的，多轮工具调用会立刻断链。
def test_loop_writes_back_tool_result_with_same_id():
    registry, runtime, loop = _stack()
    seen: list[list[dict]] = []

    # 两轮假响应：第一轮要求调用 get_weather，第二轮拿到 Tool Result 后直接作答。
    responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_A",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": json.dumps({"city": "上海", "days": 2}, ensure_ascii=False),
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
        {
            "choices": [{"message": {"role": "assistant", "content": "上海未来两天多云，出门带件外套。"}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
        },
    ]

    async def fake_chat(messages, tools):
        seen.append([dict(m) for m in messages])
        assert tools[0]["function"]["name"] == "get_weather"
        return responses[len(seen) - 1]

    loop._chat = fake_chat  # type: ignore[method-assign]
    ctx = build_context("tester", "viewer", "tr_loop", source="test")
    run = asyncio.run(loop.run("上海天气怎么样", ctx))

    assert run.answer.startswith("上海未来两天")
    assert run.turns == 2
    assert run.tool_calls[0].tool_call_id == "call_A"
    assert run.tool_calls[0].ok is True
    assert run.usage["total_tokens"] == 43

    tool_messages = [m for m in seen[1] if m["role"] == "tool"]
    assert tool_messages[0]["tool_call_id"] == "call_A"
    assert json.loads(tool_messages[0]["content"])["source"] == "fixture"
    assistant = [m for m in seen[1] if m["role"] == "assistant"][0]
    assert assistant["tool_calls"][0]["id"] == "call_A"


# 契约：参数非法时不执行 handler，而是把结构化 error 作为 tool 消息回传让模型自纠。
# 必须测：错误回写是模型唯一能改正的依据；retryable=False 也必须如实传递，避免它盲目重试。
def test_loop_reports_invalid_arguments_back_to_model():
    registry, runtime, loop = _stack()
    responses = [
        {
            "choices": [
                {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_bad",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city": "上海", "days": 99}'},
                            }
                        ],
                    }
                }
            ]
        },
        {"choices": [{"message": {"content": "参数不对，我改用 3 天。"}}]},
    ]
    seen = []

    async def fake_chat(messages, tools):
        seen.append(messages)
        return responses[len(seen) - 1]

    loop._chat = fake_chat  # type: ignore[method-assign]
    run = asyncio.run(loop.run("上海 99 天", build_context("tester", "viewer", "tr_bad", source="test")))

    assert run.tool_calls[0].ok is False
    assert run.tool_calls[0].error["code"] == "INVALID_ARGUMENT"
    assert runtime.handler_calls.get("get_weather", 0) == 0
    tool_message = [m for m in seen[1] if m["role"] == "tool"][0]
    assert json.loads(tool_message["content"])["error"]["retryable"] is False


# 契约：direct 后端缺少 api_key 时，构造 Loop 就必须抛 LLMNotConfigured。
# 必须测：缺凭据若不显式报错，会拖到运行期变成一次难以定位的上游 401。
def test_loop_requires_configuration():
    registry, runtime, _ = _stack()
    # 直连模式必须有 api_key；网关模式的本地 Ollama 不需要密钥
    loop = AgentLoop(
        runtime, registry, LLMSettings("http://fake", None, "fake-model", backend="direct")
    )
    with pytest.raises(LLMNotConfigured):
        asyncio.run(loop.run("上海天气", build_context("tester", "viewer", "tr_cfg")))


# 契约：gateway 模式允许 api_key 为空（本地 Ollama 无鉴权），并选中 GatewayChatClient。
# 必须测：两条后端路径凭据要求不同，改配置校验时极易把本地演示模式一起封死。
def test_gateway_mode_needs_no_api_key():
    registry, runtime, _ = _stack()
    loop = AgentLoop(
        runtime,
        registry,
        LLMSettings("http://127.0.0.1:8000/v1", None, "qwen3-local", backend="gateway"),
    )
    assert loop.settings.configured is True
    assert isinstance(loop.backend, GatewayChatClient)

"""网关 SSE 聚合测试：确认 part1 网关下发的 tool_call 帧能被拼回完整调用。"""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from weather_agent.llm_client import (  # noqa: E402
    GatewayChatClient,
    _aggregate_sse,
    _merge_tool_call,
    build_chat_backend,
)


# 按 SSE 线格式包一层 data: 前缀，与网关实际下发的帧保持一致。
def _sse(payload: dict) -> str:
    return "data: " + json.dumps(payload, ensure_ascii=False)


# 把固定列表包装成异步迭代器，模拟响应体逐行到达。
async def _lines(items: list[str]):
    for item in items:
        yield item


# 为什么要测：完整帧是最简单形态，连它都拼不回，后面的拆包逻辑无从谈起。
def test_ollama_complete_tool_call_frame():
    """Ollama 适配器一次给出完整调用，聚合后 id/name/arguments 都要在。"""
    frames = [
        _sse(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_0",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": '{"city":"上海","days":2}',
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ]
            }
        ),
        _sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}),
        "data: [DONE]",
    ]
    message, usage, finish = asyncio.run(_aggregate_sse(_lines(frames)))
    assert finish == "tool_calls"
    assert message["content"] == ""
    assert message["tool_calls"][0]["id"] == "call_0"
    assert message["tool_calls"][0]["function"]["name"] == "get_weather"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"])["days"] == 2
    assert usage == {}


# 为什么要测：index 是唯一配对依据，按到达顺序拼接会把两个调用的 arguments 串到一起。
def test_partial_arguments_are_concatenated_by_index():
    """OpenAI 协议会把 arguments 拆成多块，且第二个调用晚到。"""
    frames = [
        _sse(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_a",
                                    "function": {"name": "get_weather", "arguments": '{"city":'},
                                }
                            ]
                        }
                    }
                ]
            }
        ),
        _sse(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "function": {"arguments": '"上海"}'}},
                                {
                                    "index": 1,
                                    "id": "call_b",
                                    "function": {"name": "get_weather", "arguments": '{"city":"北京"}'},
                                },
                            ]
                        }
                    }
                ]
            }
        ),
        _sse({"choices": [{"delta": {"content": "可以。"}, "finish_reason": "stop"}]}),
    ]
    message, _, finish = asyncio.run(_aggregate_sse(_lines(frames)))
    assert message["content"] == "可以。"
    assert finish == "stop"
    calls = message["tool_calls"]
    assert [call["id"] for call in calls] == ["call_a", "call_b"]
    assert json.loads(calls[0]["function"]["arguments"])["city"] == "上海"
    assert json.loads(calls[1]["function"]["arguments"])["city"] == "北京"


# 契约：纯文本流不应凭空产生 tool_calls 字段，usage 从末尾单独帧里收集。
# 必须测：多出一个空 tool_calls 会让 Loop 误判"模型要求调用工具"而进入执行分支。
def test_text_and_usage_frames():
    frames = [
        _sse({"choices": [{"delta": {"content": "上海"}}]}),
        _sse({"choices": [{"delta": {"content": "晴"}}]}),
        _sse(
            {
                "choices": [],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
            }
        ),
        "data: [DONE]",
    ]
    message, usage, _ = asyncio.run(_aggregate_sse(_lines(frames)))
    assert message["content"] == "上海晴"
    assert "tool_calls" not in message
    assert usage["total_tokens"] == 15


# 契约：网关下发 error 帧时抛出可读 RuntimeError，并保留上游错误码。
# 必须测：静默吞掉错误帧会让调用方一直等一个永远不来的 finish，表现为无响应。
def test_error_frame_raises_readable_error():
    frames = [_sse({"error": {"code": "upstream_unavailable", "message": "模型不可用"}})]
    try:
        asyncio.run(_aggregate_sse(_lines(frames)))
    except RuntimeError as exc:
        assert "upstream_unavailable" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("应当抛出 RuntimeError")


# 契约：模型漏给 id 时补一个可复现的 call_{index}，而不是留空。
# 必须测：id 为空会让后续 tool 消息无法回写，Loop 在这一步就断掉。
def test_missing_id_gets_stable_fallback():
    calls: dict = {}
    _merge_tool_call(calls, {"index": 0, "function": {"name": "get_weather", "arguments": "{}"}})
    assert calls[0]["id"] == "call_0"


# 契约：按 backend 字段选网关实现还是直连实现，两者行为不同但接口相同。
# 必须测：选错实现会把网关地址当官方 API 直连，报错信息极具误导性。
def test_backend_factory_switches_implementation():
    gateway = build_chat_backend(
        backend="gateway",
        base_url="http://127.0.0.1:8000/v1",
        api_key=None,
        model="qwen3-local",
        temperature=0.2,
    )
    direct = build_chat_backend(
        backend="direct",
        base_url="https://api.deepseek.com/v1",
        api_key="sk-x",
        model="deepseek-chat",
        temperature=0.2,
    )
    assert isinstance(gateway, GatewayChatClient)
    assert direct.__class__.__name__ == "DirectChatClient"

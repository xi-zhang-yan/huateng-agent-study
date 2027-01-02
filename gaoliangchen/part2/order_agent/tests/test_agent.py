"""用假模型验证编排循环：工具调用 -> 结果回填 -> 最终答复，不依赖网络。"""

import asyncio
import json

import pytest

from agent.core import AgentError, OrderAgent
from order.repository import OrderRepository
from order.service import OrderService
from tools.order_tools import register_order_tools
from tools.registry import ToolRegistry


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen_messages = []

    async def chat(self, messages, tools=None):
        self.seen_messages.append(list(messages))
        return self.replies.pop(0)


def build_agent(tmp_path, replies, max_steps=3):
    service = OrderService(OrderRepository(str(tmp_path / "agent.db")))
    registry = ToolRegistry()
    register_order_tools(registry, service)
    llm = FakeLLM(replies)
    return OrderAgent(llm, registry, max_steps=max_steps), llm, service


def test_agent_creates_order_then_replies(tmp_path):
    tool_call = {
        "id": "call_1",
        "function": {
            "name": "create_order",
            "arguments": json.dumps(
                {"items": [{"name": "美式", "quantity": 2, "unit_price": 18.5}]}, ensure_ascii=False
            ),
        },
    }
    agent, llm, service = build_agent(
        tmp_path,
        [{"content": "", "tool_calls": [tool_call]}, {"content": "已为您下单，共 37 元"}],
    )

    reply = asyncio.run(agent.run("来两杯美式"))

    assert reply == "已为您下单，共 37 元"
    assert service.list_orders()[0].total == 37.0
    # 第二轮请求里应带上工具执行结果
    tool_messages = [m for m in llm.seen_messages[1] if m["role"] == "tool"]
    assert tool_messages and json.loads(tool_messages[0]["content"])["ok"] is True


def test_agent_passes_tool_error_back_to_model(tmp_path):
    tool_call = {
        "id": "call_2",
        "function": {"name": "get_order", "arguments": json.dumps({"order_id": "ORDNOTEXIST"})},
    }
    agent, _, _ = build_agent(
        tmp_path,
        [{"content": "", "tool_calls": [tool_call]}, {"content": "没有找到这个订单"}],
    )

    assert asyncio.run(agent.run("查一下 ORDNOTEXIST")) == "没有找到这个订单"


def test_agent_raises_when_steps_exhausted(tmp_path):
    looping = {"id": "call_x", "function": {"name": "list_orders", "arguments": "{}"}}
    replies = [{"content": "", "tool_calls": [looping]}, {"content": "", "tool_calls": [looping]}]
    agent, _, _ = build_agent(tmp_path, replies, max_steps=2)

    with pytest.raises(AgentError):
        asyncio.run(agent.run("我下过哪些单"))


def test_agent_tolerates_invalid_arguments_json(tmp_path):
    bad_call = {"id": "call_3", "function": {"name": "list_orders", "arguments": "{oops"}}
    agent, llm, _ = build_agent(
        tmp_path, [{"content": "", "tool_calls": [bad_call]}, {"content": "还没有订单"}]
    )

    assert asyncio.run(agent.run("我下过哪些单")) == "还没有订单"
    tool_messages = [m for m in llm.seen_messages[1] if m["role"] == "tool"]
    assert json.loads(tool_messages[0]["content"])["count"] == 0

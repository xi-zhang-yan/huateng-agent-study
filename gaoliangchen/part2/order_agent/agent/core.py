"""Agent 编排循环：模型 -> 工具 -> 模型，直到给出最终答复。"""

import json
import logging

from agent.prompts import SYSTEM_PROMPT
from infra.llm import LLMClient
from tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class AgentError(Exception):
    """对话无法完成（步数超限等）。"""


class OrderAgent:
    def __init__(self, llm: LLMClient, tools: ToolRegistry, max_steps: int = 5) -> None:
        self._llm = llm
        self._tools = tools
        self._max_steps = max_steps

    async def run(self, message: str, history: list[dict] | None = None) -> str:
        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(history or [])
        messages.append({"role": "user", "content": message})

        for _ in range(self._max_steps):
            reply = await self._llm.chat(messages, self._tools.schemas())
            tool_calls = reply.get("tool_calls") or []

            assistant_message: dict = {"role": "assistant", "content": reply.get("content") or ""}
            if tool_calls:
                assistant_message["tool_calls"] = tool_calls
            messages.append(assistant_message)

            if not tool_calls:
                return (reply.get("content") or "").strip()

            for call in tool_calls:
                function = call.get("function") or {}
                name = function.get("name", "")
                arguments = self._parse_arguments(function.get("arguments"))
                result = await self._tools.call(name, arguments)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", ""),
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        logger.warning("达到最大推理步数：%s", self._max_steps)
        raise AgentError("对话步数超过上限，请把需求拆小后重试")

    @staticmethod
    def _parse_arguments(raw: object) -> dict:
        if isinstance(raw, dict):
            return raw
        if not raw:
            return {}
        try:
            parsed = json.loads(str(raw))
        except json.JSONDecodeError:
            logger.warning("工具参数不是合法 JSON")
            return {}
        return parsed if isinstance(parsed, dict) else {}

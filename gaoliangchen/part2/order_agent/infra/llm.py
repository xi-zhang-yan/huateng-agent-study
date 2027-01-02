"""OpenAI 兼容聊天客户端，只负责一次请求/响应，不含业务逻辑。"""

import logging

import httpx

from infra.config import Settings

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """调用大模型失败（未配置、网络、上游错误、响应结构异常）。"""


class LLMClient:
    def __init__(self, settings: Settings, timeout: float = 60.0) -> None:
        self._settings = settings
        self._timeout = timeout

    async def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """返回 assistant message，可能带 tool_calls。"""
        if not self._settings.llm_configured:
            raise LLMError("未配置 ORDER_AGENT_LLM_API_KEY")

        payload: dict = {"model": self._settings.llm_model, "messages": messages}
        if tools:
            payload["tools"] = tools

        url = f"{self._settings.llm_base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self._settings.llm_api_key}"}

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(url, json=payload, headers=headers)
        except httpx.HTTPError as exc:
            # 只记录异常类型，避免密钥或请求体进入日志
            logger.warning("调用大模型网络异常：%s", type(exc).__name__)
            raise LLMError("调用大模型失败：网络异常") from exc

        if response.status_code != 200:
            logger.warning("大模型返回非 200：%s", response.status_code)
            raise LLMError(f"大模型返回错误状态 {response.status_code}")

        try:
            return response.json()["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError("大模型返回结构异常") from exc

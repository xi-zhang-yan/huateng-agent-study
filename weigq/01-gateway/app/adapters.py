"""统一模型适配器接口 + OpenAI 兼容实现 + Mock 实现（离线演示）。"""
from __future__ import annotations

import asyncio
import json
import re
from abc import ABC, abstractmethod
from typing import Any, AsyncIterator

import httpx

from app.config import ModelConfig
from app.schemas import NormalizedRequest


class ModelAdapter(ABC):
    @abstractmethod
    async def complete(self, req: NormalizedRequest) -> dict[str, Any]: ...

    @abstractmethod
    def stream(self, req: NormalizedRequest) -> AsyncIterator[dict[str, Any]]: ...

    async def aclose(self) -> None:  # 默认无资源
        return None


class OpenAICompatibleAdapter(ModelAdapter):
    def __init__(self, config: ModelConfig):
        self.config = config
        self.client = httpx.AsyncClient(
            base_url=config.base_url.rstrip("/"),
            timeout=config.timeout,
        )

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.config.api_key:
            h["Authorization"] = f"Bearer {self.config.api_key}"
        h.update(self.config.headers)
        return h

    def _payload(self, req: NormalizedRequest, stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": req.messages,
            "stream": stream,
        }
        payload.update(req.params)
        return payload

    async def complete(self, req: NormalizedRequest) -> dict[str, Any]:
        r = await self.client.post(
            "/chat/completions",
            json=self._payload(req, False),
            headers=self._headers(),
        )
        r.raise_for_status()
        return r.json()

    async def stream(self, req: NormalizedRequest) -> AsyncIterator[dict[str, Any]]:
        async with self.client.stream(
            "POST",
            "/chat/completions",
            json=self._payload(req, True),
            headers=self._headers(),
        ) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    yield json.loads(data)
                except json.JSONDecodeError:
                    continue

    async def aclose(self) -> None:
        await self.client.aclose()


class MockAdapter(ModelAdapter):
    """离线演示：将输入的最后一条 user 消息原样按 token 流式吐出。"""

    def __init__(self, config: ModelConfig):
        self.config = config

    @staticmethod
    def _extract_text(req: NormalizedRequest) -> str:
        for m in reversed(req.messages):
            if m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, str):
                    return c
                if isinstance(c, list):  # OpenAI 多模态 content 数组
                    parts = []
                    for item in c:
                        if isinstance(item, dict) and item.get("type") == "text":
                            parts.append(item.get("text", ""))
                    return " ".join(parts)
        return "hello"

    async def complete(self, req: NormalizedRequest) -> dict[str, Any]:
        text = self._extract_text(req)
        return {
            "id": f"chatcmpl-mock-{id(req)}",
            "object": "chat.completion",
            "created": 0,
            "model": self.config.model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": f"[mock] {text}"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": len(text.split()), "completion_tokens": len(text.split()), "total_tokens": 2 * len(text.split())},
        }

    async def stream(self, req: NormalizedRequest) -> AsyncIterator[dict[str, Any]]:
        text = f"[mock] {self._extract_text(req)}"
        words = re.split(r"(\s+)", text)
        for i, chunk in enumerate(words):
            if not chunk:
                continue
            await asyncio.sleep(0.05)
            yield {
                "id": f"chatcmpl-mock-{id(req)}",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": self.config.model,
                "choices": [{
                    "index": 0,
                    "delta": {"content": chunk},
                    "finish_reason": "stop" if i == len(words) - 1 else None,
                }],
            }


def build_adapter(cfg: ModelConfig) -> ModelAdapter:
    if cfg.provider == "mock":
        return MockAdapter(cfg)
    return OpenAICompatibleAdapter(cfg)

"""工具注册表：统一生成 schema、统一调度、统一异常兜底。

handler 签名为 handler(**arguments) -> dict，同步或异步均可；
返回 dict 会原样作为工具结果交给模型。
"""

import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict
    handler: Callable[..., dict]


class ToolRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"工具重复注册：{spec.name}")
        self._specs[spec.name] = spec

    def schemas(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in self._specs.values()
        ]

    async def call(self, name: str, arguments: dict) -> dict:
        spec = self._specs.get(name)
        if spec is None:
            return {"ok": False, "error": f"未知工具：{name}"}

        try:
            result: Any = spec.handler(**arguments)
            if inspect.isawaitable(result):
                result = await result
            return result
        except Exception as exc:
            # 兜底：让模型看到可读错误并自行修正，而不是让整轮对话 500
            logger.exception("工具执行失败：%s", name)
            return {"ok": False, "error": str(exc)}

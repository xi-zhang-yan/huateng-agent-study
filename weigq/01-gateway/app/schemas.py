"""请求/响应协议模型：兼容 OpenAI Chat Completions 与 Responses API。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict


class ChatMessage(BaseModel):
    role: str
    content: Any = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    model_config = ConfigDict(extra="allow")


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    stream: bool = False
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    response_format: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    user: str | None = None
    prompt_template: str | None = None   # 扩展字段：指定系统提示词模板
    model_config = ConfigDict(extra="allow")


class ResponsesRequest(BaseModel):
    model: str
    input: Any
    instructions: str | None = None
    stream: bool = False
    temperature: float | None = None
    max_output_tokens: int | None = None
    tools: list[dict[str, Any]] | None = None
    metadata: dict[str, Any] | None = None
    previous_response_id: str | None = None
    prompt_template: str | None = None
    model_config = ConfigDict(extra="allow")


@dataclass(slots=True)
class NormalizedRequest:
    """网关内部统一的请求形态。"""
    model: str
    messages: list[dict[str, Any]]
    stream: bool
    params: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    protocol: str = "chat"
    request_id: str = ""
    trace_id: str = ""
    task_id: str | None = None
    prompt_template: str | None = None

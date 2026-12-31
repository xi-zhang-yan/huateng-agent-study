"""对外 API 的请求模型，字段与 OpenAI Chat Completions 对齐。"""

# 【职责】定义"客户端能看到的那一层"请求契约：字段名、必填性、默认值都与 OpenAI 对齐，
#        这样现有的 OpenAI SDK 与客户端不用改一行代码就能接进来。
# 【边界】只做协议适配与形状校验，不做业务校验（模型是否存在、消息是否超长交给 service 层），
#        也不定义内部统一模型——那个在 app/adapters/base.py 的 ChatRequest。
# 【为什么要有两层模型】对外契约会随 OpenAI 演进而变，内部契约要稳定给所有适配器用；
#        两层之间用 to_chat_request 转换，改一侧就不至于波及另一侧。

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.adapters import ChatRequest


# 字段组说明：role 限定四种角色，越界值在入口就被拒绝；
# content 可为空（工具调用轮的 assistant 消息本来就没有文本）；
# name 用于多角色区分；tool_call_id 是工具结果的回填凭据；tool_calls 是助手发起的调用。
# 这些可选字段必须保留，否则 OpenAI 的 tool 消息链路会在网关这一跳被截断。
class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


# 字段组说明：model + messages 是必需项；stream / temperature / max_tokens 控制行为；
# tools + tool_choice 是工具调用；response_schema 是输出结构约束。
class ChatCompletionRequest(BaseModel):
    model: str
    # min_length=1：空消息列表在任何上游都必然报错，提前在门口拒绝，错误信息更准确，
    # 也就不必让一次注定失败的请求走上游再花一次网络往返。
    messages: list[Message] = Field(min_length=1)
    # 网关默认流式返回；显式传 false 才走一次性 JSON。
    stream: bool = True
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    # 统一的模型输出结构（JSON Schema），传入后各适配器会转成厂商原生约束。
    # 注意：网关只在它与 AGENT_OUTPUT_SCHEMA 完全相等时才启用本地二次校验（见 gateway.loop），
    # 所以这个字段同时是"给厂商的约束"和"是否开启本地校验"的开关。
    response_schema: dict[str, Any] | None = None

    # 为什么要多一次转换而不是直接用这个模型：对外契约与内部契约必须能独立演化。
    # 以后对外加字段、改默认值，只要这里补一行映射，适配器与 Agent 循环都不用动。
    def to_chat_request(self) -> ChatRequest:
        """转成适配器使用的统一请求，丢掉客户端没填的可选字段。"""

        return ChatRequest(
            model=self.model,
            # exclude_none 是关键：上游对"显式 null"的处理并不一致（有的直接报错），
            # 只把客户端真正填过的字段带下去，才能让"没传"和"传了空"不混为一谈。
            messages=tuple(message.model_dump(exclude_none=True) for message in self.messages),
            stream=self.stream,
            # 转成 tuple 让内部请求不可变：适配器拿到的消息序列不该被中途改写，
            # 否则同一次请求里的重试可能发出内容不同的消息。
            tools=tuple(self.tools or ()),
            tool_choice=self.tool_choice,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            response_schema=self.response_schema,
        )

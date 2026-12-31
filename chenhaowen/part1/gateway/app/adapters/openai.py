"""OpenAI 协议适配器，也是所有 OpenAI 兼容厂商的公共实现。"""

# 教学导读：这是四家里"形状最接近内部协议"的适配器，也是兼容厂商的复用基类。
# 内部 ChatRequest 的 messages 直接沿用 OpenAI 格式，所以字段几乎不需要改写。
# 真正要翻译的地方只有四处：
# 1) 结构化输出：OpenAI 走 response_format，且严格 schema 与 json_object 是两档能力；
# 2) 流式用量：默认不返回，要显式打开 stream_options.include_usage 才会有尾块；
# 3) 流式拼装：content 与 tool_calls 的 arguments 都是碎片，靠 index 归组；
# 4) 结束原因：OpenAI 的 finish_reason 取值恰好与网关统一取值同名，不需要映射表。

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from app.adapters.base import (
    BaseAdapter,
    ChatRequest,
    ChatResponse,
    StreamChunk,
    parse_usage,
)


# 下面三个类属性就是适配器的"配置面"：name 是注册表里的键，path 是相对路径，
# default_base_url 是默认地址。子类只覆盖这几个常量，就能变成一个新厂商。
class OpenAIAdapter(BaseAdapter):
    """OpenAI Chat Completions 协议；兼容厂商只需覆盖默认地址。"""

    name = "openai"
    path = "/chat/completions"
    default_base_url = "https://api.openai.com/v1"
    # 部分兼容厂商只支持 {"type": "json_object"}，子类可置 False。
    json_schema_supported = True
    # 是否支持 stream_options.include_usage；不支持的厂商子类置 False。
    stream_usage_supported = True

    # 鉴权固定走 Bearer；需要 api-key 头或额外版本头的厂商由子类重写此方法。
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def response_format(self, schema: dict[str, Any]) -> dict[str, Any]:
        """把统一输出结构转成厂商的 response_format 参数。"""

        if not self.json_schema_supported:
            # 降级只保留"输出必须是合法 JSON"这一条约束，字段结构退回由提示词自己保证。
            return {"type": "json_object"}
        return {
            # 严格模式：上游按 schema 约束解码，字段缺失或类型不符会被上游直接拦下。
            "type": "json_schema",
            "json_schema": {"name": "structured_output", "strict": True, "schema": schema},
        }

    def payload(self, request: ChatRequest) -> dict[str, Any]:
        # messages 与内部形状一致，原样透传；其余字段按需追加。
        # 值为 None 的一律不传，避免把"未指定"变成"显式 null"被部分厂商拒绝。
        body: dict[str, Any] = {
            "model": request.model,
            "messages": list(request.messages),
            "stream": request.stream,
        }
        if request.stream and self.stream_usage_supported:
            # OpenAI 流式默认不返回用量，需显式要求最后一个 chunk 带上 usage。
            body["stream_options"] = {"include_usage": True}
        if request.response_schema is not None:
            body["response_format"] = self.response_format(request.response_schema)
        if request.tools:
            # tools 的外层 {"type": "function", "function": {...}} 与内部一致，直接透传。
            body["tools"] = list(request.tools)
        if request.tool_choice:
            body["tool_choice"] = request.tool_choice
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.max_tokens is not None:
            # 内部字段名就是照 OpenAI 取的，所以这里只是搬运；新版接口另叫
            # max_completion_tokens，换厂商时这是最容易踩空的命名差异。
            body["max_tokens"] = request.max_tokens
        return body

    # 非流式响应：只取第一个候选，把 message 里的字段摊平成统一结果。
    def parse_response(self, data: dict[str, Any], request: ChatRequest) -> ChatResponse:
        choice = data["choices"][0]
        # 没有结束原因映射表的原因：OpenAI 的 stop / length / tool_calls / content_filter
        # 就是网关统一取值，这里只做 None 兜底成 "stop"。
        message = choice.get("message") or {}
        return ChatResponse(
            content=message.get("content"),
            tool_calls=tuple(message.get("tool_calls") or ()),
            finish_reason=choice.get("finish_reason") or "stop",
            # usage 的键名与 parse_usage 的默认键名一致，不需要额外传参。
            usage=parse_usage(data.get("usage")),
        )

    def parse_stream_chunk(self, event: str, data: dict[str, Any], state: dict[str, Any]) -> Iterable[StreamChunk]:
        # 流式的本质是"拆件"：上游把一次回答切成很多 chunk，每个 chunk 只带增量。
        # 这里不负责拼接，只负责把增量翻译成统一 kind，交给网关侧按顺序组装。
        usage = parse_usage(data.get("usage"))
        if usage:
            # 带用量的 chunk 可能单独成块，先于候选字段处理。
            yield StreamChunk(kind="usage", data=usage)
        choices = data.get("choices") or ()
        if not choices:
            # 开启 include_usage 后，最后一个 chunk 只有用量、没有候选。
            return
        choice = choices[0]
        delta = choice.get("delta") or {}
        # 思维链内容在 DeepSeek / Qwen 等模型上通过 reasoning_content 返回。
        if delta.get("reasoning_content"):
            yield StreamChunk(kind="reasoning", data=delta["reasoning_content"])
        if delta.get("content"):
            # content 是文本片段而非整段回答，网关侧累加后才等于最终内容。
            yield StreamChunk(kind="content", data=delta["content"])
        for call in delta.get("tool_calls") or ():
            # arguments 可能分多块到达，index 供网关侧聚合。
            yield StreamChunk(kind="tool_call", data=call)
        if choice.get("finish_reason"):
            # finish_reason 通常只出现在最后一个候选 chunk 上，取值与统一协议同名，直接用。
            yield StreamChunk(kind="finish", data=choice["finish_reason"])

# 本文件是网关里唯一一个"完全不讲 OpenAI 协议"的适配器，难点全在协议翻译上。
# Ollama 是本地推理服务（默认 http://localhost:11434），它的 /api/chat 有三个特点：
# 一是不鉴权，二是流式返回 NDJSON（每行一个完整 JSON，没有 SSE 的 event:/data:），
# 三是字段命名自成一套（done_reason、eval_count、message.thinking）。
# 网关对外仍然只讲 OpenAI 形状，所以这里的工作就是把这套原生协议双向翻译：
# 进来的 messages / tools 要翻成 Ollama 认识的形态，回去的响应要翻成统一模型。
# 设计取舍：宁可做一次字段搬迁，也不要求客户端为本地模型改代码，
# 这样同一份上层 Agent 代码可以在云端厂商和本地模型之间无缝切换。
"""Ollama 本地模型适配器：走原生 /api/chat 协议，流式响应是 NDJSON 而非 SSE。"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterable
from typing import Any

import httpx

from app.adapters.base import (
    AdapterError,
    BaseAdapter,
    ChatRequest,
    ChatResponse,
    StreamChunk,
    Usage,
    map_finish_reason,
)

# Ollama 的结束原因只有 stop / length 两种常见取值，与网关统一取值同名，
# 所以这张表几乎是个恒等映射；留成表是为了以后多出取值时只改这里。
FINISH_REASONS = {"stop": "stop", "length": "length"}


# 响应方向的工具调用转换：Ollama 给的是对象，且常常不带 id。
# OpenAI 侧要求 arguments 必须是 JSON 字符串、并且有 id 可以在后续回合里引用，
# 所以这里要序列化参数、并按顺序补一个稳定的 id。
def _tool_calls(raw_calls: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ollama 返回对象形式的 arguments 且没有 id，这里补成 OpenAI 风格。"""

    calls = []
    for index, call in enumerate(raw_calls):
        function = call.get("function") or {}
        arguments = function.get("arguments")
        # 已经是字符串就原样用，只有对象才需要序列化；ensure_ascii=False 保留中文，
        # 否则中文参数会被转成 \uXXXX，虽然合法但客户端日志里几乎没法读。
        calls.append(
            {
                "index": index,
                "id": call.get("id") or f"call_{index}",
                "type": "function",
                "function": {
                    "name": function.get("name"),
                    "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments or {}, ensure_ascii=False),
                },
            }
        )
    return calls


# Ollama 的用量字段叫 prompt_eval_count / eval_count，含义与 OpenAI 的两项一致，
# 只是名字不同，所以直接在这里改名，而不是去动公共的 parse_usage。
def _usage(data: dict[str, Any]) -> Usage | None:
    prompt, completion = data.get("prompt_eval_count"), data.get("eval_count")
    if isinstance(prompt, int) and isinstance(completion, int):
        return Usage(prompt_tokens=prompt, completion_tokens=completion)
    return None


# 请求方向的工具调用转换，和多轮对话直接相关。
# 只在 message 里出现 tool_calls 时才动它，普通文本消息原样透传，减少出错面。
def _messages(messages: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """把 OpenAI 形态的 tool_calls 转成 Ollama 原生形态。

    OpenAI 协议里 `function.arguments` 是 JSON 字符串，而 Ollama 的 /api/chat
    要求它是对象；多轮工具调用把 assistant 消息回传时，字符串会直接 400。
    """

    normalized: list[dict[str, Any]] = []
    for message in messages:
        item = dict(message)
        calls = item.get("tool_calls")
        if calls:
            rewritten = []
            for call in calls:
                entry = dict(call)
                function = dict(entry.get("function") or {})
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    try:
                        function["arguments"] = json.loads(arguments or "{}")
                    except json.JSONDecodeError:
                        function["arguments"] = {}
                entry["function"] = function
                rewritten.append(entry)
            item["tool_calls"] = rewritten
        normalized.append(item)
    return normalized


class OllamaAdapter(BaseAdapter):
    """本地服务默认不鉴权；temperature、max_tokens 分别对应 options 里的两个字段。"""

    # path 是 /api/chat（不是 OpenAI 的 /chat/completions），端口 11434 是 Ollama 默认端口。
    name = "ollama"
    path = "/api/chat"
    default_base_url = "http://localhost:11434"

    # 请求拼装：Ollama 把采样参数收在 options 里，且字段名与 OpenAI 不同
    # （max_tokens 要写成 num_predict），所以不能直接把统一请求序列化出去。
    def payload(self, request: ChatRequest) -> dict[str, Any]:
        # model 只在建连时确定一次，之后整条流都用它：上下文和已产生的 delta
        # 都是按这个模型算的，中途换模型会前后对不上，所以没有"流中切模型"这回事。
        body: dict[str, Any] = {
            "model": request.model,
            "messages": _messages(request.messages),
            "stream": request.stream,
        }
        # options 里只放调用方真的指定过的项：传了 None 反而会覆盖服务端默认值。
        options: dict[str, Any] = {}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        if options:
            body["options"] = options
        if request.response_schema is not None:
            # Ollama 0.5+ 的 format 参数直接接受 JSON Schema。
            body["format"] = request.response_schema
        if request.tools:
            # 工具定义（名称/描述/JSON Schema 参数）与 OpenAI 结构一致，直接透传即可。
            body["tools"] = list(request.tools)
        return body

    # 非流式响应解析。Ollama 把正文和工具调用都塞在 message 里，用量在顶层。
    def parse_response(self, data: dict[str, Any], request: ChatRequest) -> ChatResponse:
        message = data.get("message") or {}
        calls = _tool_calls(message.get("tool_calls") or ())
        return ChatResponse(
            content=message.get("content") or None,
            tool_calls=tuple(calls),
            # 只要有工具调用就报 tool_calls：上层依赖这个原因决定要不要接着跑一轮工具，
            # 而 Ollama 的 done_reason 这时常常仍给 "stop"，直接用它会让 Agent 提前收尾。
            finish_reason="tool_calls" if calls else map_finish_reason(data.get("done_reason"), FINISH_REASONS),
            usage=_usage(data),
        )

    # 覆盖基类的 SSE 解析，因为 Ollama 流式返回的是 NDJSON：一行一个完整 JSON 对象，
    # 没有 event:/data: 前缀，也没有空行分帧，只能按行切。
    async def iter_stream(self, response: httpx.Response, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        async for line in response.aiter_lines():
            # 空行只是心跳或排版，不是帧；跳过而不是当错误。
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            # 有一行解析失败就说明连接被截断或版本不匹配，宁可明确报错也不要输出半截内容。
            except json.JSONDecodeError as exc:
                raise AdapterError(502, "upstream_error", "上游 NDJSON 格式异常") from exc
            # Ollama 的错误是以一行 {"error": "..."} 的形式混在流里返回的，状态码可能仍是 200。
            if data.get("error"):
                raise AdapterError(502, "upstream_error", "上游流式响应失败")
            message = data.get("message") or {}
            # 思维链单独成帧；不转发会让客户端在长思考期间收不到任何数据而超时。
            if message.get("thinking"):
                yield StreamChunk(kind="reasoning", data=message["thinking"])
            # 同一行里可能既有 thinking 又有 content，所以两条独立的 if，不是 elif。
            if message.get("content"):
                yield StreamChunk(kind="content", data=message["content"])
            for call in _tool_calls(message.get("tool_calls") or ()):
                yield StreamChunk(kind="tool_call", data=call)
            # done 为真表示这一行是收尾行；用量计数也只在最后一帧出现，
            # 因此先发结束原因再发用量，与 OpenAI 的收尾顺序保持一致。
            if data.get("done"):
                yield StreamChunk(kind="finish", data=map_finish_reason(data.get("done_reason"), FINISH_REASONS))
                usage = _usage(data)
                if usage:
                    yield StreamChunk(kind="usage", data=usage)

"""Anthropic Claude 适配器：Messages 协议，消息与工具格式和 OpenAI 不同。"""

# 教学导读：这是四家里"形状差异最大"的一家，先把差异列清楚，代码就好读了。
# 请求侧：
# - system 不再是 messages 里的一条，而是顶层 system 字符串；
# - messages 的 content 可以是内容块数组，文本块与工具块平级，顺序即语义；
# - 工具结果不是 role=tool 的消息，而是 user 消息里的 tool_result 块；
# - 工具定义用 input_schema，且没有 OpenAI 的 {"type": "function"} 外壳；
# - tool_choice 是对象（如 {"type": "auto"}），不是字符串 "auto"；
# - max_tokens 必填，temperature 上限为 1，没有 response_format 这个开关。
# 响应侧：结束原因叫 stop_reason，用量叫 input_tokens / output_tokens；
# 流式不是 choices/delta，而是一串具名事件，需要按事件名分别处理。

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
    parse_usage,
)

# 归一表：把 Claude 的 stop_reason 映射成统一取值（tool_use → tool_calls 是关键一条）。
# 表里没有的值由 base.map_finish_reason 兜底成 stop，所以不必穷举上游所有枚举。
FINISH_REASONS = {"end_turn": "stop", "tool_use": "tool_calls", "max_tokens": "length", "stop_sequence": "stop"}

# 结构化输出用的工具名，只在 response_schema 存在时使用。
STRUCTURED_TOOL = "structured_output"


# path 是 /messages 而不是 /chat/completions；default_max_tokens 之所以存在，
# 是因为 Anthropic 强制要求该字段，客户端没给时必须补一个默认值才能发出去。
class AnthropicAdapter(BaseAdapter):
    """Claude 使用 x-api-key 与 anthropic-version 请求头，system 是顶层字段。"""

    name = "anthropic"
    path = "/messages"
    default_base_url = "https://api.anthropic.com/v1"
    default_max_tokens = 4096

    # 两个头都必需：x-api-key 替代 Bearer；anthropic-version 把协议版本钉死，
    # 否则上游升级可能悄悄改变响应结构。
    def headers(self) -> dict[str, str]:
        return {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}

    def payload(self, request: ChatRequest) -> dict[str, Any]:
        # 一次遍历同时做两件事：抽出 system 内容，其余消息按 Claude 的形状重排。
        messages: list[dict[str, Any]] = []
        system: list[str] = []
        for message in request.messages:
            role = message["role"]
            if role == "system":
                # 先收集、最后用换行拼成一个字符串，因为顶层 system 只接受单个字符串。
                system.append(message["content"])
            elif role == "tool":
                # 工具结果在 Anthropic 里是 user 消息中的 tool_result 内容块。
                # tool_call_id 要填进 tool_use_id，它是回连"哪一次调用"的唯一凭据。
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": message["tool_call_id"],
                                "content": message["content"],
                            }
                        ],
                    }
                )
            elif role == "assistant" and message.get("tool_calls"):
                # assistant 的工具调用要拆成 tool_use 内容块，arguments 需还原成对象。
                blocks: list[dict[str, Any]] = []
                if message.get("content"):
                    blocks.append({"type": "text", "text": message["content"]})
                for call in message["tool_calls"]:
                    # arguments 在 OpenAI 是 JSON 字符串，Claude 要的是对象，必须反序列化；
                    # 解析失败属于请求构造错误，直接映射成 400，别让它漂到上游再变成 5xx。
                    try:
                        arguments = json.loads(call["function"]["arguments"] or "{}")
                    except (KeyError, TypeError, ValueError) as exc:
                        raise AdapterError(400, "invalid_request", "工具参数不是合法 JSON") from exc
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": call["id"],
                            "name": call["function"]["name"],
                            "input": arguments,
                        }
                    )
                messages.append({"role": "assistant", "content": blocks})
            else:
                # 普通 user 消息保持字符串形式的 content，Claude 两种写法都接受。
                messages.append({"role": role, "content": message["content"]})

        # 顶层必填/半必填项先放齐：model、messages、max_tokens、stream。
        body: dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            # Anthropic 强制要求 max_tokens。
            "max_tokens": request.max_tokens or self.default_max_tokens,
            "stream": request.stream,
        }
        if system:
            body["system"] = "\n".join(system)
        if request.response_schema is not None:
            # Anthropic 没有 response_format，用"强制调用某个工具"等价实现结构化输出。
            body["tools"] = [
                {
                    "name": STRUCTURED_TOOL,
                    "description": "按约定结构返回最终结果",
                    "input_schema": request.response_schema,
                }
            ]
            # 还必须用对象形式把这个工具"锁死"，否则模型可能压根不去调用它。
            body["tool_choice"] = {"type": "tool", "name": STRUCTURED_TOOL}
        else:
            # tool_choice="none" 在 Claude 没有对应值，只能靠"不传 tools"来表达。
            if request.tools and request.tool_choice != "none":
                # OpenAI 的 function.parameters 在 Anthropic 中叫 input_schema。
                body["tools"] = [
                    {
                        "name": tool["function"]["name"],
                        "description": tool["function"].get("description", ""),
                        "input_schema": tool["function"].get("parameters") or {"type": "object"},
                    }
                    for tool in request.tools
                ]
            # 策略取值也要换形态：OpenAI 传字符串，Claude 传对象；
            # required（必须调工具）在 Claude 里叫 any，auto 则同名。
            if request.tool_choice == "required":
                body["tool_choice"] = {"type": "any"}
            elif request.tool_choice == "auto":
                body["tool_choice"] = {"type": "auto"}
        if request.temperature is not None:
            # 值域差异：Claude 是 0 到 1，OpenAI 是 0 到 2。超限直接报错而不是静默截断，
            # 因为静默改参会让调用方误以为自己的设置生效了。
            if not 0 <= request.temperature <= 1:
                raise AdapterError(400, "capability_not_supported", "Claude 的 temperature 必须在 0 到 1 之间")
            body["temperature"] = request.temperature
        return body

    # 非流式解析：content 是内容块数组，要按块类型分别落到正文或工具调用上。
    def parse_response(self, data: dict[str, Any], request: ChatRequest) -> ChatResponse:
        text: list[str] = []
        calls: list[dict[str, Any]] = []
        structured: str | None = None
        # 三路分流：text 拼正文；tool_use 的含义取决于这次请求是不是要结构化输出。
        for block in data["content"]:
            if block["type"] == "text":
                text.append(block["text"])
            elif block["type"] == "tool_use" and request.response_schema is not None:
                # 结构化输出：把强制工具的入参还原成 JSON 正文，不作为工具调用暴露。
                structured = json.dumps(block["input"], ensure_ascii=False)
            elif block["type"] == "tool_use":
                # 反向转换：对象重新编码成 OpenAI 风格的 arguments 字符串。
                calls.append(
                    {
                        "id": block["id"],
                        "type": "function",
                        "function": {
                            "name": block["name"],
                            "arguments": json.dumps(block["input"], ensure_ascii=False),
                        },
                    }
                )
        # 正文优先级：结构化结果 > 拼接文本块；两者都没有时给 None，保持"无正文"语义。
        return ChatResponse(
            content=structured if structured is not None else "".join(text) or None,
            tool_calls=tuple(calls),
            # 结构化模式下强制 stop：这个 tool_use 是网关自己造的，不能让客户端拿它去执行。
            finish_reason="stop" if structured is not None else map_finish_reason(data.get("stop_reason"), FINISH_REASONS),
            # 用量键名与 OpenAI 不同，必须显式把两个键名传给 parse_usage。
            usage=parse_usage(data.get("usage"), "input_tokens", "output_tokens"),
        )

    async def iter_stream(self, response: httpx.Response, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        """结构化模式下把流式工具参数攒成完整 JSON，一次性作为正文下发。"""

        # 非结构化模式没有缓冲需求，直接复用基类的逐块透传。
        if request.response_schema is None:
            async for chunk in super().iter_stream(response, request):
                yield chunk
            return

        # 结构化模式的核心矛盾：客户端要的是一段完整 JSON，上游却按碎片下发，
        # 所以这里先把工具参数全部攒下，等流结束再一次性下发正文。
        arguments: list[str] = []
        finish = "stop"
        usage: Usage | None = None
        async for chunk in super().iter_stream(response, request):
            if chunk.kind == "tool_call":
                # 结构化模式只有一个强制工具，参数碎片直接顺序拼接即可，无需按 index 归组。
                arguments.append((chunk.data.get("function") or {}).get("arguments", ""))
            elif chunk.kind == "finish":
                # 强制工具调用的结束原因是 tool_use，对客户端仍表现为正常结束。
                finish = "stop" if chunk.data == "tool_calls" else chunk.data
            elif chunk.kind == "usage":
                usage = chunk.data
        # 汇总阶段：顺序必须是 content → finish → usage，
        # 与客户端"先收内容、再收结束、最后收用量"的预期一致。
        yield StreamChunk(kind="content", data="".join(arguments))
        yield StreamChunk(kind="finish", data=finish)
        if usage is not None:
            yield StreamChunk(kind="usage", data=usage)

    # 用量必须跨事件累积：input_tokens 只在 message_start 出现，output_tokens 在
    # message_delta 出现，所以先用 state 存中间值，两边齐了才上报。
    def new_stream_state(self) -> dict[str, Any]:
        return {"prompt_tokens": None, "completion_tokens": None}

    # 流式主入口：Claude 用事件名表达语义，事件名来自 SSE 的 event: 行
    # （由基类 sse_frames 解析后传入），这里按事件名分派，而不是按字段猜。
    def parse_stream_chunk(self, event: str, data: dict[str, Any], state: dict[str, Any]) -> Iterable[StreamChunk]:
        if event == "message_start":
            # 消息开始：只带输入侧用量，先存起来等着和输出侧配对。
            state["prompt_tokens"] = (data.get("message", {}).get("usage") or {}).get("input_tokens")
        elif event == "content_block_start":
            # 一个内容块开始：文本块不需要占位，工具块要立刻把 id 与名字发出去。
            block = data.get("content_block") or {}
            if block.get("type") == "tool_use":
                # 先产出工具名和空参数，后续参数通过 input_json_delta 补齐。
                yield StreamChunk(
                    kind="tool_call",
                    data={
                        "index": data.get("index", 0),
                        "id": block.get("id"),
                        "type": "function",
                        "function": {"name": block.get("name"), "arguments": ""},
                    },
                )
        elif event == "content_block_delta":
            # 真正的增量都在这里：三种 delta 分别对应正文、思维链、工具参数。
            delta = data.get("delta") or {}
            if delta.get("type") == "text_delta":
                yield StreamChunk(kind="content", data=delta["text"])
            elif delta.get("type") == "thinking_delta":
                yield StreamChunk(kind="reasoning", data=delta.get("thinking", ""))
            elif delta.get("type") == "input_json_delta":
                # partial_json 是"还没闭合"的 JSON 片段，且只带 index 不带 id，
                # 由网关按 index 与前面的占位块归并成完整 arguments。
                yield StreamChunk(
                    kind="tool_call",
                    data={"index": data.get("index", 0), "function": {"arguments": delta.get("partial_json", "")}},
                )
        elif event == "message_delta":
            # 收尾事件：stop_reason 与输出侧用量都在这里，两者都可能缺席。
            reason = (data.get("delta") or {}).get("stop_reason")
            if reason:
                yield StreamChunk(kind="finish", data=map_finish_reason(reason, FINISH_REASONS))
            state["completion_tokens"] = (data.get("usage") or {}).get("output_tokens")
            prompt, completion = state["prompt_tokens"], state["completion_tokens"]
            # 两侧都拿到才上报用量，避免给出不完整的数字。
            if isinstance(prompt, int) and isinstance(completion, int):
                yield StreamChunk(
                    kind="usage",
                    data=Usage(prompt_tokens=prompt, completion_tokens=completion),
                )

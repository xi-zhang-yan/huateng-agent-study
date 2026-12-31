"""Google Gemini 适配器：generateContent 协议，角色、工具与参数命名均与 OpenAI 不同。"""

# 教学导读：Gemini 把一次请求拆得最散，几乎逐字段换名，先记一张对照表最省事。
# 请求侧：
# - 模型名与动作在 URL 里（/models/{model}:generateContent），不在请求体；
# - 角色只有 user / model 两种，system 走顶层 systemInstruction；
# - 消息内容是 parts 数组，文本是 {"text": ...}，调用是 {"functionCall": ...}；
# - 工具结果要写成 user 消息里的 functionResponse，而且必须带工具名；
# - 工具定义缩进 functionDeclarations，参数字段名仍是 parameters，没有 type 外壳；
# - 生成参数全部塞进 generationConfig，max_tokens 改名叫 maxOutputTokens；
# - 结构化输出用 responseMimeType + responseSchema，且 schema 只支持 OpenAPI 子集。
# 响应侧：结束原因是全大写枚举，用量叫 usageMetadata(promptTokenCount / candidatesTokenCount)。

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from app.adapters.base import (
    BaseAdapter,
    ChatRequest,
    ChatResponse,
    StreamChunk,
    map_finish_reason,
    parse_usage,
)

# 归一表：上游是全大写枚举，这里映射回统一的小写取值，键名大小写不能写错。
# SAFETY 与 RECITATION 都是"被内容策略拦下"，统一归为 content_filter，语义等价于 OpenAI。
FINISH_REASONS = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "OTHER": "stop",
}


def to_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """把 JSON Schema 转成 Gemini 的 responseSchema。

    Gemini 只接受 OpenAPI 子集：类型要大写，联合类型里的 null 折叠为 nullable，
    并不支持 additionalProperties 等字段，这里只保留它认识的键。
    """

    result: dict[str, Any] = {}
    # 白名单式重建：只挑 Gemini 认识的键，多传一个未知键（如 additionalProperties）
    # 就会被上游以 400 拒绝，所以这里宁丢不传。
    type_value = schema.get("type")
    if isinstance(type_value, list):
        # 联合类型：Gemini 没有 oneOf 的等价写法，只能取非 null 的那个类型，
        # 再用 nullable 这个专有字段表达"可以为空"。
        types = [item for item in type_value if item != "null"]
        type_value = types[0] if types else None
        if "null" in schema["type"]:
            result["nullable"] = True
    if type_value:
        # 类型必须大写（STRING / OBJECT / ARRAY），这是与 JSON Schema 最直观的差异。
        result["type"] = str(type_value).upper()
    if "description" in schema:
        result["description"] = schema["description"]
    if "enum" in schema:
        result["enum"] = list(schema["enum"])
    if "required" in schema:
        result["required"] = list(schema["required"])
    if "properties" in schema:
        # 嵌套结构必须递归转换，否则内层对象的类型还是小写，照样被上游打回。
        result["properties"] = {key: to_gemini_schema(value) for key, value in schema["properties"].items()}
    if "items" in schema:
        result["items"] = to_gemini_schema(schema["items"])
    return result


# 本类没有 path 属性：Gemini 的路径里同时带了模型名和动作，光靠基类的
# base_url + path 拼不出来，所以是少数必须整段重写 url() 的适配器。
class GeminiAdapter(BaseAdapter):
    """Gemini 的模型名在 URL 路径里，鉴权用 x-goog-api-key 请求头。"""

    name = "gemini"
    default_base_url = "https://generativelanguage.googleapis.com/v1beta"

    # 流式与非流式是两个不同的动作名；流式必须加 alt=sse，
    # 否则上游返回的是一整个 JSON 数组，而不是可以逐条解析的事件流。
    def url(self, request: ChatRequest, stream: bool) -> str:
        action = "streamGenerateContent?alt=sse" if stream else "generateContent"
        return f"{self.base_url}/models/{request.model}:{action}"

    def headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self.api_key}

    def payload(self, request: ChatRequest) -> dict[str, Any]:
        # 与 Claude 类似，一次遍历做三件事：抽 system、转工具结果、重排普通消息。
        contents: list[dict[str, Any]] = []
        system: list[str] = []
        for message in request.messages:
            role = message["role"]
            if role == "system":
                system.append(message["content"])
                continue
            if role == "tool":
                # 工具结果在 Gemini 里是 user 消息中的 functionResponse 部分。
                # 名字要靠 functionResponse.name 和之前的 functionCall 配对，
                # 而 OpenAI 的 tool 消息只带 tool_call_id，取不到名字时退回占位名。
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": message.get("name") or "tool",
                                    "response": {"result": message["content"]},
                                }
                            }
                        ],
                    }
                )
                continue
            parts: list[dict[str, Any]] = []
            # parts 是内容块数组，文本块与调用块平级，可以同处一条消息。
            if message.get("content"):
                parts.append({"text": message["content"]})
            if role == "assistant":
                for call in message.get("tool_calls") or ():
                    # args 必须是对象：OpenAI 传的是 JSON 字符串，这里必须反序列化。
                    parts.append(
                        {
                            "functionCall": {
                                "name": call["function"]["name"],
                                "args": json.loads(call["function"].get("arguments") or "{}"),
                            }
                        }
                    )
            # 角色归一：assistant → model，其余一律 user（system 已在上面剥离）。
            contents.append({"role": "model" if role == "assistant" else "user", "parts": parts})

        # 顶层只有 contents；system 走单独的 systemInstruction 字段。
        body: dict[str, Any] = {"contents": contents}
        if system:
            body["systemInstruction"] = {"parts": [{"text": "\n".join(system)}]}
        # 生成参数统一收进 generationConfig，扁平传会直接被忽略。
        generation: dict[str, Any] = {}
        if request.temperature is not None:
            generation["temperature"] = request.temperature
        if request.max_tokens is not None:
            # 命名差异：内部的 max_tokens 在 Gemini 叫 maxOutputTokens。
            generation["maxOutputTokens"] = request.max_tokens
        if request.response_schema is not None:
            # Gemini 用 responseMimeType + responseSchema 约束结构化输出。
            # 两个键必须成对出现：只给 schema 而不声明 application/json，schema 会被忽略。
            generation["responseMimeType"] = "application/json"
            generation["responseSchema"] = to_gemini_schema(request.response_schema)
        # 空对象不传：部分版本会把空的 generationConfig 当作非法参数。
        if generation:
            body["generationConfig"] = generation
        if request.tools:
            # Gemini 只接受 name/description/parameters，需要去掉 OpenAI 的 type 外壳。
            body["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": tool["function"]["name"],
                            "description": tool["function"].get("description", ""),
                            "parameters": tool["function"].get("parameters") or {"type": "object"},
                        }
                        for tool in request.tools
                    ]
                }
            ]
        # 工具选择策略：OpenAI 的 tool_choice 在 Gemini 里是 toolConfig.functionCallingConfig.mode，
        # 取值也从 auto/required/none 变成 AUTO/ANY/NONE，必须显式翻译，否则调用方的约束会被静默忽略。
        # 只翻译三种已知取值：未知字符串宁可不下发（Gemini 默认 AUTO），也不猜成"禁止调用"。
        if request.tools and request.tool_choice:
            mode = {"auto": "AUTO", "required": "ANY", "none": "NONE"}.get(
                str(request.tool_choice).lower()
            )
            if mode:
                body["toolConfig"] = {"functionCallingConfig": {"mode": mode}}
        return body

    # 候选可能为空：被安全策略拦下时 candidates 缺失，这里统一降级成空列表，
    # 让调用方不必到处判空。
    @staticmethod
    def _parts(data: dict[str, Any]) -> list[dict[str, Any]]:
        candidates = data.get("candidates") or ()
        if not candidates:
            return []
        return (candidates[0].get("content") or {}).get("parts") or []

    # 上游不给调用 id，只能自己造一个稳定的 call_{序号}：
    # 统一协议里的 tool_call 必须带 id，客户端才能拿它回连工具结果。
    @staticmethod
    def _tool_call(part: dict[str, Any], index: int) -> dict[str, Any]:
        call = part["functionCall"]
        return {
            "index": index,
            "id": f"call_{index}",
            "type": "function",
            # args 是对象，统一协议要字符串，这里做一次反向序列化。
            "function": {"name": call.get("name"), "arguments": json.dumps(call.get("args") or {}, ensure_ascii=False)},
        }

    # 用量键名映射：usageMetadata 里是 promptTokenCount / candidatesTokenCount。
    @staticmethod
    def _usage(data: dict[str, Any]):
        return parse_usage(data.get("usageMetadata"), "promptTokenCount", "candidatesTokenCount")

    # 非流式解析：parts 里既可能是文本也可能是调用，逐块分流。
    def parse_response(self, data: dict[str, Any], request: ChatRequest) -> ChatResponse:
        text: list[str] = []
        calls: list[dict[str, Any]] = []
        for part in self._parts(data):
            if "text" in part:
                text.append(part["text"])
            elif "functionCall" in part:
                # 工具序号用已收集数量自增，保证多个并行调用各有唯一 id。
                calls.append(self._tool_call(part, len(calls)))
        # 取第一个候选的结束原因；候选缺失时用空字典兜底，避免索引越界。
        candidate = (data.get("candidates") or [{}])[0]
        return ChatResponse(
            content="".join(text) or None,
            tool_calls=tuple(calls),
            finish_reason=map_finish_reason(candidate.get("finishReason"), FINISH_REASONS),
            usage=self._usage(data),
        )

    # 流式：每个事件都是一份"到目前为止"的快照，这里只把其中的增量部分摘出来，
    # 累积工作交给网关侧；工具序号存在 state 里，才能跨事件保持自增。
    def parse_stream_chunk(self, event: str, data: dict[str, Any], state: dict[str, Any]) -> Iterable[StreamChunk]:
        for part in self._parts(data):
            if part.get("text"):
                yield StreamChunk(kind="content", data=part["text"])
            elif "functionCall" in part:
                # Gemini 的流式工具调用一次性给出完整参数，直接用自增序号造 id。
                index = state.get("tool_index", 0)
                state["tool_index"] = index + 1
                yield StreamChunk(kind="tool_call", data=self._tool_call(part, index))
        candidate = (data.get("candidates") or [{}])[0]
        if candidate.get("finishReason"):
            # finishReason 出现在哪个事件上不固定，一旦出现就代表本轮结束。
            yield StreamChunk(kind="finish", data=map_finish_reason(candidate["finishReason"], FINISH_REASONS))
        # 用量字段在流式事件里会反复出现，这里逐个原样上报，不做去重。
        usage = self._usage(data)
        if usage:
            yield StreamChunk(kind="usage", data=usage)

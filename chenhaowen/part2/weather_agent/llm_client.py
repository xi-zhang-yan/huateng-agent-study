"""模型客户端：直连或经由 part1 的 LLM Gateway，统一以"流式增量事件"暴露。

事件形状（供 AgentLoop 消费）：
    {"kind": "content",   "data": "文本片段"}
    {"kind": "reasoning", "data": "思维链片段"}
    {"kind": "tool_call", "data": {index,id,type,function}}
    {"kind": "usage",     "data": {prompt_tokens,...}}
    {"kind": "finish",    "data": "stop" | "tool_calls" | ...}

为什么统一走流式：
1. part1 网关的非流式响应只回填 content，会丢掉 tool_calls；
2. 前端要逐字显示，就必须一路上都是流。
"""

# ---------------------------------------------------------------------------
# 本文件在链路中的位置
#   AgentLoop -> ChatBackend（本文件的 Protocol）-> _post_stream -> 模型 HTTP 接口
#
# 它把 gateway / direct 两个后端的差异（地址、密钥来源、分片方式）全部吸收掉，
# 对外只吐统一的增量事件，所以 AgentLoop 不需要知道自己到底连的是谁。
# ---------------------------------------------------------------------------

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import httpx

# 默认值只保证"开箱能跑"：网关指向本机 part1 服务，直连指向 DeepSeek 官方端点。
DEFAULT_GATEWAY_URL = "http://127.0.0.1:8000/v1"
DEFAULT_DIRECT_URL = "https://api.deepseek.com/v1"


# 用 Protocol 而不是抽象基类：两个客户端不必继承任何东西，
# 只要方法签名对得上就算实现，测试里写个满足签名的小对象也能直接替换。
class ChatBackend(Protocol):
    def stream(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> AsyncIterator[dict[str, Any]]:
        """逐条产出上面的增量事件。"""

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """把整轮增量聚合成一条 OpenAI 形状的响应。"""


# 一次流式请求就是一个异步生成器：连接在迭代期间一直打开，边收边往外吐，
# 因此调用方必须把事件消费完，否则连接会一直挂着不释放。
async def _post_stream(
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    timeout_s: float,
) -> AsyncIterator[dict[str, Any]]:
    """发一次流式请求，把 SSE 行解析成增量事件。"""
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            async with client.stream("POST", url, headers=headers, json=body) as resp:
                # 错误状态码在响应头里就能看出来，必须在开始迭代前判断，
                # 否则会把一整段 JSON / HTML 错误体当作 SSE 一行行慢慢解析下去。
                # 只截前 300 字符：有的网关会回整页 HTML，日志里既塞不下也不安全。
                if resp.status_code >= 400:
                    detail = (await resp.aread()).decode("utf-8", "ignore")[:300]
                    raise RuntimeError(f"模型接口返回 {resp.status_code}：{detail}")
                # 连接与解析分开：这里只负责连上并把行流出来，
                # 怎么把一行行文本变成事件，交给下面那个函数，两者可以分别测试。
                async for event in _iter_sse_events(resp.aiter_lines()):
                    yield event
    # 统一收敛成 RuntimeError 并带上地址：上层只需要兜一种异常，
    # 不必认识 httpx 的十几种错误类型，出问题时也能一眼看出连的是哪儿。
    except httpx.HTTPError as exc:
        raise RuntimeError(f"连不上模型接口（{url}）：{type(exc).__name__}") from exc


# SSE 本质上是一行行纯文本，真正有用的只有以 "data:" 开头的行，
# 其余（event: / id: / 空行 / 心跳注释）都属于传输层噪音，直接跳过即可。
async def _iter_sse_events(lines: AsyncIterator[str]) -> AsyncIterator[dict[str, Any]]:
    async for line in lines:
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data:
            continue
        # [DONE] 是协议规定的正常结束标记：用 return 收掉生成器即可，这不是错误。
        if data == "[DONE]":
            return
        payload = json.loads(data)
        # 有的服务用 200 状态码把错误塞进 payload 里，不显式检查，
        # 上层只会看到"模型什么都没说"，真正的报错信息就丢了。
        if payload.get("error"):
            error = payload["error"]
            raise RuntimeError(f"模型错误 {error.get('code')}：{error.get('message')}")
        # usage 通常只在最后一块出现，有就发出去，没有就让上层自己决定要不要统计。
        if payload.get("usage"):
            yield {"kind": "usage", "data": payload["usage"]}
        # 一般只有一个 choice（n=1），写成循环是为了兼容一次返回多个候选的实现。
        for choice in payload.get("choices") or ():
            delta = choice.get("delta") or {}
            # 三种增量可能同时出现在同一块里：可见回答、思维链、工具调用分片。
            if delta.get("reasoning_content"):
                yield {"kind": "reasoning", "data": delta["reasoning_content"]}
            if delta.get("content"):
                yield {"kind": "content", "data": delta["content"]}
            for call in delta.get("tool_calls") or ():
                yield {"kind": "tool_call", "data": call}
            if choice.get("finish_reason"):
                yield {"kind": "finish", "data": choice["finish_reason"]}


# 为什么必须按 index 合并：OpenAI 会把一个 tool_call 拆成多块流回来
# （先 id + name，再一点点 arguments 文本），index 是唯一能把碎片拼回同一次调用的线索；
# 而本地 Ollama 往往一次给全量，所以这段代码要同时扛住"分片"和"整块"两种形态。
def _merge_tool_call(acc: dict[int, dict[str, Any]], delta: dict[str, Any]) -> None:
    """按 index 拼接分片的 name / arguments；Ollama 一次给全量，OpenAI 会分多块。"""
    index = delta.get("index", 0)
    # setdefault 让"第一次见到这个 index"和"又见到它"走同一条路，少一种分支就少一处错。
    entry = acc.setdefault(
        index,
        {
            "index": index,
            "id": None,
            "type": "function",
            "function": {"name": "", "arguments": ""},
        },
    )
    # id 只在第一块出现，判空之后再写，避免后续的空块把它覆盖成 None。
    if delta.get("id"):
        entry["id"] = delta["id"]
    function = delta.get("function") or {}
    if function.get("name"):
        entry["function"]["name"] += function["name"]
    if function.get("arguments"):
        entry["function"]["arguments"] += function["arguments"]
    # 兜底造一个稳定 id：本地 Ollama 可能不给 id，但回写 tool 消息时这个字段不能为空。
    if not entry["id"]:
        entry["id"] = f"call_{index}"


# complete() 不是另写一套请求逻辑，而是"跑一遍流再把事件拼回去"：
# 两条路径共用同一份流式实现，才不会出现"流式正常、非流式丢 tool_calls"这种分裂。
async def _aggregate_events(events: AsyncIterator[dict[str, Any]]) -> dict[str, Any]:
    """把增量事件聚合成 chat.completion 子集，供非流式调用方使用。"""
    text_parts: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    usage: dict[str, int] = {}
    finish_reason: str | None = None

    # 聚合时刻意忽略 reasoning：思维链是给人看的，不该混进 assistant 的 content 里。
    async for event in events:
        kind, data = event["kind"], event["data"]
        if kind == "content":
            text_parts.append(data)
        elif kind == "tool_call":
            _merge_tool_call(calls, data)
        elif kind == "usage":
            _merge_usage(usage, data)
        elif kind == "finish":
            finish_reason = data

    message: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
    # 排序后再剥掉内部使用的 index 字段：产出的形状必须和真实接口的返回一致，
    # 上层才能对两种后端一视同仁。
    if calls:
        message["tool_calls"] = [
            {key: value for key, value in calls[index].items() if key != "index"}
            for index in sorted(calls)
        ]
    return {
        "choices": [{"message": message, "finish_reason": finish_reason or "stop"}],
        "usage": usage,
    }


# 这个薄封装留给老的调用方：它只是把聚合结果拆成三元组，
# 真正的聚合逻辑只有 _aggregate_events 一处，避免两套实现慢慢跑偏。
async def _aggregate_sse(lines: AsyncIterator[str]) -> tuple[dict[str, Any], dict[str, int], str | None]:
    """兼容旧用法：直接把 SSE 行聚合成 (message, usage, finish)。"""
    payload = await _aggregate_events(_iter_sse_events(lines))
    choice = payload["choices"][0]
    return choice["message"], payload["usage"], choice["finish_reason"]


# 与 AgentLoop 里的计数保持同一策略：只接受真正的 int，
# 字段缺失或为 null 时跳过，绝不用 0 把已经累计好的数字冲掉。
def _merge_usage(acc: dict[str, int], usage: dict[str, Any]) -> None:
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = usage.get(key)
        if isinstance(value, int):
            acc[key] = acc.get(key, 0) + value


# 网关版和直连版的请求体一模一样，分成两个类型是为了把"语义"分开：
# 一个经过 part1 网关，一个直连云厂商或本机 Ollama，将来各自的鉴权/重试才能独立演进。
@dataclass(frozen=True)
class GatewayChatClient:
    """通过 part1 的 LLM Gateway 调用模型（SSE 直通）。"""

    base_url: str
    model: str
    api_key: str | None = None
    temperature: float = 0.2
    timeout_s: float = 300.0

    def _request(self, messages, tools) -> tuple[str, dict[str, str], dict[str, Any]]:
        # 只负责拼请求、不负责发送：拆开之后"发什么"和"什么时候发"可以分别推理和测试。
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            # 网关默认就是流式；显式写上，避免默认值变化影响工具调用
            "stream": True,
            "temperature": self.temperature,
        }
        # 没有工具时不要传空 tools 数组：个别服务端会因此拒绝请求，或强行返回 tool_calls。
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return f"{self.base_url.rstrip('/')}/chat/completions", headers, body

    # 只是把生成器交出去，不在这里开始收数据：谁迭代，请求才真正发出。
    def stream(self, messages, tools) -> AsyncIterator[dict[str, Any]]:
        url, headers, body = self._request(messages, tools)
        return _post_stream(url, headers, body, self.timeout_s)

    # 非流式对外接口：内部照样走流再聚合，保证两条路径的行为永远一致。
    async def complete(self, messages, tools) -> dict[str, Any]:
        return await _aggregate_events(self.stream(messages, tools))


# 直连版：地址换成云厂商或本机 Ollama 的 /v1 即可，协议仍是 OpenAI Compatible。
@dataclass(frozen=True)
class DirectChatClient:
    """直连任意 OpenAI Compatible 服务（DeepSeek 官方或 Ollama 的 /v1），同样走流式。"""

    base_url: str
    model: str
    api_key: str | None = None
    temperature: float = 0.2
    timeout_s: float = 300.0

    def _request(self, messages, tools) -> tuple[str, dict[str, str], dict[str, Any]]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": self.temperature,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return f"{self.base_url.rstrip('/')}/chat/completions", headers, body

    def stream(self, messages, tools) -> AsyncIterator[dict[str, Any]]:
        url, headers, body = self._request(messages, tools)
        return _post_stream(url, headers, body, self.timeout_s)

    async def complete(self, messages, tools) -> dict[str, Any]:
        return await _aggregate_events(self.stream(messages, tools))


# 唯一决定"这次到底连谁"的地方：把配置里的字符串换成具体客户端，
# 其余代码只依赖 ChatBackend 协议，换后端不必改动 AgentLoop。
def build_chat_backend(
    *,
    backend: Literal["gateway", "direct"],
    base_url: str,
    api_key: str | None,
    model: str,
    temperature: float,
    timeout_s: float = 300.0,
) -> ChatBackend:
    if backend == "gateway":
        return GatewayChatClient(
            base_url=base_url,
            model=model,
            api_key=api_key,
            temperature=temperature,
            timeout_s=timeout_s,
        )
    return DirectChatClient(
        base_url=base_url,
        model=model,
        api_key=api_key,
        temperature=temperature,
        timeout_s=timeout_s,
    )

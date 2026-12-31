# 本文件在网关链路中的位置：它是最靠近上游的那一层"公共地基"。
# 链路大致是 HTTP 入口 -> 路由/服务层 -> 适配器 -> 上游厂商，
# 服务层只认识 OpenAI 形状的请求和下面这几个统一模型，不直接碰任何厂商 JSON。
# 设计取舍：不把厂商报文原样透传，而是先翻译成统一模型再往上传。
# 好处是新增厂商时改动只落在一个文件里，上层路由逻辑一行都不用动；
# 代价是多一次序列化/反序列化，但相对一次几十毫秒的网络往返可以忽略。
# 另外错误、用量、结束原因也都建模成统一形状，因为这些东西一旦散落在各处，
# 重试、计费、前端提示就会各写一套判断，最后必然对不上。
"""适配器基类与统一数据结构。

网关内部只使用这里定义的 ChatRequest / ChatResponse / StreamChunk，
各厂商的协议差异全部收敛到 app/adapters 下的具体适配器。
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterable
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict


# 用量单独建模而不是塞进 ChatResponse 的散字段：计费和限额都读它，形状必须稳定。
# frozen=True 让它创建后不可变，可以安全地在并发请求间传递和缓存。
class Usage(BaseModel):
    """一次调用的 Token 用量；上游没给时保持 None，不伪造为 0。"""

    model_config = ConfigDict(frozen=True)

    prompt_tokens: int
    completion_tokens: int

    # 总额用计算得出而不是额外存一个字段：存了就有两项相加对不上的风险。
    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


# 网关对外的唯一请求契约。字段名刻意沿用 OpenAI 的叫法，客户端换后端不用改代码。
# extra="forbid" 是为了让拼错的参数在入口就报错；静默忽略会变成难查的"参数不生效"。
# 消息与工具用元组而非列表：请求会在多层之间传递，任何一层都不该中途改写它。
class ChatRequest(BaseModel):
    """统一请求；messages 沿用 OpenAI 消息格式，适配器只做必要转换。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    messages: tuple[dict[str, Any], ...]
    stream: bool = False
    tools: tuple[dict[str, Any], ...] = ()
    tool_choice: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    # 统一的模型输出结构（JSON Schema）；为 None 时按自由文本输出。
    response_schema: dict[str, Any] | None = None


# 非流式结果的标准形状。content 允许为空：只有工具调用时正文本来就是 None。
# finish_reason 一律用统一取值（stop / length / tool_calls），不透传厂商原词。
class ChatResponse(BaseModel):
    """统一非流式响应。"""

    model_config = ConfigDict(frozen=True)

    content: str | None = None
    tool_calls: tuple[dict[str, Any], ...] = ()
    finish_reason: str = "stop"
    usage: Usage | None = None


# 流式增量的统一形状。五种 kind 覆盖了客户端真正要区分的行为：
# 正文、思维链、工具调用、结束原因、用量。
# 上层只按 kind 分发即可，不需要知道上游用的是 SSE 还是 NDJSON、字段叫什么。
class StreamChunk(BaseModel):
    """统一流式增量：content / reasoning / tool_call / finish / usage。"""

    model_config = ConfigDict(frozen=True)

    kind: Literal["content", "reasoning", "tool_call", "finish", "usage"]
    data: Any = None


# 错误在这里也是一种"协议"，不是抛出去就算完的意外。
# 每个错误都带状态码、业务码、能否重试、是否需要重新授权，
# 上层因此可以统一决定"自动重试"还是"直接回给客户端"，不必逐个读错误字符串。
# 判断依据只看这些结构化字段，字符串只用于给人看，随时可以改文案。
class AdapterError(Exception):
    """适配器统一异常；message 面向客户端，不透出上游原始报文。"""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        retry_after: str | None = None,
        auth_required: bool = False,
    ) -> None:
        super().__init__(message)
        # 全部落成显式属性：上层 catch 到之后直接读字段，不必再去解析异常文本。
        self.status_code = status_code
        self.code = code
        self.message = message
        self.retryable = retryable
        self.retry_after = retry_after
        # 权限不足时置真：调用方应拒绝请求或重新授权，而不是重试。
        self.auth_required = auth_required


# 用量字段名各厂商写法不同（prompt_tokens / input_tokens / prompt_eval_count），
# 所以把字段名做成参数由适配器传入，避免在这里堆一串 if 分支去猜。
# 只有两项都是整数才认为用量可信：缺一项就当成未知，宁可没有也不编造一个 0。
def parse_usage(
    data: Any,
    prompt_key: str = "prompt_tokens",
    completion_key: str = "completion_tokens",
) -> Usage | None:
    """两个计数都存在时才生成用量；字段名可由适配器指定。"""

    if not isinstance(data, dict):
        return None
    prompt = data.get(prompt_key)
    completion = data.get(completion_key)
    if isinstance(prompt, int) and isinstance(completion, int):
        return Usage(prompt_tokens=prompt, completion_tokens=completion)
    return None


# 结束原因归一化。若不给兜底值，每个调用方都得自己处理"厂商返回了没见过的原因"，
# 因此这里把未知一律降级为 stop，保证上层拿到的永远是合法取值。
def map_finish_reason(reason: str | None, mapping: dict[str, str]) -> str:
    """把厂商的结束原因翻译成统一取值，未知时按正常结束处理。"""

    if not reason:
        return "stop"
    return mapping.get(reason, "stop")


# HTTP 状态码到网关错误的映射。重点不是改个数字，而是把"重试有没有意义"翻译出来：
# 429、408、5xx 属于暂时性故障，标 retryable；401/403 重试多少次都不会变好，标授权问题。
def upstream_error(response: httpx.Response) -> AdapterError:
    """把上游 HTTP 失败统一成网关错误。"""

    status = response.status_code
    # 400 里最常见也最值得单独拆出来的是上下文超限：客户端需要截断对话再试。
    if status == 400:
        try:
            error = response.json().get("error") or {}
            code = error.get("code") or error.get("type")
            if code == "context_length_exceeded":
                return AdapterError(400, "context_length_exceeded", "上游上下文长度超限")
        except (ValueError, AttributeError):
            pass
    if status in (401, 403):
        # 权限不足不重试也不兜底：直接让调用方处理授权。
        return AdapterError(403, "permission_denied", "上游鉴权失败，请重新授权或检查密钥", auth_required=True)
    if status == 404:
        return AdapterError(404, "model_not_found", "上游模型不存在")
    if status == 429:
        # 把上游的 retry-after 一起带回：上层可以照着上游的节奏退避，不用自己猜间隔。
        return AdapterError(429, "upstream_rate_limited", "上游限流", retryable=True, retry_after=response.headers.get("retry-after"))
    if status in (408, 504):
        # 上游自己报的请求超时也归到 504：对客户端来说语义一致，都是"上游太慢"。
        return AdapterError(504, "upstream_timeout", "上游超时", retryable=True)
    if status >= 500:
        # 统一压成 503 而不是原样透传 500/502/504，客户端只需处理一种"暂时不可用"。
        return AdapterError(503, "upstream_unavailable", "上游不可用", retryable=True)
    # 剩下的奇怪状态码一律当"上游拒绝"，避免把上游语义混进网关自己的 bug 里。
    return AdapterError(502, "upstream_error", "上游拒绝了请求")


# SSE 解析的最小实现：逐行读、遇到空行才认为一个事件完整。
# 为什么必须逐行而不是一次性读完：HTTP 的传输分块边界和事件边界毫无关系，
# 一个事件可能被拆进两个网络包，也可能几个事件挤在一个包里，只有空行是可靠的分界。
# 这里只负责把字节流变成 (事件名, JSON)，协议之上的语义交给各适配器自己解释。
async def sse_frames(response: httpx.Response) -> AsyncIterator[tuple[str, dict]]:
    """把 SSE 行流解析成 (事件名, JSON 数据)；空行代表一个事件结束。"""

    event = "message"
    buffer: list[str] = []
    async for line in response.aiter_lines():
        # 空行是 SSE 规范里唯一的分帧依据：它表示"上面的 data 行攒够了"。
        if not line:
            if buffer:
                payload = "\n".join(buffer)
                # OpenAI 风格的结束哨兵，收到就收尾，它后面不再有真实内容。
                if payload == "[DONE]":
                    return
                try:
                    yield event, json.loads(payload)
                # 半截事件或非 JSON 数据都算上游违约；转成网关错误比让 JSONDecodeError 穿出去更好处理。
                except json.JSONDecodeError as exc:
                    raise AdapterError(502, "upstream_error", "上游 SSE 事件格式异常") from exc
            event, buffer = "message", []
        # event: 与 data: 都要容忍冒号后没有空格，因为规范允许省略，strip 一次就都兼容了。
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            buffer.append(line[5:].strip())
    # 部分上游最后一个事件不带结尾空行，这里补处理。
    if buffer:
        try:
            yield event, json.loads("\n".join(buffer))
        except json.JSONDecodeError as exc:
            raise AdapterError(502, "upstream_error", "上游 SSE 事件格式异常") from exc


# 模板方法模式的骨架：HTTP 收发、超时、错误映射、流式循环这些"每个厂商都一样"的脏活
# 全写在这里，子类只需要回答三件事——请求体长什么样、响应怎么读、流式帧怎么拆。
# 这样新增厂商时不可能漏掉超时处理、错误映射这类细节，也不会各写一套互相不一致。
class BaseAdapter(ABC):
    """所有厂商适配器的公共骨架：负责 HTTP 收发、错误映射与流式框架。

    子类只需要实现 payload / parse_response / parse_stream_chunk，
    需要特殊协议时再覆盖 url、headers 或 iter_stream。
    """

    # 下面几个类属性就是默认配置：name 供注册表查找，path 与 base_url 拼出上游地址。
    name = "base"
    path = "/chat/completions"
    default_base_url = ""
    timeout = 60.0

    def __init__(
        self,
        api_key: str = "",
        base_url: str | None = None,
        *,
        timeout: float | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        """外部可注入 client，便于复用连接池或在测试中替换为模拟上游。"""

        self.api_key = api_key
        # 末尾斜杠先去掉，否则拼出来会是 //api/chat 这种双重斜杠。
        self.base_url = (base_url or self.default_base_url).rstrip("/")
        # 超时按实例保存：不同厂商的合理等待时间差别很大，写死成模块常量迟早要改。
        self.timeout = self.timeout if timeout is None else timeout
        # 注入的 client 优先：线上复用连接池，测试里换成假上游，都不用改调用代码。
        self._client = client or httpx.AsyncClient(timeout=self.timeout)

    # 支持 async with：无论正常结束还是抛异常，退出时都会关掉底层连接池，
    # 否则每次请求新建的适配器会不断泄漏 socket。
    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "BaseAdapter":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    # url 与 headers 做成可覆盖的方法而不是配置项：绝大多数厂商的差别只在路径和鉴权头，
    # 留成方法后个别厂商（比如 Anthropic）连拼地址的规则都能自己改。
    def url(self, request: ChatRequest, stream: bool) -> str:
        return self.base_url + self.path

    def headers(self) -> dict[str, str]:
        return {}

    # 两个 abstractmethod 就是子类必须回答的核心问题：请求怎么拼、响应怎么读。
    # 其余能力都有默认实现，子类不必为了覆盖而覆盖。
    @abstractmethod
    def payload(self, request: ChatRequest) -> dict[str, Any]:
        """把统一请求转换成厂商要求的 JSON 请求体。"""

    @abstractmethod
    def parse_response(self, data: dict[str, Any], request: ChatRequest) -> ChatResponse:
        """把厂商的非流式响应转换成统一结果；request 用于判断结构化输出等模式。"""

    # 流式默认不产出任何东西：不想支持流式的适配器什么都不用写，也就不会"看起来支持"。
    def parse_stream_chunk(self, event: str, data: dict[str, Any], state: dict[str, Any]) -> Iterable[StreamChunk]:
        """把单条上游流式事件转换成若干统一增量；state 用于跨事件累积。"""

        return ()

    # state 必须每条流一份、用完即弃：工具调用参数会被拆成多个分片陆续到达，
    # 需要跨事件拼接，但把它挂到实例上就会被并发请求互相污染。
    def new_stream_state(self) -> dict[str, Any]:
        return {}

    # 非流式调用：一次请求换一个完整结果。所有失败都在这里收敛成 AdapterError，
    # 上层因此永远只处理一种异常类型，也就能统一决定重试还是报错。
    async def complete(self, request: ChatRequest) -> ChatResponse:
        """发起一次非流式请求。"""

        # 以方法语义为准强制改掉 stream：调用方可能把字段带错了，
        # 这里若不纠正，就会拿着一个 "stream": true 的请求体去等一个非流式结果。
        request = request.model_copy(update={"stream": False})
        try:
            response = await self._client.post(
                self.url(request, False),
                json=self.payload(request),
                headers=self.headers(),
            )
        # 连接阶段的失败还没有 response 可看，只能按异常类型推断原因。
        except httpx.TimeoutException as exc:
            raise AdapterError(504, "upstream_timeout", "上游超时", retryable=True) from exc
        except httpx.RequestError as exc:
            raise AdapterError(503, "upstream_unavailable", "上游连接失败", retryable=True) from exc
        # 收到了响应但状态码是错的，交给统一映射来决定重试语义。
        if response.is_error:
            raise upstream_error(response)
        try:
            return self.parse_response(response.json(), request)
        # 解析阶段"读字段读不到"的异常全部一并收口：
        # 任何一个 KeyError 漏出去，最后都会在客户端变成一个莫名其妙的 500。
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise AdapterError(502, "upstream_error", "上游响应格式异常") from exc

    # 流式调用：必须用 client.stream 而不是 post，因为响应体是边下边读的，
    # post 会先把整个 body 缓冲完再返回，流式就彻底失去意义了。
    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        """发起流式请求，逐块产出统一增量。"""

        request = request.model_copy(update={"stream": True})
        try:
            async with self._client.stream(
                "POST",
                self.url(request, True),
                json=self.payload(request),
                headers=self.headers(),
            ) as response:
                if response.is_error:
                    # 流式响应体还没读过，直接解析会抛 ResponseNotRead；
                    # 先读出来，错误信息才能映射成 AdapterError 而不是断开连接。
                    await response.aread()
                    raise upstream_error(response)
                # 必须在 async with 内部就把 chunk 交出去：退出上下文管理器会关掉连接，
                # 还想继续读就来不及了，所以这里用 yield 边读边转发，而不是先收集再返回。
                async for chunk in self.iter_stream(response, request):
                    yield chunk
        except httpx.TimeoutException as exc:
            raise AdapterError(504, "upstream_timeout", "上游超时", retryable=True) from exc
        except httpx.RequestError as exc:
            raise AdapterError(503, "upstream_unavailable", "上游连接失败", retryable=True) from exc

    # 默认按 SSE 走。非 SSE 协议（例如 Ollama 的 NDJSON）不覆盖 parse_stream_chunk
    # 而是整体覆盖这个方法，因为连"怎么切帧"都不一样，只换解析函数是不够的。
    async def iter_stream(self, response: httpx.Response, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        """默认按 SSE 解析；非 SSE 协议（如 Ollama 的 NDJSON）可覆盖此方法。"""

        # state 只服务这一条流，请求结束就丢，绝不跨请求复用。
        state = self.new_stream_state()
        async for event, data in sse_frames(response):
            # 有的上游明明返回 200，却把错误塞在事件体里，这里要再兜一层。
            if isinstance(data, dict) and data.get("error"):
                raise AdapterError(502, "upstream_error", "上游流式响应失败")
            for chunk in self.parse_stream_chunk(event, data, state):
                yield chunk

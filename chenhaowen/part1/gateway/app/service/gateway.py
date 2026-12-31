"""网关服务：按配置选择适配器，串起 AgentLoop，并把结果序列化成 SSE 流。"""

# 【位置】本文件是 part1 网关的编排层，一次请求的完整链路是：
#   HTTP 入口 -> Router 选出候选模型（主模型 + 备用链）-> 按 provider 取适配器
#   -> AgentLoop 跑多轮工具调用与输出校验 -> 统一成 AgentResult 或逐条 SSE 帧。
# 这层不处理厂商私有字段（适配器负责），也不做单次调用的重试细节（AgentLoop 负责），
# 它只回答三个问题：调用谁、失败了能不能换、结果怎么下发给客户端。

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from app.adapters import AdapterError, BaseAdapter, ChatRequest, StreamChunk, Usage, create_adapter
from app.config import Settings, load_settings
from app.service.agent import AgentLoop, AgentResult
from app.service.router import Router
from app.service.structured import AGENT_OUTPUT_SCHEMA, validate_agent_output
from app.service.usage import usage_meter


# 帧格式必须是 "data: " 前缀加一个空行结尾：少了结尾空行，浏览器端的 EventSource
# 不会触发 onmessage。集中在这里编码，客户端只需要认识一种格式。
def sse(payload: dict[str, Any]) -> str:
    """把一条数据编码成 SSE 帧；ensure_ascii=False 让中文原样下发。"""

    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


# 网关是进程级单例（见文件末尾 get_gateway），所以这里刻意不放请求级状态；
# 有状态的只有适配器缓存和用量统计两样东西，其余都是纯编排。
class Gateway:
    """模型名 -> 厂商适配器 -> Agent 循环 -> 流式帧 的全链路编排。"""

    def __init__(self, settings: Settings) -> None:
        # 配置在启动时注入、运行期只读；适配器缓存则是懒加载，第一次用到才建连接。
        self.settings = settings
        self.router = Router(settings)
        self._adapters: dict[str, BaseAdapter] = {}
        # 进程级累计统计；/v1/usage 与 AgentLoop 共用同一份数据。
        self.meter = usage_meter

    # 工厂加缓存：具体用哪个适配器实现由配置里的 adapter 字段决定，这里不写
    # if provider == "xxx" 的分支，新增厂商只要改配置；缓存是为了复用底层连接池。
    def adapter(self, provider: str) -> BaseAdapter:
        """适配器按需创建并复用，避免每次请求都新建连接池。"""

        adapter = self._adapters.get(provider)
        if adapter is not None:
            return adapter
        config = self.settings.providers.get(provider)
        if config is None:
            raise AdapterError(400, "unsupported_provider", f"未配置的厂商: {provider}")
        adapter = create_adapter(
            config.adapter,
            api_key=config.api_key,
            base_url=config.base_url,
            **({"api_version": config.api_version} if config.api_version else {}),
        )
        self._adapters[provider] = adapter
        return adapter

    # 下面两个方法返回的列表顺序就是降级顺序：第 0 个是首选，往后依次是备用链；
    # 去重和对未登记模型的报错都在 Router 里做，这里只做 provider 到适配器的映射。
    def resolve(self, model: str) -> tuple[BaseAdapter, str]:
        """把对外模型名解析成首选适配器与上游真实模型 ID。"""

        return self.candidates(model)[0]

    # 只构造适配器引用，不发起任何网络请求：真正的调用要等到 complete/stream。
    def candidates(self, model: str) -> list[tuple[BaseAdapter, str]]:
        """按主模型 + 备用链返回可尝试的 (适配器, 上游模型 ID) 列表。"""

        return [(self.adapter(target.provider), target.model) for target in self.router.candidates(model)]

    # 每个候选模型都新建一个 AgentLoop：累计用量、已修复次数都是实例级状态，
    # 切模型时不该被继承过来，换一个模型就从干净状态重新开始跑。
    def loop(self, adapter: BaseAdapter, request: ChatRequest, *, fallback_enabled: bool = True) -> AgentLoop:
        # 请求要求统一输出结构时，启用校验与修复机制。
        validator = validate_agent_output if request.response_schema == AGENT_OUTPUT_SCHEMA else None
        return AgentLoop(
            adapter,
            max_steps=self.settings.max_steps,
            call_timeout=self.settings.timeout,
            meter=self.meter,
            output_validator=validator,
            fallback_enabled=fallback_enabled,
        )

    # snapshot() 返回的是拷贝：遍历时可能还有并发请求在写 meter，直接迭代原表会炸。
    def usage(self) -> dict[str, Any]:
        """按模型汇总进程内累计用量，供 /v1/usage 返回。"""

        snapshot = self.meter.snapshot()
        return {
            "models": {
                model: {
                    "prompt_tokens": record.prompt_tokens,
                    "completion_tokens": record.completion_tokens,
                    "total_tokens": record.total_tokens,
                    "requests": record.requests,
                }
                for model, record in snapshot.items()
            },
            "total_tokens": sum(record.total_tokens for record in snapshot.values()),
            "total_requests": sum(record.requests for record in snapshot.values()),
        }

    # 只有最后一个候选才打开 fallback_enabled：前面失败说明还有备用模型可试，
    # 此时应该抛可重试错误让循环继续往下走，而不是提前甩一句"正在思考"给用户。
    # 也正因如此重试被刻意拆成两层——内层 AgentLoop 管单次调用重试，外层这里只负责换模型。
    async def complete(self, request: ChatRequest) -> AgentResult:
        """非流式调用：主模型不可用时按备用链切换，最后一个模型才做降级/兜底。"""

        targets = self.candidates(request.model)
        for index, (adapter, upstream) in enumerate(targets):
            is_last = index == len(targets) - 1
            try:
                return await self.loop(adapter, request, fallback_enabled=is_last).run(
                    request.model_copy(update={"model": upstream})
                )
            except AdapterError as exc:
                if is_last or not exc.retryable:
                    raise
        raise AdapterError(503, "upstream_unavailable", "所有候选模型均不可用", retryable=True)

    # 与 complete 的唯一区别是 emitted 这个标志：它记录"是否已经向客户端发过增量"。
    # 首 delta 之前客户端什么都没看到，换模型是安全的；首 delta 之后已经下发了半截正文，
    # 再换模型会拼出重复或前后矛盾的内容，所以只能结束流。
    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        """流式调用：只在尚未向客户端吐出内容时切换备用模型。"""

        targets = self.candidates(request.model)
        for index, (adapter, upstream) in enumerate(targets):
            is_last = index == len(targets) - 1
            emitted = False
            try:
                async for chunk in self.loop(adapter, request, fallback_enabled=is_last).stream(
                    request.model_copy(update={"model": upstream})
                ):
                    emitted = True
                    yield chunk
                return
            except AdapterError as exc:
                if emitted or is_last or not exc.retryable:
                    raise

    # 这里是"统一增量 -> OpenAI 兼容帧"的翻译层；chunk_id 与 created 全程不变，
    # 客户端可以据此把同一次回答的所有帧归成一组。
    async def sse_stream(self, request: ChatRequest) -> AsyncIterator[str]:
        """把统一增量逐条编码成 OpenAI 兼容的 SSE 帧，最后补 [DONE]。"""

        chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        try:
            async for chunk in self.stream(request):
                if chunk.kind == "usage":
                    yield sse(self.frame(chunk_id, created, request.model, usage=chunk.data))
                elif chunk.kind == "finish":
                    yield sse(self.frame(chunk_id, created, request.model, finish_reason=chunk.data))
                elif chunk.kind == "tool_call":
                    yield sse(self.frame(chunk_id, created, request.model, delta={"tool_calls": [chunk.data]}))
                elif chunk.kind == "reasoning":
                    # 思维链字段沿用 DeepSeek 的命名，客户端不认识时可直接忽略。
                    yield sse(self.frame(chunk_id, created, request.model, delta={"reasoning_content": chunk.data}))
                else:
                    yield sse(self.frame(chunk_id, created, request.model, delta={"content": chunk.data}))
        except AdapterError as exc:
            # 流已经开始，只能用错误帧告知客户端，不能改 HTTP 状态码。
            yield sse(
                {
                    "error": {
                        "message": exc.message,
                        "type": exc.code,
                        "code": exc.code,
                        "requires_authorization": exc.auth_required,
                    }
                }
            )
        # 无论成功还是报错都补 [DONE]，否则客户端会一直挂在"还有下文"的状态里。
        yield "data: [DONE]\n\n"

    # 纯用量帧给空的 choices：客户端习惯从 choices[0] 取内容，给空数组
    # 它就不会把这一帧渲染成一条空消息。
    @staticmethod
    def frame(
        chunk_id: str,
        created: int,
        model: str,
        *,
        delta: dict[str, Any] | None = None,
        finish_reason: str | None = None,
        usage: Usage | None = None,
    ) -> dict[str, Any]:
        """构造单条 chat.completion.chunk；纯用量帧不带 choices。"""

        payload: dict[str, Any] = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [] if usage is not None and delta is None else [
                {"index": 0, "delta": delta or {}, "finish_reason": finish_reason}
            ],
        }
        if usage is not None:
            payload["usage"] = {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            }
        return payload

    # 与非流式分开构造：这里要给出完整的 message，流式那边只给 delta 片段。
    @staticmethod
    def completion_payload(model: str, result: AgentResult) -> dict[str, Any]:
        """非流式响应体，结构与 OpenAI chat.completion 一致。"""

        payload: dict[str, Any] = {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result.content},
                    "finish_reason": "stop",
                }
            ],
        }
        if result.usage is not None:
            payload["usage"] = {
                "prompt_tokens": result.usage.prompt_tokens,
                "completion_tokens": result.usage.completion_tokens,
                "total_tokens": result.usage.total_tokens,
            }
        return payload

    # 逐个关掉已缓存的适配器连接池，进程退出或测试重置状态时调用。
    async def aclose(self) -> None:
        for adapter in self._adapters.values():
            await adapter.aclose()
        self._adapters.clear()


# 模块级单例：避免每个请求都重新读配置、重新建适配器。
_gateway: Gateway | None = None


def get_gateway() -> Gateway:
    """进程内单例，首次访问时加载配置。"""

    global _gateway
    if _gateway is None:
        _gateway = Gateway(load_settings())
    return _gateway


# 把单例置空，下次 get_gateway 会按最新配置重建；测试里靠它重置全局状态。
async def close_gateway() -> None:
    global _gateway
    if _gateway is not None:
        await _gateway.aclose()
        _gateway = None

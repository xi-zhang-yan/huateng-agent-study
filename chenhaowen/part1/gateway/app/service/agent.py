"""Agent 主循环：多步工具调用、输出校验纠错与失败处理策略。

"无响应"包含三种情况：
1. 上游超时或不可用（AdapterError.retryable 为真），重试后仍然失败；
2. 非流式回复既没有正文也没有工具调用；
3. 流式在吐出任何正文之前就失败，或者上游正常结束却一个字都没给。

纠错机制：
- 字段缺失、类型错误、组合冲突：把校验错误回填给模型让它修复，最多 max_repairs 次，
  修复失败才抛 422；
- 网络超时、限流：调用层按指数退避重试，并尊重上游 Retry-After；
- 权限不足：不重试，直接抛出 403，由调用方决定拒绝或重新授权；
- 知识库不可用：按 kb_fallback 选择停止、切换备用服务或转人工。
"""

# 【位置】本文件是网关里真正"和模型多轮对话"的那一层，由 Gateway.complete / Gateway.stream 调用。
# 一次 run()/stream() 内部循环做三件事：把历史 messages 发给上游、把 tool_calls 的执行结果
# 回写成 tool 消息、直到模型不再要工具就产出最终回答。选模型归 Router，抹平厂商差异归 Adapter，
# 这一层只负责"循环本身"以及循环里各种失败该怎么收场。

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from app.adapters import AdapterError, BaseAdapter, ChatRequest, ChatResponse, StreamChunk, Usage
from app.service.fallback import PROTOCOL_VERSION, AnswerCache, answer_cache, task_key
from app.service.usage import ModelUsage, UsageMeter, usage_meter

# 两段面向用户的固定话术：前者是"还在思考"，后者是知识库挂了转人工。
FALLBACK_MESSAGE = "当前正在思考中，请稍等。。。"
HANDOFF_MESSAGE = "知识库暂时不可用，已为您转接人工处理，请稍候。"

# 校验失败后回传给模型的修复指令。
REPAIR_PROMPT = """上一次输出未通过结构校验，请修正后重新返回完整 JSON，不要解释或补充其他内容。
校验错误：
{errors}"""

# 工具执行函数：接收工具名与已解析的参数，返回给模型看的文本结果。
ToolRunner = Callable[[str, dict[str, Any]], Awaitable[str]]
# 输出校验函数：返回空列表表示通过，否则返回逐条错误说明。
OutputValidator = Callable[[str], list[str]]


# 用具名异常而不是返回错误串，是为了把"知识库不可用"和"工具自己报错"区分开，
# 上层才能按 kb_fallback 决定是停止、切换备用服务还是转人工。
class KnowledgeBaseUnavailable(Exception):
    """知识库（或外部检索服务）不可用；由工具实现主动抛出。"""

    def __init__(self, message: str = "知识库暂时不可用") -> None:
        super().__init__(message)
        self.message = message


# frozen=True：结果一旦产出就不许再改，避免下游各层偷偷改写状态、排查时对不上。
class AgentResult(BaseModel):
    """一次 Agent 循环的最终结果。"""

    model_config = ConfigDict(frozen=True)

    content: str
    steps: int = 1
    fallback: bool = False
    handoff: bool = False
    # 是否使用降级答案（同一问题近期成功生成的只读答案）。
    degraded: bool = False
    usage: Usage | None = None


# 上游没给精确用量时整条链保持 None，而不是当 0 累加：0 会污染 meter 的统计口径，
# 让"没有数据"和"真的没消耗"混成同一件事。
def merge_usage(total: Usage | None, extra: Usage | None) -> Usage | None:
    """累加多步调用的用量；整条链上都没有精确值时保持 None。"""

    if extra is None:
        return total
    if total is None:
        return extra
    return Usage(
        prompt_tokens=total.prompt_tokens + extra.prompt_tokens,
        completion_tokens=total.completion_tokens + extra.completion_tokens,
    )


# 流式下 tools 的 arguments 是分片到达的，只有 index 相同才属于同一次调用，
# 所以这里按 index 累加字符串，全部收完才是一段完整 JSON。
def merge_tool_call(acc: dict[int, dict[str, Any]], delta: dict[str, Any]) -> None:
    """把流式工具调用片段按 index 拼成完整调用；参数是分块到达的。"""

    index = delta.get("index", 0)
    entry = acc.setdefault(
        index,
        {"index": index, "id": None, "type": "function", "function": {"name": "", "arguments": ""}},
    )
    if delta.get("id"):
        entry["id"] = delta["id"]
    function = delta.get("function") or {}
    if function.get("name"):
        entry["function"]["name"] += function["name"]
    if function.get("arguments"):
        entry["function"]["arguments"] += function["arguments"]
    if entry["id"] is None:
        # 少数上游只给 index 不给 id，这里补一个稳定的伪 id，回写 tool 消息时才有得配对。
        entry["id"] = f"call_{index}"


# 这个类是整套"可用性兜底"的汇聚点：无响应不直接抛给调用方，而是返回兜底文案；
# 只有 fallback_enabled=False（说明网关还有备用模型可试）时才抛可重试错误，让上层去换模型。
class AgentLoop:
    """驱动"模型思考 -> 执行工具 -> 继续思考"的循环。

    adapter 可以是任意 BaseAdapter 实例；tool_runner 为空时按纯对话处理。
    模型无响应时不会抛给调用方，而是返回统一的兜底文案。
    每次上游调用的 Token 用量都会累加到本实例的 total_usage，
    并同步记入 meter（默认进程级共享），用于统计当前模型累计消耗。
    """

    # 这里有三个容易混淆的"次数"，它们是逐层收窄的关系，不是相乘的关系：
    #   max_steps   循环轮数，每轮最多一次模型调用加一批工具执行；
    #   retries     单次上游调用的重试次数，只作用在 _call / _stream_step 内部；
    #   max_repairs 输出结构校验失败后，让模型自我修复的次数。
    # 一次请求的上游调用上限约为 max_steps * (1 + retries)，网关那层再乘候选模型数。
    # 如果每一层都各自放大重试，真实打到上游的 QPS 会成倍膨胀，所以退避重试只放在最内层。
    def __init__(
        self,
        adapter: BaseAdapter,
        *,
        tool_runner: ToolRunner | None = None,
        fallback_tool_runner: ToolRunner | None = None,
        max_steps: int = 6,
        fallback_message: str = FALLBACK_MESSAGE,
        retries: int = 1,
        retry_backoff: float = 0.5,
        max_backoff: float = 8.0,
        max_repairs: int = 2,
        call_timeout: float | None = None,
        meter: UsageMeter | None = None,
        output_validator: OutputValidator | None = None,
        kb_fallback: Literal["stop", "switch", "handoff"] = "handoff",
        cache: AnswerCache | None = None,
        protocol_version: int = PROTOCOL_VERSION,
        fallback_enabled: bool = True,
    ) -> None:
        self.adapter = adapter
        self.tool_runner = tool_runner
        self.fallback_tool_runner = fallback_tool_runner
        self.max_steps = max_steps
        self.fallback_message = fallback_message
        self.retries = retries
        self.retry_backoff = retry_backoff
        self.max_backoff = max_backoff
        self.max_repairs = max_repairs
        self.call_timeout = call_timeout
        self.meter = meter or usage_meter
        self.output_validator = output_validator
        self.kb_fallback = kb_fallback
        # 降级用的答案缓存；默认进程级共享，便于跨请求回放同一问题的答案。
        self.cache = cache or answer_cache
        self.protocol_version = protocol_version
        # 为 False 时不再降级/兜底，而是抛出可重试错误，交由网关切换备用模型。
        self.fallback_enabled = fallback_enabled
        # 本实例内所有调用（含工具循环的每一轮）累计的用量。
        self.total_usage: Usage | None = None

    @property
    def total_tokens(self) -> int:
        """本实例累计消耗的 Token 总数；没有精确用量时为 0。"""

        return self.total_usage.total_tokens if self.total_usage else 0

    def model_usage(self, model: str) -> ModelUsage | None:
        """查询某个模型在 meter 中的累计用量（跨实例共享）。"""

        return self.meter.get(model)

    def _record(self, model: str, usage: Usage | None) -> None:
        """把一次调用的用量累加到实例总计与模型累计表。"""

        if usage is None:
            return  # 上游没给精确用量时不计数，避免污染统计。
        self.total_usage = merge_usage(self.total_usage, usage)
        self.meter.add(model, usage)

    def _validate(self, content: str) -> list[str]:
        return self.output_validator(content) if self.output_validator else []

    def _repair_message(self, errors: list[str]) -> dict[str, str]:
        """把校验错误整理成给模型的修复指令。"""

        return {"role": "user", "content": REPAIR_PROMPT.format(errors="\n".join(f"- {error}" for error in errors))}

    def _remember(self, request: ChatRequest, answer: str) -> None:
        """成功生成答案后写入缓存，供后续失败时降级回放。"""

        if answer:
            self.cache.put(
                task_key(request.messages),
                answer,
                model=request.model,
                protocol_version=self.protocol_version,
            )

    # 回放的是"同一问题近期成功过的答案"，只是替用户挡住一次白屏：结果上打 degraded
    # 标记，调用方据此知道这是旧答案而不是本轮新生成的。
    def _degrade(self, request: ChatRequest, step: int, usage: Usage | None) -> AgentResult | None:
        """回放同一问题近期成功生成的只读答案；无安全结果时返回 None。"""

        decision = self.cache.decide(task_key(request.messages), protocol_version=self.protocol_version)
        if decision.decision is None:
            return None
        return AgentResult(content=decision.decision.answer, steps=step, degraded=True, usage=usage)

    def _degrade_or_fallback(self, request: ChatRequest, step: int, usage: Usage | None) -> AgentResult:
        """降级命中则回放只读答案，否则返回"正在思考"的兜底文案。"""

        degraded = self._degrade(request, step, usage)
        if degraded is not None:
            return degraded
        return AgentResult(content=self.fallback_message, steps=step, fallback=True, usage=usage)

    # 所有"模型不干了"的分支都从这里收口：非流式和流式共用同一套判定，
    # 免得两个入口对"该兜底还是该抛错"给出不一致的结论。
    def _unavailable(self, request: ChatRequest, step: int, usage: Usage | None) -> AgentResult:
        """模型不可用：允许兜底时降级，否则抛可重试错误供上层切换模型。"""

        if not self.fallback_enabled:
            raise AdapterError(503, "upstream_unavailable", "模型不可用", retryable=True)
        return self._degrade_or_fallback(request, step, usage)

    # 非流式主流程：一轮循环对应一次模型调用；模型要工具就执行完继续下一轮，
    # 不要工具就校验、缓存并收尾。
    async def run(self, request: ChatRequest) -> AgentResult:
        """非流式执行：返回最终回答，无响应时返回兜底文案。"""

        # 拷贝一份：本轮追加的消息不该写回调用方传进来的 request，重试或切模型时
        # 都要能从原始历史重新开始。
        messages = list(request.messages)
        usage: Usage | None = None
        repairs = 0
        for step in range(1, self.max_steps + 1):
            try:
                response = await self._call(request.model_copy(update={"messages": tuple(messages), "stream": False}))
            except AdapterError as exc:
                if not exc.retryable:
                    raise  # 参数错误、鉴权失败等不是"无响应"，交给上层处理。
                # 模型不可用：先尝试回放同问题的只读答案，再退到兜底文案。
                return self._unavailable(request, step, usage)

            self._record(request.model, response.usage)
            usage = merge_usage(usage, response.usage)
            # 既没有正文也没有工具调用，等于模型空转了一圈，按"无响应"处理，
            # 而不是把空字符串当成正常答案返回给客户端。
            if not response.content and not response.tool_calls:
                return self._unavailable(request, step, usage)

            if response.tool_calls and self.tool_runner is not None:
                # assistant 消息必须先落历史，再去执行工具：OpenAI 协议要求 tool 结果
                # 紧跟在同一批 tool_calls 的 assistant 消息之后，顺序反了上游直接 400。
                messages.append(
                    {
                        "role": "assistant",
                        "content": response.content or "",
                        "tool_calls": list(response.tool_calls),
                    }
                )
                try:
                    messages.extend(await self._run_tools(response.tool_calls))
                except KnowledgeBaseUnavailable as exc:
                    return self._kb_result(exc, step, usage)
                continue

            content = response.content or ""
            errors = self._validate(content)
            if not errors:
                self._remember(request, content)
                return AgentResult(content=content, steps=step, usage=usage)
            if repairs >= self.max_repairs:
                # 修复无果同样先尝试降级；没有可安全使用的答案才报 422。
                if self.fallback_enabled:
                    degraded = self._degrade(request, step, usage)
                    if degraded is not None:
                        return degraded
                raise AdapterError(
                    422,
                    "invalid_model_output",
                    "模型输出不符合约定结构：" + "；".join(errors),
                )
            # 字段缺失/类型错误/组合冲突：把不合格输出和校验错误回填，让模型修复。
            repairs += 1
            messages.append({"role": "assistant", "content": content})
            messages.append(self._repair_message(errors))

        # 轮数耗尽仍没有最终回答，同样按"还在思考"处理。
        return self._unavailable(request, self.max_steps, usage)

    # emitted_any 是流式下的分界线：一旦向客户端发过增量，后面就不允许再用兜底文案
    # 替换正文，只能补一个 finish=error 收尾。
    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        """流式执行：逐块转发增量，只在客户端还没收到正文时补兜底文案。

        配置了 output_validator 时会先缓存正文，校验通过才下发，
        这样校验失败可以继续让模型修复，而不会把错误内容发给客户端。
        """

        messages = list(request.messages)
        emitted_any = False
        fallback = False
        finish = "stop"
        repairs = 0
        usage: Usage | None = None
        degraded: AgentResult | None = None
        for _ in range(self.max_steps):
            current = request.model_copy(update={"messages": tuple(messages), "stream": True})
            calls: dict[int, dict[str, Any]] = {}
            produced = False
            step_finish: str | None = None
            step_usage: Usage | None = None
            step_text: list[str] = []
            try:
                async for chunk in self._stream_step(current):
                    if chunk.kind == "usage":
                        # 本步用量先攒着，收尾时统一上报，避免出现在 finish 之前。
                        step_usage = merge_usage(step_usage, chunk.data)
                        continue
                    if chunk.kind == "finish":
                        step_finish = chunk.data
                        continue
                    if chunk.kind == "tool_call":
                        merge_tool_call(calls, chunk.data)
                        produced = emitted_any = True
                        yield chunk
                        continue
                    if chunk.kind == "content":
                        step_text.append(chunk.data)
                        produced = True
                        if self.output_validator is not None:
                            continue  # 校验模式先缓存，通过后再一次性下发。
                        emitted_any = True
                        yield chunk
                        continue
                    if chunk.kind == "reasoning" and self.output_validator is not None:
                        continue
                    produced = emitted_any = True
                    yield chunk
            except AdapterError as exc:
                if emitted_any:
                    # 正文已经发出去了，兜底文案会显得错乱，只能收尾。
                    finish = "error"
                    break
                if not exc.retryable:
                    raise
                # 网关还有备用模型时不在这里兜底，直接抛给上层切换。
                if not self.fallback_enabled:
                    raise
                # 模型不可用：先尝试回放同问题的只读答案。
                degraded = self._degrade(request, 0, usage)
                if degraded is None:
                    fallback = True
                break
            finally:
                # 即使客户端中途断开，已产生的用量也要计入累计。
                self._record(current.model, step_usage)
                usage = merge_usage(usage, step_usage)

            if calls and self.tool_runner is not None:
                # 与非流式同理：assistant(tool_calls) 先入历史，tool 结果才有地方挂。
                messages.append({"role": "assistant", "content": "", "tool_calls": list(calls.values())})
                try:
                    messages.extend(await self._run_tools(calls.values()))
                except KnowledgeBaseUnavailable as exc:
                    result = self._kb_result(exc, 0, usage)
                    yield StreamChunk(kind="content", data=result.content)
                    yield StreamChunk(kind="finish", data="stop")
                    if usage is not None:
                        yield StreamChunk(kind="usage", data=usage)
                    return
                continue

            if not produced and not calls:
                # 上游正常结束但没有任何输出，视为无响应。
                if not self.fallback_enabled:
                    raise AdapterError(503, "upstream_unavailable", "模型返回空响应", retryable=True)
                degraded = self._degrade(request, 0, usage)
                if degraded is None:
                    fallback = True
                break

            if self.output_validator is not None:
                content = "".join(step_text)
                errors = self._validate(content)
                if errors:
                    if repairs >= self.max_repairs:
                        degraded = self._degrade(request, 0, usage) if self.fallback_enabled else None
                        if degraded is None:
                            raise AdapterError(
                                422,
                                "invalid_model_output",
                                "模型输出不符合约定结构：" + "；".join(errors),
                            )
                        break
                    repairs += 1
                    messages.append({"role": "assistant", "content": content})
                    messages.append(self._repair_message(errors))
                    continue
                if content:
                    yield StreamChunk(kind="content", data=content)
            self._remember(request, "".join(step_text))
            finish = step_finish or "stop"
            break
        else:
            # 轮数耗尽仍没有最终回答，同样先降级再兜底。
            if not self.fallback_enabled:
                raise AdapterError(503, "upstream_unavailable", "模型未给出最终回答", retryable=True)
            degraded = self._degrade(request, 0, usage)
            if degraded is None:
                fallback = True

        if degraded is not None:
            yield StreamChunk(kind="content", data=degraded.content)
            yield StreamChunk(kind="finish", data="stop")
            if usage is not None:
                yield StreamChunk(kind="usage", data=usage)
            return
        if fallback:
            yield StreamChunk(kind="content", data=self.fallback_message)
        yield StreamChunk(kind="finish", data="stop" if fallback else finish)
        if usage is not None:
            yield StreamChunk(kind="usage", data=usage)

    # 重试窗口只覆盖"还没吐出任何一块"的阶段：yielded 一旦为真，再重试就会让客户端
    # 收到重复片段。所以判断顺序是 先看 yielded、再看 retryable、最后看次数。
    async def _stream_step(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        """单步流式调用；首块之前失败时按退避策略重试。"""

        for attempt in range(self.retries + 1):
            yielded = False
            try:
                async for chunk in self.adapter.stream(request):
                    yielded = True
                    yield chunk
                return
            except AdapterError as exc:
                # 已经吐出内容就无法安全重试，否则客户端会收到重复片段。
                if yielded or not exc.retryable or attempt == self.retries:
                    raise
                await asyncio.sleep(self._backoff(attempt, exc))

    # 指数退避给上游喘息时间；上游给了 Retry-After 就取较大值表示尊重它的指令，
    # max_backoff 封顶则防止重试几次后把等待拉到分钟级、把请求挂死。
    def _backoff(self, attempt: int, error: AdapterError | None = None) -> float:
        """指数退避；上游给了 Retry-After 时以它为准，并受 max_backoff 封顶。"""

        delay = self.retry_backoff * (2**attempt)
        if error is not None and error.retry_after:
            try:
                delay = max(delay, float(error.retry_after))
            except ValueError:
                pass
        return min(delay, self.max_backoff)

    # 超时被翻译成 504 并标成 retryable，这样"上游慢"和"上游拒绝"在上层看来
    # 走的是同一套重试/切换路径，不用每个调用点都判断一次超时。
    async def _call(self, request: ChatRequest) -> ChatResponse:
        """带退避重试的非流式调用；超时与限流在重试耗尽后统一抛出。"""

        last: AdapterError | None = None
        for attempt in range(self.retries + 1):
            try:
                async with asyncio.timeout(self.call_timeout):
                    return await self.adapter.complete(request)
            except TimeoutError:
                last = AdapterError(504, "upstream_timeout", "模型调用无响应", retryable=True)
            except AdapterError as exc:
                # 权限不足等不可恢复错误不重试，立即向上抛出。
                if not exc.retryable:
                    raise
                last = exc
            if attempt < self.retries:
                await asyncio.sleep(self._backoff(attempt, last))
        assert last is not None
        raise last

    # tool_call_id 必须和模型给的 id 原样回写：上游靠它把"这条结果属于哪次调用"对上，
    # 自己生成或改写 id，下一轮模型就看不到工具结果，甚至直接报 400。
    async def _run_tools(self, calls: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        """依次执行工具，并把结果包装成 OpenAI 风格的 tool 消息。"""

        results = []
        for call in calls:
            function = call.get("function") or {}
            arguments = json.loads(function.get("arguments") or "{}")
            output = await self._execute_tool(function.get("name", ""), arguments)
            results.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id"),
                    "name": function.get("name"),
                    "content": output,
                }
            )
        return results

    # 切换只对"知识库不可用"生效，工具自身的其它异常照常抛出：
    # 备用检索服务和主服务的接口一致，换过去才有意义。
    async def _execute_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """执行单个工具；知识库不可用时按策略切换备用服务。"""

        try:
            return await self.tool_runner(name, arguments)
        except KnowledgeBaseUnavailable:
            if self.kb_fallback == "switch" and self.fallback_tool_runner is not None:
                return await self.fallback_tool_runner(name, arguments)
            raise

    # 默认走 handoff：知识库挂了时"假装还能答"危害最大，交给人工比给个残缺答案更稳妥。
    def _kb_result(self, exc: KnowledgeBaseUnavailable, step: int, usage: Usage | None) -> AgentResult:
        """知识库不可用的收尾：转人工或停止并给出说明。"""

        if self.kb_fallback == "handoff":
            return AgentResult(content=HANDOFF_MESSAGE, steps=step, fallback=True, handoff=True, usage=usage)
        return AgentResult(content=exc.message, steps=step, fallback=True, usage=usage)

# ===========================================================================
# runtime.py —— Tool Runtime：模型输出与真实副作用之间唯一的执行边界
#
# 在链路中的位置：
#   Agent 循环把模型给出的 ToolCall 列表交给 ToolRuntime.execute()
#   -> 这里串行完成 Input 校验、授权、风险/审批、handler 执行（硬超时 + 有限重试）、
#   Output 校验，最后回写带原始 tool_call_id 的 ToolResultMessage。
#   契约数据（ToolDefinition / Schema / ToolError）全部来自 contracts.py。
#
# 为什么把顺序写死在这里，而不是让每个工具自己决定：
#   顺序本身就是一条安全属性。校验必须早于授权（不能拿脏数据去查权限），
#   授权必须早于执行（绝不"先做了再问"），Output 校验必须晚于执行
#   （对 handler 的返回值同样保持不信任）。新增工具只能提供 handler，改不动这条轨道。
# ===========================================================================
"""Tool Runtime：把模型的候选动作收进确定性执行边界。

顺序固定为：
接收 Tool Call → 校验工具与参数 → 读取可信身份并授权 → 风险/重试判断
→ 执行 handler → 校验 Output → 生成带原始 tool_call_id 的 Tool Result → 写 Trace & Audit
"""

from __future__ import annotations

import asyncio
import copy
import json
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable

from pydantic import ValidationError

from .contracts import (
    RETRYABLE_CODES,
    AgentTool,
    ExecutionContext,
    RiskLevel,
    StrictModel,
    ToolCall,
    ToolError,
    ToolErrorCode,
    ToolFailure,
    ToolResultMessage,
    format_validation_error,
)


# 统一时间戳格式：带时区的毫秒级 ISO 字符串，Trace 与 Audit 共用，跨服务也便于排序比对。
def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


# 一条 Trace 事件 = 一次阶段跃迁（received / authorized / executed / completed ...），
# 只记决策结论与耗时，不记完整参数：可观测系统往往是日志链路里最容易泄露输入的地方。
@dataclass(frozen=True)
class TraceEvent:
    seq: int
    at: str
    stage: str
    status: str
    tool: str
    tool_call_id: str
    detail: str
    duration_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "at": self.at,
            "stage": self.stage,
            "status": self.status,
            "tool": self.tool,
            "tool_call_id": self.tool_call_id,
            "detail": self.detail,
            "duration_ms": self.duration_ms,
        }


# TraceStore 只做一件事：按 trace_id 攒一条时间线，顺带用"最近活跃"淘汰旧数据。
# 之所以用 OrderedDict：淘汰策略需要 move_to_end，普通 dict 表达不了这个意图。
class TraceStore:
    """内存 Trace：每个 trace_id 一条时间线，保留最近 N 条。"""

    def __init__(self, max_traces: int = 200) -> None:
        self._max = max_traces
        # 有上限的容器：调试数据可以丢旧的，但不能让进程内存随运行时长无限增长。
        self._traces: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def append(
        self,
        trace_id: str,
        *,
        stage: str,
        status: str,
        tool: str,
        tool_call_id: str,
        detail: str,
        duration_ms: float | None = None,
        actor: str | None = None,
    ) -> None:
        trace = self._traces.get(trace_id)
        if trace is None:
            trace = {
                "trace_id": trace_id,
                "created_at": _now_iso(),
                "actor": actor or "",
                "events": [],
            }
            self._traces[trace_id] = trace
            # 超限就从最早插入的 trace 开始丢：新请求的现场比旧请求更有诊断价值。
            while len(self._traces) > self._max:
                self._traces.popitem(last=False)
        event = TraceEvent(
            seq=len(trace["events"]) + 1,
            at=_now_iso(),
            stage=stage,
            status=status,
            tool=tool,
            tool_call_id=tool_call_id,
            detail=detail,
            duration_ms=duration_ms,
        )
        trace["events"].append(event.to_dict())
        # 每写一条就挪到末尾：这样淘汰顺序跟的是"最后活跃时间"，而不是"创建时间"。
        trace["updated_at"] = _now_iso()
        self._traces.move_to_end(trace_id)

    def get(self, trace_id: str) -> dict[str, Any] | None:
        trace = self._traces.get(trace_id)
        # 返回深拷贝：调用方改返回值既不能污染内部状态，也不能顺手篡改这份诊断证据。
        return copy.deepcopy(trace) if trace else None

    # 倒序返回：最新的 trace 排最前，符合"先看最近异常"的排查习惯。
    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        items = list(self._traces.values())[-limit:]
        return [copy.deepcopy(item) for item in reversed(items)]


# Audit 与 Trace 分工不同：Trace 回答"这一次为什么这么走"，Audit 回答
# "谁在何时调了什么、结果如何、是否被拒"。读者与保留策略都不一样，所以分开存。
class AuditLog:
    """内存审计：记录谁在什么 trace 下调用了什么工具、结果如何、是否被拒绝。"""

    def __init__(self, max_records: int = 300) -> None:
        # deque(maxlen=...) 自带"满了挤掉最旧"的语义，不需要手写淘汰代码。
        self._records: deque[dict[str, Any]] = deque(maxlen=max_records)

    def record(
        self,
        *,
        trace_id: str,
        tool_call_id: str,
        tool: str,
        actor: str,
        role: str,
        source: str,
        status: str,
        arguments: Any,
        duration_ms: float,
        error_code: str | None = None,
    ) -> dict[str, Any]:
        entry = {
            "id": f"aud_{uuid.uuid4().hex[:10]}",
            "at": _now_iso(),
            "trace_id": trace_id,
            "tool_call_id": tool_call_id,
            "tool": tool,
            "actor": actor,
            "role": role,
            "source": source,
            "status": status,
            "error_code": error_code,
            "duration_ms": round(duration_ms, 2),
            "arguments": arguments,
        }
        self._records.appendleft(entry)
        return entry

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        return list(self._records)[:limit]


# 注册表是"模型可见工具集"的唯一出口：Runtime 用它查实现，Agent 用 snapshot() 拿公开描述。
# 两边读同一份数据，模型永远看不到 handler。
class ToolRegistry:
    """工具注册表。模型侧只拿到 snapshot() 产出的公开 Schema。"""

    def __init__(self) -> None:
        self._tools: dict[str, AgentTool] = {}

    def register(self, tool: AgentTool) -> None:
        name = tool.definition.name
        # 同名重复注册直接报错：静默覆盖会让"线上跑的到底是哪个 handler"不可追溯。
        if name in self._tools:
            raise ValueError(f"工具已注册：{name}")
        self._tools[name] = tool

    def get(self, name: str) -> AgentTool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[AgentTool]:
        return list(self._tools.values())

    def names(self) -> list[str]:
        return sorted(self._tools)

    def snapshot(self) -> tuple[dict[str, Any], ...]:
        """冻结当前可见工具：一次 Agent 运行内模型与 Runtime 使用同一版本。"""
        # deepcopy 是关键：即使外部改了拿到的 schema，也影响不到注册表里的定义。
        return tuple(
            copy.deepcopy(tool.definition.to_model_tool())
            for tool in self._tools.values()
        )

    def describe(self) -> list[dict[str, Any]]:
        return [tool.definition.to_public_dict() for tool in self._tools.values()]


# 一次 execute() 就是一条不可跳步的流水线：所有拒绝走 _reject()，所有出口走 _finish()。
# 于是"每个 tool_call_id 必有且仅有一条结果""每次调用必留审计"由结构保证，而不是靠自觉。
class ToolRuntime:
    def __init__(
        self,
        registry: ToolRegistry,
        audit: AuditLog | None = None,
        traces: TraceStore | None = None,
    ) -> None:
        self.registry = registry
        self.audit = audit or AuditLog()
        self.traces = traces or TraceStore()
        #: 证据计数器：非法调用时 handler_calls 必须保持为 0
        self.handler_calls: dict[str, int] = {}
        # rejected 单独计数：拒绝率是"模型是否在乱猜工具"最直接的信号。
        self.rejected = 0

    # -- 对外接口 ---------------------------------------------------------

    # 全流程刻意写在一个函数里线性展开：顺序肉眼可读、可审计，
    # 每个提前 return 都对应一种"确定不能继续"的理由，没有藏在子函数里的分支。
    async def execute(self, call: ToolCall, ctx: ExecutionContext) -> ToolResultMessage:
        started = time.perf_counter()
        trace_args = {"tool": call.name, "tool_call_id": call.id, "actor": ctx.user_id}

        def trace(stage: str, status: str, detail: str, duration_ms: float | None = None) -> None:
            self.traces.append(
                ctx.trace_id, stage=stage, status=status, detail=detail, duration_ms=duration_ms, **trace_args
            )

        # 第一件事就把原始参数写进 Trace：后面校验可能失败，但"模型提交了什么"必须留痕。
        trace("received", "ok", f"arguments={_short(call.arguments)}")

        # 工具白名单先于一切：注册表里没有的名字，连解析参数都不必做就直接拒绝。
        tool = self.registry.get(call.name)
        if tool is None:
            return self._reject(
                call, ctx, started, trace,
                ToolError.of(
                    ToolErrorCode.TOOL_NOT_FOUND,
                    f"工具不存在：{call.name}",
                    "只能调用当前可见工具列表中的工具",
                ),
            )

        # 先做 JSON 语法解析、再做 Schema 校验，两步分开报错，
        # 模型才能分清自己是"JSON 写坏了"还是"字段填错了"。
        try:
            payload = call.parse_arguments()
        except ValueError as exc:
            return self._reject(
                call, ctx, started, trace,
                ToolError.of(ToolErrorCode.INVALID_ARGUMENT, str(exc), "请修正 JSON 参数后重试"),
            )

        try:
            # 这是不可信输入真正落地的位置：strict 模式不会把字符串 "3" 悄悄转成整数 3。
            params: StrictModel = tool.definition.input_model.model_validate(payload)
        except ValidationError as exc:
            return self._reject(
                call, ctx, started, trace,
                ToolError.of(
                    ToolErrorCode.INVALID_ARGUMENT,
                    f"参数未通过 Input Schema：{format_validation_error(exc)}",
                    "只允许填写公开 Schema 中的字段，且类型必须一致",
                ),
                arguments=payload,
            )
        trace("input_validated", "ok", f"参数通过 {tool.definition.input_model.__name__} 校验")

        # 授权只看 ctx.permissions（服务端查表结果），完全不理会参数里的任何自我声明。
        if tool.definition.permission and tool.definition.permission not in ctx.permissions:
            return self._reject(
                call, ctx, started, trace,
                ToolError.of(
                    ToolErrorCode.PERMISSION_DENIED,
                    f"角色 {ctx.role} 缺少权限 {tool.definition.permission}",
                    "不要重试同一调用；提示用户切换身份或联系管理员",
                ),
                arguments=payload,
            )

        # 高风险工具再加一道审批闸门：审批记录同样来自 ctx，模型无法自称"已经批准"。
        if tool.definition.risk is RiskLevel.HIGH and call.name not in ctx.approvals:
            return self._reject(
                call, ctx, started, trace,
                ToolError.of(
                    ToolErrorCode.APPROVAL_REQUIRED,
                    "该工具属于高风险操作，缺少人工审批记录",
                    "进入人工确认流程后再重试",
                ),
                arguments=payload,
            )
        trace(
            "authorized",
            "ok",
            f"permission={tool.definition.permission} risk={tool.definition.risk.value}",
        )

        # 重试预算只对幂等工具开放：非幂等工具无论多急都只跑一次，避免重复副作用。
        attempts = tool.definition.max_attempts if tool.definition.idempotent else 1
        error: ToolError | None = None
        output: StrictModel | None = None

        # 重试是"有限且带预算"的：次数由工具定义写死，每次尝试都受同一个 timeout_s 约束。
        for attempt in range(1, attempts + 1):
            exec_started = time.perf_counter()
            # 计数器只在这里自增：handler_calls 就是"副作用真正发生过几次"的证词。
            self.handler_calls[call.name] = self.handler_calls.get(call.name, 0) + 1
            try:
                # wait_for 提供硬超时：超时后协程被取消，不会在后台偷偷把活干完。
                output = await asyncio.wait_for(
                    tool.handler(params, ctx), timeout=tool.definition.timeout_s
                )
                error = None
            except (asyncio.TimeoutError, TimeoutError):
                error = ToolError.of(
                    ToolErrorCode.TIMEOUT,
                    f"工具执行超过 {tool.definition.timeout_s}s",
                    "只读工具可在预算内重试",
                )
            # 三类失败归一到同一种 ToolError 形状：业务失败沿用原错误码，
            # 其它异常一律降级成 UPSTREAM_ERROR，栈信息与内部实现绝不原样漏给模型。
            except ToolFailure as exc:
                error = exc.error
            except Exception as exc:  # noqa: BLE001 - handler 内部异常统一归一化
                error = ToolError.of(
                    ToolErrorCode.UPSTREAM_ERROR,
                    f"{type(exc).__name__}: {exc}",
                    "属于瞬时故障，可在预算内重试",
                )
            exec_ms = (time.perf_counter() - exec_started) * 1000

            if error is None:
                trace("executed", "ok", f"handler 返回 {type(output).__name__}", round(exec_ms, 2))
                break

            trace(
                "executed",
                "error",
                f"attempt {attempt}/{attempts} 失败：{error.code.value} {error.message}",
                round(exec_ms, 2),
            )
            # 三个条件缺一不可：错误本身可重试、工具幂等、预算还没用完。
            can_retry = (
                error.code in RETRYABLE_CODES
                and tool.definition.idempotent
                and attempt < attempts
            )
            if not can_retry:
                break
            trace("retry", "warn", f"幂等只读工具，准备第 {attempt + 1} 次尝试")

        # 循环出口统一判一次：重试全失败时带着最后一次的错误返回，不会被当成成功。
        if error is not None or output is None:
            return self._finish(
                call, ctx, started, trace, ok=False,
                error=error or ToolError.of(ToolErrorCode.UPSTREAM_ERROR, "未知失败"),
                content=None,
            )

        # Output 也必须过 Schema：handler 是自家代码同样会写错，坏数据不能让模型去猜。
        try:
            validated = tool.definition.output_model.model_validate(output)
        except ValidationError as exc:
            return self._finish(
                call, ctx, started, trace, ok=False,
                error=ToolError.of(
                    ToolErrorCode.INVALID_OUTPUT,
                    f"handler 返回不符合 Output Schema：{format_validation_error(exc)}",
                    "这是实现缺陷，不应让模型猜字段",
                    retryable=False,
                ),
                content=None,
            )
        trace("output_validated", "ok", f"结果通过 {tool.definition.output_model.__name__} 校验")

        return self._finish(call, ctx, started, trace, ok=True, error=None, content=validated)

    # 并发只改变"谁先完成"，不改变"结果属于谁"：身份由每个协程自己随身携带。
    async def execute_batch(
        self, calls: Iterable[ToolCall], ctx: ExecutionContext
    ) -> list[ToolResultMessage]:
        """并行执行一批调用：调用 ID 跟着协程走，不按完成顺序猜结果。"""

        async def bound(call: ToolCall) -> tuple[str, ToolResultMessage]:
            result = await self.execute(call, ctx)
            return call.id, result

        # 返回 (call.id, result) 元组，让"身份"和"结果"绑在一起穿过并发的乱序完成。
        tasks = [asyncio.create_task(bound(call)) for call in calls]
        results: list[ToolResultMessage] = []
        for task in asyncio.as_completed(tasks):
            call_id, result = await task
            # 自检而非信任：一旦 ID 对不上宁可抛错中断，也不把别人的结果喂给模型。
            if result.tool_call_id != call_id:
                raise RuntimeError("tool_call_id 与执行对象错配")
            results.append(result)
        return results

    # -- 内部 -------------------------------------------------------------

    # 所有"不能继续"的路径都收敛到这里：统一计数、统一写 Trace、统一生成结果，
    # 免得某天新增一个分支忘了回写 tool_call_id，模型端就一直等不到结果。
    def _reject(
        self,
        call: ToolCall,
        ctx: ExecutionContext,
        started: float,
        trace,
        error: ToolError,
        arguments: Any = None,
    ) -> ToolResultMessage:
        self.rejected += 1
        trace("rejected", "error", f"{error.code.value}：{error.message}")
        return self._finish(
            call, ctx, started, trace, ok=False, error=error, content=None, arguments=arguments
        )

    # 唯一的结果出口：成功与失败共用同一条路径拼 ToolResultMessage 并落审计，
    # 这样"有结果必有审计"是结构保证，而不是每个分支各自记得写一遍。
    def _finish(
        self,
        call: ToolCall,
        ctx: ExecutionContext,
        started: float,
        trace,
        *,
        ok: bool,
        error: ToolError | None,
        content: StrictModel | None,
        arguments: Any = None,
    ) -> ToolResultMessage:
        duration_ms = (time.perf_counter() - started) * 1000
        # 成功回业务体、失败回 {"error": ...}：两种 body 形状都稳定，模型才学得会分支处理。
        if ok and content is not None:
            body = content.model_dump()
            trace("completed", "ok", f"Tool Result 已生成（tool_call_id={call.id}）", round(duration_ms, 2))
        else:
            assert error is not None
            body = {"error": error.model_dump()}
            trace("completed", "error", f"结构化错误 {error.code.value}", round(duration_ms, 2))

        trace("audited", "ok", "审计已落库", round(duration_ms, 2))
        # 参数优先用"已校验后的 payload"，校验没过时退回原始字符串，保证审计不断档。
        self.audit.record(
            trace_id=ctx.trace_id,
            tool_call_id=call.id,
            tool=call.name,
            actor=ctx.user_id,
            role=ctx.role,
            source=ctx.source,
            status="ok" if ok else "rejected",
            arguments=arguments if arguments is not None else _safe_json(call.arguments),
            duration_ms=duration_ms,
            error_code=error.code.value if error else None,
        )
        return ToolResultMessage(
            tool_call_id=call.id,
            name=call.name,
            ok=ok,
            content=json.dumps(body, ensure_ascii=False),
            duration_ms=round(duration_ms, 2),
            error=error,
        )


# 进日志/追踪之前一律截断：原始 arguments 可能很长，也可能被塞进诱导性长文本。
def _short(text: str, limit: int = 240) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit] + "…"


# 审计里的 arguments 尽量存成结构化 JSON；解析不了就原样存字符串，不丢证据也不抛错。
def _safe_json(text: str) -> Any:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text

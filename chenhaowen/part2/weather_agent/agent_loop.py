"""最小 Agent Loop：模型提出 Tool Call，Runtime 执行，结果带 tool_call_id 回写。

默认通过 part1 的 LLM Gateway 访问模型（本地 Ollama → gateway → 本 Loop）；
把 `LLM_BACKEND=direct` 则可直连任意 OpenAI Compatible 服务。
"""

# ---------------------------------------------------------------------------
# 本文件在整条链路中的位置
#   用户问题 -> AgentLoop（本文件） -> ChatBackend（llm_client.py） -> 模型
#                 |                        ^
#                 v                        |
#             ToolRuntime（runtime.py） 真实工具与数据源
#
# 它只做"编排"，不做"执行"：组装 messages、发请求、把 tool_calls 交给 Runtime、
# 把工具结果原样回写、判断何时结束。参数校验、权限、重试全部在 runtime.py 一侧。
# ---------------------------------------------------------------------------

from __future__ import annotations

import json
import os
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal

from .contracts import ExecutionContext, ToolCall
from .llm_client import (
    DEFAULT_DIRECT_URL,
    DEFAULT_GATEWAY_URL,
    ChatBackend,
    _merge_tool_call,
    build_chat_backend,
)
from .runtime import ToolRegistry, ToolRuntime


# 单独定义一个异常类型，是为了让上层能区分"压根没配好"和"运行中出错"两种情况：
# 前者应该在启动或首次调用时立刻暴露出来，后者才值得重试。
class LLMNotConfigured(RuntimeError):
    """没有配置模型凭据时抛出，由上层转成可读提示。"""


# 把模型连接参数收成一个不可变快照：环境变量只在启动时读一次，
# 这样同一次请求里 base_url / model / 超时 不会因为外部改动而互相错位。
@dataclass(frozen=True)
class LLMSettings:
    base_url: str
    api_key: str | None
    model: str
    temperature: float = 0.2
    timeout_s: float = 60.0
    #: gateway = 走 part1 的 LLM Gateway；direct = 直连 OpenAI Compatible 服务
    backend: Literal["gateway", "direct"] = "gateway"

    # 环境变量全是字符串，先在入口收敛成 "gateway" | "direct" 两个字面量，
    # 后面所有分支就不用再做字符串比较，也不会拼错一个值就连到错误的服务。
    @classmethod
    def from_env(cls) -> "LLMSettings":
        raw_backend = os.getenv("LLM_BACKEND", "gateway").lower()
        backend: Literal["gateway", "direct"] = (
            "direct" if raw_backend == "direct" else "gateway"
        )
        # 默认值必须跟着 backend 走：先决定"连谁"，再取默认地址和默认模型，
        # 顺序反了就会出现"网关地址配了个云端模型名"这种跑不通的组合。
        default_base = DEFAULT_GATEWAY_URL if backend == "gateway" else DEFAULT_DIRECT_URL
        default_model = "qwen3-local" if backend == "gateway" else "deepseek-chat"
        return cls(
            base_url=os.getenv("LLM_BASE_URL", default_base).rstrip("/"),
            api_key=os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or None,
            model=os.getenv("LLM_MODEL", default_model),
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
            timeout_s=float(os.getenv("LLM_TIMEOUT", "300")),
            backend=backend,
        )

    # 上层拿这个布尔值做"快速失败"：配置缺失就立刻报错，
    # 而不是等几十秒网络超时之后才让用户看到一个含糊的失败。
    @property
    def configured(self) -> bool:
        """网关走本地 Ollama 时不需要密钥；直连云端才必须配置 api_key。"""
        return self.backend == "gateway" or bool(self.api_key)


# 下面两个 dataclass 是"给人看的账本"，不会再被塞回 messages：
# 一个记录单次工具调用，一个汇总整轮结果，前端展示和事后排查都依赖它们。
@dataclass
class ToolCallTrace:
    tool_call_id: str
    name: str
    arguments: str
    ok: bool
    duration_ms: float
    result: Any = None
    error: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "arguments": self.arguments,
            "ok": self.ok,
            "duration_ms": self.duration_ms,
            "result": self.result,
            "error": self.error,
        }


@dataclass
class AgentRunResult:
    answer: str
    model: str
    turns: int
    trace_id: str
    tool_calls: list[ToolCallTrace] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "model": self.model,
            "turns": self.turns,
            "trace_id": self.trace_id,
            "tool_calls": [item.to_dict() for item in self.tool_calls],
            "usage": self.usage,
        }


# 系统提示词把"哪类错误该怎么处理"写成规则，等于把一部分决策权交还给模型：
# 少了这一段，模型看到 TIMEOUT 和 INVALID_ARGUMENT 往往只会原样重试同一个调用。
SYSTEM_PROMPT = (
    "你是一个天气助手。用户询问天气时必须调用 get_weather 工具获取真实数据，"
    "不要编造温度、湿度或降水概率。工具返回结构化错误时，根据 error.code 决定下一步："
    "INVALID_ARGUMENT 可以修正参数后重试；PERMISSION_DENIED / APPROVAL_REQUIRED 必须停止并说明原因；"
    "TIMEOUT / UPSTREAM_ERROR 最多再试一次；INVALID_OUTPUT 直接告知用户工具不可用。"
    "最终回答用中文，先给结论，再给出行建议。"
)


# Agent Loop 只依赖 ChatBackend 协议，不关心背后是网关还是直连；
# 因此测试时可以注入假的 backend，验证循环逻辑而不发真正的网络请求。
class AgentLoop:
    def __init__(
        self,
        runtime: ToolRuntime,
        registry: ToolRegistry,
        settings: LLMSettings | None = None,
        backend: ChatBackend | None = None,
    ) -> None:
        self.runtime = runtime
        self.registry = registry
        self.settings = settings or LLMSettings.from_env()
        self.backend = backend or build_chat_backend(
            backend=self.settings.backend,
            base_url=self.settings.base_url,
            api_key=self.settings.api_key,
            model=self.settings.model,
            temperature=self.settings.temperature,
            timeout_s=self.settings.timeout_s,
        )

    # 非流式路径：每轮"发请求 -> 读完整回复 -> 有 tool_calls 就执行并回写"，
    # 直到模型不再要工具为止；最后返回一个完整结果对象，适合 CLI 或脚本一次性取结论。
    async def run(
        self, message: str, ctx: ExecutionContext, max_turns: int = 4
    ) -> AgentRunResult:
        if not self.settings.configured:
            raise LLMNotConfigured(
                "未配置模型凭据：设置 LLM_API_KEY（DeepSeek）或指向本地 Ollama 的 /v1 端点"
            )

        # 先拍一份工具清单快照：本轮内工具集合固定，
        # 避免中途注册了新工具导致前后两轮看到的 schema 不一致。
        tools = list(self.registry.snapshot())
        # messages 是这个 Agent 唯一的"记忆"：模型本身无状态，每轮都要把完整历史重发，
        # 包括之前的 assistant 回复和 tool 结果，否则模型根本不知道工具到底返回了什么。
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": message},
        ]
        calls: list[ToolCallTrace] = []
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        answer = ""
        turn = 0

        for turn in range(1, max_turns + 1):
            # 每一轮都是一次独立的 HTTP 请求："多轮"是这里循环叠出来的，不是服务端的会话。
            payload = await self._chat(messages, tools)
            choice = (payload.get("choices") or [{}])[0]
            assistant = choice.get("message") or {}
            self._accumulate_usage(usage, payload.get("usage") or {})

            raw_calls = assistant.get("tool_calls") or []
            message: dict[str, Any] = {
                "role": "assistant",
                "content": assistant.get("content") or "",
            }
            if raw_calls:
                message["tool_calls"] = raw_calls
            # 必须先把 assistant 消息（哪怕 content 为空、只有 tool_calls）写进历史：
            # 下面追加的 tool 消息是在"回答它"，这条链缺一环，多数服务端会直接返回 400。
            messages.append(message)
            if not raw_calls:
                answer = (assistant.get("content") or "").strip()
                break

            # 模型的输出属于不可信输入：这里只做最小归一化（补 id、统一转成字符串），
            # 真正的参数校验和权限判断留在 Runtime，Loop 不越权替它决定。
            parsed = [
                ToolCall(
                    id=str(item.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                    name=str((item.get("function") or {}).get("name") or ""),
                    arguments=str((item.get("function") or {}).get("arguments") or "{}"),
                )
                for item in raw_calls
            ]
            # 一批 tool_calls 整体交给 Runtime 并行执行：模型只提出意图，
            # 执行策略（校验、权限、超时、重试）全在 Runtime 那一侧。
            results = await self.runtime.execute_batch(parsed, ctx)
            # 并行完成顺序不可靠，按 tool_call_id 取回自己那份结果
            by_id = {result.tool_call_id: result for result in results}
            for call in parsed:
                result = by_id[call.id]
                # tool 消息必须按模型给出的调用顺序逐条追加，且 tool_call_id 原样带回：
                # 模型靠这个 id 把自己的调用和结果配对，id 被改写或顺序打乱就会被误读。
                messages.append(result.to_message())
                body = _loads(result.content)
                calls.append(
                    ToolCallTrace(
                        tool_call_id=result.tool_call_id,
                        name=call.name,
                        arguments=call.arguments,
                        ok=result.ok,
                        duration_ms=result.duration_ms,
                        result=None if not result.ok else body,
                        error=None if result.ok else body.get("error"),
                    )
                )
        # for 正常跑完（没有 break）意味着工具调用打满了 max_turns：
        # 这里给一句兜底答复，而不是把空字符串当成答案返回给用户。
        else:
            answer = answer or "工具调用轮次已达上限，请缩小问题范围后重试。"

        return AgentRunResult(
            answer=answer,
            model=self.settings.model,
            turns=turn,
            trace_id=ctx.trace_id,
            tool_calls=calls,
            usage=usage,
        )

    # 流式路径和 run() 是同一套状态机，区别只在"边收边发"：
    # 文本增量立刻下发，tool_calls 必须先攒齐再执行，因为拆开的半截 JSON 根本没法解析。
    async def stream(
        self, message: str, ctx: ExecutionContext, max_turns: int = 4
    ) -> AsyncIterator[dict[str, Any]]:
        """流式版本的 Agent Loop：模型增量边收边发，工具仍由 Runtime 完整执行。

        事件类型：turn / delta / reasoning / tool_call / final / error
        """
        if not self.settings.configured:
            yield {
                "type": "error",
                "code": "LLM_NOT_CONFIGURED",
                "message": "未配置模型凭据：设置 LLM_API_KEY（DeepSeek）或指向本地 Ollama 的 /v1 端点",
            }
            return

        tools = list(self.registry.snapshot())
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": message},
        ]
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        answer = ""
        turn = 0

        for turn in range(1, max_turns + 1):
            # 先 yield turn、再去请求模型：前端要能立刻画出"第 N 轮进行中"，
            # 若等模型首字节回来才发，用户会先盯着几秒空白以为卡死了。
            yield {"type": "turn", "turn": turn}
            # text_parts 收全文是为了回写历史；calls_acc 按 index 攒分片回来的 tool_calls。
            text_parts: list[str] = []
            calls_acc: dict[int, dict[str, Any]] = {}

            try:
                # content 可以直接下发；reasoning 只做展示；tool_call 还是半成品，
                # 必须按 index 攒到本轮结束，才能拼成一个可执行的调用。
                async for event in self.backend.stream(messages, tools):
                    kind = event["kind"]
                    if kind == "content":
                        text_parts.append(event["data"])
                        yield {"type": "delta", "text": event["data"]}
                    elif kind == "reasoning":
                        yield {"type": "reasoning", "text": event["data"]}
                    elif kind == "tool_call":
                        _merge_tool_call(calls_acc, event["data"])
                    elif kind == "usage":
                        self._accumulate_usage(usage, event["data"])
            # 流一旦开始，就没法再"返回一个错误对象"了，只能补发 error 事件收尾，
            # 否则前端会一直转圈等一个永远不会到来的 final。
            except RuntimeError as exc:
                yield {"type": "error", "code": "LLM_REQUEST_FAILED", "message": str(exc)}
                return

            # 按 index 排序后再剥掉这个内部字段：客户端回来的顺序不保证稳定，
            # 排序能让同一批调用在多轮之间保持可复现的顺序，也方便对日志。
            raw_calls = [
                {key: value for key, value in calls_acc[index].items() if key != "index"}
                for index in sorted(calls_acc)
            ]
            assistant: dict[str, Any] = {
                "role": "assistant",
                "content": "".join(text_parts),
            }
            if raw_calls:
                assistant["tool_calls"] = raw_calls
            # 同 run()：assistant 消息必须先落历史，后面追加的 tool 消息才有"归属"。
            messages.append(assistant)

            if not raw_calls:
                answer = "".join(text_parts).strip()
                break

            parsed = [
                ToolCall(
                    id=str(item.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                    name=str((item.get("function") or {}).get("name") or ""),
                    arguments=str((item.get("function") or {}).get("arguments") or "{}"),
                )
                for item in raw_calls
            ]
            results = await self.runtime.execute_batch(parsed, ctx)
            by_id = {result.tool_call_id: result for result in results}
            for call in parsed:
                result = by_id[call.id]
                messages.append(result.to_message())
                body = _loads(result.content)
                # 每个工具结果单独发一个事件，前端才能逐个把卡片从"执行中"翻成"完成"，
                # 而不是等整批跑完再一起刷新。
                yield {
                    "type": "tool_call",
                    "tool_call_id": result.tool_call_id,
                    "name": call.name,
                    "arguments": call.arguments,
                    "ok": result.ok,
                    "duration_ms": result.duration_ms,
                    "result": None if not result.ok else body,
                    "error": None if result.ok else body.get("error"),
                }
        # 同样：跑满 max_turns 还没结束，就给一句兜底答复，避免前端拿到空答案。
        else:
            answer = answer or "工具调用轮次已达上限，请缩小问题范围后重试。"

        # 只有正常收尾才发 final：answer / turns / usage / trace_id 一次给全，
        # 前端据此关闭 loading，并把这条 trace 与后台日志对上。
        yield {
            "type": "final",
            "answer": answer,
            "turns": turn,
            "usage": usage,
            "trace_id": ctx.trace_id,
            "model": self.settings.model,
        }

    # 抽一层薄封装，让 run() 不直接依赖某个具体后端；
    # 将来要加"先重试再降级"这类策略，也只改这一处。
    async def _chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        """交给模型客户端：网关（SSE 聚合）或直连，结果形状一致。"""
        return await self.backend.complete(messages, tools)

    # usage 跨轮累加求和、而不是用最后一次覆盖：一次问答可能请求模型多次，
    # 只留最后一份会低估成本。字段缺失或为 null 时跳过，别用 0 冲掉已有计数。
    @staticmethod
    def _accumulate_usage(acc: dict[str, int], usage: dict[str, Any]) -> None:
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = usage.get(key)
            if isinstance(value, int):
                acc[key] = acc.get(key, 0) + value


# 工具结果是字符串，展示和判断都需要结构；解析失败就原样包进 raw，
# 宁可让上层看到原始文本，也不要在这里抛异常打断整轮对话。
def _loads(text: str) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {"raw": text}
    return data if isinstance(data, dict) else {"raw": data}

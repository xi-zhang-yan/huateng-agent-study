"""LangGraph 编排：prepare → prompt → route → invoke → validate → persist。"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from langgraph.graph import END, StateGraph

from app.adapters import build_adapter
from app.config import GatewayConfig
from app.observability.tracer import Tracer
from app.prompts.manager import PromptManager
from app.routing.router import ModelRouter
from app.schemas import NormalizedRequest
from app.tasks.manager import TaskManager


@dataclass
class GraphState:
    req: NormalizedRequest
    cfg: GatewayConfig
    router: ModelRouter
    prompts: PromptManager
    tracer: Tracer
    tasks: TaskManager
    candidates: list = field(default_factory=list)
    chosen_model: str | None = None
    chosen_adapter: Any = None
    prompt_injected: str | None = None
    result: dict[str, Any] | None = None
    stream_task_id: str | None = None
    error: str | None = None
    started_at: float = 0.0


def _node_prepare(state: GraphState) -> GraphState:
    state.started_at = time.perf_counter()
    state.candidates = state.router.candidates("chat")
    if not state.candidates:
        state.error = "no available model"
    return state


def _node_prompt(state: GraphState) -> GraphState:
    messages, name = state.prompts.inject(state.req.messages, state.req.prompt_template)
    state.req.messages = messages
    state.prompt_injected = name
    return state


def _node_route(state: GraphState) -> GraphState:
    if state.error:
        return state
    state.chosen_model = state.candidates[0].id
    state.chosen_adapter = build_adapter(state.candidates[0])
    return state


async def _node_invoke(state: GraphState) -> GraphState:
    if state.error:
        return state
    import asyncio
    started = time.perf_counter()
    router = state.router
    attempts = max(
        int(state.cfg.retry.get("max_attempts", 3)),
        int(state.candidates[0].max_retries) + 1,
    )
    base = float(state.cfg.retry.get("backoff_base", 0.2))
    cap = float(state.cfg.retry.get("backoff_max", 2.0))

    for idx, model in enumerate(state.candidates):
        adapter = build_adapter(model)
        router.acquire(model.id)
        try:
            for attempt in range(attempts):
                try:
                    state.result = await adapter.complete(state.req)
                    router.record_success(model.id, (time.perf_counter() - started) * 1000)
                    state.chosen_model = model.id
                    state.chosen_adapter = adapter
                    return state
                except Exception as e:
                    if attempt == attempts - 1:
                        router.record_failure(model.id)
                        if idx == len(state.candidates) - 1:
                            state.error = str(e)
                        break
                    await asyncio.sleep(min(base * (2 ** attempt), cap))
        finally:
            router.release(model.id)
    return state


def _node_validate(state: GraphState) -> GraphState:
    if state.error or not state.result:
        return state
    # 输出格式校验：必须包含 choices
    if "choices" not in state.result:
        state.error = "invalid model response: missing choices"
        state.result = None
    return state


def _node_persist(state: GraphState) -> GraphState:
    # 由 main 层在请求结束时统一持久化，避免图执行器持有数据库句柄
    return state


def build_graph():
    g = StateGraph(GraphState)
    g.add_node("prepare", _node_prepare)
    g.add_node("prompt", _node_prompt)
    g.add_node("route", _node_route)
    g.add_node("invoke", _node_invoke)
    g.add_node("validate", _node_validate)
    g.add_node("persist", _node_persist)

    g.set_entry_point("prepare")
    g.add_edge("prepare", "prompt")
    g.add_edge("prompt", "route")
    g.add_edge("route", "invoke")
    g.add_edge("invoke", "validate")
    g.add_edge("validate", "persist")
    g.add_edge("persist", END)
    return g.compile()

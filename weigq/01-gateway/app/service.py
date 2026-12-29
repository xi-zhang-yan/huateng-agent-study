"""网关核心服务：对外暴露 complete / stream 两类主入口。"""
from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any, AsyncIterator

from app.adapters import build_adapter
from app.config import GatewayConfig
from app.graph import GraphState, build_graph
from app.observability.tracer import Tracer
from app.persistence.store import get_store
from app.prompts.manager import PromptManager
from app.routing.router import ModelRouter
from app.schemas import ChatCompletionRequest, NormalizedRequest, ResponsesRequest
from app.tasks.manager import TaskManager


class GatewayService:
    def __init__(self, cfg: GatewayConfig):
        self.cfg = cfg
        self.router = ModelRouter(cfg.models, cfg.routing)
        self.prompts = PromptManager(cfg.prompts)
        self.tasks = TaskManager(event_window=cfg.storage.event_window)
        self.tracer = Tracer(enabled=cfg.tracing.enabled)
        self.graph = build_graph()

    # ---------- 请求归一化 ----------
    def normalize_chat(self, req: ChatCompletionRequest) -> NormalizedRequest:
        messages = [m.model_dump(exclude_none=True) for m in req.messages]
        params = req.model_dump(
            exclude={"model", "messages", "stream", "metadata", "user", "prompt_template"},
            exclude_none=True,
        )
        return NormalizedRequest(
            model=req.model,
            messages=messages,
            stream=req.stream,
            params=params,
            metadata=req.metadata or {},
            protocol="chat",
            request_id=f"req_{uuid.uuid4().hex}",
            trace_id=uuid.uuid4().hex,
            prompt_template=req.prompt_template,
        )

    def normalize_responses(self, req: ResponsesRequest) -> NormalizedRequest:
        if isinstance(req.input, str):
            messages = [{"role": "user", "content": req.input}]
        elif isinstance(req.input, list):
            messages = []
            for item in req.input:
                if isinstance(item, dict):
                    messages.append(item)
                else:
                    messages.append({"role": "user", "content": str(item)})
        else:
            messages = [{"role": "user", "content": str(req.input)}]
        if req.instructions:
            messages.insert(0, {"role": "system", "content": req.instructions})
        params = req.model_dump(
            exclude={"model", "input", "instructions", "stream", "metadata", "previous_response_id", "prompt_template"},
            exclude_none=True,
        )
        if "max_output_tokens" in params:
            params["max_tokens"] = params.pop("max_output_tokens")
        return NormalizedRequest(
            model=req.model,
            messages=messages,
            stream=req.stream,
            params=params,
            metadata=req.metadata or {},
            protocol="responses",
            request_id=f"req_{uuid.uuid4().hex}",
            trace_id=uuid.uuid4().hex,
            prompt_template=req.prompt_template,
        )

    # ---------- 非流式 ----------
    async def complete(self, req: NormalizedRequest) -> tuple[dict[str, Any], str | None]:
        started = time.perf_counter()
        store = get_store()
        await store.upsert_request({
            "id": req.request_id, "trace_id": req.trace_id, "protocol": req.protocol,
            "model_requested": req.model, "stream": 0, "status": "running",
            "client_meta": req.metadata or None,
        })

        state = GraphState(
            req=req, cfg=self.cfg, router=self.router, prompts=self.prompts,
            tracer=self.tracer, tasks=self.tasks,
        )
        try:
            async with self.tracer.node(req.trace_id, req.request_id, "graph"):
                final = await self.graph.ainvoke(state)  # type: ignore[arg-type]
            # LangGraph 返回 dict（即使 state 是 dataclass）
            if isinstance(final, dict):
                err = final.get("error")
                chosen_model = final.get("chosen_model")
                prompt_injected = final.get("prompt_injected")
                result = final.get("result")
            else:
                err = getattr(final, "error", None)
                chosen_model = getattr(final, "chosen_model", None)
                prompt_injected = getattr(final, "prompt_injected", None)
                result = getattr(final, "result", None)
            if err:
                raise RuntimeError(err)
            latency = int((time.perf_counter() - started) * 1000)
            await store.upsert_request({
                "id": req.request_id, "model_used": chosen_model,
                "status": "success", "latency_ms": latency,
                "prompt_template": prompt_injected,
                "output_tokens": (result or {}).get("usage", {}).get("completion_tokens"),
            })
            return result or {}, chosen_model
        except Exception as e:
            await store.upsert_request({
                "id": req.request_id, "status": "failed",
                "error_code": type(e).__name__, "error_msg": str(e),
                "latency_ms": int((time.perf_counter() - started) * 1000),
            })
            raise

    # ---------- 流式 ----------
    async def stream(self, req: NormalizedRequest) -> str:
        task_id = f"resp_{uuid.uuid4().hex}"
        req.task_id = task_id
        store = get_store()
        await store.upsert_request({
            "id": req.request_id, "trace_id": req.trace_id, "protocol": req.protocol,
            "model_requested": req.model, "stream": 1, "status": "running",
            "task_id": task_id, "client_meta": req.metadata or None,
        })

        # 注入 system 提示词（同步逻辑）
        messages, tpl_name = self.prompts.inject(req.messages, req.prompt_template)
        req.messages = messages
        req.prompt_template = tpl_name

        async def producer_factory(state):
            # 先做候选选择，再在每个候选上尝试流式调用
            candidates = self.router.candidates("chat")
            if not candidates:
                yield "response.failed", {"error": "no available model"}
                return

            emitted = False
            for model in candidates:
                adapter = build_adapter(model)
                self.router.acquire(model.id)
                started = time.perf_counter()
                try:
                    yield "route.chosen", {"model": model.id}
                    async for chunk in adapter.stream(req):  # type: ignore[attr-defined]
                        if state.cancelled:
                            return
                        emitted = True
                        # DB 持久化失败不应阻断主流程（断点续传仍可用内存事件）
                        try:
                            await store.add_task_event(task_id, state.seq + 1, "response.output_text.delta", chunk)
                        except Exception:
                            pass
                        yield "response.output_text.delta", chunk
                    self.router.record_success(model.id, (time.perf_counter() - started) * 1000)
                    try:
                        await store.upsert_request({
                            "id": req.request_id, "model_used": model.id, "status": "success",
                            "prompt_template": tpl_name,
                        })
                    except Exception:
                        pass
                    return
                except Exception as e:
                    self.router.record_failure(model.id)
                    if emitted:  # 已经吐出过内容就不能再切换模型，只能报错
                        yield "response.failed", {"error": str(e), "model": model.id}
                        return
                    continue
                finally:
                    self.router.release(model.id)
            yield "response.failed", {"error": "all candidates failed"}

        await self.tasks.start(task_id, producer_factory)
        return task_id

    # ---------- SSE 输出 ----------
    @staticmethod
    def sse(event: str, data: Any) -> str:
        import json
        return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

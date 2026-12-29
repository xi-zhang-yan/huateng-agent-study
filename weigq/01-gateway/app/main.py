"""FastAPI 入口：Chat Completions / Responses / SSE / 取消 / 重放 / 控制台页面。"""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse

from app.config import load_config, mask_sensitive
from app.persistence.store import get_store, init_store
from app.schemas import ChatCompletionRequest, ResponsesRequest
from app.service import GatewayService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("gateway")

cfg = load_config()
service = GatewayService(cfg)


@asynccontextmanager
async def lifespan(app: FastAPI):
    store = init_store(cfg)
    await store.init()
    log.info("gateway ready, models=%d backend=%s", len(cfg.models), cfg.storage.backend)
    yield
    await store.close()


app = FastAPI(title="Agent Gateway", version="0.1.0", lifespan=lifespan)


# ============================================================
# Chat Completions
# ============================================================
@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    normalized = service.normalize_chat(req)
    if req.stream:
        task_id = await service.stream(normalized)
        # 直接 SSE 返回，首包即任务元信息
        async def event_gen():
            yield service.sse("response.started", {"task_id": task_id})
            async for seq, item in service.tasks.subscribe(task_id):
                yield service.sse(item["event"], {"seq": seq, **item["data"]})
        return StreamingResponse(event_gen(), media_type="text/event-stream")
    else:
        result, model_used = await service.complete(normalized)
        return JSONResponse(result)


# ============================================================
# Responses API
# ============================================================
@app.post("/v1/responses")
async def responses(req: ResponsesRequest):
    normalized = service.normalize_responses(req)
    if req.stream:
        task_id = await service.stream(normalized)
        async def event_gen():
            yield service.sse("response.started", {"task_id": task_id})
            async for seq, item in service.tasks.subscribe(task_id):
                yield service.sse(item["event"], {"seq": seq, **item["data"]})
        return StreamingResponse(event_gen(), media_type="text/event-stream")

    result, model_used = await service.complete(normalized)
    # 将 chat completion 形态转换为 Responses 形态
    choices = result.get("choices", [])
    text = "".join(c.get("message", {}).get("content", "") or "" for c in choices)
    return JSONResponse({
        "id": normalized.task_id or f"resp_{normalized.request_id}",
        "object": "response",
        "model": model_used,
        "output": [{"role": "assistant", "content": [{"type": "output_text", "text": text}]}],
        "usage": result.get("usage"),
        "status": "completed",
    })


# ============================================================
# 任务管理：取消 / 重放 / 查询
# ============================================================
@app.post("/v1/responses/{task_id}/cancel")
async def cancel_task(task_id: str):
    ok = await service.tasks.cancel(task_id)
    return {"cancelled": ok, "task_id": task_id}


@app.get("/v1/responses/{task_id}/stream")
async def replay_stream(task_id: str, after_seq: int = Query(0, alias="after_seq")):
    """客户端断点续传：传入上次收到的最大 seq。"""
    state = service.tasks.get(task_id)
    if not state:
        raise HTTPException(404, "task not found")
    async def event_gen():
        async for seq, item in service.tasks.subscribe(task_id, after_seq=after_seq):
            yield service.sse(item["event"], {"seq": seq, **item["data"]})
    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.get("/v1/responses/{task_id}")
async def get_task(task_id: str):
    state = service.tasks.get(task_id)
    if not state:
        raise HTTPException(404, "task not found")
    return {
        "task_id": task_id,
        "done": state.done,
        "cancelled": state.cancelled,
        "seq": state.seq,
        "events": [{"seq": s, **item} for s, item in state.events],
    }


# ============================================================
# 运维接口
# ============================================================
@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/admin/models")
async def admin_models():
    return service.router.snapshot()


@app.get("/admin/requests")
async def admin_requests(limit: int = 50):
    return await get_store().list_requests(limit=limit)


@app.get("/admin/trace/{trace_id}")
async def admin_trace(trace_id: str):
    return await get_store().list_trace(trace_id)


@app.get("/admin/config")
async def admin_config():
    return mask_sensitive(cfg)


# ============================================================
# 控制台页面
# ============================================================
WEB_DIR = Path(__file__).resolve().parent.parent / "web"


@app.get("/", include_in_schema=False)
async def console():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/web/{filename}", include_in_schema=False)
async def web_static(filename: str):
    fp = WEB_DIR / filename
    if not fp.exists():
        raise HTTPException(404)
    return FileResponse(fp)

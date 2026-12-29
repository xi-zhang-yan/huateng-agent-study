"""全链路节点追踪：将各节点状态异步写入数据库，避免阻塞主流程。"""
from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from app.persistence.store import get_store

log = logging.getLogger("gateway.trace")


class Tracer:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    @asynccontextmanager
    async def node(self, trace_id: str, request_id: str, name: str, model_id: str | None = None):
        if not self.enabled:
            yield
            return
        started = time.perf_counter()
        status = "ok"
        detail: dict[str, Any] = {}
        try:
            yield detail
        except Exception as exc:
            status = "error"
            detail = {"error": str(exc)}
            raise
        finally:
            latency = int((time.perf_counter() - started) * 1000)
            try:
                store = get_store()
                await store.add_trace_node({
                    "trace_id": trace_id,
                    "request_id": request_id,
                    "node_name": name,
                    "status": status,
                    "model_id": model_id,
                    "latency_ms": latency,
                    "detail": detail or None,
                })
            except Exception as e:  # 持久化失败不影响主链路
                log.warning("trace persist failed: %s", e)

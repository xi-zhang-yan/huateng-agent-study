"""智能路由与调度：能力过滤 + 健康熔断 + 加权选路 + 故障转移。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from app.config import ModelConfig


@dataclass
class ModelHealth:
    healthy: bool = True
    failures: int = 0
    success: int = 0
    total: int = 0
    latency_ms: float = 0.0
    inflight: int = 0
    open_until: float = 0.0   # 熔断恢复时间点（monotonic）


@dataclass
class RouterSnapshot:
    capabilities: dict[str, list[str]] = field(default_factory=dict)


class ModelRouter:
    def __init__(self, models: list[ModelConfig], routing: dict | None = None):
        self.models = {m.id: m for m in models}
        self.routing = routing or {}
        self.health = {m.id: ModelHealth() for m in models}
        self.failure_threshold = int(self.routing.get("failure_threshold", 3))
        self.cooldown_seconds = float(self.routing.get("cooldown_seconds", 30))
        self.weights = self.routing.get("weights", {"latency": 0.5, "error_rate": 0.4, "load": 0.1})

        # 自动生成全局能力表：capability -> [model_id, ...]
        self.capability_table: dict[str, list[str]] = {}
        for m in models:
            for cap in m.capabilities:
                self.capability_table.setdefault(cap, []).append(m.id)

    # ---------- 选路 ----------
    def candidates(self, capability: str = "chat") -> list[ModelConfig]:
        now = time.monotonic()
        scored: list[tuple[float, ModelConfig]] = []
        for model in self.models.values():
            h = self.health[model.id]
            if capability and capability not in model.capabilities:
                continue
            if h.open_until > now:
                continue
            # 半开探测期：failures 重置
            if h.failures >= self.failure_threshold:
                h.failures = 0
                h.healthy = True
            scored.append((self._score(model, h), model))
        scored.sort(key=lambda x: x[0])
        return [m for _, m in scored]

    def _score(self, model: ModelConfig, h: ModelHealth) -> float:
        error_rate = 1.0 - (h.success / h.total if h.total else 1.0)
        concurrency = max(int(model.limits.get("concurrency", 100)), 1)
        load = min(h.inflight / concurrency, 1.0)
        latency = h.latency_ms / 1000.0
        return (
            float(self.weights.get("latency", 0.5)) * latency
            + float(self.weights.get("error_rate", 0.4)) * error_rate
            + float(self.weights.get("load", 0.1)) * load
            - model.priority * 0.001
        )

    # ---------- 指标 ----------
    def acquire(self, model_id: str) -> None:
        if model_id in self.health:
            self.health[model_id].inflight += 1

    def release(self, model_id: str) -> None:
        h = self.health.get(model_id)
        if h:
            h.inflight = max(0, h.inflight - 1)

    def record_success(self, model_id: str, latency_ms: float) -> None:
        h = self.health[model_id]
        h.success += 1
        h.total += 1
        h.failures = 0
        h.healthy = True
        h.latency_ms = h.latency_ms * 0.7 + latency_ms * 0.3 if h.latency_ms else latency_ms

    def record_failure(self, model_id: str) -> None:
        h = self.health[model_id]
        h.total += 1
        h.failures += 1
        if h.failures >= self.failure_threshold:
            h.healthy = False
            h.open_until = time.monotonic() + self.cooldown_seconds

    def snapshot(self) -> dict:
        return {
            "capabilities": self.capability_table,
            "models": {
                mid: {
                    "healthy": h.healthy,
                    "failures": h.failures,
                    "success": h.success,
                    "total": h.total,
                    "latency_ms": round(h.latency_ms, 2),
                    "inflight": h.inflight,
                }
                for mid, h in self.health.items()
            },
        }

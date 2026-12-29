"""持久化层：SQLAlchemy Async，SQLite / MySQL 双后端。"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from sqlalchemy import JSON, BigInteger, DateTime, Float, Integer, String, Text, create_engine, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.config import GatewayConfig


class Base(DeclarativeBase):
    pass


class RequestRecord(Base):
    __tablename__ = "gw_request"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    trace_id: Mapped[str] = mapped_column(String(64), index=True)
    task_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    protocol: Mapped[str] = mapped_column(String(16))
    model_requested: Mapped[str] = mapped_column(String(64))
    model_used: Mapped[str | None] = mapped_column(String(64), nullable=True)
    stream: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(16), default="running")
    prompt_template: Mapped[str | None] = mapped_column(String(64), nullable=True)
    input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(32), nullable=True)
    error_msg: Mapped[str | None] = mapped_column(Text, nullable=True)
    client_meta: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class TraceNode(Base):
    __tablename__ = "gw_trace_node"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(String(64), index=True)
    request_id: Mapped[str] = mapped_column(String(64), index=True)
    node_name: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16))
    model_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    detail: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class TaskEvent(Base):
    __tablename__ = "gw_task_event"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    task_id: Mapped[str] = mapped_column(String(64), index=True)
    seq: Mapped[int] = mapped_column(Integer)
    event: Mapped[str] = mapped_column(String(64))
    data: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class ModelMetric(Base):
    __tablename__ = "gw_model_metric"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    model_id: Mapped[str] = mapped_column(String(64), index=True)
    healthy: Mapped[int] = mapped_column(Integer, default=1)
    failures: Mapped[int] = mapped_column(Integer, default=0)
    success: Mapped[int] = mapped_column(Integer, default=0)
    total: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0)
    inflight: Mapped[int] = mapped_column(Integer, default=0)
    sampled_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class Store:
    def __init__(self, cfg: GatewayConfig):
        backend = cfg.storage.backend.lower()
        url = cfg.storage.mysql_url if backend == "mysql" and cfg.storage.mysql_url else cfg.storage.sqlite_url
        if not url.startswith("sqlite") and "asyncmy" not in url and "+aiosqlite" not in url:
            # 兼容手工写法
            url = url
        self.engine = create_async_engine(url, echo=False, future=True)
        self.session_factory = async_sessionmaker(self.engine, expire_on_commit=False, class_=AsyncSession)

    async def init(self) -> None:
        # SQLite 会自动建表；MySQL 部署可使用 sql/schema.sql
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def close(self) -> None:
        await self.engine.dispose()

    # ---------- 请求 ----------
    async def upsert_request(self, rec: dict[str, Any]) -> None:
        async with self.session_factory() as s:
            row = await s.get(RequestRecord, rec["id"])
            if row is None:
                row = RequestRecord(id=rec["id"])
                s.add(row)
            for k, v in rec.items():
                if k == "id":
                    continue
                setattr(row, k, v)
            await s.commit()

    async def get_request(self, request_id: str) -> dict[str, Any] | None:
        async with self.session_factory() as s:
            row = await s.get(RequestRecord, request_id)
            return None if row is None else _row_to_dict(row)

    async def list_requests(self, limit: int = 50) -> list[dict[str, Any]]:
        async with self.session_factory() as s:
            res = await s.execute(select(RequestRecord).order_by(RequestRecord.created_at.desc()).limit(limit))
            return [_row_to_dict(r) for r in res.scalars().all()]

    # ---------- 链路节点 ----------
    async def add_trace_node(self, node: dict[str, Any]) -> None:
        async with self.session_factory() as s:
            s.add(TraceNode(**node))
            await s.commit()

    async def list_trace(self, trace_id: str) -> list[dict[str, Any]]:
        async with self.session_factory() as s:
            res = await s.execute(select(TraceNode).where(TraceNode.trace_id == trace_id).order_by(TraceNode.id))
            return [_row_to_dict(r) for r in res.scalars().all()]

    # ---------- 任务事件（持久化用于断点续传） ----------
    async def add_task_event(self, task_id: str, seq: int, event: str, data: dict) -> None:
        async with self.session_factory() as s:
            s.add(TaskEvent(task_id=task_id, seq=seq, event=event, data=data))
            await s.commit()

    async def list_task_events(self, task_id: str, after_seq: int = 0) -> list[dict[str, Any]]:
        async with self.session_factory() as s:
            res = await s.execute(
                select(TaskEvent)
                .where(TaskEvent.task_id == task_id, TaskEvent.seq > after_seq)
                .order_by(TaskEvent.seq)
            )
            return [_row_to_dict(r) for r in res.scalars().all()]

    # ---------- 指标 ----------
    async def snapshot_metric(self, model_id: str, data: dict[str, Any]) -> None:
        async with self.session_factory() as s:
            s.add(ModelMetric(model_id=model_id, **data))
            await s.commit()


def _row_to_dict(row: Any) -> dict[str, Any]:
    out = {}
    for col in row.__table__.columns:
        v = getattr(row, col.name)
        if isinstance(v, datetime):
            v = v.isoformat()
        out[col.name] = v
    return out


# 全局单例
_store: Store | None = None


def init_store(cfg: GatewayConfig) -> Store:
    global _store
    _store = Store(cfg)
    return _store


def get_store() -> Store:
    if _store is None:
        raise RuntimeError("Store not initialized")
    return _store

"""流式任务管理：分段返回、重订阅、断点续传、主动取消。"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable


@dataclass
class TaskState:
    task_id: str
    seq: int = 0
    done: bool = False
    cancelled: bool = False
    events: list[tuple[int, dict[str, Any]]] = field(default_factory=list)
    subscribers: set[asyncio.Queue] = field(default_factory=set)
    runner: asyncio.Task | None = None


class TaskManager:
    def __init__(self, event_window: int = 2000):
        self._tasks: dict[str, TaskState] = {}
        self._window = event_window

    async def start(self, task_id: str, producer_factory: "Callable[[TaskState], AsyncIterator[tuple[str, Any]]]") -> TaskState:
        state = TaskState(task_id=task_id)
        self._tasks[task_id] = state

        async def runner() -> None:
            try:
                async for event, data in producer_factory(state):
                    if state.cancelled:
                        break
                    await self.publish(task_id, event, data)
                if not state.cancelled:
                    await self.publish(task_id, "response.completed", {"status": "completed"})
            except asyncio.CancelledError:
                state.cancelled = True
                await self.publish(task_id, "response.cancelled", {"status": "cancelled"})
                raise
            except Exception as exc:
                await self.publish(task_id, "response.failed", {"error": str(exc)})
            finally:
                state.done = True
                for q in list(state.subscribers):
                    q.put_nowait(None)

        state.runner = asyncio.create_task(runner())
        return state

    async def publish(self, task_id: str, event: str, data: Any) -> None:
        state = self._tasks[task_id]
        state.seq += 1
        item = (state.seq, {"event": event, "data": data})
        state.events.append(item)
        if len(state.events) > self._window:
            state.events = state.events[-self._window:]
        for q in list(state.subscribers):
            try:
                q.put_nowait(item)
            except asyncio.QueueFull:
                pass

    async def subscribe(self, task_id: str, after_seq: int = 0) -> AsyncIterator[tuple[int, dict[str, Any]]]:
        state = self._tasks.get(task_id)
        if not state:
            return
        q: asyncio.Queue = asyncio.Queue(maxsize=1000)
        # 先回放历史事件（断点续传关键逻辑）
        for seq, item in state.events:
            if seq > after_seq:
                try:
                    q.put_nowait((seq, item))
                except asyncio.QueueFull:
                    break
        if state.done:
            q.put_nowait(None)
        else:
            state.subscribers.add(q)
        try:
            while True:
                item = await q.get()
                if item is None:
                    break
                yield item
        finally:
            state.subscribers.discard(q)

    async def cancel(self, task_id: str) -> bool:
        state = self._tasks.get(task_id)
        if not state or state.done:
            return False
        state.cancelled = True
        if state.runner:
            state.runner.cancel()
        return True

    def get(self, task_id: str) -> TaskState | None:
        return self._tasks.get(task_id)

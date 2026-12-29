import asyncio

import pytest

from app.tasks.manager import TaskManager


@pytest.mark.asyncio
async def test_publish_and_subscribe():
    tm = TaskManager()

    async def prod(state):
        for i in range(3):
            yield "evt", {"i": i}
            await asyncio.sleep(0.01)

    state = await tm.start("t1", prod)
    # 等到完成
    for _ in range(50):
        if state.done:
            break
        await asyncio.sleep(0.05)

    events = []
    async for seq, item in tm.subscribe("t1"):
        events.append((seq, item))
    assert len(events) >= 4  # 3 次 evt + 1 次 completed


@pytest.mark.asyncio
async def test_replay_from_seq():
    tm = TaskManager()

    async def prod(state):
        for i in range(3):
            yield "evt", {"i": i}

    state = await tm.start("t2", prod)
    for _ in range(50):
        if state.done:
            break
        await asyncio.sleep(0.05)

    # 从 seq=2 之后开始回放，应只拿到剩余事件
    seen = []
    async for seq, item in tm.subscribe("t2", after_seq=2):
        seen.append(seq)
    assert seen[0] > 2


@pytest.mark.asyncio
async def test_cancel():
    tm = TaskManager()

    async def prod(state):
        for i in range(100):
            await asyncio.sleep(0.05)
            yield "evt", {"i": i}

    state = await tm.start("t3", prod)
    await asyncio.sleep(0.05)
    ok = await tm.cancel("t3")
    assert ok is True
    for _ in range(50):
        if state.done:
            break
        await asyncio.sleep(0.05)
    assert state.cancelled is True

"""模型响应失败时的降级：回退到同一问题近期成功生成的只读答案。

安全使用缓存答案需要同时满足：
1. 任务键一致（同一问题）；
2. 协议版本一致（输出结构未变）；
3. 仍在有效期内。
任一不满足则 decision = None，由调用方走既有的兜底逻辑。
"""

# 【位置】这是降级链的最后一环：网关的候选模型全部不可用、或模型迟迟给不出结果时，
# 靠它回放一句已知可用的答案，先挡住一次白屏。候选模型的选择与顺序由 router.py 决定，
# 不在这里；本文件只回答一个问题——"这条旧答案现在还能不能安全地发给用户"。

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel, ConfigDict

# 当前答案协议版本；输出结构变更时应递增，旧缓存随之失效。
PROTOCOL_VERSION = 1
DEFAULT_TTL_SECONDS = 300.0
DEFAULT_MAX_ENTRIES = 256


# expires_at 在写入时就换算好，而不是每次读取再算：decide 里只剩一次数值比较，
# 判断路径足够短，也不会因为读的时候再取一次 time.time 而出现边界抖动。
class CachedAnswer(BaseModel):
    """只读的缓存答案；模型不可用时直接回放。"""

    model_config = ConfigDict(frozen=True)

    task_key: str
    protocol_version: int
    answer: str
    model: str = ""
    created_at: float
    expires_at: float

    # 用 >= 而不是 >：TTL 边界行为确定，测试里传固定 now 就能稳定断言。
    def is_expired(self, now: float) -> bool:
        return now >= self.expires_at


# 除了结论，还带一个 reason：降级是静默发生的，不记录拒绝原因的话，线上很难回答
# "这次为什么没走降级"，测试也少了一个稳定的断言点。
class FallbackDecision(BaseModel):
    """降级决策；decision 为 None 表示没有可安全使用的结果。"""

    model_config = ConfigDict(frozen=True)

    decision: CachedAnswer | None = None
    reason: str = ""


# 键的唯一要求是"同一个问题必须得到同一个键"：sort_keys 消除字段顺序差异，
# 紧凑分隔符消除逗号后空格差异，否则同一份消息换个写法就命中不了。
def task_key(messages: Iterable[dict[str, Any]]) -> str:
    """把问题（消息序列）归一化后取哈希，作为任务键。"""

    canonical = json.dumps(list(messages), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# 刻意只做进程内内存缓存：网关本身无状态，多副本之间不共享，降级只求"最近的还热着"，
# 不值得为它引入 Redis 这类外部依赖。
class AnswerCache:
    """进程内的答案缓存；按任务键保存并校验协议版本与有效期。"""

    def __init__(self, ttl: float = DEFAULT_TTL_SECONDS, max_entries: int = DEFAULT_MAX_ENTRIES) -> None:
        self.ttl = ttl
        self.max_entries = max_entries
        self._entries: dict[str, CachedAnswer] = {}

    def put(
        self,
        key: str,
        answer: str,
        *,
        model: str = "",
        protocol_version: int = PROTOCOL_VERSION,
        now: float | None = None,
    ) -> CachedAnswer:
        """记录一次成功生成的答案，供后续降级回放。"""

        current = time.time() if now is None else now
        cached = CachedAnswer(
            task_key=key,
            protocol_version=protocol_version,
            answer=answer,
            model=model,
            created_at=current,
            expires_at=current + self.ttl,
        )
        self._entries[key] = cached
        # 写入后立刻裁剪，把清理成本摊到每次 put 上，读取路径就只负责判断、不负责维护。
        self._prune(current)
        return cached

    def decide(
        self,
        key: str,
        *,
        protocol_version: int = PROTOCOL_VERSION,
        now: float | None = None,
    ) -> FallbackDecision:
        """依次检查任务键、协议版本、有效期，返回可安全回放的答案。"""

        # 检查顺序有讲究：先看键（没有就说明这问题从没成功过），再看协议版本
        # （输出结构变了，旧答案可能不合新 schema），最后才看有效期。
        current = time.time() if now is None else now
        cached = self._entries.get(key)
        if cached is None:
            return FallbackDecision(reason="未命中任务键")
        if cached.protocol_version != protocol_version:
            return FallbackDecision(
                reason=f"协议版本不一致：缓存 {cached.protocol_version}，当前 {protocol_version}"
            )
        if cached.is_expired(current):
            self._entries.pop(key, None)
            return FallbackDecision(reason="缓存答案已过期")
        return FallbackDecision(decision=cached, reason="命中近期成功答案")

    def clear(self) -> None:
        self._entries.clear()

    # 超出容量时按写入时间淘汰最旧的那几条（FIFO），不做 LRU：
    # 降级场景只关心"最近的答案还热着"，多维护一份访问顺序没有收益。
    def _prune(self, now: float) -> None:
        """清理过期条目，并在超出容量时淘汰最早写入的答案。"""

        for key in [key for key, cached in self._entries.items() if cached.is_expired(now)]:
            self._entries.pop(key, None)
        if len(self._entries) > self.max_entries:
            for key in sorted(self._entries, key=lambda item: self._entries[item].created_at)[
                : len(self._entries) - self.max_entries
            ]:
                self._entries.pop(key, None)


# 进程级默认缓存：多个 AgentLoop 实例共享同一批成功答案。
answer_cache = AnswerCache()

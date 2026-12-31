"""按模型累计 Token 用量，供 Agent 循环与网关统计。"""

# 【职责】进程内按模型做加法：prompt/completion Token 与请求次数，供 /v1/usage 与
#        AgentLoop 记账。
# 【边界】不落库、不跨进程、不做成本换算：重启即清零，成本与报表属于网关之外的事。
#        也正因不落库，这里的数字只能当"本进程的健康指标"，不能当账单依据。

from __future__ import annotations

from pydantic import BaseModel

from app.adapters import Usage


# 为什么请求数要单独计：只看 Token 无法区分"少量大请求"和"海量小请求"，
# 而后者往往才是限流与成本异常的信号。
class ModelUsage(BaseModel):
    """单个模型的累计用量。"""

    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    requests: int = 0

    # 总数由分项派生，不单独存字段：三份数字各存一份，迟早会互相对不上。
    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


# 不加锁的原因：所有累加都在 asyncio 单线程里同步完成，中间没有 await 让出控制权，
# 因此天然原子；真加了锁反而会让人误以为它支持多线程。
class UsageMeter:
    """进程内按模型累加用量；asyncio 单线程执行，无需加锁。"""

    def __init__(self) -> None:
        self._usage: dict[str, ModelUsage] = {}

    def add(self, model: str, usage: Usage) -> ModelUsage:
        """累加一次调用的用量，并返回该模型的最新累计值。"""

        # setdefault 让"第一次见到的模型"自动建档，调用方不必先注册再上报，
        # 否则每个新模型上线都要多一步初始化，漏了就会丢统计数据。
        record = self._usage.setdefault(model, ModelUsage(model=model))
        record.prompt_tokens += usage.prompt_tokens
        record.completion_tokens += usage.completion_tokens
        record.requests += 1
        # 上游没返回用量时不会被累加（调用方只在拿到 Usage 时才上报），
        # 因此这里的数字是"已知用量"，不会把缺失值当成 0 混进平均值。
        # 不把内部可变记录暴露给调用方，避免外部改写统计值。
        return record.model_copy()

    def get(self, model: str) -> ModelUsage | None:
        record = self._usage.get(model)
        return record.model_copy() if record is not None else None

    def total_tokens(self, model: str) -> int:
        record = self._usage.get(model)
        return record.total_tokens if record else 0

    def snapshot(self) -> dict[str, ModelUsage]:
        return {model: record.model_copy() for model, record in self._usage.items()}

    # 提供按模型重置：测试或换 Key 后通常只想清一条，全清会让 /v1/usage 突然归零，
    # 掩盖正在排查的问题。
    def reset(self, model: str | None = None) -> None:
        """清空统计；传入模型名时只重置该模型。"""

        if model is None:
            self._usage.clear()
        else:
            self._usage.pop(model, None)


# 进程级默认统计器：多个 AgentLoop 实例按模型共享累计值。
# 共享是刻意的：/v1/usage 与 Agent 循环必须看到同一份数字，否则两边会互相矛盾。
usage_meter = UsageMeter()

# ===========================================================================
# contracts.py —— 工具契约层：整条 Function Calling 链路的"合同文本"
#
# 在链路中的位置：
#   模型侧只看得到 ToolDefinition.to_model_tool() 产出的 name/description/parameters；
#   runtime.py 拿着同一份 ToolDefinition 加上 AgentTool.handler，去做校验、授权、
#   执行与回写。契约（本文件）与执行（runtime.py）拆成两个文件，是为了让
#   "模型能看见什么"和"应用内部怎么执行"在代码结构上就无法混为一谈。
#
# 为什么这样切分：
#   1. 对模型可见的信息越少，提示注入的着力点就越少：handler、权限、风险不外泄；
#   2. Input/Output Schema 是纯数据描述，可单独测试与复用，不该和执行逻辑纠缠；
#   3. Trace/Audit 只依赖这些数据类，不必 import 运行时，避免循环依赖。
# ===========================================================================
"""工具契约层。

这里只放"协议"，不放执行：模型能看到名称、描述、Input Schema；
handler、权限要求、风险等级和重试策略只留在应用侧，绝不出现在 to_model_tool() 的结果里。
"""

# 延迟注解求值：Handler 需要用字符串引用后面才定义的 ExecutionContext，省掉前向声明。
from __future__ import annotations

# 标准库负责"数据形状与序列化"，pydantic 负责"数据校验"，两边职责不重叠。
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Awaitable, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


# 各 Input/Output Schema 的共同基类：把"严格校验"集中在唯一一处定义。
# 不让每个模型各写一份 ConfigDict，是为了避免某个模型漏配 strict 就留下隐式转换后门。
class StrictModel(BaseModel):
    """严格模型：拒绝额外字段，禁止隐式类型转换。

    模型生成的 arguments 是不可信输入，任何多出来的字段（例如 user_id、approved）
    都必须在这一层被拒绝，而不是进入 handler 后被悄悄忽略。
    """

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


# ---------------------------------------------------------------------------
# Input Schema：模型 -> Runtime
# ---------------------------------------------------------------------------


# Input Schema 是模型与 Runtime 之间的第一道闸门：字段、取值范围、枚举都写死在代码里，
# 模型只能在这个允许集合内表达意图，越界的"创意"在校验阶段就被拦下。
class WeatherQueryInput(StrictModel):
    city: str = Field(
        min_length=1,
        max_length=40,
        description="城市名称，支持中文或英文，例如：上海、东京、San Francisco",
    )
    days: int = Field(default=3, ge=1, le=7, description="预报天数，取值 1-7")
    unit: Literal["celsius", "fahrenheit"] = Field(
        default="celsius", description="温度单位"
    )

    # 单字段约束表达不了"文本内容是否安全"，所以补一层模型级校验：
    # 拦住换行与制表符，避免城市名被用来伪造日志行或把多行指令混进参数。
    @model_validator(mode="after")
    def _check_city(self) -> "WeatherQueryInput":
        if any(ch in self.city for ch in "\r\n\t"):
            raise ValueError("city 不能包含换行或制表符")
        if not self.city.strip():
            raise ValueError("city 不能为空白")
        return self


# ---------------------------------------------------------------------------
# Output Schema：业务系统 -> Agent
# ---------------------------------------------------------------------------


# Output Schema 全部用嵌套模型而不是裸 dict：返回形状由契约固定下来，
# 下游既不用猜字段名，也不会因为 handler 多塞一个字段就被静默当成合法结果。
class CurrentWeather(StrictModel):
    observed_at: str
    temperature: float
    feels_like: float
    humidity: int
    wind_speed: float
    precipitation_probability: int
    weather_code: int
    condition: str
    icon: str


class HourlyPoint(StrictModel):
    time: str
    temperature: float
    precipitation_probability: int
    weather_code: int
    condition: str


class DailyPoint(StrictModel):
    date: str
    temp_max: float
    temp_min: float
    precipitation_probability: int
    weather_code: int
    condition: str
    icon: str


# 顶层输出再包一层元信息（城市、时区、单位、数据来源）：
# 只回一堆数字的话，模型既不知道单位，也不知道数据到底属于哪座城市。
class WeatherQueryOutput(StrictModel):
    city: str
    region: str
    country: str
    timezone: str
    latitude: float
    longitude: float
    unit: Literal["celsius", "fahrenheit"]
    current: CurrentWeather
    hourly: list[HourlyPoint]
    daily: list[DailyPoint]
    source: Literal["open-meteo", "fixture"]
    fetched_at: str


# ---------------------------------------------------------------------------
# Error Schema：失败 -> 下一轮决策
# ---------------------------------------------------------------------------


# 错误码是"给程序看"的稳定枚举，message 才是"给人看"的自由文本，两者不能混用：
# Runtime 靠 code 决定是否重试，靠 message/hint 让模型知道下一步该换个做法还是收手。
class ToolErrorCode(str, Enum):
    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
    NOT_FOUND = "NOT_FOUND"
    TIMEOUT = "TIMEOUT"
    UPSTREAM_ERROR = "UPSTREAM_ERROR"
    INVALID_OUTPUT = "INVALID_OUTPUT"
    TOOL_NOT_FOUND = "TOOL_NOT_FOUND"


# 可重试白名单刻意用"列出"而不是"排除"：将来新增的错误码默认不可重试，
# 于是"把参数错误重放多次"这类误重试的风险默认是关闭的。
#: 只有瞬时故障才允许 Runtime 用同样的参数重试；权限与参数错误绝不重试。
RETRYABLE_CODES = frozenset({ToolErrorCode.TIMEOUT, ToolErrorCode.UPSTREAM_ERROR})


# Error Schema：失败同样是一等公民的数据结构，必须可序列化进 Tool Result。
# 用 BaseModel 而非异常类，是因为它要跨"Runtime -> 模型"的边界走 JSON。
class ToolError(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: ToolErrorCode
    message: str
    retryable: bool
    hint: str | None = None

    @classmethod
    def of(
        cls,
        code: ToolErrorCode,
        message: str,
        hint: str | None = None,
        retryable: bool | None = None,
    ) -> "ToolError":
        # retryable 不传就按错误码推导，保证"错误码"和"是否可重试"永远同一口径。
        return cls(
            code=code,
            message=message,
            retryable=code in RETRYABLE_CODES if retryable is None else retryable,
            hint=hint,
        )


# 异常只在进程内充当信号：它让 handler 能用 raise 的方式带着结构化信息失败，
# 一旦越过边界就必须转成 ToolError，模型永远看不到 Python 栈。
class ToolFailure(Exception):
    """handler / 数据源内部抛出的结构化失败。

    ToolError 只是可序列化的协议对象，不是异常；Runtime 捕获 ToolFailure 后
    统一转成带 tool_call_id 的 Tool Result。
    """

    def __init__(self, error: ToolError) -> None:
        super().__init__(error.message)
        self.error = error

    @classmethod
    def of(
        cls,
        code: ToolErrorCode,
        message: str,
        hint: str | None = None,
        retryable: bool | None = None,
    ) -> "ToolFailure":
        return cls(ToolError.of(code, message, hint, retryable))


# ---------------------------------------------------------------------------
# ToolCall / ToolResult：模型提议与 Runtime 回写
# ---------------------------------------------------------------------------


# 模型提出的东西一律当作"候选动作"：id 由模型生成，arguments 还是裸字符串。
# 这层刻意不做解析，把"解析 + 校验"全部留给 Runtime 单点完成，避免两处口径不一致。
@dataclass(frozen=True)
class ToolCall:
    """模型提出的候选动作。id 用于把结果和调用绑定，arguments 是未经校验的 JSON 字符串。"""

    id: str
    name: str
    arguments: str

    def parse_arguments(self) -> dict[str, Any]:
        """仅做"是不是合法 JSON 对象"的语法解析，不做业务校验。"""
        # 空字符串兜底成 {}：不少模型会省略无参工具的 arguments 字段。
        try:
            payload = json.loads(self.arguments or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError(f"arguments 不是合法 JSON：{exc.msg}") from exc
        if not isinstance(payload, dict):
            raise ValueError("arguments 必须是 JSON 对象")
        return payload


# 回写模型的消息只把"协议要求的四要素"塞进 content，
# ok / duration_ms / error 留作应用侧观测字段，不污染模型上下文。
@dataclass(frozen=True)
class ToolResultMessage:
    """写回模型的消息。tool_call_id 必须与原调用完全一致，无论成功还是失败。"""

    tool_call_id: str
    name: str
    ok: bool
    content: str
    duration_ms: float
    error: ToolError | None = None

    def to_message(self) -> dict[str, Any]:
        return {
            "role": "tool",
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "content": self.content,
        }


# ---------------------------------------------------------------------------
# 工具定义与装配（应用侧，模型不可见）
# ---------------------------------------------------------------------------


# 风险等级驱动"是否需要人工审批"，是与权限并列的第二道闸门：
# 权限回答"你能不能调"，风险回答"这一次调用要不要人再看一眼"。
class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


# ToolDefinition 是"可外发部分 + 服务端策略"的合集：
# 前四个字段允许外发，其余（权限、风险、超时、幂等性、重试次数）只留在应用侧。
@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    input_model: type[StrictModel]
    output_model: type[StrictModel]
    permission: str
    risk: RiskLevel
    timeout_s: float
    idempotent: bool
    max_attempts: int = 1

    # 唯一流向模型的出口：schema 只由 Input Schema 生成，绝不掺入任何策略字段。
    def to_model_tool(self) -> dict[str, Any]:
        """只输出模型选择工具所需的三样东西：name、description、parameters。"""
        schema = self.input_model.model_json_schema()
        # 去掉 pydantic 自动补的 title，减少与语义无关的噪音，也省模型上下文预算。
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }

    # 给管理台/开发者看的完整视图：连策略字段和 Output Schema 一起给，模型拿不到这一份。
    def to_public_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "permission": self.permission,
            "risk": self.risk.value,
            "timeout_s": self.timeout_s,
            "idempotent": self.idempotent,
            "max_attempts": self.max_attempts,
            "input_schema": self.input_model.model_json_schema(),
            "output_schema": self.output_model.model_json_schema(),
        }


# handler 签名固定为（已校验的参数, 可信上下文）-> 待校验的输出模型：
# 参数过了 Input Schema 才算数，身份只从 ctx 取，handler 因此没有"越权"的口子。
Handler = Callable[[Any, "ExecutionContext"], Awaitable[StrictModel]]


# 定义与实现刻意拆成两个字段：handler 不写在 ToolDefinition 里，
# 于是 to_model_tool() 的返回值天然不可能带上可执行代码。
@dataclass(frozen=True)
class AgentTool:
    """Runtime 可执行的工具：定义 + 私有 handler。handler 永远不会发给模型。"""

    definition: ToolDefinition
    handler: Handler


# 可信上下文的唯一来源是服务端身份（登录态或服务间凭证），
# 正因如此它不出现在任何 Input Schema 里：模型根本没有字段可以伪造成 user_id。
@dataclass(frozen=True)
class ExecutionContext:
    """可信上下文：由登录态或服务间身份生成，模型不能填写。"""

    user_id: str
    role: str
    tenant: str
    permissions: frozenset[str]
    trace_id: str
    source: Literal["web", "cli", "model", "test"] = "web"
    approvals: frozenset[str] = frozenset()


# 角色到权限的换算只发生在服务端查表这一步，ctx.permissions 是查表结果，
# 于是"模型声称自己是 admin"这类注入在执行层根本没有着力点。
#: 角色到权限的映射放在服务端，不来自模型参数。
ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    "viewer": frozenset({"weather:read"}),
    "analyst": frozenset({"weather:read", "weather:export"}),
    "admin": frozenset({"weather:read", "weather:export", "weather:admin"}),
    "guest": frozenset(),
}


# 唯一的上下文构造入口：permissions 只能由 role 推导，调用方没有参数可以直接塞权限。
# 未知角色按空权限处理（默认拒绝），这样拼错角色名只会"调不动"，不会"全放行"。
def build_context(
    user_id: str,
    role: str,
    trace_id: str,
    source: Literal["web", "cli", "model", "test"] = "web",
    tenant: str = "default",
    approvals: frozenset[str] = frozenset(),
) -> ExecutionContext:
    return ExecutionContext(
        user_id=user_id,
        role=role,
        tenant=tenant,
        permissions=ROLE_PERMISSIONS.get(role, frozenset()),
        trace_id=trace_id,
        source=source,
        approvals=approvals,
    )


# pydantic 的原始报错又长又结构化，这里压成"字段: 原因"的短句，
# 因为它最终会经 Tool Result 回到模型上下文，太长只会挤占上下文预算。
def format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    # 只取前 5 条：多数错误是同一根因的连锁反应，全量回传既费 token 又没有新信息。
    for err in exc.errors()[:5]:
        location = ".".join(str(item) for item in err["loc"]) or "<root>"
        parts.append(f"{location}: {err['msg']}")
    return "；".join(parts)

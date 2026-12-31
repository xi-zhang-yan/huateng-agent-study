"""get_weather 工具装配：Schema + 权限 + 风险 + 私有 handler。"""

# 本文件是「装配层」，夹在数据层与 Runtime 之间：
#   Runtime 只认 AgentTool（definition + handler）；模型只认 definition 导出的那份 JSON Schema。
# 所以这里同时写了三样东西：给模型看的说明、给 Runtime 用的风控参数、只在本进程内用的 handler。

from __future__ import annotations

from .contracts import (
    AgentTool,
    ExecutionContext,
    RiskLevel,
    ToolDefinition,
    WeatherQueryInput,
    WeatherQueryOutput,
)
from .data_source import WeatherService, weather_service_from_env

# 进程级单例：整个服务共用同一个数据源对象，地理编码缓存才能跨请求复用。
_service: WeatherService = weather_service_from_env()


# 读取当前数据源的只读入口，给健康检查、调试脚本这类「只想看一眼」的场景用。
def get_weather_service() -> WeatherService:
    return _service


# 替换数据源的唯一入口：CLI 想强制离线、测试想注入假数据，都从这里换实现，
# 而不是让每个调用方各自判断该走哪条分支。用 global 是刻意的——依赖只有一个，不值得为它建容器。
def configure_weather_service(service: WeatherService) -> None:
    """便于 CLI / 测试替换数据源（例如强制 fixture）。"""
    global _service
    _service = service


# handler 的纪律：只读、幂等，失败时抛 ToolFailure 而不是裸异常。
# 裸异常会被 Runtime 归一化成 UPSTREAM_ERROR，只剩一句 message，没有可执行的 hint；
# 抛 ToolFailure 才能把 code / hint / retryable 一起交给模型，让它知道该重试还是该问用户。
async def query_weather(
    params: WeatherQueryInput, ctx: ExecutionContext
) -> WeatherQueryOutput:
    """只读业务实现：参数已由 Runtime 按 Input Schema 校验，这里不再相信原始 JSON。"""
    return await _service.query(params)


# 工具的完整契约，四项各对应一个工程问题：
#   input/output 两个 Schema -> 进出都能校验，模型无法自造字段、也无法收到脏数据；
#   permission + risk 由服务端决定谁能调、要不要人工确认；timeout_s + max_attempts 给上游抖动
#   设好时间与重试上限；idempotent=True 表示只读重试没有副作用，Runtime 才敢在预算内重试。
WEATHER_TOOL = AgentTool(
    definition=ToolDefinition(
        name="get_weather",
        description=(
            "查询指定城市的实时天气与未来 1-7 天预报，返回当前温度、体感温度、湿度、风速、"
            "逐小时温度与降水概率、每日最高最低温。只读取天气数据，不能修改任何账户、订单或设备状态。"
            "当用户询问天气、气温、是否下雨、穿衣或出行建议时使用；需要用户所在城市时先询问城市名。"
        ),
        input_model=WeatherQueryInput,
        output_model=WeatherQueryOutput,
        permission="weather:read",
        risk=RiskLevel.LOW,
        timeout_s=8.0,
        idempotent=True,
        max_attempts=2,
    ),
    handler=query_weather,
)

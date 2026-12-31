# 包的对外门面：调用方（server / cli / 测试）只从这里取组件，不直接深入内部模块，
# 这样以后调整文件划分时，外部导入路径不会跟着碎掉。
"""天气工具 + Tool Runtime 演示包。"""

# 契约层：模型可见的 ToolDefinition、可信的 ExecutionContext、三份 Schema 与错误类型，
# 全部是"形状"，不含任何业务逻辑，所以可以被任何一层安全引用。
from .contracts import (
    AgentTool,
    ExecutionContext,
    RiskLevel,
    ToolCall,
    ToolDefinition,
    ToolError,
    ToolErrorCode,
    ToolFailure,
    WeatherQueryInput,
    WeatherQueryOutput,
    build_context,
)
# 执行层：注册表、唯一执行入口、Trace 与 Audit 存储。
from .runtime import AuditLog, ToolRegistry, ToolRuntime, TraceStore
# 业务装配：具体工具及其数据源单例，换业务只需替换这一行。
from .weather_tool import WEATHER_TOOL, configure_weather_service, get_weather_service

# 显式声明导出清单：让 `from weather_agent import *` 与 IDE 补全保持可预期，
# 也避免内部辅助函数被误当成公共 API 使用。
__all__ = [
    "AgentTool",
    "AuditLog",
    "ExecutionContext",
    "RiskLevel",
    "ToolCall",
    "ToolDefinition",
    "ToolError",
    "ToolErrorCode",
    "ToolFailure",
    "ToolRegistry",
    "ToolRuntime",
    "TraceStore",
    "WEATHER_TOOL",
    "WeatherQueryInput",
    "WeatherQueryOutput",
    "build_context",
    "configure_weather_service",
    "get_weather_service",
]

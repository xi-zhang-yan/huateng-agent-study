# 本文件是适配器这一层的"总装配台"，在网关链路里负责最后一跳的选择：
# 配置里写了 provider 名字，这里把它变成某个具体适配器实例，交给服务层调用。
# 设计取舍：用一张 name -> 类的注册表，而不是在工厂函数里写 if/elif 长链。
# 前者的好处是新增厂商不用改工厂逻辑，甚至可以由插件在运行时调用 register_adapter 追加；
# 后者每加一家就要动一次核心文件，很容易顺手写错分支顺序。
# 别名表则解决"同一个厂商在配置里有一堆叫法"的现实问题，避免拼写差异导致启动失败。
"""厂商适配器注册表与统一入口。

用法：
    adapter = create_adapter("deepseek", api_key=key)
    result = await adapter.complete(request)

    async for chunk in adapter.stream(request):
        ...

新增厂商时只需实现 BaseAdapter 并用 register_adapter 登记。
"""

from __future__ import annotations

from typing import Any

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.base import (
    AdapterError,
    BaseAdapter,
    ChatRequest,
    ChatResponse,
    StreamChunk,
    Usage,
)
from app.adapters.gemini import GeminiAdapter
from app.adapters.ollama import OllamaAdapter
from app.adapters.openai import OpenAIAdapter
from app.adapters.openai_compatible import (
    ArkAdapter,
    AzureOpenAIAdapter,
    DeepSeekAdapter,
    MoonshotAdapter,
    OpenAICompatibleAdapter,
    QwenAdapter,
    ZhipuAdapter,
)

# 注册表在导入时一次性建好：键取各类自己的 name 属性，
# 这样"名字"只在一处定义，不会出现注册表里的名字和类里的 name 不一致。
_ADAPTERS: dict[str, type[BaseAdapter]] = {
    cls.name: cls
    for cls in (
        OpenAIAdapter,
        OpenAICompatibleAdapter,
        AzureOpenAIAdapter,
        AnthropicAdapter,
        GeminiAdapter,
        OllamaAdapter,
        DeepSeekAdapter,
        QwenAdapter,
        ZhipuAdapter,
        MoonshotAdapter,
        ArkAdapter,
    )
}

# 配置里常见的同义写法统一映射到规范名。
# 注意这里只做"名字归一"，不改变行为：local 和 ollama 指向同一个适配器，
# 用户写哪个都能跑起来，少一类"配置没错但就是不生效"的排查成本。
_ALIASES = {
    "openai_compatible": "openai-compatible",
    "dashscope": "qwen",
    "bailian": "qwen",
    "aliyun": "qwen",
    "google": "gemini",
    "claude": "anthropic",
    "azure": "azure_openai",
    "ark": "ark",
    "doubao": "ark",
    "local": "ollama",
    "vllm": "openai-compatible",
}

__all__ = [
    "AdapterError",
    "BaseAdapter",
    "ChatRequest",
    "ChatResponse",
    "StreamChunk",
    "Usage",
    "available_adapters",
    "create_adapter",
    "register_adapter",
]


# 供外部（含插件或测试）在运行时追加适配器，注册表是模块级字典，改一次全局生效。
def register_adapter(name: str, adapter_cls: type[BaseAdapter]) -> None:
    """登记（或覆盖）一个适配器，供配置按名字实例化。"""

    _ADAPTERS[name] = adapter_cls


# 返回排序后的名字列表，用于启动时打印能力清单或给配置校验提供可选项。
def available_adapters() -> list[str]:
    return sorted(_ADAPTERS)


# 工厂函数：名字 -> 实例。先过别名表再查注册表，两步都不命中就报错。
# 错误用 AdapterError(400) 而不是 KeyError：这是配置写错，属于客户端可修正的问题，
# 应该在网关的错误协议里表达出来，而不是变成服务端 500。
# 注意 base_url 传空时不要在这里填空串，交给适配器决定默认值，工厂不需要知道各家地址。
def create_adapter(provider: str, *, api_key: str = "", base_url: str | None = None, **kwargs: Any) -> BaseAdapter:
    """按厂商名创建适配器；base_url 为空时使用该适配器的默认地址。"""

    # 先归一化名字：_ALIASES 里没有的就按原样查，允许自定义注册名直接生效。
    name = _ALIASES.get(provider, provider)
    adapter_cls = _ADAPTERS.get(name)
    if adapter_cls is None:
        raise AdapterError(400, "unsupported_provider", f"不支持的厂商: {provider}")
    # **kwargs 透传下去，用于注入超时或自定义 client，工厂本身不关心这些参数。
    return adapter_cls(api_key=api_key, base_url=base_url, **kwargs)

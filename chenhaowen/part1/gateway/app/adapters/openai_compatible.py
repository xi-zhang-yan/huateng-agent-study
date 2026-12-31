"""OpenAI 兼容协议的国内厂商适配器。

这些厂商的请求/响应结构与 OpenAI 一致，因此只覆盖默认地址（个别再补请求头），
复用 OpenAIAdapter 的完整收发与解析逻辑。
"""

# 教学导读：这个文件几乎没有协议代码，全是"配置型适配器"。
# 只要厂商自称 OpenAI 兼容，差异就只剩三处，且都能用覆盖常量或方法表达：
# 1) 地址：base_url 不同，注意各家版本尾巴（/v1、/v4、/api/v3、/compatible-mode/v1）不能照抄；
# 2) 能力：是否支持严格 json_schema、是否接受 stream_options，用类属性开关自动降级；
# 3) 鉴权与路径：少数厂商（如 Azure）把模型名放进 URL、把 Bearer 换成 api-key 头。
# 继承而不复制代码的收益很直接：修一次响应解析，下面七家同时受益。

from __future__ import annotations

from app.adapters.openai import OpenAIAdapter


# 通用兼容层：默认地址指向本地 vLLM 常用的 8000 端口，覆盖自建与三方聚合服务。
class OpenAICompatibleAdapter(OpenAIAdapter):
    """自建或三方 OpenAI 兼容服务（vLLM、OpenRouter 等）的通用适配器。"""

    name = "openai-compatible"
    default_base_url = "http://localhost:8000/v1"


# DeepSeek 的两个开关很典型：它认 OpenAI 的字段名，但不认 OpenAI 的新能力。
# 关掉 json_schema_supported 后 response_format 会退化成 json_object；
# 关掉 stream_usage_supported 后请求体不再带 stream_options，否则会被判参数非法。
class DeepSeekAdapter(OpenAICompatibleAdapter):
    """DeepSeek 官方接口；流式 delta 中可能带 reasoning_content。"""

    name = "deepseek"
    default_base_url = "https://api.deepseek.com/v1"
    # 只支持 JSON 模式，不接受带 schema 的严格模式。
    json_schema_supported = False
    # 不接受 stream_options，用量由末块自带或干脆不返回。
    stream_usage_supported = False


# 百炼的兼容模式路径必须带 /compatible-mode，漏掉会打到 DashScope 原生协议上。
class QwenAdapter(OpenAICompatibleAdapter):
    """阿里云百炼（DashScope）的 OpenAI 兼容模式。"""

    name = "qwen"
    default_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    json_schema_supported = False
    stream_usage_supported = False


# 智谱的版本尾巴是 /api/paas/v4，不是常见的 /v1，地址抄错直接 404。
class ZhipuAdapter(OpenAICompatibleAdapter):
    """智谱 GLM 开放平台。"""

    name = "zhipu"
    default_base_url = "https://open.bigmodel.cn/api/paas/v4"
    json_schema_supported = False
    stream_usage_supported = False


# Kimi 走标准 /v1；上下文窗口与 temperature 值域按模型不同，能力以文档为准。
class MoonshotAdapter(OpenAICompatibleAdapter):
    """月之暗面 Kimi 开放平台。"""

    name = "moonshot"
    default_base_url = "https://api.moonshot.cn/v1"
    json_schema_supported = False
    stream_usage_supported = False


# 方舟兼容层的版本是 /api/v3；model 通常填推理接入点，而不是模型族名。
class ArkAdapter(OpenAICompatibleAdapter):
    """火山引擎方舟（豆包）模型服务。"""

    name = "ark"
    default_base_url = "https://ark.cn-beijing.volces.com/api/v3"
    json_schema_supported = False
    stream_usage_supported = False


# Azure 是唯一需要改 URL 与鉴权头的兼容厂商，正好演示"何时该覆盖方法而不是改常量"：
# 它的请求路径里嵌了部署名与版本号，光换 base_url 表达不出来，只能重写 url()。
class AzureOpenAIAdapter(OpenAICompatibleAdapter):
    """Azure OpenAI：模型名放在路径里，鉴权用 api-key 头而不是 Bearer。"""

    name = "azure_openai"
    default_base_url = "https://example.openai.azure.com"

    # api_version 用构造参数注入并存下来，默认值钉一个稳定版本，避免上游滚动升级。
    def __init__(self, api_key: str = "", base_url: str | None = None, *, api_version: str = "2024-10-21", **kwargs) -> None:
        super().__init__(api_key, base_url, **kwargs)
        self.api_version = api_version

    # 整段重写 URL：没有直连的 /chat/completions，路径是部署名 + 固定后缀，
    # 版本号则作为 api-version 查询参数，缺了任一环都会 404。
    def url(self, request, stream: bool) -> str:
        return f"{self.base_url}/openai/deployments/{request.model}/chat/completions?api-version={self.api_version}"

    # 鉴权头由 Authorization: Bearer 换成 api-key，这是与 OpenAI 最大的形状差异。
    def headers(self) -> dict[str, str]:
        return {"api-key": self.api_key}

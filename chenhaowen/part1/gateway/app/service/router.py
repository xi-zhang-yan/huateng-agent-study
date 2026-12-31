"""模型路由：按对外模型名给出候选顺序（主模型 + 备用链）。"""

# 【职责】把"对外模型名"翻译成一组按优先级排好的 ModelConfig，交给上层依次尝试。
# 【边界】不发网络请求、不做重试与降级：本模块只回答"下一步该问谁"，
#        真正的切换时机在 service/gateway.py，路由不感知任何厂商协议。
# 【为什么】对外是 OpenAI 兼容协议，但内部不能直接拿 OpenAI 的响应模型当内部模型：
#        它装不下思维链、工具调用差异、"上游没给用量"这些真实情况。所以这里只挑
#        ModelConfig，字段含义交给各适配器解释，路由层完全不参与协议转换。

from __future__ import annotations

from app.adapters import AdapterError
from app.config import ModelConfig, Settings


# Router 只依赖 Settings，因此选路逻辑可以脱离网络单独测试：
# 新增一家厂商、换一套协议，都不需要改动这个文件。
class Router:
    """只负责"选哪个模型"，不关心具体厂商协议；备用链来自配置。"""

    # 直接持有配置引用即可，无需深拷贝：Settings 是 frozen 模型，运行期不会被就地改写。
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    # 返回整条候选链而不是单个模型：因为"选哪个"和"选中的不可用怎么办"是同一个问题，
    # 一次给全，调用方就不必为了备用模型再回头问第二次。
    def candidates(self, model: str) -> list[ModelConfig]:
        """返回该模型的首选与备用模型；未登记时抛 404。"""

        primary = self.settings.models.get(model)
        if primary is None:
            # 未登记的模型名是调用方输入错误（OpenAI 协议同样回 404 model_not_found），
            # 用 5xx 会让客户端持续重试一个永远不可能成功的请求。
            raise AdapterError(404, "model_not_found", f"未登记的模型: {model}")
        result = [primary]
        seen = {primary.name}
        for name in self.settings.fallbacks.get(model, []):
            target = self.settings.models.get(name)
            # 备用链里引用了不存在的模型名时静默跳过：单个配置笔误不该连累主模型的可用性。
            if target is not None and name not in seen:
                result.append(target)
                seen.add(name)
        return result

    # 只取首选模型的厂商，用于日志与统计打标；选路本身不依赖它的返回值。
    def provider_of(self, model: str) -> str:
        return self.candidates(model)[0].provider

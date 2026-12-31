"""配置加载：优先读 gateway.yaml，缺失时回退 gateway.example.yaml。"""

# 【职责】把 YAML + 环境变量变成一个不可变的 Settings 对象，供网关读取。
# 【边界】只做"读取 + 展开 + 校验"，不做连通性测试、不写默认厂商、不做热更新：
#        配置改了要重启，因为进程内已经按旧配置建好了适配器与连接池。
# 【为什么全部 frozen】配置在运行期被就地修改，会让不同请求看到不同配置，
#        这类问题极难复现；宁可重启，也不给运行期留一个可变的配置口子。

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

PROJECT_DIR = Path(__file__).resolve().parent.parent
# 真实配置在前、示例配置在后：仓库里提交含密钥的 gateway.yaml 会直接泄漏，
# 所以约定真实文件不入库，只提交 example 保证新人能一键跑起来。
CONFIG_FILES = ("gateway.yaml", "gateway.example.yaml")
# 只认 ${大写环境变量名}，避免误伤正文里其它花括号写法，也顺便挡住非法变量名。
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


# 字段组说明：name 是配置里的键，也是 models 里 provider 引用的目标；
# adapter 决定用哪套协议实现，允许与厂商名不同（如 doubao 走 ark）；
# api_key 一般写成 ${ENV} 由环境注入；base_url 与 api_version 用于覆盖默认端点与前缀，
# 留空即使用适配器内置的默认值（代理、私有化部署、Azure 的版本号都靠这三个字段表达）。
class ProviderConfig(BaseModel):
    """一个上游厂商；adapter 决定使用哪个协议实现。"""

    model_config = ConfigDict(frozen=True)

    name: str
    adapter: str
    api_key: str = ""
    base_url: str | None = None
    api_version: str | None = None


# 为什么把"对外模型名"和"上游 model"拆成两个字段：对外名字是给调用方的稳定契约，
# 上游 ID 会随厂商升级、区域、版本变化；拆开后换版本只改配置，客户端完全无感。
# 这也是"OpenAI 兼容协议不能直接当内部模型"的落地方式：名字稳定，映射可变。
class ModelConfig(BaseModel):
    """对外模型名到上游真实模型 ID 的映射。"""

    model_config = ConfigDict(frozen=True)

    name: str
    provider: str
    model: str


# 字段组说明：providers 是"怎么连上游"，models 是"对外名字映射到哪个上游 ID"，
# fallbacks 是"主模型不可用时按序尝试谁"，timeout 是单次上游调用的超时（秒），
# max_steps 是 Agent 循环的最大轮数（防止模型无限自我循环烧配额）。
class Settings(BaseModel):
    """整份网关配置；字段类型由 Pydantic 在加载时校验。"""

    model_config = ConfigDict(frozen=True)

    providers: dict[str, ProviderConfig]
    models: dict[str, ModelConfig]
    # 备用链：模型名 -> 备用模型名列表，主模型不可用时按序切换。
    # 默认给空 dict 而不是 None：调用方总能直接遍历，不必在每个使用点判空。
    fallbacks: dict[str, list[str]] = {}
    timeout: float = Field(default=60.0, gt=0)
    max_steps: int = Field(default=6, ge=1)
    # 调用方 Key 只用于验证请求，不与上游厂商 Key 混用；空列表保留本地开发模式。
    # 通过 gateway.yaml 的 server.api_keys 加载，Settings 固化后所有请求使用同一份配置。
    api_keys: tuple[str, ...] = ()


# 递归遍历是必要的：api_key 往往嵌在 providers -> 某厂商 -> api_key 三层之下，
# 只替换顶层字符串会漏掉真正敏感的那一层。
# 未设置的环境变量替换为空串而不是保留占位符：把 ${X} 原样发给上游，报错信息会指向
# "鉴权失败"这种误导性结论；空串能让"忘了配"在调用时立刻显形。
def expand_env(value: Any) -> Any:
    """把 ${ENV_VAR} 替换成环境变量；未设置时替换为空串。"""

    if isinstance(value, str):
        return _ENV_PATTERN.sub(lambda match: os.environ.get(match.group(1), ""), value)
    if isinstance(value, dict):
        return {key: expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_env(item) for item in value]
    return value


def load_settings(path: str | Path | None = None) -> Settings:
    """读取并解析配置；配置文件里的敏感信息通过环境变量注入。"""

    if path is None:
        # 按 CONFIG_FILES 的顺序找第一个存在的文件；两个都没有就直接失败，
        # 不做"内置默认配置"的幻想——没有厂商与模型的网关启动起来也没有意义。
        for name in CONFIG_FILES:
            candidate = PROJECT_DIR / name
            if candidate.exists():
                path = candidate
                break
        if path is None:
            raise FileNotFoundError(f"在 {PROJECT_DIR} 下找不到 {' / '.join(CONFIG_FILES)}")

    # 顺序很重要：先 expand_env 再交给 Pydantic。反过来会拿 "${DEEPSEEK_KEY}" 这个
    # 字面量去做校验，等于校验了个空。yaml 读到空文件时 safe_load 返回 None，这里兜成 {}。
    data = expand_env(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    providers = {
        name: ProviderConfig(
            name=name,
            # adapter 缺省时退回配置键本身，这样多数厂商只写一行配置也能用。
            adapter=raw.get("adapter") or name,
            api_key=raw.get("api_key") or "",
            # 空串统一收成 None：否则 "" 会被当成一个合法的 base_url 或版本号发出去，
            # 报错会出现在上游而看不出是配置留空导致的。
            base_url=raw.get("base_url") or None,
            api_version=raw.get("api_version") or None,
        )
        for name, raw in (data.get("providers") or {}).items()
    }
    models = {
        # 以 item["name"] 为键：对外模型名既是路由入口，也是去重依据，
        # 重复写同名模型时后写的会静默覆盖前者（宁可覆盖，也不要两份互相矛盾的路由）。
        item["name"]: ModelConfig(name=item["name"], provider=item["provider"], model=item["model"])
        for item in data.get("models") or ()
    }
    return Settings(
        providers=providers,
        models=models,
        # list(chain) 复制一份：yaml 里的对象是可变列表，转成新列表可防止
        # 后续有人拿到 Settings 后又把原来的数据结构改掉，破坏"配置不可变"的约定。
        fallbacks={name: list(chain) for name, chain in (data.get("fallbacks") or {}).items()},
        # 只在字段缺失/null 时使用默认值；显式写 0 会交给 Field 校验并报配置错误。
        timeout=60.0 if data.get("timeout") is None else data["timeout"],
        max_steps=6 if data.get("max_steps") is None else data["max_steps"],
        # tuple 防止请求运行期间改动 Key 列表；服务重启后才应用配置变更。
        api_keys=tuple((data.get("server") or {}).get("api_keys") or ()),
    )

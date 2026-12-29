"""配置中心：从 YAML 动态加载，支持 ${ENV} 环境变量注入。"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    id: str
    type: str = "llm"                      # llm | multimodal | embedding
    provider: str = "openai_compatible"    # openai_compatible | mock | ...
    base_url: str
    api_key: str = ""
    model: str
    capabilities: list[str] = Field(default_factory=list)
    priority: int = 0
    timeout: float = 60.0
    max_retries: int = 2
    limits: dict[str, int] = Field(default_factory=dict)
    headers: dict[str, str] = Field(default_factory=dict)


class StorageConfig(BaseModel):
    backend: str = "sqlite"
    sqlite_url: str = "sqlite+aiosqlite:///./data/gateway.db"
    mysql_url: str = ""
    event_window: int = 2000


class TracingConfig(BaseModel):
    enabled: bool = True
    service_name: str = "agent-gateway"
    sample_ratio: float = 1.0


class GatewayConfig(BaseModel):
    server: dict[str, Any] = Field(default_factory=lambda: {"host": "0.0.0.0", "port": 8000})
    storage: StorageConfig = Field(default_factory=StorageConfig)
    tracing: TracingConfig = Field(default_factory=TracingConfig)
    models: list[ModelConfig] = Field(default_factory=list)
    routing: dict[str, Any] = Field(default_factory=dict)
    retry: dict[str, Any] = Field(default_factory=dict)
    prompts: dict[str, Any] = Field(default_factory=dict)


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand(value: Any) -> Any:
    """递归将 ${VAR} 替换为环境变量值。敏感信息不会被写入日志。"""
    if isinstance(value, str):
        return _ENV_PATTERN.sub(lambda m: os.getenv(m.group(1), ""), value)
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    return value


def mask_sensitive(cfg: GatewayConfig) -> dict[str, Any]:
    """生成脱敏后的配置快照（用于持久化/展示），API Key 仅保留后 4 位。"""
    data = cfg.model_dump()
    for m in data.get("models", []):
        if m.get("api_key"):
            m["api_key"] = "***" + m["api_key"][-4:]
    return data


@lru_cache(maxsize=8)
def load_config(path: str = "config/gateway.yaml") -> GatewayConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return GatewayConfig.model_validate(_expand(raw))

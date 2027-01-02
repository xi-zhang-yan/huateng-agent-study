"""集中读取环境变量；其他模块禁止直接访问 os.environ。"""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    db_path: str
    max_agent_steps: int

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_api_key)


def load_settings() -> Settings:
    return Settings(
        llm_base_url=os.getenv("ORDER_AGENT_LLM_BASE_URL", "https://api.deepseek.com/v1").rstrip("/"),
        llm_api_key=os.getenv("ORDER_AGENT_LLM_API_KEY", "").strip(),
        llm_model=os.getenv("ORDER_AGENT_LLM_MODEL", "deepseek-chat").strip(),
        db_path=os.getenv("ORDER_AGENT_DB_PATH", "order_agent.db").strip(),
        max_agent_steps=int(os.getenv("ORDER_AGENT_MAX_STEPS", "5")),
    )

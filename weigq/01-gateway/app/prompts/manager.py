"""系统提示词模板管理：外部文件 + Jinja2 变量替换 + 动态注入。"""
from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined, TemplateNotFound


class PromptManager:
    def __init__(self, config: dict):
        self.dir = Path(config.get("dir", "./config/prompts"))
        self.default = config.get("default_template", "system_default")
        self.templates: dict[str, dict] = config.get("templates", {}) or {}
        self.env = Environment(
            loader=FileSystemLoader(str(self.dir)),
            undefined=StrictUndefined,
            autoescape=False,
        )

    def render(self, name: str | None = None, variables: dict | None = None) -> str:
        name = name or self.default
        meta = self.templates.get(name)
        if not meta:
            raise KeyError(f"template not registered: {name}")
        ctx = dict(meta.get("variables", {}) or {})
        ctx.update(variables or {})
        try:
            tpl = self.env.get_template(meta["file"])
        except TemplateNotFound as e:
            raise RuntimeError(f"prompt file missing: {meta['file']}") from e
        return tpl.render(**ctx).strip()

    def inject(self, messages: list[dict], name: str | None = None, variables: dict | None = None) -> tuple[list[dict], str | None]:
        """若首条已是 system，则不重复注入；否则在头部插入渲染后的 system 消息。"""
        try:
            rendered = self.render(name, variables)
        except Exception:
            return messages, None
        if messages and messages[0].get("role") == "system":
            messages = [dict(messages[0], content=rendered + "\n\n" + str(messages[0].get("content", "")))] + list(messages[1:])
        else:
            messages = [{"role": "system", "content": rendered}] + list(messages)
        return messages, name or self.default

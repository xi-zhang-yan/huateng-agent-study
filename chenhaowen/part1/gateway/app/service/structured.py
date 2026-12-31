"""模型结构化输出的统一定义。

所有需要"模型按固定结构回答"的场景都用这里的 schema 约束输出，
避免各厂商适配器各自定义格式。schema 采用 JSON Schema 写法，
OpenAI、Gemini 等厂商可直接复用，Anthropic 可用等价工具定义。

约定：
- action = search_docs 时，query 为检索语句，answer 为空；
- action = finish 时，answer 为最终回答，query 为空。
"""

# 【职责】定义"模型必须按此结构回答"的唯一契约，并给出与之等价的本地校验函数。
# 【边界】不生成提示词、不调用模型、不做修复：修复提示与次数上限在 service/agent.py，
#        这里只负责"判定这次输出合格与否"，是一个纯函数模块。
# 【为什么还要本地校验】各家厂商的 JSON 模式与工具调用只保证"语法上像 JSON"，
#        不保证 enum 取值、null 组合、多余字段这些语义约束，甚至会被服务端静默放宽；
#        把校验权收回到本地，才能保证下游拿到的结构在所有厂商上行为一致。

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

# required 与 additionalProperties 都写死，是因为两个方向都要拒绝：
# 字段少一个，调用方就得多写"可能不存在"的分支；字段多一个，说明模型在自己发明结构。
# 字段多一个少一个都要拒绝，下游才能只按一种形状写解析代码。
# 统一输出结构：模型必须返回且只返回这三个字段。
AGENT_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": ["search_docs", "finish"],
        },
        # 用 "string|null" 而不是"字段可选"：required 仍要求字段出现，
        # 于是"本次不适用"只有 null 一种表达，不会出现"缺失"和"为空"两种状态混用。
        "query": {"type": ["string", "null"]},
        "answer": {"type": ["string", "null"]},
    },
    "required": ["action", "query", "answer"],
    "additionalProperties": False,
}


# 为什么还要这份 Pydantic 镜像：schema 是"发给厂商的数据"，本进程没法直接用它做严格校验；
# 镜像模型才是本地二次校验的执行者。两边必须同步修改，否则会出现厂商放行、本地拒绝的裂缝。
class AgentOutput(BaseModel):
    """与 AGENT_OUTPUT_SCHEMA 一一对应的校验模型。

    用法：AgentOutput.model_validate_json(model_reply)，
    字段缺失、多余字段或 action 取值越界都会直接抛校验错误。
    """

    action: Literal["search_docs", "finish"]
    query: str | None
    answer: str | None

    # 与 schema 的 additionalProperties=false 对齐，多余字段直接报错。
    model_config = ConfigDict(extra="forbid")


# 返回错误列表而不是抛异常：这些错误要原样交给模型做一次定向修复，
# 列表便于拼成提示；空列表即"通过"，调用方据此决定是否继续主流程。
def validate_agent_output(text: str) -> list[str]:
    """校验模型输出，返回逐条错误说明；空列表表示通过。

    覆盖三类问题：
    - 字段缺失（required 未满足）；
    - 类型错误（不是 JSON、字段类型不符、多余字段）；
    - 组合冲突（action 与 query / answer 的取值矛盾）。
    """

    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        # 解析失败这里不做补救（剥离代码块、截取花括号之类）：任何补救都要再花一次模型调用，
        # 这类重试必须由上层按次数上限统一管，散落在校验函数里就会失控。
        return ["输出不是合法 JSON"]

    try:
        output = AgentOutput.model_validate(data)
    except ValidationError as exc:
        # 逐条给出"字段路径: 原因"，而不是一句笼统的"格式错误"：
        # 模型只有看到具体字段名，才可能在一次修复里改对。
        return [
            f"{'.'.join(str(part) for part in error['loc']) or 'root'}: {error['msg']}"
            for error in exc.errors()
        ]

    # 下面这段是"跨字段约束"：单看每个字段都合法，组合起来才矛盾。
    # JSON Schema 难以表达"action 为 A 时 B 必须为空"，只能在这里补上语义层校验。
    if output.action == "search_docs":
        if not output.query:
            return ["action 为 search_docs 时 query 不能为空"]
        if output.answer is not None:
            return ["action 为 search_docs 时 answer 必须为 null"]
    else:
        if not output.answer:
            return ["action 为 finish 时 answer 不能为空"]
        if output.query is not None:
            return ["action 为 finish 时 query 必须为 null"]
    # 走到这里说明三类问题都不存在，返回空列表即"校验通过"。
    return []

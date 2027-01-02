# order_agent 项目协作约定（agent.md）

> 本文件是本项目的“宪法”。任何人（包括 AI 编程助手）在本项目中新增或修改代码前，
> 必须先阅读并遵守本文件。需求尚未确定的部分用 🚧 标注，确定后请同步更新本文档。

---

## 1. 项目概述

**业务场景：** 🚧 待确认（电商下单 / 餐饮点单 / 企业工单 / 其他）

**一句话目标（North Star）：**
> 🚧 例：用户用自然语言描述需求，agent 能在 N 轮对话内完成一次合法下单并返回订单号。
> 后续所有功能都必须服务于这句话；不服务的功能先砍掉。

当前阶段：**P0 骨架已搭建**（可启动、可测试、无真实业务规则）。

---

## 2. 目录结构与模块边界

按**业务能力 / 变化原因**拆分，不按代码类型（models/views/controllers）拆分。

```
order_agent/
├── agent/          # 智能体核心：意图理解、对话编排、工具调度（变因：换模型 / 加策略）
│   ├── core.py     #   Agent 编排循环（tool calling loop）
│   └── prompts.py  #   系统提示词
├── tools/          # 工具层：暴露给模型的可调用能力（变因：新增/对接待办系统）
│   ├── registry.py #   工具注册表与统一调度（含参数校验与异常兜底）
│   └── order_tools.py # 下单 / 查单 / 列单工具
├── order/          # 订单领域：实体、业务校验、持久化（变因：业务规则调整）
│   ├── models.py
│   ├── repository.py
│   └── service.py
├── api/            # HTTP 接口层（变因：加端点 / 改协议）
│   ├── routes.py
│   └── schemas.py
├── infra/          # 基础设施：配置、模型客户端、日志（变因：换厂商 / 换数据库）
│   ├── config.py
│   ├── llm.py
│   └── logging.py
├── docs/plans/     # 设计文档（每个功能必须先有设计，再写代码）
├── tests/          # 测试（行为护栏）
├── main.py         # 装配入口（唯一创建对象、注入依赖的地方）
├── pyproject.toml
├── .env.example
└── .gitignore
```

**依赖方向（单向，禁止循环依赖）：**

```
api → agent → tools → order
infra 被各层调用，但不反向依赖业务
```

判定拆分是否合理：**改一个业务需求，是否尽量只动一个模块？** 若要追 5 个文件，说明拆错了。

---

## 3. 技术栈（已确认）

| 项 | 选型 | 说明 |
|---|---|---|
| 运行时 | Python 3.14 | 本机已装，`>=3.12` 声明 |
| Web 框架 | FastAPI + uvicorn | 与 part1 一致 |
| 模型接入 | OpenAI 兼容协议 | `base_url + api_key + model`，换厂商只改环境变量 |
| Agent 模式 | 原生 tool calling 循环 | 不引入 LangChain 等黑盒框架 |
| 存储 | SQLite（stdlib `sqlite3`） | 订单整体序列化为 JSON 存 `payload` 列，业务字段未定时免改表 |
| HTTP 客户端 | httpx | 异步调用大模型 |
| 测试 | pytest + `fastapi.testclient` | 不依赖真实 API Key |
| 前端 | 🚧 待定 | P0 先只做 API |
| 依赖管理 | venv + pip（`pyproject.toml`） | 本机未安装 uv |

---

## 4. 配置与密钥管理

- 所有密钥、外部地址、数据库路径统一走环境变量，**只在 `infra/config.py` 读取**，其他模块禁止直接 `os.environ`。
- **禁止**硬编码密钥、**禁止**写入日志、**禁止**下发到前端响应。
- 提供 `.env.example` 作为模板，真实 `.env` 不入库。
- 环境变量清单：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `ORDER_AGENT_LLM_BASE_URL` | `https://api.deepseek.com/v1` | OpenAI 兼容 base_url |
| `ORDER_AGENT_LLM_API_KEY` | 空 | 未配置时 `/api/chat` 返回 502 |
| `ORDER_AGENT_LLM_MODEL` | `deepseek-chat` | 模型 ID |
| `ORDER_AGENT_DB_PATH` | `order_agent.db` | SQLite 文件路径 |
| `ORDER_AGENT_MAX_STEPS` | `5` | 单轮对话最大推理步数 |

---

## 5. 编码铁律（AI 编程助手必读）

1. **先设计文档，后写代码。** 每个功能在 `docs/plans/` 下有对应说明（目标、输入输出、边界），代码实现必须能在文档中找到依据。
2. **一次只做一件事，且明确“不准动”的范围。** 改哪个文件、实现什么函数、不准碰哪些模块，必须在指令里说清；AI 不得顺手重构无关代码。
3. **新功能必须带测试。** 测试不仅验证正确性，更是锁定行为的护栏——没有测试的项目，迭代三次必崩。
4. **禁止跨层访问实现细节。** 只通过模块暴露的接口交互（如 `api` 只能调 `agent.run()`，不得直接操作 `order.repository`）。
5. **禁止到处复制粘贴。** 日志、配置、错误处理、外部客户端统一下沉到 `infra`，全项目共用一份。
6. **不留冗余。** 删掉无用注释、死代码、未使用 import；保持与现有代码风格一致。
7. **不引入未确认的新依赖。** 加新包前必须说明理由并确认。
8. **异常转换在边界做。** 领域层抛业务异常（如 `OrderValidationError`），`api` 层统一转 HTTP 状态码；不要在领域层 import fastapi。

---

## 6. 开发工作流

```
确定需求 → 写 docs/plans/ 设计文档 → 拆 P0/P1/P2 优先级
       → 先做 P0 端到端最小闭环 → 写测试 → 跑通
       → 再迭代 P1 → 每个里程碑结束做一次“体检”
```

**本地运行：**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
```

**里程碑体检清单：**

- [ ] 全部测试通过
- [ ] 无循环依赖、无跨层违规调用
- [ ] 无死代码 / 无用注释
- [ ] `docs/plans/` 与代码同步，无过期设计

---

## 7. 待确认需求清单

- [ ] **业务场景：** 电商下单 / 餐饮点单 / 企业工单 / 其他？
- [ ] **目标用户：** C 端消费者 / B 端客服 / 内部员工？
- [ ] **核心动作：** 下单 / 查单 / 取消 / 改单 / 状态通知？哪些是 P0？
- [ ] **商品数据来源：** 固定商品目录（带价格）/ 对接真实系统 / 用户自述价格？
- [ ] **是否需要前端页面？**
- [ ] **交付深度：** 个人练习 demo / 可演示 / 可交付？

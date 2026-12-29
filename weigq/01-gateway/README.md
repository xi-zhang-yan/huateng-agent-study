# Agent Gateway（基于 LangChain + LangGraph 的企业级 Agent 网关）

一个面向多模型、多协议、可观测、可运维的 Agent 网关服务。完整兼容 OpenAI Chat Completions 与 Responses 两种 API，统一封装模型接入、智能路由、故障转移、流式续传、取消、全链路日志与配置中心。

---

## 1. 架构总览

```
客户端（Web 控制台 / OpenAI SDK / 业务后端）
        │
        ▼
┌──────────────────────── FastAPI 接入层 ────────────────────────┐
│  POST /v1/chat/completions   POST /v1/responses                 │
│  GET  /v1/responses/{id}/stream   POST /v1/responses/{id}/cancel│
│  GET  /admin/*  /health                                         │
└────────────────────────────────────────────────────────────────┘
        │
        ▼
┌────────────── 请求适配层 ──────────────┐   ┌──── Web 控制台 (web/index.html) ────┐
│ Chat Completions  ⇄  NormalizedRequest │   │ 请求构造 / 流式响应 / 取消 / 重放     │
│ Responses         ⇄  NormalizedRequest │   └────────────────────────────────────┘
└────────────────────────────────────────┘
        │
        ▼
┌──────────────── LangGraph 编排图 ────────────────────────────────┐
│ prepare → prompt → route → invoke → validate → persist          │
│   · 能力过滤      · 模板注入      · 加权选路 · 重试/故障转移     │
└────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────── 模型适配层 ───────────┐  ┌──── 任务管理器 ────┐
│ OpenAICompatibleAdapter         │  │ 分段seq / 重订阅    │
│ MockAdapter（离线演示）          │  │ 断点续传 / 主动取消 │
└─────────────────────────────────┘  └────────────────────┘
        │
        ▼
┌──────────────── 持久化 & 可观测 ────────────────────────────────┐
│ SQLite / MySQL（SQLAlchemy Async）                              │
│ gw_request / gw_trace_node / gw_task_event / gw_model_metric   │
└────────────────────────────────────────────────────────────────┘
```

---

## 2. 目录结构

```text
├─ pyproject.toml                # 依赖声明
├─ README.md                     # 本文件
├─ config/
│  ├─ gateway.yaml               # 主配置（模型、路由、重试、提示词）
│  └─ prompts/
│     ├─ system_default.j2       # 默认系统提示词
│     └─ system_vision.j2        # 多模态系统提示词
├─ sql/
│  └─ schema.sql                # MySQL 建表脚本
├─ app/
│  ├─ main.py                    # FastAPI 入口
│  ├─ service.py                 # 网关核心服务
│  ├─ graph.py                  # LangGraph 编排图
│  ├─ config.py                 # 配置中心
│  ├─ schemas.py                # 协议模型
│  ├─ adapters.py                # 模型适配器
│  ├─ routing/router.py          # 智能路由
│  ├─ tasks/manager.py          # 流式任务管理
│  ├─ prompts/manager.py        # 提示词模板
│  ├─ observability/tracer.py   # 链路节点
│  └─ persistence/store.py      # SQLite/MySQL 持久化
├─ web/
│  └─ index.html                # 控制台页面
└─ tests/
   ├─ test_router.py
   ├─ test_prompts.py
   ├─ test_tasks.py
   └─ test_service.py
```

---

## 3. 快速开始

### 3.1 安装依赖

```powershell
cd weiguoqi
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
# 如需 MySQL 后端：
# pip install asyncmy
```

### 3.2 配置

编辑 `config/gateway.yaml`：

- `storage.backend`: `sqlite` 或 `mysql`
- `models[].api_key`: 使用 `${OPENAI_API_KEY}` 等环境变量注入，严禁明文写入配置
- `routing.failure_threshold` / `cooldown_seconds`: 熔断策略
- `prompts.templates`: 注册外部提示词模板

### 3.3 启动

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

打开浏览器访问 <http://localhost:8000/> 即可看到控制台。

---

## 4. 核心能力对照表

| 需求 | 实现位置 | 说明 |
| --- | --- | --- |
| Chat Completions 兼容 | `app/main.py: chat_completions` | 请求体与 OpenAI 对齐，支持流式与非流式 |
| Responses API 兼容 | `app/main.py: responses` | 自动把 output 转成 `output_text` 结构 |
| SSE 流式 | `app/service.py: stream` + `web/index.html` | `event:` + `data:` 标准 SSE |
| 多模型统一适配 | `app/adapters.py` | `ModelAdapter` 抽象类，OpenAI 兼容实现 |
| 配置中心 | `app/config.py` | YAML + `${ENV}` 注入 + 脱敏快照 |
| 能力表自动生成 | `app/routing/router.py: capability_table` | 启动时从 models.capabilities 构建 |
| 健康 / 延迟 / 成功率 / 负载 | `ModelRouter.health` | 指数加权延迟、连续失败、inflight 计数 |
| 故障转移 | `app/service.py: stream` / `app/graph.py: _node_invoke` | 候选列表顺序尝试，首个失败后切换 |
| 自动重试 | `app/graph.py: _node_invoke` | 指数退避，按 `retry.max_attempts` 配置 |
| 输出校验 | `_node_validate` | 校验 `choices` 字段存在 |
| 提示词模板 | `app/prompts/manager.py` | Jinja2 + 变量替换 + system 注入 |
| 全链路日志 | `app/persistence/store.py: gw_trace_node` | prepare/prompt/route/invoke/validate 节点 |
| 断点续传 | `app/tasks/manager.py: subscribe(after_seq)` | 回放历史 seq 之后的事件 |
| 主动取消 | `POST /v1/responses/{id}/cancel` | `asyncio.Task.cancel()` |
| SQLite / MySQL | `app/persistence/store.py` | SQLAlchemy Async 双后端 |
| Web 操作页面 | `web/index.html` | 单文件、无依赖 |

---

## 5. API 示例

### 5.1 Chat Completions（流式）

```bash
curl -N http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mock-local",
    "messages": [{"role":"user","content":"hello"}],
    "stream": true
  }'
```

返回 SSE：

```
event: response.started
data: {"task_id":"resp_xxx"}

event: route.chosen
data: {"seq":1,"model":"mock-local"}

event: response.output_text.delta
data: {"seq":2,"choices":[{"delta":{"content":"[mock]"}}]}

event: response.completed
data: {"seq":N,"status":"completed"}
```

### 5.2 断点续传

```bash
# 浏览器中断后，使用已收到的最大 seq 继续拉取
curl -N "http://localhost:8000/v1/responses/resp_xxx/stream?after_seq=20"
```

### 5.3 主动取消

```bash
curl -X POST http://localhost:8000/v1/responses/resp_xxx/cancel
```

### 5.4 运维

```bash
curl http://localhost:8000/admin/models     # 能力表 + 健康指标
curl http://localhost:8000/admin/requests  # 最近请求
curl http://localhost:8000/admin/trace/{trace_id}  # 单次请求的所有链路节点
curl http://localhost:8000/admin/config    # 脱敏后的配置
```

---

## 6. 数据库

### 6.1 SQLite（默认）

应用启动时自动 `create_all`，无需手工执行 SQL。数据文件在 `./data/gateway.db`。

### 6.2 MySQL

1. 创建数据库：`CREATE DATABASE agent_gateway DEFAULT CHARSET utf8mb4;`
2. 执行 `sql/schema.sql`（含索引、注释、外键关系）。
3. 修改 `config/gateway.yaml`：
   ```yaml
   storage:
     backend: mysql
     mysql_url: mysql+asyncmy://user:pass@127.0.0.1:3306/agent_gateway?charset=utf8mb4
   ```

表说明：

| 表 | 用途 |
| --- | --- |
| `gw_request` | 一次请求的元数据、状态、token 用量、错误信息 |
| `gw_trace_node` | 请求生命周期各节点（prepare/prompt/route/invoke/...）的耗时与状态 |
| `gw_task_event` | 流式任务事件（seq 单调递增，用于断点续传） |
| `gw_model_metric` | 模型健康指标定时快照（运维分析） |
| `gw_config_snapshot` | 配置版本快照（脱敏后） |

---

## 7. 单元测试

```powershell
pytest -q
```

覆盖：

- `test_router.py`：能力过滤、熔断、健康恢复、负载影响
- `test_prompts.py`：Jinja2 渲染、system 注入与合并
- `test_tasks.py`：发布订阅、断点续传、主动取消
- `test_service.py`：完整非流式 + 流式端到端（使用 MockAdapter）

---

## 8. 生产化清单

- [x] 配置全部通过 YAML + 环境变量驱动
- [x] 敏感字段（API Key）通过 `${ENV}` 注入，`/admin/config` 返回脱敏值
- [x] 熔断 + 重试 + 故障转移三层兜底
- [x] 流式任务事件保留窗口（`storage.event_window`）+ 数据库持久化（断点续传）
- [ ] 多实例部署：将 `TaskManager` 替换为 Redis Pub/Sub + Stream
- [ ] OpenTelemetry OTLP 导出（当前只落库，可按 `app/observability/tracer.py` 扩展）
- [ ] 配额 / RBAC / API Key 鉴权中间件
- [ ] Prometheus `/metrics` 指标暴露

---

## 9. 安全约束（强制）

1. **严禁**将 `api_key`、token 等敏感信息写入 `config/gateway.yaml` 或任何日志。
2. 所有 `${ENV}` 注入仅在进程内完成；`/admin/config` 输出前必须经过 `mask_sensitive()` 处理。
3. 提示词注入时不得回显最终 system 内容给客户端。

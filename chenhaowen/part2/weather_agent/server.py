"""FastAPI 服务：可视化页面 + 确定性工具调用 + 真实 Function Calling。"""

# 本文件是「对外的一层皮」：把 Runtime 与 AgentLoop 包装成 HTTP 接口和一个页面。
# 三条主线要分清楚：
#   /api/weather -> 绕开模型，直接跑一次工具调用（结果确定，可反复验收，不依赖 LLM）
#   /api/chat    -> 走真实 Function Calling，模型边生成边用 SSE 推给浏览器
#   /api/tools、/api/audit、/api/trace -> 把工具契约、审计与链路证据摊开给人看

from __future__ import annotations

import json
import os
import hmac
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from .agent_loop import AgentLoop, LLMNotConfigured, LLMSettings
from .contracts import ToolCall, build_context
from .runtime import AuditLog, ToolRegistry, ToolRuntime, TraceStore
from .weather_tool import WEATHER_TOOL

# 静态页面目录：与本包的 Python 代码分开放，改页面不用碰服务逻辑。
WEB_DIR = Path(__file__).resolve().parent.parent / "web"


# 应用工厂而不是模块级装配：依赖都在这个函数的闭包里创建，
# 测试想要一份干净环境时再调一次 create_app() 就行，不会和别的实例互相污染。
def create_app() -> FastAPI:
    # 装配顺序很重要：注册表 -> trace/审计 -> Runtime -> 模型循环。
    # Runtime 得先拿到 registry 才知道有哪些工具，AgentLoop 又得拿着 Runtime 才敢执行模型提议。
    registry = ToolRegistry()
    registry.register(WEATHER_TOOL)

    traces = TraceStore()
    audit = AuditLog()
    runtime = ToolRuntime(registry, audit=audit, traces=traces)
    settings = LLMSettings.from_env()
    loop = AgentLoop(runtime, registry, settings)

    # 显式来源白名单；默认仅允许本机页面来源，部署时通过 WEATHER_CORS_ORIGINS 扩展。
    cors_origins = [origin.strip() for origin in os.getenv("WEATHER_CORS_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000").split(",") if origin.strip()]
    app = FastAPI(title="Weather Tool Runtime", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    # 顺手挂到 app.state：请求里虽然靠闭包就能拿到，但调试和测试时从外部取一份更省事。
    app.state.runtime = runtime
    app.state.registry = registry
    app.state.traces = traces
    app.state.audit = audit
    app.state.loop = loop
    app.state.settings = settings

    # 对外只返回稳定错误码；异常正文可能含 URL、请求参数或凭据，留给服务端日志处理。
    @app.exception_handler(Exception)
    async def unhandled(_request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            {"error": {"code": "INTERNAL_ERROR", "message": "服务内部错误"}},
            status_code=500,
        )

    # 首页直接吐静态 HTML，不引模板引擎：整个 Demo 就一个页面，没必要多一层渲染。
    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    # 健康检查顺带回显「数据源模式」和「模型是否配置」：
    # 这两项决定整条链路还能不能真跑，出问题时第一眼就能看出来。
    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "tools": registry.names(),
            "data_source": _data_source_mode(),
            "llm_configured": settings.configured,
        }

    # 配置回显（刻意不回传 API Key 本身）：前端据此决定是提示「去配 .env」还是显示聊天入口。
    @app.get("/api/config")
    async def config() -> dict[str, Any]:
        return {
            "llm": {
                "configured": settings.configured,
                "backend": settings.backend,
                "model": settings.model,
                "base_url": settings.base_url,
            },
            "data_source": _data_source_mode(),
            "tools": registry.names(),
        }

    # 同时给出两份视图：to_public_dict 是给人看的完整契约（含权限、风险、超时），
    # to_model_tool 才是模型真正收到的那份——它永远看不到 handler 和内部依赖。
    @app.get("/api/tools")
    async def tools() -> dict[str, Any]:
        return {
            "tools": [
                {
                    "definition": tool.definition.to_public_dict(),
                    "model_tool": tool.definition.to_model_tool(),
                }
                for tool in registry.list_tools()
            ]
        }

    # 直接调用入口：不经过模型，手工构造一个 ToolCall 交给 Runtime。
    # 它的价值是可重复验收——同样的参数必须得到同样的校验、权限判断和错误码。
    @app.post("/api/weather")
    async def weather(
        payload: dict[str, Any] = Body(...),
        authorization: str | None = Header(default=None),
    ) -> JSONResponse:
        # 每次请求一个新 trace_id：后面的 trace 事件和审计记录都靠它串成一串。
        trace_id = _new_trace_id()
        # HTTP 请求不能自选 user/role；未接登录系统时固定为只读 guest 身份。
        ctx = _request_context(authorization, trace_id, "web")
        call = ToolCall(
            id=f"call_{uuid.uuid4().hex[:10]}",
            name="get_weather",
            arguments=json.dumps(payload, ensure_ascii=False),
        )
        # 执行前后各读一次 handler 计数器：差值就是「真的进过业务代码」的次数。
        # 被拦下的调用这个差值必须是 0，这是页面上最有力的证据。
        before = runtime.handler_calls.get("get_weather", 0)
        result = await runtime.execute(call, ctx)
        after = runtime.handler_calls.get("get_weather", 0)
        # 一次把证据全给出去：结果、耗时、trace 时间线、最近审计、handler 调用次数。
        # 审计在写入时就只保留服务端可信身份（actor/role/source）和已校验参数，
        # 既不含模型推理也不含任何凭据，所以可以直接给页面看，不需要再脱敏一遍。
        body = {
            "trace_id": trace_id,
            "tool_call_id": call.id,
            "ok": result.ok,
            "error": result.error.model_dump() if result.error else None,
            "result": None if not result.ok else json.loads(result.content),
            "duration_ms": result.duration_ms,
            "trace": traces.get(trace_id),
            "audit": audit.recent(5),
            "handler_calls": after - before,
        }
        # 失败用 422 而不是 500：这是「调用本身不合法」，不是服务器自己崩了。
        return JSONResponse(body, status_code=200 if result.ok else 422)

    # 聊天入口，默认走 SSE 流式。原因很实际：模型回答要几秒到几十秒，
    # 一次性等完用户会以为页面卡死；流式可以先把字一个个吐出来，观感差别很大。
    @app.post("/api/chat")
    async def chat(payload: dict[str, Any] = Body(...), authorization: str | None = Header(default=None)):
        # 空消息直接 400：宁可早失败，也别带着空字符串白白消耗一次模型调用。
        message = str(payload.get("message") or "").strip()
        if not message:
            raise HTTPException(status_code=400, detail="message 不能为空")
        trace_id = _new_trace_id()
        # 默认 True：不传 stream 也按流式处理，浏览器天然支持 EventSource；
        # 只有需要一次性拿完整 JSON 的脚本/测试才显式传 false。
        stream_mode = bool(payload.get("stream", True))
        # 忽略请求体中的身份字段，身份只从已验证的服务端凭据映射得到。
        ctx = _request_context(authorization, trace_id, "model")

        # SSE 分支：用一个 async generator 当管道，模型吐出什么就往下游写什么。
        if stream_mode:
            async def events() -> AsyncIterator[str]:
                """SSE：模型增量边收边发；工具执行完成后再下发 tool_call 事件。"""
                # 流一旦开始（响应头已经发出）就无法再改状态码，
                # 所以下面所有异常都只能作为一条 error 事件塞进流里，不能抛出去。
                try:
                    async for event in loop.stream(message, ctx):
                        if event["type"] == "final":
                            event["trace"] = traces.get(trace_id)
                            event["audit"] = audit.recent(10)
                        yield _sse(event)
                except LLMNotConfigured as exc:
                    yield _sse(
                        {"type": "error", "code": "LLM_NOT_CONFIGURED", "message": str(exc)}
                    )
                except Exception as exc:  # noqa: BLE001 - 流已开始，只能发错误事件
                    yield _sse(
                        {
                            "type": "error",
                            "code": "LLM_REQUEST_FAILED",
                            "message": "模型请求失败",
                        }
                    )
                # [DONE] 是给前端的结束哨兵：浏览器见到它就关连接、停掉加载动画。
                yield "data: [DONE]\n\n"

            # media_type + no-cache + 关掉反向代理缓冲，三件套缺一个都可能让流被攒成一坨才发。
            return StreamingResponse(
                events(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        # 非流式分支：同一次 Agent 运行，只是等它整体结束再一次性返回。
        try:
            run = await loop.run(message, ctx)
        except LLMNotConfigured as exc:
            # 模型没配：返回 503 + 可操作提示，而不是 500——问题在部署配置，不在请求本身。
            return JSONResponse(
                {
                    "error": {"code": "LLM_NOT_CONFIGURED", "message": str(exc)},
                    "hint": "在 .env 中配置 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL 后重启服务；"
                    "页面上的「直接调用工具」不依赖模型。",
                },
                status_code=503,
            )
        except RuntimeError as exc:
            return JSONResponse(
                {"error": {"code": "LLM_REQUEST_FAILED", "message": "模型请求失败"}},
                status_code=502,
            )
        # 附加字段和流式的 final 事件保持一致：trace 用于复盘，
        # audit 用于回答「谁在什么时候调了什么工具、结果如何」。
        body = run.to_dict()
        body["trace"] = traces.get(trace_id)
        body["audit"] = audit.recent(10)
        return JSONResponse(body)

    # limit 用 Query(ge=1, le=200) 卡住上下界：接口参数也要设上限，
    # 否则一个请求就能把内存里所有记录拉走，放大内存与带宽开销。
    @app.get("/api/audit")
    async def audit_log(limit: int = Query(default=30, ge=1, le=200)) -> dict[str, Any]:
        return {"records": audit.recent(limit)}

    # Trace 是排障时间线：received / input_validated / authorized / executed 每步都有记录，
    # 所以「参数到底过没过校验」「handler 有没有被调用」都能拿证据说话，而不是靠嘴解释。
    @app.get("/api/traces")
    async def recent_traces(limit: int = Query(default=10, ge=1, le=100)) -> dict[str, Any]:
        return {"traces": traces.recent(limit)}

    # 查不到就用 404：不要返回空对象，否则调用方分不清「没这条」和「还没跑完」。
    @app.get("/api/trace/{trace_id}")
    async def get_trace(trace_id: str) -> dict[str, Any]:
        trace = traces.get(trace_id)
        if trace is None:
            raise HTTPException(status_code=404, detail="trace 不存在")
        return trace

    return app


# 环境变量的薄封装：/api/health 与 /api/config 都要回显数据源模式，
# 集中一处读取，避免哪天改了变量名却漏改其中一个。
def _data_source_mode() -> str:
    return os.getenv("WEATHER_SOURCE", "auto")


def _request_context(authorization: str | None, trace_id: str, source: str):
    """从服务端配置的 Bearer Key 解析身份；未配置 Key 时只给固定只读 guest。"""
    raw = os.getenv("WEATHER_API_KEYS", "").strip()
    if not raw:
        return build_context("web-guest", "guest", trace_id, source=source)
    try:
        key_map = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError("WEATHER_API_KEYS 必须是 JSON 对象") from exc
    scheme, _, token = (authorization or "").partition(" ")
    identity = next((value for key, value in key_map.items() if hmac.compare_digest(token, key)), None) if scheme.lower() == "bearer" else None
    if not isinstance(identity, dict):
        raise HTTPException(status_code=401, detail="missing_or_invalid_api_key", headers={"WWW-Authenticate": "Bearer"})
    # role 由服务端 Key 映射提供，绝不从请求头或请求体读取。
    return build_context(str(identity.get("user_id", "api-client")), str(identity.get("role", "guest")), trace_id, source=source, tenant=str(identity.get("tenant", "default")))


# SSE 协议规定每条消息以 "data: " 开头、以空行结尾；
# 少那个空行浏览器就不会把它当成一个完整事件——这是手写 SSE 最容易踩的坑。
def _sse(payload: dict[str, Any]) -> str:
    """一条 SSE 帧；ensure_ascii=False 让中文原样下发。"""
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


# 前缀 tr_ 让人在日志里一眼认出这是 trace id，随机段保证并发请求不会撞车。
def _new_trace_id() -> str:
    return f"tr_{uuid.uuid4().hex[:12]}"


# 模块级实例：uvicorn 用 "weather_agent.server:app" 导入的就是这一个对象。
app = create_app()

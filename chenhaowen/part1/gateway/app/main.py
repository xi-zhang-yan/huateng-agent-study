"""FastAPI 入口：uvicorn app.main:app --reload"""

# 【职责】应用组装：注册路由、注册统一异常处理、管理生命周期（启动预加载、退出清理）。
# 【边界】不写任何业务逻辑；网关实例本身在 service/gateway.py 里以单例形式创建，
#        这里只决定"什么时候创建、什么时候销毁"。
# 【为什么分层这么薄】入口文件越薄，越能保证测试与生产跑的是同一套组装逻辑，
#        差异只剩 uvicorn 的启动参数。

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.adapters import AdapterError
from app.api.routes import router
from app.service.gateway import close_gateway, get_gateway


# 把适配器异常统一收敛在这一个处理器里，好处是：适配器可以在任意深度直接抛 AdapterError，
# 不必每层都写 try/except；客户端看到的错误体也永远只有一种形状，与 OpenAI 保持一致。
# 注意这里只回显 message/type/code：绝不透出上游原始报文与请求头，配置里的 API Key
# 一旦进了响应体或日志就等于泄漏，所以"不下发"是硬约束，不是优化项。
async def adapter_error_handler(request: Request, exc: AdapterError) -> JSONResponse:
    """把适配器异常统一映射成 OpenAI 风格的错误体。"""

    # 只有上游明确给出等待时间时才回 Retry-After：凭空编一个退避值会诱导客户端
    # 在最不该重试的时候重试（例如鉴权失败）。
    headers = {"Retry-After": exc.retry_after} if exc.retry_after else None
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "message": exc.message,
                "type": exc.code,
                "code": exc.code,
                # 权限不足时提示调用方走授权流程，而不是重试。
                # 这个字段存在的意义就是让客户端区分"重试有用"和"重试无用"，
                # 否则客户端会无脑重试，把配额和用户时间一起烧掉。
                "requires_authorization": exc.auth_required,
            }
        },
        headers=headers,
    )


# 在 lifespan 里预加载网关，是为了让"配置写错"在启动阶段就暴露（进程直接起不来），
# 而不是等到第一个真实请求才 500；退出时关闭连接池，避免端口与连接泄漏，也让热重载干净。
@asynccontextmanager
async def lifespan(app: FastAPI):
    get_gateway()  # 启动即加载配置，配置有误在启动阶段暴露
    yield
    await close_gateway()


# 用工厂函数而不是在模块顶层直接建 app：测试可以多次构造互不干扰的应用实例，
# 不复用全局单例里可能残留的适配器与统计状态。
def create_app() -> FastAPI:
    application = FastAPI(title="LLM 网关", version="0.1.0", lifespan=lifespan)
    # 异常处理器注册在应用级别，路由内部就不需要为上游错误写分支。
    application.add_exception_handler(AdapterError, adapter_error_handler)
    application.include_router(router)
    return application


# 模块级 app 只服务于"uvicorn 按字符串路径导入"这一启动方式（见本文件首行命令），
# 它不是被内部代码使用的入口。
app = create_app()

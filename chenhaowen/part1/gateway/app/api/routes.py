"""对外 HTTP 接口：OpenAI 兼容的 Chat Completions，默认以 SSE 流式返回。"""

# 【职责】只负责 HTTP 外形：路径、请求体校验、状态码、流式响应封装。
# 【边界】不选模型、不拼提示词、不做重试：这些都在 service/gateway.py，
#        本文件薄到可以直接对照 OpenAI 接口文档逐条核对外形是否兼容。
# 【为什么流式是默认】网关主要服务逐字输出的 Agent 场景；OpenAI 官方默认非流式，
#        这里刻意不同，因此请求模型里把 stream 的默认值写成 True，二者要一起看。

from __future__ import annotations

import hmac
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

from app.schemas import ChatCompletionRequest
from app.service.gateway import get_gateway

router = APIRouter()


def require_gateway_key(authorization: str | None = Header(default=None)) -> None:
    """当配置了 server.api_keys 时验证 Bearer Key；未配置时保留本机开发用法。"""
    # 只在 Gateway 的调用方 Key 列表非空时启用；上游模型 Key 不可用于调用本网关。
    keys = get_gateway().settings.api_keys
    if not keys:
        return
    scheme, _, supplied = (authorization or "").partition(" ")
    # compare_digest 降低逐字符比较带来的时序泄露；错误只说明凭据无效，不回显收到的值。
    if scheme.lower() != "bearer" or not supplied or not any(
        hmac.compare_digest(supplied, key) for key in keys
    ):
        raise HTTPException(status_code=401, detail="missing_or_invalid_api_key", headers={"WWW-Authenticate": "Bearer"})

# 关闭中间层缓冲，否则流式内容会被攒齐后一次性下发。
SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}


@router.get("/health")
async def health() -> dict[str, str]:
    # 不探测上游：上游抖动不该让网关被判为不健康而被摘掉，那会把局部故障放大成全站不可用。
    return {"status": "ok"}


@router.get("/v1/usage", dependencies=[Depends(require_gateway_key)])
async def usage() -> dict[str, Any]:
    """各模型进程内累计的 Token 用量，进程重启后清零。"""

    # 直接读网关共享的统计器，不落库：数字只代表本进程生命周期，
    # 多副本部署时需要外部聚合才有意义，这里不做假装是账单的统计。
    return get_gateway().usage()


# 这个函数刻意只留流式与非流式两条分支，且都把编排交给 gateway：
# 让"协议外形"和"编排细节"的分界线一眼可见，也方便对照 OpenAI 文档逐个核对。
# 认证放在依赖层，流式与非流式共用同一检查，避免 SSE 分支漏掉鉴权。
@router.post("/v1/chat/completions", dependencies=[Depends(require_gateway_key)])
async def chat_completions(payload: ChatCompletionRequest):
    """stream=true（默认）返回 text/event-stream，stream=false 返回完整 JSON。"""

    gateway = get_gateway()
    # 对外模型名到内部统一请求的转换只在这里发生一次：API 契约变化不会渗到 service 层。
    request = payload.to_chat_request()
    if payload.stream:
        # 先解析一次：模型未登记等配置错误要返回 404，而不是 200 的空流。
        gateway.resolve(payload.model)
        return StreamingResponse(
            gateway.sse_stream(request),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )
    result = await gateway.complete(request)
    # 非流式走一次完整调用，而不是把流拼起来：这样错误还能用真实 HTTP 状态码表达，
    # 用量也是上游给的那一份，不必自己累加。模型名回显调用方传的值，而不是上游 ID。
    return JSONResponse(gateway.completion_payload(payload.model, result))

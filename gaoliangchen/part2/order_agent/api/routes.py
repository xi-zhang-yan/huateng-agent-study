"""路由定义。领域异常与外部异常在这里统一转换为 HTTP 状态码。"""

from fastapi import APIRouter, HTTPException, Request

from agent.core import AgentError
from api.schemas import ChatRequest, ChatResponse, HealthResponse
from infra.llm import LLMError

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    settings = request.app.state.settings
    return HealthResponse(
        status="ok",
        llm_configured=settings.llm_configured,
        model=settings.llm_model,
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    agent = request.app.state.agent
    history = [message.model_dump() for message in payload.history]
    try:
        reply = await agent.run(payload.message.strip(), history)
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except AgentError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ChatResponse(reply=reply)

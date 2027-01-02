"""应用装配入口：唯一创建对象、注入依赖的地方。"""

from fastapi import FastAPI

from agent.core import OrderAgent
from api.routes import router
from infra.config import Settings, load_settings
from infra.llm import LLMClient
from infra.logging import configure_logging
from order.repository import OrderRepository
from order.service import OrderService
from tools.order_tools import register_order_tools
from tools.registry import ToolRegistry


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    configure_logging()

    repository = OrderRepository(settings.db_path)
    service = OrderService(repository)

    registry = ToolRegistry()
    register_order_tools(registry, service)

    app = FastAPI(title="order_agent")
    app.state.settings = settings
    app.state.order_service = service
    app.state.agent = OrderAgent(LLMClient(settings), registry, max_steps=settings.max_agent_steps)
    app.include_router(router, prefix="/api")
    return app


app = create_app()

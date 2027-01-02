"""订单相关工具。只做参数透传和结果整形，业务规则全部在 order.service。"""

from order.service import OrderNotFoundError, OrderService, OrderValidationError
from tools.registry import ToolRegistry, ToolSpec


def register_order_tools(registry: ToolRegistry, service: OrderService) -> None:
    registry.register(
        ToolSpec(
            name="create_order",
            description=(
                "创建一笔订单。当用户已明确商品名称、数量和单价后调用。"
                "若信息不全，先向用户追问，不要猜测价格。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "description": "订单商品列表",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string", "description": "商品名称"},
                                "quantity": {"type": "integer", "description": "数量，必须大于 0"},
                                "unit_price": {"type": "number", "description": "单价，单位元"},
                            },
                            "required": ["name", "quantity", "unit_price"],
                        },
                    },
                    "remark": {"type": "string", "description": "订单备注，可省略"},
                },
                "required": ["items"],
            },
            handler=lambda items, remark="": _create_order(service, items, remark),
        )
    )

    registry.register(
        ToolSpec(
            name="get_order",
            description="按订单号查询订单详情。订单号格式如 ORDXXXXXXXXXX。",
            parameters={
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "订单号"},
                },
                "required": ["order_id"],
            },
            handler=lambda order_id: _get_order(service, order_id),
        )
    )

    registry.register(
        ToolSpec(
            name="list_orders",
            description="列出最近的订单，用于回答“我最近下了什么单”这类问题。",
            parameters={
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "返回条数，默认 10"},
                },
            },
            handler=lambda limit=10: _list_orders(service, limit),
        )
    )


def _create_order(service: OrderService, items: list[dict], remark: str) -> dict:
    try:
        order = service.create_order(items, remark)
    except OrderValidationError as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True, "message": "下单成功", "order": order.to_dict()}


def _get_order(service: OrderService, order_id: str) -> dict:
    try:
        order = service.get_order(order_id)
    except OrderNotFoundError as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True, "order": order.to_dict()}


def _list_orders(service: OrderService, limit: int) -> dict:
    orders = service.list_orders(limit)
    return {"ok": True, "count": len(orders), "orders": [order.to_dict() for order in orders]}

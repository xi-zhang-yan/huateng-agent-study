"""订单业务规则。校验不过抛 OrderValidationError，由上层决定如何呈现。"""

from datetime import datetime, timezone
from uuid import uuid4

from order.models import Order, OrderItem
from order.repository import OrderRepository


class OrderValidationError(ValueError):
    """订单参数不合法。"""


class OrderNotFoundError(LookupError):
    """订单不存在。"""


class OrderService:
    def __init__(self, repository: OrderRepository) -> None:
        self._repository = repository

    def create_order(self, items: list[dict], remark: str = "") -> Order:
        parsed = [self._parse_item(raw) for raw in items]
        if not parsed:
            raise OrderValidationError("订单至少需要一个商品")

        total = round(sum(item.quantity * item.unit_price for item in parsed), 2)
        order = Order(
            id=f"ORD{uuid4().hex[:10].upper()}",
            status="created",
            items=parsed,
            total=total,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            remark=remark.strip(),
        )
        self._repository.save(order)
        return order

    def get_order(self, order_id: str) -> Order:
        order = self._repository.get(order_id.strip().upper())
        if order is None:
            raise OrderNotFoundError(f"订单不存在：{order_id}")
        return order

    def list_orders(self, limit: int = 20) -> list[Order]:
        return self._repository.list_recent(max(1, min(limit, 100)))

    @staticmethod
    def _parse_item(raw: dict) -> OrderItem:
        name = str(raw.get("name", "")).strip()
        if not name:
            raise OrderValidationError("商品名称不能为空")

        try:
            quantity = int(raw.get("quantity", 0))
        except (TypeError, ValueError) as exc:
            raise OrderValidationError(f"商品「{name}」的数量必须是整数") from exc
        if quantity <= 0:
            raise OrderValidationError(f"商品「{name}」的数量必须大于 0")

        try:
            unit_price = float(raw.get("unit_price", 0))
        except (TypeError, ValueError) as exc:
            raise OrderValidationError(f"商品「{name}」的单价必须是数字") from exc
        if unit_price < 0:
            raise OrderValidationError(f"商品「{name}」的单价不能为负")

        return OrderItem(name=name, quantity=quantity, unit_price=unit_price)

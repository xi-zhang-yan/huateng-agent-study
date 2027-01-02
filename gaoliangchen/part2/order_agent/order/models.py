"""订单实体。字段随业务确认后扩展，当前只保留通用最小集合。"""

from dataclasses import asdict, dataclass


@dataclass
class OrderItem:
    name: str
    quantity: int
    unit_price: float


@dataclass
class Order:
    id: str
    status: str
    items: list[OrderItem]
    total: float
    created_at: str
    remark: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

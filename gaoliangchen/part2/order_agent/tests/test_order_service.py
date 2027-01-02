import pytest

from order.repository import OrderRepository
from order.service import OrderNotFoundError, OrderService, OrderValidationError


@pytest.fixture()
def service(tmp_path):
    return OrderService(OrderRepository(str(tmp_path / "orders.db")))


def test_create_order_computes_total_and_persists(service):
    order = service.create_order(
        [{"name": "美式", "quantity": 2, "unit_price": 18.5}, {"name": "拿铁", "quantity": 1, "unit_price": 25}]
    )
    assert order.id.startswith("ORD")
    assert order.total == 62.0
    assert order.status == "created"

    loaded = service.get_order(order.id)
    assert loaded.total == 62.0
    assert [item.name for item in loaded.items] == ["美式", "拿铁"]


def test_create_order_allows_empty_remark(service):
    order = service.create_order([{"name": "美式", "quantity": 1, "unit_price": 18}])
    assert order.remark == ""


@pytest.mark.parametrize(
    "items",
    [
        [],
        [{"name": "", "quantity": 1, "unit_price": 10}],
        [{"name": "美式", "quantity": 0, "unit_price": 10}],
        [{"name": "美式", "quantity": 1, "unit_price": -1}],
        [{"name": "美式", "quantity": "两杯", "unit_price": 10}],
    ],
)
def test_create_order_rejects_invalid_items(service, items):
    with pytest.raises(OrderValidationError):
        service.create_order(items)


def test_get_missing_order_raises(service):
    with pytest.raises(OrderNotFoundError):
        service.get_order("ORDNOTEXIST")


def test_list_orders_returns_latest_first(service):
    first = service.create_order([{"name": "美式", "quantity": 1, "unit_price": 18}])
    second = service.create_order([{"name": "拿铁", "quantity": 1, "unit_price": 25}])
    ids = [order.id for order in service.list_orders()]
    assert ids == [second.id, first.id]

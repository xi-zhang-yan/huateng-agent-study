"""SQLite 持久化。订单整体序列化为 JSON 存 payload 列，业务字段变动无需改表。"""

import json
import sqlite3

from order.models import Order, OrderItem


class OrderRepository:
    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._conn: sqlite3.Connection | None = None

    def _connection(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS orders ("
                "id TEXT PRIMARY KEY, "
                "status TEXT NOT NULL, "
                "payload TEXT NOT NULL, "
                "created_at TEXT NOT NULL)"
            )
            self._conn.commit()
        return self._conn

    def save(self, order: Order) -> None:
        self._connection().execute(
            "INSERT OR REPLACE INTO orders (id, status, payload, created_at) VALUES (?, ?, ?, ?)",
            (order.id, order.status, json.dumps(order.to_dict(), ensure_ascii=False), order.created_at),
        )
        self._connection().commit()

    def get(self, order_id: str) -> Order | None:
        row = self._connection().execute(
            "SELECT payload FROM orders WHERE id = ?", (order_id,)
        ).fetchone()
        return self._to_order(row[0]) if row else None

    def list_recent(self, limit: int = 20) -> list[Order]:
        rows = self._connection().execute(
            "SELECT payload FROM orders ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,)
        ).fetchall()
        return [self._to_order(row[0]) for row in rows]

    @staticmethod
    def _to_order(payload: str) -> Order:
        data = json.loads(payload)
        data["items"] = [OrderItem(**item) for item in data["items"]]
        return Order(**data)

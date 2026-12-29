"""The online store app. It is only used for testing, never for training."""

import re
import sqlite3
from dataclasses import dataclass

from envs.base import App

STATUSES = ("processing", "shipped", "delivered", "cancelled")


@dataclass(frozen=True)
class World:
    today: str
    customers: tuple  # (id, name, city)
    orders: tuple  # (id, customer_id, status, placed_on, address)
    items: tuple  # (order_id, product, quantity, unit_price)


def _words(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


class StoreEnv(App):
    _role = "store support"

    def _open(self, world: World):
        self._today = world.today
        self._db = sqlite3.connect(":memory:")
        self._db.row_factory = sqlite3.Row
        self._db.executescript(
            """
            CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
            CREATE TABLE orders (
                id INTEGER PRIMARY KEY, customer_id INTEGER, status TEXT, placed_on TEXT,
                address TEXT, refunded INTEGER DEFAULT 0
            );
            CREATE TABLE items (
                order_id INTEGER, product TEXT, quantity INTEGER, unit_price INTEGER
            );
            """
        )
        self._db.executemany("INSERT INTO customers VALUES (?, ?, ?)", world.customers)
        self._db.executemany(
            "INSERT INTO orders (id, customer_id, status, placed_on, address) "
            "VALUES (?, ?, ?, ?, ?)",
            world.orders,
        )
        self._db.executemany("INSERT INTO items VALUES (?, ?, ?, ?)", world.items)

    def _state(self) -> list[tuple]:
        """Everything a tool can change. Addresses ignore case, commas and extra spaces."""
        orders = [
            (r["id"], r["status"], _words(r["address"]), r["refunded"])
            for r in self._db.execute("SELECT * FROM orders ORDER BY id")
        ]
        items = [
            tuple(r) for r in self._db.execute("SELECT * FROM items ORDER BY order_id, product")
        ]
        return orders + items

    # ---------------------------------------------------------------- tools

    def find_customer(self, name: str) -> dict:
        """Look up customers by full or partial name. May return several people.

        Args:
            name: Full or partial name.
        """
        rows = self._db.execute(
            "SELECT * FROM customers WHERE name LIKE ? ORDER BY id", (f"%{name.strip()}%",)
        )
        return {"customers": [dict(r) for r in rows]}

    def list_orders(self, customer_id: int | None = None, status: str | None = None) -> dict:
        """List orders, optionally for one customer or with one status.

        Args:
            customer_id: Only orders of this customer.
            status: One of processing, shipped, delivered or cancelled.
        """
        if status is not None and status not in STATUSES:
            return {"error": f"Status must be one of: {', '.join(STATUSES)}."}
        rows = self._db.execute(
            "SELECT id FROM orders WHERE (:c IS NULL OR customer_id = :c) "
            "AND (:s IS NULL OR status = :s) ORDER BY placed_on, id",
            {"c": customer_id, "s": status},
        ).fetchall()
        return {"orders": [self._details(r["id"]) for r in rows]}

    def get_order(self, order_id: int) -> dict:
        """Show one order with its items, address, status and total.

        Args:
            order_id: The order number.
        """
        return self._details(order_id) or {"error": f"No order with number {order_id}."}

    def cancel_order(self, order_id: int) -> dict:
        """Cancel an order. Only possible while it is processing.

        Args:
            order_id: The order number.
        """
        if problem := self._not_processing(order_id):
            return {"error": problem}
        self._db.execute("UPDATE orders SET status = 'cancelled' WHERE id = ?", (order_id,))
        self._wrote = True
        return {"ok": True, "cancelled": self._details(order_id)}

    def change_address(self, order_id: int, address: str) -> dict:
        """Change the delivery address of an order. Only possible while it is processing.

        Args:
            order_id: The order number.
            address: The full new address.
        """
        if problem := self._not_processing(order_id):
            return {"error": problem}
        self._db.execute("UPDATE orders SET address = ? WHERE id = ?", (address, order_id))
        self._wrote = True
        return {"ok": True, "updated": self._details(order_id)}

    def set_quantity(self, order_id: int, product: str, quantity: int) -> dict:
        """Change how many of a product are in an order. Only possible while it is processing.

        Args:
            order_id: The order number.
            product: The product name as shown in the order.
            quantity: The new number of units, at least 1.
        """
        if problem := self._not_processing(order_id):
            return {"error": problem}
        if quantity < 1:
            return {"error": "The quantity must be at least 1."}
        changed = self._db.execute(
            "UPDATE items SET quantity = ? WHERE order_id = ? AND LOWER(product) = LOWER(?)",
            (quantity, order_id, product.strip()),
        )
        if not changed.rowcount:
            return {"error": f"Order {order_id} has no product called '{product}'."}
        self._wrote = True
        return {"ok": True, "updated": self._details(order_id)}

    def refund(self, order_id: int, amount: int) -> dict:
        """Refund part or all of an order, in rupees. Only possible after delivery.

        Args:
            order_id: The order number.
            amount: Amount in whole rupees.
        """
        order = self._details(order_id)
        if order is None:
            return {"error": f"No order with number {order_id}."}
        if order["status"] != "delivered":
            return {"error": f"Order {order_id} is {order['status']}, not delivered."}
        if not 0 < amount <= order["total"] - order["refunded"]:
            return {"error": "The amount must be above 0 and at most what is left of the total."}
        self._db.execute(
            "UPDATE orders SET refunded = refunded + ? WHERE id = ?", (amount, order_id)
        )
        self._wrote = True
        return {"ok": True, "refunded": self._details(order_id)}

    # -------------------------------------------------------------- helpers

    def _details(self, order_id) -> dict | None:
        row = self._db.execute(
            "SELECT o.id AS order_id, c.name AS customer_name, o.status, o.placed_on, o.address, "
            "o.refunded FROM orders o JOIN customers c ON c.id = o.customer_id WHERE o.id = ?",
            (order_id,),
        ).fetchone()
        if row is None:
            return None
        items = [
            dict(r)
            for r in self._db.execute(
                "SELECT product, quantity, unit_price FROM items WHERE order_id = ? "
                "ORDER BY product",
                (order_id,),
            )
        ]
        total = sum(i["quantity"] * i["unit_price"] for i in items)
        return {**dict(row), "items": items, "total": total}

    def _not_processing(self, order_id) -> str | None:
        order = self._details(order_id)
        if order is None:
            return f"No order with number {order_id}."
        if order["status"] != "processing":
            return f"Order {order_id} is already {order['status']}, so it can't be changed."
        return None

"""Add and remove Sales Order lines, with revision history."""
from __future__ import annotations

import pytest

from backend.db import sales_db


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    path = str(tmp_path / "sales.db")
    monkeypatch.setenv("SALES_DB_PATH", path)
    monkeypatch.setattr(sales_db, "_DB", path)
    sales_db.init_db()
    yield


def test_free_size_line_can_be_replaced_with_size_lines():
    num = sales_db.create_order({
        "status": "Draft",
        "lines": [{"sku": "KURTI-FREE", "sku_name": "Kurti", "qty": 30}],
    })
    order = next(o for o in sales_db.list_orders() if o["so_number"] == num)
    sales_db.add_so_line(order["id"], {"sku": "KURTI-S", "qty": 10}, actor="manager")
    sales_db.add_so_line(order["id"], {"sku": "KURTI-M", "qty": 10}, actor="manager")
    sales_db.add_so_line(order["id"], {"sku": "KURTI-L", "qty": 10}, actor="manager")
    free = next(l for l in sales_db.list_orders()[0]["lines"] if l["sku"] == "KURTI-FREE")
    sales_db.delete_so_line(free["id"], actor="manager")
    revised = next(o for o in sales_db.list_orders() if o["so_number"] == num)
    assert {l["sku"] for l in revised["lines"]} == {"KURTI-S", "KURTI-M", "KURTI-L"}
    assert sum(l["qty"] for l in revised["lines"]) == 30
    history = sales_db.list_so_line_audit(order["id"])
    assert [h["action"] for h in history] == ["ADD_STYLE", "ADD_STYLE", "ADD_STYLE", "REMOVE_STYLE"]

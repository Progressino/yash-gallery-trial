"""Piece barcodes, finishing scan-and-verify, warehouse allotment."""
from __future__ import annotations

import pytest

from backend.db import item_db, production_db
from backend.services import piece_tracking as pt


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    prod = str(tmp_path / "production.db")
    items = str(tmp_path / "items.db")
    sales = str(tmp_path / "sales.db")
    monkeypatch.setenv("PRODUCTION_DB_PATH", prod)
    monkeypatch.setenv("ITEM_DB_PATH", items)
    monkeypatch.setenv("SALES_DB_PATH", sales)
    monkeypatch.setattr(production_db, "_DB", prod)
    monkeypatch.setattr(item_db, "DB_PATH", items)
    production_db.init_db()
    item_db.init_db()
    pt.ensure_tables()
    yield


def _jo(number: str, process: str, sku: str, qty: int, so: str = "SO-1") -> tuple[int, int]:
    conn = production_db._connect()
    conn.execute(
        """INSERT INTO job_orders(jo_number, jo_date, so_number, sku, process, planned_qty, balance_qty, status)
           VALUES(?,?,?,?,?,?,?, 'Created')""",
        (number, "2026-12-01", so, sku, process, qty, qty),
    )
    jid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    conn.execute(
        """INSERT INTO jo_lines(jo_id, so_number, sku, planned_qty, balance_qty)
           VALUES(?,?,?,?,?)""",
        (jid, so, sku, qty, qty),
    )
    lid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    conn.commit()
    conn.close()
    return jid, lid


def test_barcode_is_one_piece_and_cannot_exceed_the_job():
    _jo("JO-C1", "Cutting", "KURTI-M", 2)
    first = pt.generate_barcodes("JO-C1", user="cutter")
    assert first["created"] == 2
    assert {p["so_number"] for p in first["pieces"]} == {"SO-1"}
    assert {p["sku"] for p in first["pieces"]} == {"KURTI-M"}
    assert {p["size"] for p in first["pieces"]} == {"M"}
    again = pt.generate_barcodes("JO-C1", user="cutter")
    assert again["created"] == 0


def test_scan_groups_job_orders_and_posts_only_after_a_different_person_confirms():
    _jo("JO-C1", "Cutting", "KURTI-M", 1, so="SO-1")
    _jo("JO-C2", "Cutting", "KURTI-L", 1, so="SO-2")
    fin1, _ = _jo("JO-F1", "Finishing", "KURTI-M", 1, so="SO-1")
    fin2, _ = _jo("JO-F2", "Finishing", "KURTI-L", 1, so="SO-2")
    pt.generate_barcodes("JO-C1")
    pt.generate_barcodes("JO-C2")
    codes = [r["piece_code"] for r in pt.list_barcodes("JO-C1")] + [r["piece_code"] for r in pt.list_barcodes("JO-C2")]
    view = pt.scan_piece(codes[0], user="counter")
    view = pt.scan_piece(codes[1], user="counter")
    assert view["scanned_qty"] == 2
    assert {g["finishing_jo"] for g in view["groups"]} == {"JO-F1", "JO-F2"}
    with pytest.raises(ValueError, match="already"):
        pt.scan_piece(codes[0], user="counter")
    with pytest.raises(ValueError, match="Unknown barcode"):
        pt.scan_piece("PC99999999", user="counter")
    # Resume is the same open document.
    assert pt.current_session("counter")["session_no"] == view["session_no"]
    pt.submit_session(view["id"], user="counter")
    with pytest.raises(ValueError, match="different person"):
        pt.verify_session(view["id"], user="counter")
    pt.verify_session(view["id"], user="checker")
    # Stock is not a finishing concern: no item row is required to confirm the JO receipt.
    done = pt.confirm_session(view["id"], user="checker")
    assert done["status"] == "Confirmed"
    assert done["confirmed_by"] == "checker"
    conn = production_db._connect()
    got = {
        r["jo_number"]: r["received_qty"]
        for r in conn.execute("SELECT jo_number, received_qty FROM job_orders").fetchall()
    }
    conn.close()
    assert got["JO-F1"] == 1 and got["JO-F2"] == 1
    assert got["JO-C1"] == 0
    with pytest.raises(ValueError, match="already"):
        pt.scan_piece(codes[0], user="counter")
    assert fin1 and fin2


def test_removal_before_confirm_is_recorded_and_the_piece_can_be_scanned_again():
    _jo("JO-C1", "Cutting", "KURTI-M", 1)
    _jo("JO-F1", "Finishing", "KURTI-M", 1)
    code = pt.generate_barcodes("JO-C1")["pieces"][0]["piece_code"]
    view = pt.scan_piece(code, user="counter")
    view = pt.remove_scan(view["id"], code, user="counter", reason="Wrong piece")
    assert view["scanned_qty"] == 0
    assert view["events"][-1]["action"] == "removed"
    again = pt.scan_piece(code, user="counter")
    assert again["scanned_qty"] == 1


def test_warehouse_stock_moves_only_when_the_warehouse_confirms_and_a_new_style_defaults_to_vdn():
    types = {r["code"]: r["id"] for r in item_db.list_item_types()}
    item_db.create_item("KURTI-M", "Kurti", types["FG"], uom="PCS")
    _jo("JO-C1", "Cutting", "KURTI-M", 2)
    _jo("JO-F1", "Finishing", "KURTI-M", 2)
    codes = [p["piece_code"] for p in pt.generate_barcodes("JO-C1")["pieces"]]
    view = pt.scan_piece(codes[0], user="counter")
    pt.scan_piece(codes[1], user="counter")
    pt.submit_session(view["id"], user="counter")
    pt.verify_session(view["id"], user="checker")
    pt.confirm_session(view["id"], user="checker")
    item = item_db.get_item_by_code("KURTI-M")
    assert float(item["stock"] or 0) == 0

    suggestion = pt.recommend_allotment("KURTI-M", 2)
    assert suggestion["suggested"] == {"VDN": 2, "Tatiawas": 0}
    assert suggestion["posted"] is False

    sent = pt.create_allotment(view["id"], [
        {"sku": "KURTI-M", "size": "M", "warehouse": "VDN", "qty": 1},
        {"sku": "KURTI-M", "size": "M", "warehouse": "Tatiawas", "qty": 1},
    ], user="planner")
    assert {d["warehouse"] for d in sent["documents"]} == {"VDN", "Tatiawas"}
    assert float(item_db.get_item_by_code("KURTI-M")["stock"] or 0) == 0

    vdn = next(d for d in pt.list_warehouse_docs("VDN") if d["status"] == "Pending")
    partial = pt.confirm_warehouse(vdn["doc_no"], [{"sku": "KURTI-M", "size": "M", "qty": 1}], user="store")
    assert partial["status"] == "Confirmed"
    assert float(item_db.get_item_by_code("KURTI-M")["stock"] or 0) == 1
    tat = next(d for d in pt.list_warehouse_docs("Tatiawas") if d["status"] == "Pending")
    assert tat["lines"][0]["pending"] == 1

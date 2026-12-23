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


def test_screen_endpoints_from_tags_through_warehouse(client):
    """The Finishing & Warehouse page: generate, scan, verify, allot, receive."""
    types = {r["code"]: r["id"] for r in item_db.list_item_types()}
    item_db.create_item("KURTI-M", "Kurti", types["FG"], uom="PCS")
    _jo("JO-C1", "Cutting", "KURTI-M", 2)
    _jo("JO-F1", "Finishing", "KURTI-M", 2)

    made = client.post("/api/piece-tracking/barcodes/generate", json={"jo_number": "JO-C1", "user_name": "counter"})
    assert made.status_code == 200, made.text
    assert made.json()["created"] == 2
    listed = client.get("/api/piece-tracking/barcodes", params={"jo_number": "JO-C1"})
    assert listed.status_code == 200
    codes = [r["piece_code"] for r in listed.json()]
    printed = client.get("/api/piece-tracking/barcodes/print", params={"jo_number": "JO-C1"})
    assert printed.status_code == 200 and codes[0] in printed.text

    first = client.post("/api/piece-tracking/scan", json={"code": codes[0], "user_name": "counter"})
    assert first.status_code == 200, first.text
    session_id = first.json()["id"]
    second = client.post("/api/piece-tracking/scan", json={"code": f"PC:{codes[1]}", "user_name": "counter"})
    assert second.status_code == 200
    assert second.json()["scanned_qty"] == 2
    assert second.json()["groups"][0]["job_qty"] == 2
    dup = client.post("/api/piece-tracking/scan", json={"code": codes[0], "user_name": "counter"})
    assert dup.status_code == 400

    resumed = client.get("/api/piece-tracking/session", params={"user_name": "counter"})
    assert resumed.status_code == 200 and resumed.json()["id"] == session_id

    removed = client.post("/api/piece-tracking/session/remove", json={
        "session_id": session_id, "piece_code": codes[1], "user_name": "counter", "reason": "Counted twice by mistake",
    })
    assert removed.status_code == 200 and removed.json()["scanned_qty"] == 1
    client.post("/api/piece-tracking/scan", json={"code": codes[1], "user_name": "counter"})

    submitted = client.post("/api/piece-tracking/session/submit", json={"session_id": session_id, "user_name": "counter"})
    assert submitted.status_code == 200 and submitted.json()["status"] == "Pending Verification"
    invoice = client.get(f"/api/piece-tracking/sessions/{session_id}/invoice")
    assert invoice.status_code == 200 and "Temporary finishing receipt" in invoice.text
    same = client.post("/api/piece-tracking/session/verify", json={"session_id": session_id, "user_name": "counter"})
    assert same.status_code == 400
    verified = client.post("/api/piece-tracking/session/verify", json={"session_id": session_id, "user_name": "checker"})
    assert verified.status_code == 200 and verified.json()["status"] == "Verified"
    confirmed = client.post("/api/piece-tracking/session/confirm", json={"session_id": session_id, "user_name": "checker"})
    assert confirmed.status_code == 200 and confirmed.json()["status"] == "Confirmed"
    assert float(item_db.get_item_by_code("KURTI-M")["stock"] or 0) == 0

    pending = client.get("/api/piece-tracking/allot/pending")
    assert pending.status_code == 200 and sum(r["qty"] for r in pending.json()) == 2
    hint = client.get("/api/piece-tracking/allot/suggest", params={"sku": "KURTI-M", "qty": 2})
    assert hint.status_code == 200 and hint.json()["posted"] is False
    assert hint.json()["suggested"]["VDN"] + hint.json()["suggested"]["Tatiawas"] == 2
    sent = client.post("/api/piece-tracking/allot", json={
        "session_id": session_id,
        "user_name": "planner",
        "splits": [
            {"sku": "KURTI-M", "size": "M", "warehouse": "VDN", "qty": 2},
            {"sku": "KURTI-M", "size": "M", "warehouse": "Tatiawas", "qty": 0},
        ],
    })
    assert sent.status_code == 200, sent.text
    assert sent.json()["documents"][0]["warehouse"] == "VDN"

    docs = client.get("/api/piece-tracking/warehouse", params={"warehouse": "VDN", "status": "Pending"})
    assert docs.status_code == 200 and docs.json()[0]["lines"][0]["pending"] == 2
    doc_no = docs.json()[0]["doc_no"]
    partial = client.post("/api/piece-tracking/warehouse/receive", json={
        "doc_no": doc_no, "user_name": "store", "short_close": False,
        "lines": [{"sku": "KURTI-M", "size": "M", "qty": 1}],
    })
    assert partial.status_code == 200, partial.text
    assert partial.json()["status"] == "Partial"
    assert partial.json()["lines"][0]["pending"] == 1
    assert float(item_db.get_item_by_code("KURTI-M")["stock"] or 0) == 1
    done = client.post("/api/piece-tracking/warehouse/receive", json={
        "doc_no": doc_no, "user_name": "store", "short_close": False,
        "lines": [{"sku": "KURTI-M", "size": "M", "qty": 1}],
    })
    assert done.status_code == 200 and done.json()["status"] == "Confirmed"
    assert float(item_db.get_item_by_code("KURTI-M")["stock"] or 0) == 2
    stock = client.get("/api/piece-tracking/inventory")
    assert stock.status_code == 200
    assert stock.json()["totals"]["VDN"] == 2
    invoice_done = client.get(f"/api/piece-tracking/sessions/{session_id}/invoice")
    assert "Yash Gallery" in invoice_done.text
    assert "Grand total" in invoice_done.text and "2 PCS" in invoice_done.text
    assert "IST" in invoice_done.text


def test_return_for_correction_keeps_history_and_blocks_edits_until_returned():
    _jo("JO-C1", "Cutting", "KURTI-M", 2)
    _jo("JO-F1", "Finishing", "KURTI-M", 2)
    codes = [p["piece_code"] for p in pt.generate_barcodes("JO-C1")["pieces"]]
    view = pt.scan_piece(codes[0], user="counter")
    pt.scan_piece(codes[1], user="counter")
    pt.submit_session(view["id"], user="counter")
    with pytest.raises(ValueError, match="Return the document"):
        pt.remove_scan(view["id"], codes[1], user="counter", reason="Wrong piece")
    returned = pt.return_for_correction(view["id"], user="checker", reason="Physical count is short")
    assert returned["status"] == "Open"
    assert any(e["action"] == "returned" for e in returned["events"])
    fixed = pt.remove_scan(view["id"], codes[1], user="counter", reason="Not in the carton")
    assert fixed["scanned_qty"] == 1
    again = pt.scan_piece(codes[1], user="counter")
    assert again["scanned_qty"] == 2
    html = pt.invoice_html(view["id"])
    assert "Yash Gallery" in html and "2 PCS" in html and "IST" in html

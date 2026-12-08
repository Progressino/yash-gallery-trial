"""Printed fabric QC holds rejected metres until a confirmed dispatch."""
from __future__ import annotations

import sqlite3

import pytest

from backend.db import grey_db, item_db, production_db, purchase_db
from backend.services import fabric_allocation_engine as alloc
from backend.services import fabric_rejection as rej
from backend.services import fabric_warehouse as fw


@pytest.fixture(autouse=True)
def isolated_dbs(tmp_path, monkeypatch):
    grey = str(tmp_path / "grey.db")
    pur = str(tmp_path / "purchase.db")
    prod = str(tmp_path / "production.db")
    items = str(tmp_path / "items.db")
    monkeypatch.setenv("GREY_DB_PATH", grey)
    monkeypatch.setenv("PURCHASE_DB_PATH", pur)
    monkeypatch.setenv("PRODUCTION_DB_PATH", prod)
    monkeypatch.setenv("ITEM_DB_PATH", items)
    monkeypatch.setattr(grey_db, "_DB", grey)
    monkeypatch.setattr(grey_db, "_PRODUCTION_DB", prod)
    monkeypatch.setattr(purchase_db, "_DB", pur)
    monkeypatch.setattr(production_db, "_DB", prod)
    monkeypatch.setattr(item_db, "DB_PATH", items)
    grey_db.init_db()
    purchase_db.init_db()
    production_db.init_db()
    item_db.init_db()
    yield


def _item(code: str, qty: float, day: str = "2026-12-01") -> int:
    sfg = next(t["id"] for t in item_db.list_item_types() if t["code"] == "SFG")
    item_id = item_db.create_item(item_code=code, item_name=code, item_type_id=sfg)
    if qty:
        item_db.adjust_item_stock(
            item_id, qty, "IN", entry_date=day, reason="Opening Stock", created_by="admin",
        )
    return item_id


def _adj_count(code: str) -> int:
    conn = item_db._connect()
    try:
        return int(conn.execute(
            "SELECT COUNT(*) FROM item_stock_adjustments WHERE item_code=?", (code,)
        ).fetchone()[0])
    finally:
        conn.close()


def _stock(code: str) -> float:
    conn = item_db._connect()
    try:
        row = conn.execute("SELECT stock FROM items WHERE item_code=?", (code,)).fetchone()
        return float(row["stock"] or 0)
    finally:
        conn.close()


def test_qc_holds_rejected_metres_and_dispatch_is_the_only_out():
    code = "P900"
    _item(code, 100)
    grey_db.insert_printed_fabric_unchecked(
        code, 100, fabric_name="Floral", printer="PrintCo",
        jwo_ref="JWO-9", grn_ref="GRN-9", receive_date="2026-12-01",
    )
    before = _adj_count(code)
    result = grey_db.do_printed_fabric_qc({
        "fabric_code": code, "jwo_ref": "JWO-9",
        "passed_qty": 40, "reprocess_qty": 35, "permanent_qty": 25,
        "reason": "Shade", "defect": "Patchy print", "vendor": "PrintCo",
        "qc_date": "2026-12-03", "qc_by": "QC",
    })
    assert result["qc_id"]
    assert _adj_count(code) == before
    assert _stock(code) == 100
    led = fw.build_ledger(pcode=code)
    reject = next(r for r in led["rows"] if r["txn_type"] == fw.T_QC_REJECT)
    assert reject["is_transfer"] and reject["out_qty"] == 0 and reject["qty"] == 60
    st = fw.stock_by_pcode(code)[0]
    assert st["rejected"] == 60
    assert st["free"] == 40
    assert st["physical"] == 100
    assert alloc.printed_opening_allocatable(code)["allocatable"] == 0

    rp = rej.create_reprocess(result["qc_id"], 35, expected_date="2020-01-01", vendor="PrintCo")
    assert _stock(code) == 100
    rej.dispatch_reprocess(rp["rp_number"], 35, doc_date="2026-12-04")
    assert _stock(code) == 65
    with pytest.raises(ValueError):
        rej.dispatch_reprocess(rp["rp_number"], 35)
    rej.receive_reprocess(rp["rp_number"], 10, doc_date="2026-12-06")
    conn = grey_db._connect()
    try:
        pending = conn.execute(
            """SELECT COALESCE(SUM(qty),0) FROM printed_fabric_stock
               WHERE fabric_code=? AND status='Unchecked'""",
            (code,),
        ).fetchone()[0]
        vendor = conn.execute(
            "SELECT vendor_qty FROM fabric_rejected_balance WHERE qc_id=? AND disposition='reprocess'",
            (result["qc_id"],),
        ).fetchone()[0]
    finally:
        conn.close()
    assert float(pending) == 10
    assert float(vendor) == 25
    assert _stock(code) == 75

    ret = rej.create_vendor_return(result["qc_id"], 25, remarks="Permanent")
    assert _stock(code) == 75
    rej.dispatch_vendor_return(ret["return_no"], 25, doc_date="2026-12-07")
    assert _stock(code) == 50
    rows = fw.build_ledger(pcode=code)["rows"]
    dispatches = [r for r in rows if r["txn_type"] == fw.T_REJECT_DISPATCH]
    assert sorted(r["out_qty"] for r in dispatches) == [25.0, 35.0]
    assert not [r for r in rows if "Reprocessed fabric received" in str(r.get("remarks") or "")]
    note = rej.create_debit_note({
        "qc_id": result["qc_id"], "vendor": "PrintCo", "fabric_code": code,
        "jwo_ref": "JWO-9", "grn_ref": "GRN-9", "rejected_qty": 25,
        "grey_qty": 26, "grey_rate": 80, "process_charges": 500,
        "transport_charges": 100, "other_charges": 50, "remarks": "Shade recovery",
    })
    assert note["total_amount"] == round(26 * 80 + 500 + 100 + 50, 3)
    assert "FDN" in rej.debit_html(note["debit_no"])
    assert rp["rp_number"] in rej.challan_html(rp["rp_number"])
    report = rej.rejection_report(pcode=code)
    assert report["qc"][0]["rejected_qty"] == 60
    assert any(r["overdue"] for r in report["reprocess"])
    assert report["vendor_summary"][0]["vendor"] == "PrintCo"
    assert report["history"]


def test_historical_settle_parks_only_metres_still_in_free_stock():
    p501 = "P501Floral Green Cotton"
    _item(p501, 3221.6, "2026-12-04")
    conn = grey_db._connect()
    conn.execute(
        """INSERT INTO printed_fabric_stock(
            fabric_code, qty, passed_qty, failed_qty, status, qc_date, jwo_ref, grn_ref, printer)
           VALUES (?,0,0,2515,'QC Done','2026-12-03','JWO-0002','GRN-0004','Printer')""",
        (p501,),
    )
    conn.execute(
        """INSERT INTO printed_fabric_checked_stock(
            fabric_code, checked_qty, passed_qty, reserved_qty, available_qty)
           VALUES (?,?,0,0,?)""",
        (p501, 3221.6, 3221.6),
    )
    p500 = "P500Border Green Cotton"
    item_id = _item(p500, 1249.75, "2026-12-04")
    item_db.adjust_item_stock(
        item_id, 786, "OUT", entry_date="2026-12-05",
        reason="Stock Adjustment", created_by="admin",
    )
    conn.execute(
        """INSERT INTO printed_fabric_stock(
            fabric_code, qty, failed_qty, status, qc_date, jwo_ref, grn_ref)
           VALUES (?,0,786,'QC Done','2026-12-03','JWO-0002','GRN-0004')""",
        (p500,),
    )
    conn.execute(
        """INSERT INTO printed_fabric_checked_stock(
            fabric_code, checked_qty, reserved_qty, available_qty)
           VALUES (?,?,0,?)""",
        (p500, 1249.75, 1249.75),
    )
    p554 = "P554Floral Cotton"
    _item(p554, 146, "2026-12-04")
    conn.execute(
        """INSERT INTO printed_fabric_stock(
            fabric_code, qty, failed_qty, status, qc_date, grn_ref)
           VALUES (?,0,1762.5,'QC Done','2026-12-03','GRN-0006')""",
        (p554,),
    )
    conn.execute(
        """INSERT INTO printed_fabric_checked_stock(
            fabric_code, checked_qty, reserved_qty, available_qty)
           VALUES (?,?,0,?)""",
        (p554, 146, 146),
    )
    conn.commit()
    conn.close()

    before = {c: _adj_count(c) for c in (p501, p500, p554)}
    out = rej.settle_historical_qc_rejects()
    assert out["parked"] == [{"fabric_code": p501, "qty": 2515, "grn_ref": "GRN-0004"}]
    assert _stock(p501) == 3221.6
    assert _adj_count(p501) == before[p501]
    conn = grey_db._connect()
    try:
        avail = conn.execute(
            "SELECT available_qty, reserved_qty FROM printed_fabric_checked_stock WHERE fabric_code=?",
            (p501,),
        ).fetchone()
        assert float(avail["available_qty"]) == pytest.approx(706.6)
        assert float(avail["reserved_qty"]) == 0
        held = conn.execute(
            "SELECT SUM(inhouse_qty) FROM fabric_rejected_balance WHERE fabric_code=?",
            (p501,),
        ).fetchone()[0]
        assert float(held) == 2515
        p500_avail = conn.execute(
            "SELECT available_qty FROM printed_fabric_checked_stock WHERE fabric_code=?",
            (p500,),
        ).fetchone()[0]
        assert float(p500_avail) == 463.75
        p554_held = conn.execute(
            "SELECT COALESCE(SUM(inhouse_qty),0) FROM fabric_rejected_balance WHERE fabric_code=?",
            (p554,),
        ).fetchone()[0]
        assert float(p554_held) == 0
        assert float(conn.execute(
            "SELECT available_qty FROM printed_fabric_checked_stock WHERE fabric_code=?",
            (p554,),
        ).fetchone()[0]) == 146
    finally:
        conn.close()
    assert _adj_count(p500) == before[p500]
    assert _stock(p500) == 463.75
    again = rej.settle_historical_qc_rejects()
    assert again["parked"] == []
    assert alloc.printed_opening_allocatable(p501)["allocatable"] == 0
    st = fw.stock_by_pcode(p501)[0]
    assert st["physical"] == 3221.6
    assert st["free"] == 706.6
    assert st["rejected"] == 2515
    led = fw.build_ledger(pcode=p501)
    reject = next(r for r in led["rows"] if r["txn_type"] == fw.T_QC_REJECT)
    assert reject["is_transfer"] and reject["qty"] == 2515
    assert reject["out_qty"] == 0
    from backend.routers.item import get_item_tracking
    track = get_item_tracking(p501)
    held = [t for t in track["transactions"] if t["direction"] == "TRANSFER"]
    assert len(held) == 1 and held[0]["qty"] == 2515
    assert track["total_in"] == pytest.approx(3221.6)
    assert track["total_out"] == 0
    assert track["current_stock"] == pytest.approx(3221.6)

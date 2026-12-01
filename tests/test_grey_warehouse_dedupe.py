"""Grey Fabric Warehouse — no duplicate P-Codes; tracker QC → checked; opening sync."""
from __future__ import annotations

import pytest

from backend.db import grey_db, item_db
from backend.services import fabric_warehouse as fw


@pytest.fixture(autouse=True)
def iso(tmp_path, monkeypatch):
    grey = str(tmp_path / "grey.db")
    items = str(tmp_path / "items.db")
    monkeypatch.setenv("GREY_DB_PATH", grey)
    monkeypatch.setenv("ITEM_DB_PATH", items)
    monkeypatch.setattr(grey_db, "_DB", grey)
    monkeypatch.setattr(item_db, "DB_PATH", items)
    grey_db.init_db()
    item_db.init_db()
    yield


def _gf(code: str, stock: float = 0.0) -> int:
    gid = item_db._connect().execute("SELECT id FROM item_types WHERE code='GF'").fetchone()[0]
    iid = item_db.create_item(code, code, gid, uom="MTR")
    if stock > 0:
        item_db.adjust_item_stock(iid, stock, "IN", entry_date="2026-11-01", reason="Opening Stock")
    return iid


def test_stock_by_pcode_no_duplicate_zero_row_for_tracker_fabric():
    _gf('Cotton Malmal 80X72 48"', 0)
    conn = grey_db._connect()
    conn.execute(
        """INSERT INTO grey_tracker(
            tracker_key, po_number, material_code, material_name, received_qty, checked_qty,
            passed_qty, status, qc_status)
           VALUES ('GT-1','PO-1',?,?,5000,5000,5000,'Closed','Pass')""",
        ('Cotton Malmal 80X72 48"', 'Cotton Malmal 80X72 48"'),
    )
    conn.commit()
    conn.close()
    # Before sync: still one coalesced row (not Zero + Unchecked twin)
    rows = [r for r in fw.stock_by_pcode(stock_category="grey") if "MALMAL 80X72 48" in r["pcode"].upper()]
    assert len(rows) == 1


def test_sync_tracker_qc_makes_free_checked():
    _gf('Cotton Malmal 80X72 48"', 0)
    conn = grey_db._connect()
    conn.execute(
        """INSERT INTO grey_tracker(
            tracker_key, po_number, material_code, material_name, received_qty, checked_qty,
            passed_qty, status, qc_status)
           VALUES ('GT-2','PO-2',?,?,5000,5000,5000,'Closed','Pass')""",
        ('Cotton Malmal 80X72 48"', 'Cotton Malmal 80X72 48"'),
    )
    conn.commit()
    conn.close()
    r = grey_db.sync_grey_tracker_qc_to_checked_stock(dry_run=False)
    assert r["synced"] >= 1
    stock = fw.stock_by_pcode(pcode='Cotton Malmal 80X72 48"', stock_category="grey")
    assert len(stock) == 1
    assert stock[0]["checked"] == 5000
    assert stock[0]["unchecked"] == 0
    assert stock[0]["free"] == 5000


def test_opening_to_checked_sets_free_from_item_master():
    _gf('Slub 20x20 48"', 4258.375)
    out = grey_db.convert_grey_opening_to_checked('Slub 20x20 48"', reason="physically verified")
    assert out["checked_total"] == 4258.375
    stock = fw.stock_by_pcode(pcode='Slub 20x20 48"', stock_category="grey")
    assert stock[0]["free"] == pytest.approx(4258.375)
    assert stock[0]["physical"] == pytest.approx(4258.375)


def test_delete_item_reports_stock_history_blocker():
    iid = _gf("DUP-GREY-1", 10)
    with pytest.raises(ValueError, match="stock adjustment"):
        item_db.delete_item(iid)


def test_exact_pcode_does_not_pull_related_malmal_name():
    """Selecting MALMAL must not include Cotton Malmal metres via substring match."""
    _gf('MALMAL 80X72 48"', 0)
    _gf('Cotton Malmal 80X72 48"', 0)
    conn = grey_db._connect()
    conn.execute(
        """INSERT INTO fabric_checked_stock(
            fabric_code, fabric_name, checked_qty, passed_qty, reserved_qty, available_qty)
           VALUES (?,?,5000,5000,0,5000)""",
        ('Cotton Malmal 80X72 48"', 'Cotton Malmal 80X72 48"'),
    )
    conn.commit()
    conn.close()
    malmal = fw.stock_by_pcode(pcode='MALMAL 80X72 48"', stock_category="grey")
    assert all(r["pcode"].upper() == 'MALMAL 80X72 48"' for r in malmal)
    assert sum(r["physical"] for r in malmal) == 0
    cotton = fw.stock_by_pcode(pcode='Cotton Malmal 80X72 48"', stock_category="grey")
    assert cotton[0]["physical"] == 5000


def test_deactivate_zeros_grey_checked_and_hides_from_pickers():
    iid = _gf('Cotton Malmal 80X72 48"', 0)
    conn = grey_db._connect()
    conn.execute(
        """INSERT INTO fabric_checked_stock(
            fabric_code, fabric_name, checked_qty, passed_qty, reserved_qty, available_qty)
           VALUES (?,?,5000,5000,0,5000)""",
        ('Cotton Malmal 80X72 48"', 'Cotton Malmal 80X72 48"'),
    )
    conn.execute(
        """INSERT INTO grey_tracker(
            tracker_key, po_number, material_code, material_name, received_qty, checked_qty,
            passed_qty, status, qc_status)
           VALUES ('GT-DUP','PO-DUP',?,?,5000,5000,5000,'Closed','Pass')""",
        ('Cotton Malmal 80X72 48"', 'Cotton Malmal 80X72 48"'),
    )
    conn.commit()
    conn.close()
    out = item_db.deactivate_item(iid, reason="Duplicate fabric code")
    assert "INACTIVE" in out["item_code"].upper()
    assert out["fabric_stock"]["grey"]["rows"] == 1
    assert out["fabric_stock"]["grey"]["tracker_rows"] == 1
    # Live stock under old name is gone; inactive code is hidden from catalog.
    assert fw.stock_by_pcode(pcode='Cotton Malmal 80X72 48"', stock_category="grey") == []
    catalog = fw.stock_by_pcode(stock_category="grey", include_zero=True)
    assert not any("INACTIVE" in r["pcode"].upper() for r in catalog)
    assert not any(
        r["pcode"].upper() == 'COTTON MALMAL 80X72 48"' and r["physical"] > 0 for r in catalog
    )
    assert item_db.list_items(search="Cotton Malmal", active_only=True) == []
    inactive = item_db.list_items(search="Cotton Malmal", active_only=False)
    assert len(inactive) == 1
    assert item_db.is_inactive_item_code(inactive[0]["item_code"])
    deact = item_db.deactivate_item(iid, reason="Duplicate")
    assert "INACTIVE" in deact["item_code"].upper()

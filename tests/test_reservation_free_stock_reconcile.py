"""Free Stock must follow Active + JO Created holds; ledger keeps original alloc after release."""
from __future__ import annotations

import pytest

from backend.db import grey_db
from backend.services.fabric_allocation_engine import release_printed_allocation
from backend.services.fabric_code_normalize import reconcile_printed_checked_vs_reservations
from backend.services import fabric_warehouse as fw


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    grey = str(tmp_path / "grey.db")
    monkeypatch.setenv("GREY_DB_PATH", grey)
    monkeypatch.setattr(grey_db, "_DB", grey)
    grey_db.init_db()
    yield


def _seed_jo_created_hold(code="D11Brown Lycra", physical=868.0, held=280.0):
    conn = grey_db._connect()
    conn.execute(
        """INSERT INTO printed_fabric_checked_stock(
            fabric_code, fabric_name, checked_qty, passed_qty, reserved_qty, available_qty)
           VALUES (?,?,?,?,?,?)""",
        (code, code, physical, physical, held, physical - held),
    )
    conn.execute(
        """INSERT INTO printed_fabric_reservations(
            fabric_code, fabric_name, so_number, sku, qty, unit, status, remarks,
            reservation_kind, stage)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (code, code, "SO-0009", "SKU-L", held, "MTR", "JO Created", "MRP", "so", "RESERVED"),
    )
    conn.commit()
    conn.close()


def test_jo_created_counts_as_so_allocated_and_blocks_free():
    _seed_jo_created_hold()
    vis = grey_db.printed_stock_visibility("D11Brown Lycra")[0]
    assert vis["so_allocated"] == 280
    assert vis["free_available"] == 588
    assert vis["advance_reserved"] == 0


def test_release_jo_created_restores_full_free():
    _seed_jo_created_hold()
    rid = grey_db._connect().execute("SELECT id FROM printed_fabric_reservations").fetchone()[0]
    release_printed_allocation(rid, reason="Stale JO Created after Active-only filter")
    vis = grey_db.printed_stock_visibility("D11Brown Lycra")[0]
    assert vis["so_allocated"] == 0
    assert vis["free_available"] == 868
    row = grey_db._connect().execute(
        "SELECT reserved_qty, available_qty FROM printed_fabric_checked_stock"
    ).fetchone()
    assert float(row["reserved_qty"]) == 0
    assert float(row["available_qty"]) == 868


def test_ledger_shows_original_allocation_after_full_release():
    _seed_jo_created_hold()
    conn = grey_db._connect()
    rid = int(conn.execute("SELECT id FROM printed_fabric_reservations").fetchone()[0])
    conn.close()
    release_printed_allocation(rid, reason="release all")
    events = fw.collect_events()
    code_ev = [e for e in events if e["pcode"] == "D11Brown Lycra" and e["ref_no"] == f"RES-{rid}"]
    alloc = [e for e in code_ev if e["so_alloc_delta"] > 0]
    rel = [e for e in code_ev if e["so_alloc_delta"] < 0]
    assert alloc and alloc[0]["so_alloc_delta"] == 280
    assert rel and rel[0]["so_alloc_delta"] == -280


def test_align_bulk_sfg_matches_item_master_and_keeps_reservations(tmp_path, monkeypatch):
    from backend.db import item_db
    from backend.services.fabric_code_normalize import align_bulk_sfg_checked_to_item_master

    items = str(tmp_path / "items.db")
    monkeypatch.setenv("ITEM_DB_PATH", items)
    monkeypatch.setattr(item_db, "DB_PATH", items)
    item_db.init_db()
    sfg = item_db._connect().execute("SELECT id FROM item_types WHERE code='SFG'").fetchone()[0]
    iid = item_db.create_item("P224Test", "P224Test", sfg, uom="MTR")
    item_db.adjust_item_stock(
        iid, 827.6, "IN", entry_date="2026-12-01",
        reason="Opening Stock — physical count", reference_no="BULK-OPEN-2026-12-01",
    )
    conn = grey_db._connect()
    conn.execute(
        """INSERT INTO printed_fabric_checked_stock(
            fabric_code, fabric_name, checked_qty, passed_qty, reserved_qty, available_qty)
           VALUES ('P224Test','P224Test',1313.25,1313.25,40,1273.25)"""
    )
    conn.execute(
        """INSERT INTO printed_fabric_reservations(
            fabric_code, fabric_name, so_number, sku, qty, unit, status, remarks,
            reservation_kind, stage)
           VALUES ('P224Test','P224Test','SO-1','SKU',40,'MTR','Active','hold','so','RESERVED')"""
    )
    conn.commit()
    conn.close()
    out = align_bulk_sfg_checked_to_item_master(dry_run=False)
    assert out["aligned"] == 1
    row = grey_db._connect().execute(
        "SELECT checked_qty, reserved_qty, available_qty FROM printed_fabric_checked_stock"
    ).fetchone()
    assert float(row["checked_qty"]) == 827.6
    assert float(row["reserved_qty"]) == 40
    assert float(row["available_qty"]) == pytest.approx(787.6)
    still = grey_db._connect().execute(
        "SELECT qty, status FROM printed_fabric_reservations"
    ).fetchone()
    assert float(still["qty"]) == 40 and still["status"] == "Active"
    # Second run does not add stock or adjustments.
    before = item_db._connect().execute("SELECT COUNT(*) FROM item_stock_adjustments").fetchone()[0]
    again = align_bulk_sfg_checked_to_item_master(dry_run=False)
    after = item_db._connect().execute("SELECT COUNT(*) FROM item_stock_adjustments").fetchone()[0]
    assert again["aligned"] == 0
    assert again["unchanged"] == 1
    assert after == before


def test_reconcile_fixes_desynced_reserved():
    conn = grey_db._connect()
    conn.execute(
        """INSERT INTO printed_fabric_checked_stock(
            fabric_code, fabric_name, checked_qty, passed_qty, reserved_qty, available_qty)
           VALUES ('FX','FX',100,100,50,10)"""
    )
    # No open reservations — reserved should drop to 0, available to 100
    conn.commit()
    conn.close()
    r = reconcile_printed_checked_vs_reservations(dry_run=False)
    assert r["fixed"] >= 1
    row = grey_db._connect().execute(
        "SELECT reserved_qty, available_qty FROM printed_fabric_checked_stock WHERE fabric_code='FX'"
    ).fetchone()
    assert float(row["reserved_qty"]) == 0
    assert float(row["available_qty"]) == 100

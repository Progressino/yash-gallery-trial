"""Cancel a duplicate Job Order and reverse its confirmed material issue."""
from __future__ import annotations

import pytest

from backend.db import item_db, production_db, purchase_db


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    purchase = str(tmp_path / "purchase.db")
    production = str(tmp_path / "production.db")
    items = str(tmp_path / "items.db")
    grey = str(tmp_path / "grey.db")
    monkeypatch.setenv("PURCHASE_DB_PATH", purchase)
    monkeypatch.setenv("PRODUCTION_DB_PATH", production)
    monkeypatch.setenv("ITEM_DB_PATH", items)
    monkeypatch.setenv("GREY_DB_PATH", grey)
    monkeypatch.setattr(purchase_db, "_DB", purchase)
    monkeypatch.setattr(production_db, "_DB", production)
    monkeypatch.setattr(item_db, "DB_PATH", items)
    purchase_db.init_db()
    production_db.init_db()
    item_db.init_db()
    yield


def _jwo(processor: str) -> tuple[int, str]:
    num = purchase_db.create_jwo({
        "processor_name": processor,
        "so_reference": "",
        "lines": [{
            "input_material": "GF-1",
            "input_qty": 20,
            "output_material": "PF-1",
            "output_qty": 18,
            "process_type": "Printing",
            "rate": 1,
        }],
    })
    conn = purchase_db._connect()
    row = conn.execute("SELECT id FROM jwo_headers WHERE jwo_number=?", (num,)).fetchone()
    conn.close()
    return int(row["id"]), num


def test_duplicate_jwo_cancel_reverses_confirmed_min_and_leaves_the_original():
    keep_id, keep_no = _jwo("Printer A")
    dup_id, dup_no = _jwo("Printer A")
    min_no = purchase_db.create_min({
        "jwo_reference": dup_no,
        "lines": [{"material_code": "GF-1", "issue_qty": 20, "rate": 1}],
    })
    conn = purchase_db._connect()
    min_id = conn.execute("SELECT id FROM material_issue_notes WHERE min_number=?", (min_no,)).fetchone()["id"]
    conn.execute("UPDATE material_issue_notes SET jwo_id=? WHERE id=?", (dup_id, min_id))
    conn.commit()
    conn.close()
    purchase_db.update_min_status(min_id, "Confirmed")

    with pytest.raises(ValueError, match="confirmed"):
        purchase_db.update_jwo_status(dup_id, "Cancelled")
    with pytest.raises(ValueError, match="returned"):
        purchase_db.cancel_duplicate_jwo(dup_id, reason="Duplicate of the first order", material_returned=False)

    done = purchase_db.cancel_duplicate_jwo(
        dup_id,
        reason="Duplicate created before the requisition fix",
        actor="manager",
        material_returned=True,
    )
    assert done["status"] == "Cancelled"
    assert min_no in done["reversed_mins"]

    conn = purchase_db._connect()
    statuses = {
        r["jwo_number"]: r["status"]
        for r in conn.execute("SELECT jwo_number, status FROM jwo_headers").fetchall()
    }
    min_status = conn.execute("SELECT status, stock_posted FROM material_issue_notes WHERE id=?", (min_id,)).fetchone()
    conn.close()
    assert statuses[dup_no] == "Cancelled"
    assert statuses[keep_no] != "Cancelled"
    assert min_status["status"] == "Cancelled"
    assert int(min_status["stock_posted"] or 0) == 0
    history = purchase_db.list_jwo_cancel_audit(dup_id)
    assert history and "Duplicate" in history[0]["reason"]
    assert keep_id

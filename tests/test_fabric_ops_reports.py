"""Fabric operations reports — checking, aging, printing JO, grey issue, processor."""
from __future__ import annotations

import sqlite3
from datetime import date, timedelta

import pytest

from backend.db import grey_db, item_db, purchase_db, sales_db
from backend.services import fabric_ops_reports as ops


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    grey = str(tmp_path / "grey.db")
    pur = str(tmp_path / "purchase.db")
    items = str(tmp_path / "items.db")
    sales = str(tmp_path / "sales.db")
    monkeypatch.setenv("GREY_DB_PATH", grey)
    monkeypatch.setenv("PURCHASE_DB_PATH", pur)
    monkeypatch.setenv("ITEM_DB_PATH", items)
    monkeypatch.setenv("SALES_DB_PATH", sales)
    monkeypatch.setattr(grey_db, "_DB", grey)
    monkeypatch.setattr(purchase_db, "_DB", pur)
    monkeypatch.setattr(item_db, "DB_PATH", items)
    monkeypatch.setattr(sales_db, "_DB", sales)
    grey_db.init_db()
    purchase_db.init_db()
    item_db.init_db()
    sales_db.init_db()
    yield


def _types():
    return {r["code"]: r["id"] for r in item_db.list_item_types()}


def _bom(parent_id, child_id, child_name, qty, ctype):
    bom = item_db.create_bom(parent_id, "Default", is_default=1)
    item_db.add_bom_line(
        bom, child_name, component_type=ctype, quantity=qty, unit="MTR", component_item_id=child_id,
    )


def test_checking_and_aging_buckets():
    old = (date.today() - timedelta(days=40)).isoformat()
    recent = date.today().isoformat()
    grey_db.insert_printed_fabric_unchecked(
        "P100", 25, fabric_name="Floral", printer="A", jwo_ref="JWO-1", grn_ref="GRN-1", receive_date=old,
    )
    grey_db.insert_printed_fabric_unchecked(
        "P200", 8, fabric_name="Dot", printer="A", jwo_ref="JWO-2", grn_ref="GRN-2", receive_date=recent,
    )
    grey_db.do_printed_fabric_qc({
        "fabric_code": "P200", "jwo_ref": "JWO-2", "passed_qty": 8, "failed_qty": 0,
        "qc_by": "QC", "qc_date": recent,
    })
    check = ops.checking_report(from_date=recent, to_date=recent, view="date")
    assert check["totals"]["passed_qty"] == 8
    assert check["rows"][0]["date"] == recent

    aging = ops.aging_report(stage="unchecked")
    buckets = {b["bucket"]: b["qty"] for b in aging["buckets"]}
    assert buckets["Above 30 Days"] == 25
    assert "0-7 Days" not in buckets
    detail = ops.aging_report(stage="unchecked", bucket="Above 30 Days")
    assert detail["lines"][0]["fabric_code"] == "P100"
    assert detail["lines"][0]["grn_ref"] == "GRN-1"

    checked = ops.aging_report(stage="checked", pcode="P200")
    assert checked["total_qty"] == 8
    assert checked["lines"][0]["bucket"] == "0-7 Days"


def test_printing_jo_pending_days_separate_from_overdue():
    created = (date.today() - timedelta(days=10)).isoformat()
    due = (date.today() - timedelta(days=2)).isoformat()
    num = purchase_db.create_jwo({
        "jwo_date": created,
        "processor_name": "Print House",
        "so_reference": "SO-1",
        "expected_return_date": due,
        "lines": [{
            "input_material": "Rayon",
            "input_qty": 102,
            "output_material": "P100",
            "output_qty": 100,
        }],
    })
    rep = ops.printing_jo_report()
    row = rep["rows"][0]
    assert row["jwo_number"] == num
    assert row["state"] == "Issue Pending"
    assert row["grey_balance"] == 102
    assert row["pending_days"] == 10
    assert row["overdue_days"] == 2
    assert row["delayed"] is True
    assert row["display_status"] == "Delayed"
    assert ops.printing_jo_report(status="Delayed")["totals"]["job_orders"] == 1
    assert ops.printing_jo_detail(num)["rows"][0]["pcode"] == "P100"


def test_grey_issue_counted_once_and_stock_not_reused():
    types = _types()
    fg1 = item_db.create_item("K1", "Kurta", types["FG"], uom="PCS")
    fg2 = item_db.create_item("K2", "Kurta 2", types["FG"], uom="PCS")
    p = item_db.create_item("P100", "Floral", types["SFG"], uom="MTR")
    g = item_db.create_item("Rayon", "Rayon Grey", types["GF"], uom="MTR")
    conn = sqlite3.connect(item_db.DB_PATH)
    conn.execute("UPDATE items SET stock=200 WHERE id=?", (g,))
    conn.commit()
    conn.close()
    _bom(fg1, p, "P100", 1, "SFG")
    _bom(fg2, p, "P100", 1, "SFG")
    _bom(p, g, "Rayon", 1, "GF")
    so1 = sales_db.create_order({"so_date": "2026-12-01", "status": "Open", "lines": [{"sku": "K1", "qty": 200}]})
    sales_db.create_order({"so_date": "2026-12-02", "status": "Open", "lines": [{"sku": "K2", "qty": 150}]})

    rep = ops.grey_issue_pending()
    assert len(rep["rows"]) == 2
    summary = rep["summary"][0]
    assert summary["grey_code"] == "Rayon"
    assert summary["grey_issue_pending"] == 350
    assert summary["inhouse_available"] == 200
    assert summary["immediately_issuable"] == 200
    assert summary["balance_shortage"] == 150
    # Oldest SO takes the in-house metres.
    first = next(r for r in rep["rows"] if r["so_number"] == so1)
    assert first["immediately_issuable"] == 200
    assert first["balance_shortage"] == 0

    # Job Order for the full first requirement must not add a second row,
    # and issued grey reduces pending.
    num = purchase_db.create_jwo({
        "jwo_date": "2026-12-03",
        "processor_name": "Print House",
        "so_reference": so1,
        "lines": [{
            "input_material": "Rayon", "input_qty": 200,
            "output_material": "P100", "output_qty": 200,
        }],
    })
    pc = sqlite3.connect(purchase_db._DB)
    pc.execute("UPDATE material_issue_notes SET status='Confirmed' WHERE jwo_reference=?", (num,))
    pc.commit()
    pc.close()
    after = ops.grey_issue_pending()
    assert len(after["rows"]) == 1
    assert after["rows"][0]["so_number"] != so1
    assert after["totals"]["grey_issue_pending"] == 150
    created = ops.grey_issue_pending(jo_created="no")
    assert all(r["jo_created"] == "Not created" for r in created["rows"])


def test_processor_extra_grey_is_not_pending_production():
    types = _types()
    fg = item_db.create_item("K1", "Kurta", types["FG"], uom="PCS")
    p = item_db.create_item("P100", "Floral", types["SFG"], uom="MTR")
    g = item_db.create_item("Rayon", "Rayon Grey", types["GF"], uom="MTR")
    _bom(fg, p, "P100", 1, "SFG")
    _bom(p, g, "Rayon", 1.02, "GF")
    so = sales_db.create_order({"so_date": "2026-12-01", "status": "Open", "lines": [{"sku": "K1", "qty": 100}]})
    num = purchase_db.create_jwo({
        "processor_name": "Print House",
        "so_reference": so,
        "lines": [{
            "input_material": "Rayon", "input_qty": 102,
            "output_material": "P100", "output_qty": 100,
        }],
    })
    pc = sqlite3.connect(purchase_db._DB)
    pc.execute("UPDATE material_issue_notes SET status='Confirmed' WHERE jwo_reference=?", (num,))
    pc.execute(
        """UPDATE min_lines SET issue_qty=500
           WHERE min_id=(SELECT id FROM material_issue_notes WHERE jwo_reference=?)""",
        (num,),
    )
    pc.commit()
    pc.close()
    proc = ops.processor_report(processor="Print House")
    row = proc["rows"][0]
    assert row["grey_issued"] == 500
    # The extra 398 was not marked as advance, so it stays on this job.
    assert row["allocated_to_jobs"] == 500
    assert row["advance_grey"] == 0
    assert row["extra_printing"] == 398
    detail = ops.processor_detail("Print House")["rows"][0]
    assert detail["printed_pending"] == 100
    assert detail["under_processing"] == 100
    # A new requirement can see the extra grey, and it is not auto-purchased away
    # nor deducted.
    nxt_fg = item_db.create_item("K9", "Next", types["FG"], uom="PCS")
    _bom(nxt_fg, p, "P100", 1, "SFG")
    sales_db.create_order({"so_date": "2026-12-04", "status": "Open", "lines": [{"sku": "K9", "qty": 200}]})
    pending = ops.grey_issue_pending(pcode="P100")
    # First SO is fully issued (102 required, 500 issued) so only the new 204 remains.
    assert len(pending["rows"]) == 1
    assert pending["rows"][0]["grey_issue_pending"] == pytest.approx(204, abs=0.01)
    assert pending["rows"][0]["processor_advance_qty"] == 0
    assert pending["rows"][0]["purchase_requirement"] == pytest.approx(204, abs=0.01)

    pc = sqlite3.connect(purchase_db._DB)
    pc.execute(
        """UPDATE min_lines SET advance_qty=398
           WHERE min_id=(SELECT id FROM material_issue_notes WHERE jwo_reference=?)""",
        (num,),
    )
    pc.commit()
    pc.close()
    marked = ops.processor_report(processor="Print House")["rows"][0]
    assert marked["grey_issued"] == 500
    assert marked["allocated_to_jobs"] == 102
    assert marked["advance_grey"] == 398
    assert marked["extra_printing"] == 0
    held = ops.grey_issue_pending(pcode="P100")
    assert held["rows"][0]["processor_advance_qty"] == 398
    assert held["rows"][0]["purchase_requirement"] == pytest.approx(204, abs=0.01)


def test_same_grey_is_counted_once_per_pcode():
    num = purchase_db.create_jwo({
        "processor_name": "Alif Udhyog",
        "so_reference": "SO-0015",
        "lines": [
            {"input_material": "Cambric", "input_qty": 703, "output_material": "P1198", "output_qty": 682.524},
            {"input_material": "Cambric", "input_qty": 630, "output_material": "P1199", "output_qty": 611.65},
        ],
    })
    pc = sqlite3.connect(purchase_db._DB)
    pc.execute("UPDATE material_issue_notes SET status='Confirmed' WHERE jwo_reference=?", (num,))
    pc.execute("UPDATE min_lines SET bom_issue_qty=461.337 WHERE output_material='P1198'")
    pc.execute("UPDATE min_lines SET bom_issue_qty=471.998 WHERE output_material='P1199'")
    pc.commit()
    pc.close()
    rep = ops.processor_report(processor="Alif")
    row = rep["rows"][0]
    assert row["grey_issued"] == pytest.approx(1333, abs=0.01)
    assert row["allocated_to_jobs"] == pytest.approx(1333, abs=0.01)
    assert row["advance_grey"] == 0
    assert row["extra_printing"] == pytest.approx(399.665, abs=0.01)
    assert row["printed_pending"] == pytest.approx(1294.174, abs=0.01)
    assert row["open_orders"] == 1
    by_p = {r["pcode"]: r["grey_issued"] for r in rep["lines"]}
    assert by_p == {"P1198": 703, "P1199": 630}
    printed = ops.printing_jo_report(processor="Alif")
    assert printed["totals"]["grey_issued"] == pytest.approx(1333, abs=0.01)
    # Header was left as Draft. The report still files it under the issue, not the manual status.
    assert printed["rows"][0]["state"] == "Issued to Processor"
    assert ops.printing_jo_report(status="Issued to Processor")["totals"]["job_orders"] == 1


def test_grey_pending_follows_the_style_bom_on_a_size_line():
    types = _types()
    style = item_db.create_item("KURTI", "KURTI", types["FG"], uom="PCS")
    item_db.create_item("KURTI-M", "KURTI", types["FG"], uom="PCS")
    p = item_db.create_item("P100", "Floral", types["SFG"], uom="MTR")
    g = item_db.create_item("Rayon", "Rayon Grey", types["GF"], uom="MTR")
    conn = sqlite3.connect(item_db.DB_PATH)
    conn.execute("UPDATE items SET stock=40 WHERE id=?", (g,))
    conn.commit()
    conn.close()
    style_bom = item_db.create_bom(style, "Style", is_default=0)
    item_db.add_bom_line(style_bom, "P100", component_type="SFG", quantity=2, unit="MTR", component_item_id=p)
    grey_bom = item_db.create_bom(p, "Grey", is_default=0)
    item_db.add_bom_line(grey_bom, "Rayon", component_type="GF", quantity=1.1, unit="MTR", component_item_id=g)
    so = sales_db.create_order({
        "so_date": "2026-11-01", "status": "Approved",
        "lines": [{"sku": "KURTI-M", "qty": 10}, {"sku": "KURTI-L", "qty": 5}],
    })
    # Both sizes use the style BOM and become one Sales Order + P-Code row.
    # 15 pcs × 2 m printed × 1.1 grey = 33.
    rep = ops.grey_issue_pending()
    assert len(rep["rows"]) == 1
    row = rep["rows"][0]
    assert row["so_number"] == so
    assert row["pcode"] == "P100"
    assert row["grey_code"] == "Rayon"
    assert row["grey_issue_pending"] == pytest.approx(33, abs=0.01)
    assert row["jo_created"] == "Not created"
    assert row["pr_numbers"] == ""
    assert row["immediately_issuable"] == pytest.approx(33)
    assert rep["date_scope"] == ""
    dated = ops.grey_issue_pending(from_date="2026-12-01")
    assert dated["rows"] == []
    assert dated["date_scope"] == "sales_order_date"

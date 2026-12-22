"""Excess job-order receiving, purchase tolerance, and requisition conversion."""
from __future__ import annotations

import pytest

from backend.db import production_db, purchase_db


@pytest.fixture(autouse=True)
def isolated_dbs(tmp_path, monkeypatch):
    purchase = str(tmp_path / "purchase.db")
    production = str(tmp_path / "production.db")
    grey = str(tmp_path / "grey.db")
    monkeypatch.setenv("PURCHASE_DB_PATH", purchase)
    monkeypatch.setenv("PRODUCTION_DB_PATH", production)
    monkeypatch.setenv("GREY_DB_PATH", grey)
    monkeypatch.setattr(purchase_db, "_DB", purchase)
    monkeypatch.setattr(production_db, "_DB", production)
    purchase_db.init_db()
    production_db.init_db()
    yield


def _jwo(output_qty: float = 100) -> str:
    return purchase_db.create_jwo({
        "processor_name": "Printer",
        "lines": [{
            "input_material": "GF-1",
            "input_qty": 105,
            "output_material": "PF-1",
            "output_qty": output_qty,
            "process_type": "Printing",
            "rate": 1,
        }],
    })


def test_printing_receipt_may_exceed_expected_output():
    jwo = _jwo(100)
    num = purchase_db.create_grn({
        "grn_type": "JWO Receipt",
        "reference_number": jwo,
        "lines": [{"material_code": "PF-1", "accepted_qty": 102, "received_qty": 102, "rate": 1}],
    })
    assert num
    balance = purchase_db.get_jwo_receive_balance(jwo)
    line = balance["lines"][0]
    assert line["output_qty"] == 100
    assert line["expected_output_qty"] == 100
    assert line["actual_received_qty"] == 102
    assert line["excess_short_qty"] == 2
    conn = purchase_db._connect()
    try:
        still = conn.execute(
            "SELECT output_qty, input_qty FROM jwo_lines WHERE output_material='PF-1'"
        ).fetchone()
    finally:
        conn.close()
    assert still["output_qty"] == 100
    assert still["input_qty"] == 105


def test_po_excess_within_tolerance_needs_no_approval():
    po = purchase_db.create_po({
        "supplier_name": "Mill",
        "lines": [{"material_code": "GF-1", "material_name": "Grey", "po_qty": 100, "rate": 1}],
    })
    purchase_db.create_grn({
        "grn_type": "PO Receipt",
        "reference_number": po,
        "lines": [{"material_code": "GF-1", "accepted_qty": 108, "received_qty": 108, "rate": 1}],
    })
    rows = purchase_db.list_grns()
    assert rows[0]["status"] == "Draft"
    assert rows[0]["inventory_posted"] == 1
    balance = purchase_db.get_po_receive_balance(po)
    assert balance["lines"][0]["po_qty"] == 100
    assert balance["lines"][0]["actual_received_qty"] == 108
    assert balance["lines"][0]["excess_qty"] == 8


def test_po_excess_beyond_tolerance_waits_for_approval():
    po = purchase_db.create_po({
        "supplier_name": "Mill",
        "lines": [{"material_code": "GF-1", "material_name": "Grey", "po_qty": 100, "rate": 1}],
    })
    with pytest.raises(ValueError, match="reason"):
        purchase_db.create_grn({
            "grn_type": "PO Receipt",
            "reference_number": po,
            "lines": [{"material_code": "GF-1", "accepted_qty": 120, "received_qty": 120, "rate": 1}],
        })
    purchase_db.create_grn({
        "grn_type": "PO Receipt",
        "reference_number": po,
        "excess_reason": "Vendor roll was longer",
        "lines": [{"material_code": "GF-1", "accepted_qty": 120, "received_qty": 120, "rate": 1}],
    })
    grn = purchase_db.list_grns()[0]
    assert grn["status"] == "Pending Approval"
    assert int(grn["inventory_posted"] or 0) == 0
    purchase_db.approve_excess_grn(grn["id"], "manager")
    assert purchase_db.list_grns()[0]["status"] == "Approved"
    assert int(purchase_db.list_grns()[0]["inventory_posted"] or 0) == 0
    purchase_db.confirm_excess_grn(grn["id"], "manager")
    done = purchase_db.list_grns()[0]
    assert done["status"] == "Verified"
    assert int(done["inventory_posted"] or 0) == 1
    assert purchase_db.get_po_receive_balance(po)["lines"][0]["po_qty"] == 100


def test_requisition_line_closes_and_blocks_a_duplicate_job_order():
    conn = production_db._connect()
    conn.execute(
        """INSERT INTO mrp_material_commitments
           (so_number, material_code, material_name, unit, mrp_qty, status)
           VALUES ('SO-1', 'PF-1', 'Print', 'MTR', 500, 'Open')"""
    )
    conn.commit()
    conn.close()

    pr = purchase_db.create_pr({
        "so_reference": "SO-1",
        "pr_type": "Job Work",
        "source": "MRP",
        "lines": [{"material_code": "PF-1", "material_name": "Print", "material_type": "SFG", "required_qty": 500, "unit": "MTR"}],
    })
    prid = next(p["id"] for p in purchase_db.list_prs() if p["pr_number"] == pr)
    purchase_db.approve_pr(prid, "manager")
    purchase_db.create_jwo({
        "processor_name": "Printer",
        "pr_reference": pr,
        "so_reference": "SO-1",
        "lines": [{
            "input_material": "GF-1",
            "input_qty": 525,
            "output_material": "PF-1",
            "output_qty": 500,
            "rate": 1,
        }],
    })
    saved = next(p for p in purchase_db.list_prs() if p["pr_number"] == pr)
    line = saved["lines"][0]
    assert line["line_status"] == "Fully Converted"
    assert line["pending_qty"] == 0
    assert any(d["doc_type"] == "JWO" and d["qty"] == 500 for d in line["linked_docs"])

    with pytest.raises(ValueError, match="uncovered"):
        purchase_db.create_pr({
            "so_reference": "SO-1",
            "source": "MRP",
            "lines": [{"material_code": "PF-1", "required_qty": 500, "unit": "MTR"}],
        })

    jwo = line["linked_docs"][0]["doc_number"]
    jid = next(j["id"] for j in purchase_db.list_jwos() if j["jwo_number"] == jwo)
    purchase_db.update_jwo_status(jid, "Cancelled")
    reopened_pr = next(p for p in purchase_db.list_prs() if p["pr_number"] == pr)
    reopened = reopened_pr["lines"][0]
    assert reopened["pending_qty"] == 500
    assert reopened["line_status"] == "Open"
    assert reopened_pr["status"] == "Approved"
    with pytest.raises(ValueError, match="uncovered"):
        purchase_db.create_pr({
            "so_reference": "SO-1",
            "source": "MRP",
            "lines": [{"material_code": "PF-1", "required_qty": 500, "unit": "MTR"}],
        })
    replacement = purchase_db.create_jwo({
        "processor_name": "Printer",
        "pr_reference": pr,
        "so_reference": "SO-1",
        "lines": [{
            "input_material": "GF-1",
            "input_qty": 525,
            "output_material": "PF-1",
            "output_qty": 500,
            "rate": 1,
        }],
    })
    assert replacement
    closed = next(p for p in purchase_db.list_prs() if p["pr_number"] == pr)["lines"][0]
    assert closed["line_status"] == "Fully Converted"


def test_partial_job_order_leaves_only_the_balance_on_the_requisition():
    conn = production_db._connect()
    conn.execute(
        """INSERT INTO mrp_material_commitments
           (so_number, material_code, material_name, unit, mrp_qty, status)
           VALUES ('SO-2', 'PF-2', 'Print', 'MTR', 500, 'Open')"""
    )
    conn.commit()
    conn.close()
    pr = purchase_db.create_pr({
        "so_reference": "SO-2",
        "pr_type": "Job Work",
        "lines": [{"material_code": "PF-2", "required_qty": 500, "unit": "MTR"}],
    })
    purchase_db.create_jwo({
        "processor_name": "Printer",
        "pr_reference": pr,
        "so_reference": "SO-2",
        "lines": [{
            "input_material": "GF-2",
            "input_qty": 315,
            "output_material": "PF-2",
            "output_qty": 300,
            "rate": 1,
        }],
    })
    line = next(p for p in purchase_db.list_prs() if p["pr_number"] == pr)["lines"][0]
    assert line["line_status"] == "Partially Converted"
    assert line["pending_qty"] == 200
    with pytest.raises(ValueError, match="uncovered"):
        purchase_db.create_jwo({
            "processor_name": "Printer",
            "pr_reference": pr,
            "so_reference": "SO-2",
            "lines": [{
                "input_material": "GF-2",
                "input_qty": 315,
                "output_material": "PF-2",
                "output_qty": 300,
                "rate": 1,
            }],
        })


def test_po_can_receive_excess_after_the_ordered_quantity_is_already_in():
    po = purchase_db.create_po({
        "supplier_name": "Mill",
        "lines": [{"material_code": "GF-1", "material_name": "Grey", "po_qty": 100, "rate": 1}],
    })
    purchase_db.create_grn({
        "grn_type": "PO Receipt",
        "reference_number": po,
        "lines": [{"material_code": "GF-1", "accepted_qty": 100, "received_qty": 100, "rate": 1}],
    })
    purchase_db.create_grn({
        "grn_type": "PO Receipt",
        "reference_number": po,
        "lines": [{"material_code": "GF-1", "accepted_qty": 8, "received_qty": 8, "rate": 1}],
    })
    balance = purchase_db.get_po_receive_balance(po)
    assert balance["grn_blocked"] is False
    assert balance["lines"][0]["po_qty"] == 100
    assert balance["lines"][0]["actual_received_qty"] == 108


def test_duplicate_purchase_order_is_blocked_after_the_requisition_is_covered():
    conn = production_db._connect()
    conn.execute(
        """INSERT INTO mrp_material_commitments
           (so_number, material_code, material_name, unit, mrp_qty, status)
           VALUES ('SO-3', 'GF-3', 'Grey', 'MTR', 500, 'Open')"""
    )
    conn.commit()
    conn.close()
    pr = purchase_db.create_pr({
        "so_reference": "SO-3",
        "pr_type": "Purchase",
        "lines": [{"material_code": "GF-3", "required_qty": 500, "unit": "MTR"}],
    })
    purchase_db.create_po({
        "supplier_name": "Mill",
        "pr_reference": pr,
        "so_reference": "SO-3",
        "lines": [{"material_code": "GF-3", "material_name": "Grey", "po_qty": 500, "rate": 1}],
    })
    line = next(p for p in purchase_db.list_prs() if p["pr_number"] == pr)["lines"][0]
    assert line["line_status"] == "Fully Converted"
    with pytest.raises(ValueError, match="uncovered"):
        purchase_db.create_po({
            "supplier_name": "Mill",
            "so_reference": "SO-3",
            "lines": [{"material_code": "GF-3", "material_name": "Grey", "po_qty": 500, "rate": 1}],
        })

"""Printed-fabric QC rejection, reprocessing, vendor return and debit note.

A QC rejection moves metres from Unchecked into Rejected stock. It does not
reduce Item Master and it is not a warehouse OUT. Item Master is reduced only
when a return or reprocessing dispatch is confirmed.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime
from typing import Any, Optional

from ..db import grey_db, item_db

_EPS = 0.05


def _r(n: float) -> float:
    return round(float(n or 0), 3)


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _day() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def ensure_tables(conn: sqlite3.Connection) -> None:
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='fabric_debit_notes'"
    ).fetchone()
    if exists:
        return
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS fabric_qc_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fabric_code TEXT NOT NULL,
            fabric_name TEXT DEFAULT '',
            qc_date TEXT DEFAULT '',
            qc_by TEXT DEFAULT '',
            passed_qty REAL DEFAULT 0,
            reprocess_qty REAL DEFAULT 0,
            permanent_qty REAL DEFAULT 0,
            reason TEXT DEFAULT '',
            defect TEXT DEFAULT '',
            vendor TEXT DEFAULT '',
            jwo_ref TEXT DEFAULT '',
            grn_ref TEXT DEFAULT '',
            image_note TEXT DEFAULT '',
            source_stock_id INTEGER,
            created_at TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS fabric_rejected_balance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            qc_id INTEGER NOT NULL,
            fabric_code TEXT NOT NULL,
            disposition TEXT NOT NULL,
            vendor TEXT DEFAULT '',
            jwo_ref TEXT DEFAULT '',
            grn_ref TEXT DEFAULT '',
            inhouse_qty REAL DEFAULT 0,
            vendor_qty REAL DEFAULT 0,
            created_at TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS fabric_rejection_moves (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            qc_id INTEGER,
            fabric_code TEXT DEFAULT '',
            move_type TEXT NOT NULL,
            qty REAL DEFAULT 0,
            doc_no TEXT DEFAULT '',
            doc_date TEXT DEFAULT '',
            vendor TEXT DEFAULT '',
            remarks TEXT DEFAULT '',
            created_at TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS fabric_reprocess_orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            rp_number TEXT UNIQUE NOT NULL,
            qc_id INTEGER NOT NULL,
            original_jwo TEXT DEFAULT '',
            grn_ref TEXT DEFAULT '',
            fabric_code TEXT NOT NULL,
            vendor TEXT DEFAULT '',
            qty REAL DEFAULT 0,
            issued_qty REAL DEFAULT 0,
            received_qty REAL DEFAULT 0,
            expected_date TEXT DEFAULT '',
            status TEXT DEFAULT 'Draft',
            created_at TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS fabric_vendor_returns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            return_no TEXT UNIQUE NOT NULL,
            qc_id INTEGER NOT NULL,
            jwo_ref TEXT DEFAULT '',
            grn_ref TEXT DEFAULT '',
            fabric_code TEXT NOT NULL,
            vendor TEXT DEFAULT '',
            qty REAL DEFAULT 0,
            dispatched_qty REAL DEFAULT 0,
            status TEXT DEFAULT 'Draft',
            return_date TEXT DEFAULT '',
            remarks TEXT DEFAULT '',
            created_at TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS fabric_debit_notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            debit_no TEXT UNIQUE NOT NULL,
            debit_date TEXT DEFAULT '',
            qc_id INTEGER,
            return_id INTEGER,
            jwo_ref TEXT DEFAULT '',
            grn_ref TEXT DEFAULT '',
            vendor TEXT DEFAULT '',
            fabric_code TEXT DEFAULT '',
            rejected_qty REAL DEFAULT 0,
            grey_qty REAL DEFAULT 0,
            grey_rate REAL DEFAULT 0,
            grey_value REAL DEFAULT 0,
            process_charges REAL DEFAULT 0,
            transport_charges REAL DEFAULT 0,
            other_charges REAL DEFAULT 0,
            total_amount REAL DEFAULT 0,
            remarks TEXT DEFAULT '',
            status TEXT DEFAULT 'Draft',
            approved_by TEXT DEFAULT '',
            accounts_ref TEXT DEFAULT '',
            created_at TEXT DEFAULT (datetime('now'))
        );
        """
    )


def _next(conn, table: str, col: str, prefix: str) -> str:
    row = conn.execute(f"SELECT {col} FROM {table} ORDER BY id DESC LIMIT 1").fetchone()
    n = 1
    if row and row[0]:
        tail = str(row[0]).split("-")[-1]
        if tail.isdigit():
            n = int(tail) + 1
    return f"{prefix}-{n:04d}"


def _move(conn, *, qc_id, fabric, move_type, qty, doc_no, doc_date, vendor, remarks):
    conn.execute(
        """INSERT INTO fabric_rejection_moves(
            qc_id, fabric_code, move_type, qty, doc_no, doc_date, vendor, remarks)
           VALUES (?,?,?,?,?,?,?,?)""",
        (qc_id, fabric, move_type, _r(qty), doc_no, doc_date, vendor, remarks),
    )


def _book(fabric_code: str, qty: float, direction: str, *, doc_no: str, reason: str, day: str) -> None:
    """One Item Master movement when rejected fabric actually leaves or comes back."""
    code = (fabric_code or "").strip()
    if not code or qty <= _EPS:
        return
    conn = item_db._connect()
    try:
        row = conn.execute(
            "SELECT id FROM items WHERE item_code=? LIMIT 1", (code,)
        ).fetchone()
    finally:
        conn.close()
    if not row:
        return
    item_db.adjust_item_stock(
        int(row["id"]), qty, direction,
        entry_date=day or _day(),
        reason=reason,
        reference_no=doc_no,
        unit="MTR",
        created_by="Fabric rejection",
    )


def _book_out(fabric_code: str, qty: float, *, doc_no: str, reason: str, day: str) -> None:
    _book(fabric_code, qty, "OUT", doc_no=doc_no, reason=reason, day=day)


def _book_in(fabric_code: str, qty: float, *, doc_no: str, reason: str, day: str) -> None:
    _book(fabric_code, qty, "IN", doc_no=doc_no, reason=reason, day=day)


def record_qc_hold(
    conn: sqlite3.Connection,
    *,
    fabric_code: str,
    fabric_name: str = "",
    qc_date: str = "",
    qc_by: str = "",
    passed_qty: float = 0,
    reprocess_qty: float = 0,
    permanent_qty: float = 0,
    reason: str = "",
    defect: str = "",
    vendor: str = "",
    jwo_ref: str = "",
    grn_ref: str = "",
    image_note: str = "",
    source_stock_id: int | None = None,
    force: bool = False,
) -> dict:
    """Record the QC decision and park rejected metres in-house. No Item Master post."""
    ensure_tables(conn)
    reprocess_qty = _r(reprocess_qty)
    permanent_qty = _r(permanent_qty)
    if not force and reprocess_qty <= _EPS and permanent_qty <= _EPS:
        return {"qc_id": None}
    cur = conn.execute(
        """INSERT INTO fabric_qc_records(
            fabric_code, fabric_name, qc_date, qc_by, passed_qty, reprocess_qty, permanent_qty,
            reason, defect, vendor, jwo_ref, grn_ref, image_note, source_stock_id)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            fabric_code, fabric_name, qc_date or _day(), qc_by, _r(passed_qty),
            reprocess_qty, permanent_qty, reason, defect, vendor, jwo_ref, grn_ref,
            image_note, source_stock_id,
        ),
    )
    qc_id = int(cur.lastrowid)
    for disposition, qty in (("reprocess", reprocess_qty), ("permanent", permanent_qty)):
        if qty <= _EPS:
            continue
        conn.execute(
            """INSERT INTO fabric_rejected_balance(
                qc_id, fabric_code, disposition, vendor, jwo_ref, grn_ref, inhouse_qty, vendor_qty)
               VALUES (?,?,?,?,?,?,?,0)""",
            (qc_id, fabric_code, disposition, vendor, jwo_ref, grn_ref, qty),
        )
        _move(conn, qc_id=qc_id, fabric=fabric_code, move_type="hold", qty=qty,
              doc_no=grn_ref or jwo_ref, doc_date=qc_date or _day(), vendor=vendor,
              remarks=f"{disposition}: {reason}".strip())
    return {"qc_id": qc_id, "reprocess_qty": reprocess_qty, "permanent_qty": permanent_qty}


def _balance(conn, qc_id: int, disposition: str) -> sqlite3.Row | None:
    return conn.execute(
        """SELECT * FROM fabric_rejected_balance
           WHERE qc_id=? AND disposition=? ORDER BY id LIMIT 1""",
        (qc_id, disposition),
    ).fetchone()


def create_reprocess(qc_id: int, qty: float, *, expected_date: str = "", vendor: str = "") -> dict:
    conn = grey_db._connect()
    try:
        ensure_tables(conn)
        qc = conn.execute("SELECT * FROM fabric_qc_records WHERE id=?", (qc_id,)).fetchone()
        if not qc:
            raise ValueError("QC record not found")
        bal = _balance(conn, qc_id, "reprocess")
        have = float(bal["inhouse_qty"] or 0) if bal else 0.0
        qty = _r(qty)
        if qty <= _EPS or qty > have + _EPS:
            raise ValueError(f"Only {have} m of reprocess stock is in house for this QC")
        num = _next(conn, "fabric_reprocess_orders", "rp_number", "RP")
        vend = vendor or qc["vendor"] or ""
        conn.execute(
            """INSERT INTO fabric_reprocess_orders(
                rp_number, qc_id, original_jwo, grn_ref, fabric_code, vendor, qty, expected_date, status)
               VALUES (?,?,?,?,?,?,?,?, 'Open')""",
            (num, qc_id, qc["jwo_ref"], qc["grn_ref"], qc["fabric_code"], vend, qty, expected_date),
        )
        conn.commit()
        return {"ok": True, "rp_number": num, "qty": qty}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def dispatch_reprocess(rp_number: str, qty: float, *, doc_date: str = "") -> dict:
    """Send rejected fabric to the vendor. Deduct in-house rejected and Item Master once."""
    conn = grey_db._connect()
    try:
        ensure_tables(conn)
        order = conn.execute(
            "SELECT * FROM fabric_reprocess_orders WHERE rp_number=?", (rp_number,)
        ).fetchone()
        if not order:
            raise ValueError("Reprocessing job not found")
        qty = _r(qty or (float(order["qty"]) - float(order["issued_qty"] or 0)))
        room = _r(float(order["qty"]) - float(order["issued_qty"] or 0))
        if qty <= _EPS or qty > room + _EPS:
            raise ValueError(f"Cannot dispatch {qty} m — {room} m still open on {rp_number}")
        bal = _balance(conn, int(order["qc_id"]), "reprocess")
        have = float(bal["inhouse_qty"] or 0) if bal else 0.0
        if qty > have + _EPS:
            raise ValueError(f"Only {have} m is still in rejected stock")
        day = doc_date or _day()
        conn.execute(
            """UPDATE fabric_rejected_balance
               SET inhouse_qty = inhouse_qty - ?, vendor_qty = vendor_qty + ?
               WHERE id=?""",
            (qty, qty, int(bal["id"])),
        )
        issued = _r(float(order["issued_qty"] or 0) + qty)
        status = "Issued" if issued + _EPS >= float(order["qty"]) else "Partial"
        conn.execute(
            "UPDATE fabric_reprocess_orders SET issued_qty=?, status=? WHERE id=?",
            (issued, status, int(order["id"])),
        )
        challan = f"CH-{rp_number}"
        _move(conn, qc_id=int(order["qc_id"]), fabric=order["fabric_code"],
              move_type="reprocess_dispatch", qty=qty, doc_no=challan, doc_date=day,
              vendor=order["vendor"] or "", remarks=rp_number)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    _book_out(order["fabric_code"], qty, doc_no=challan,
              reason="Rejected fabric sent for reprocessing", day=day)
    return {"ok": True, "rp_number": rp_number, "dispatched_qty": qty, "challan_no": challan}


def receive_reprocess(rp_number: str, qty: float, *, doc_date: str = "") -> dict:
    """Returned metres go back to Unchecked for a fresh QC. Not checked stock."""
    conn = grey_db._connect()
    try:
        ensure_tables(conn)
        order = conn.execute(
            "SELECT * FROM fabric_reprocess_orders WHERE rp_number=?", (rp_number,)
        ).fetchone()
        if not order:
            raise ValueError("Reprocessing job not found")
        qty = _r(qty)
        pending = _r(float(order["issued_qty"] or 0) - float(order["received_qty"] or 0))
        if qty <= _EPS or qty > pending + _EPS:
            raise ValueError(f"Cannot receive {qty} m — {pending} m is with the vendor")
        bal = _balance(conn, int(order["qc_id"]), "reprocess")
        if not bal or float(bal["vendor_qty"] or 0) + _EPS < qty:
            raise ValueError("Vendor reprocess stock is lower than this receipt")
        day = doc_date or _day()
        conn.execute(
            "UPDATE fabric_rejected_balance SET vendor_qty = vendor_qty - ? WHERE id=?",
            (qty, int(bal["id"])),
        )
        received = _r(float(order["received_qty"] or 0) + qty)
        status = "Received" if received + _EPS >= float(order["issued_qty"] or 0) else "Partial receipt"
        conn.execute(
            "UPDATE fabric_reprocess_orders SET received_qty=?, status=? WHERE id=?",
            (received, status, int(order["id"])),
        )
        conn.execute(
            """INSERT INTO printed_fabric_stock(
                fabric_code, fabric_name, printer, qty, jwo_ref, grn_ref, receive_date, status)
               VALUES (?,?,?,?,?,?,?,'Unchecked')""",
            (
                order["fabric_code"], "", order["vendor"] or "", qty,
                order["original_jwo"] or rp_number, rp_number, day,
            ),
        )
        _move(conn, qc_id=int(order["qc_id"]), fabric=order["fabric_code"],
              move_type="reprocess_receive", qty=qty, doc_no=rp_number, doc_date=day,
              vendor=order["vendor"] or "", remarks="Back to unchecked for QC")
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    _book_in(order["fabric_code"], qty, doc_no=rp_number,
             reason="Reprocessed fabric received", day=day)
    return {"ok": True, "rp_number": rp_number, "received_qty": qty, "pending_with_vendor": _r(pending - qty)}


def create_vendor_return(qc_id: int, qty: float, *, remarks: str = "") -> dict:
    conn = grey_db._connect()
    try:
        ensure_tables(conn)
        qc = conn.execute("SELECT * FROM fabric_qc_records WHERE id=?", (qc_id,)).fetchone()
        if not qc:
            raise ValueError("QC record not found")
        bal = _balance(conn, qc_id, "permanent")
        have = float(bal["inhouse_qty"] or 0) if bal else 0.0
        qty = _r(qty)
        if qty <= _EPS or qty > have + _EPS:
            raise ValueError(f"Only {have} m of permanently rejected stock is in house")
        num = _next(conn, "fabric_vendor_returns", "return_no", "FRN")
        conn.execute(
            """INSERT INTO fabric_vendor_returns(
                return_no, qc_id, jwo_ref, grn_ref, fabric_code, vendor, qty, status, remarks)
               VALUES (?,?,?,?,?,?,?,'Open',?)""",
            (num, qc_id, qc["jwo_ref"], qc["grn_ref"], qc["fabric_code"], qc["vendor"] or "", qty, remarks),
        )
        conn.commit()
        return {"ok": True, "return_no": num, "qty": qty}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def dispatch_vendor_return(return_no: str, qty: float, *, doc_date: str = "") -> dict:
    conn = grey_db._connect()
    try:
        ensure_tables(conn)
        doc = conn.execute(
            "SELECT * FROM fabric_vendor_returns WHERE return_no=?", (return_no,)
        ).fetchone()
        if not doc:
            raise ValueError("Fabric return not found")
        qty = _r(qty or (float(doc["qty"]) - float(doc["dispatched_qty"] or 0)))
        room = _r(float(doc["qty"]) - float(doc["dispatched_qty"] or 0))
        if qty <= _EPS or qty > room + _EPS:
            raise ValueError(f"Cannot dispatch {qty} m — {room} m open on {return_no}")
        bal = _balance(conn, int(doc["qc_id"]), "permanent")
        have = float(bal["inhouse_qty"] or 0) if bal else 0.0
        if qty > have + _EPS:
            raise ValueError(f"Only {have} m is still in rejected stock")
        day = doc_date or _day()
        conn.execute(
            "UPDATE fabric_rejected_balance SET inhouse_qty = inhouse_qty - ? WHERE id=?",
            (qty, int(bal["id"])),
        )
        done = _r(float(doc["dispatched_qty"] or 0) + qty)
        status = "Dispatched" if done + _EPS >= float(doc["qty"]) else "Partial"
        conn.execute(
            """UPDATE fabric_vendor_returns
               SET dispatched_qty=?, status=?, return_date=? WHERE id=?""",
            (done, status, day, int(doc["id"])),
        )
        challan = f"CH-{return_no}"
        _move(conn, qc_id=int(doc["qc_id"]), fabric=doc["fabric_code"],
              move_type="return_dispatch", qty=qty, doc_no=challan, doc_date=day,
              vendor=doc["vendor"] or "", remarks=return_no)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    _book_out(doc["fabric_code"], qty, doc_no=challan,
              reason="Permanent rejection returned to vendor", day=day)
    return {"ok": True, "return_no": return_no, "dispatched_qty": qty, "challan_no": challan}


def create_debit_note(payload: dict) -> dict:
    conn = grey_db._connect()
    try:
        ensure_tables(conn)
        grey_qty = float(payload.get("grey_qty") or 0)
        grey_rate = float(payload.get("grey_rate") or 0)
        grey_value = _r(payload.get("grey_value") if payload.get("grey_value") not in (None, "") else grey_qty * grey_rate)
        process = float(payload.get("process_charges") or 0)
        transport = float(payload.get("transport_charges") or 0)
        other = float(payload.get("other_charges") or 0)
        total = _r(grey_value + process + transport + other)
        num = _next(conn, "fabric_debit_notes", "debit_no", "FDN")
        conn.execute(
            """INSERT INTO fabric_debit_notes(
                debit_no, debit_date, qc_id, return_id, jwo_ref, grn_ref, vendor, fabric_code,
                rejected_qty, grey_qty, grey_rate, grey_value, process_charges, transport_charges,
                other_charges, total_amount, remarks, status, accounts_ref)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                num, payload.get("debit_date") or _day(), payload.get("qc_id"),
                payload.get("return_id"), payload.get("jwo_ref") or "", payload.get("grn_ref") or "",
                payload.get("vendor") or "", payload.get("fabric_code") or "",
                _r(payload.get("rejected_qty") or 0), _r(grey_qty), _r(grey_rate), grey_value,
                _r(process), _r(transport), _r(other), total,
                payload.get("remarks") or "", "Draft", "Open — vendor account",
            ),
        )
        conn.commit()
        return {"ok": True, "debit_no": num, "total_amount": total, "accounts_ref": "Open — vendor account"}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def approve_debit_note(debit_no: str, approved_by: str = "") -> dict:
    conn = grey_db._connect()
    try:
        ensure_tables(conn)
        cur = conn.execute(
            "UPDATE fabric_debit_notes SET status='Approved', approved_by=? WHERE debit_no=?",
            (approved_by, debit_no),
        )
        if cur.rowcount == 0:
            raise ValueError("Debit note not found")
        conn.commit()
        return {"ok": True, "debit_no": debit_no, "status": "Approved"}
    finally:
        conn.close()


def challan_html(doc_no: str) -> str:
    conn = grey_db._connect()
    try:
        ensure_tables(conn)
        kind = "Reprocessing"
        row = conn.execute(
            "SELECT * FROM fabric_reprocess_orders WHERE rp_number=?", (doc_no,)
        ).fetchone()
        if row:
            title = f"Fabric Issue / Return Challan {doc_no}"
            lines = [
                ("Fabric", row["fabric_code"]),
                ("Vendor", row["vendor"] or ""),
                ("Original job", row["original_jwo"] or ""),
                ("GRN", row["grn_ref"] or ""),
                ("Quantity", f"{_r(row['issued_qty'] or row['qty'])} MTR"),
                ("Status", row["status"]),
            ]
        else:
            row = conn.execute(
                "SELECT * FROM fabric_vendor_returns WHERE return_no=?", (doc_no,)
            ).fetchone()
            if not row:
                raise ValueError("Document not found")
            kind = "Vendor return"
            title = f"Fabric Return Challan {doc_no}"
            lines = [
                ("Fabric", row["fabric_code"]),
                ("Vendor", row["vendor"] or ""),
                ("Original job", row["jwo_ref"] or ""),
                ("GRN", row["grn_ref"] or ""),
                ("Quantity", f"{_r(row['dispatched_qty'] or row['qty'])} MTR"),
                ("Status", row["status"]),
            ]
    finally:
        conn.close()
    body = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in lines)
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>
    <style>body{{font-family:sans-serif;margin:32px}} table{{border-collapse:collapse}}
    td{{border:1px solid #ccc;padding:6px 10px}}</style></head><body>
    <h2>Yash Gallery</h2><h3>{title}</h3><p>{kind}</p>
    <table>{body}</table>
    <p style="margin-top:48px">Dispatched by ____________ &nbsp; Received by ____________</p>
    </body></html>"""


def debit_html(debit_no: str) -> str:
    conn = grey_db._connect()
    try:
        ensure_tables(conn)
        row = conn.execute(
            "SELECT * FROM fabric_debit_notes WHERE debit_no=?", (debit_no,)
        ).fetchone()
        if not row:
            raise ValueError("Debit note not found")
        d = dict(row)
    finally:
        conn.close()
    rows = [
        ("Rejected printed qty", f"{d['rejected_qty']} MTR"),
        ("Grey consumption", f"{d['grey_qty']} MTR"),
        ("Grey rate", d["grey_rate"]),
        ("Grey value", d["grey_value"]),
        ("Printing / dyeing charges", d["process_charges"]),
        ("Transportation", d["transport_charges"]),
        ("Other recovery", d["other_charges"]),
        ("Total", d["total_amount"]),
    ]
    body = "".join(f"<tr><td>{k}</td><td style='text-align:right'>{v}</td></tr>" for k, v in rows)
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{debit_no}</title>
    <style>body{{font-family:sans-serif;margin:32px}} table{{border-collapse:collapse;width:420px}}
    td{{border:1px solid #ccc;padding:6px 10px}}</style></head><body>
    <h2>Yash Gallery — Debit Note</h2>
    <p><b>{d['debit_no']}</b> · {d['debit_date']} · {d['status']}<br>
    Vendor: {d['vendor']}<br>
    Fabric: {d['fabric_code']} · Job {d['jwo_ref']} · {d['grn_ref']}</p>
    <table>{body}</table>
    <p>{d['remarks'] or ''}</p>
    <p>Accounts: {d['accounts_ref']}</p>
    </body></html>"""


def _age(day: str) -> str:
    raw = (day or "")[:10]
    try:
        d = datetime.strptime(raw, "%Y-%m-%d")
    except ValueError:
        return "Undated"
    days = (datetime.now() - d).days
    if days <= 7:
        return "0-7 Days"
    if days <= 15:
        return "8-15 Days"
    if days <= 30:
        return "16-30 Days"
    return "Above 30 Days"


def rejection_report(
    *,
    from_date: str = "",
    to_date: str = "",
    pcode: str = "",
    vendor: str = "",
    grn: str = "",
    jwo: str = "",
) -> dict:
    conn = grey_db._connect()
    try:
        ensure_tables(conn)
        qcs = [dict(r) for r in conn.execute("SELECT * FROM fabric_qc_records ORDER BY qc_date, id").fetchall()]
        bals = [dict(r) for r in conn.execute("SELECT * FROM fabric_rejected_balance").fetchall()]
        rps = [dict(r) for r in conn.execute("SELECT * FROM fabric_reprocess_orders ORDER BY id DESC").fetchall()]
        rets = [dict(r) for r in conn.execute("SELECT * FROM fabric_vendor_returns ORDER BY id DESC").fetchall()]
        notes = [dict(r) for r in conn.execute("SELECT * FROM fabric_debit_notes ORDER BY id DESC").fetchall()]
        moves = [dict(r) for r in conn.execute(
            "SELECT * FROM fabric_rejection_moves ORDER BY id DESC"
        ).fetchall()]
    finally:
        conn.close()

    def ok(row, date_key="qc_date"):
        day = (row.get(date_key) or "")[:10]
        if from_date and day and day < from_date:
            return False
        if to_date and day and day > to_date:
            return False
        if pcode and pcode.lower() not in str(row.get("fabric_code") or "").lower():
            return False
        if vendor and vendor.lower() not in str(row.get("vendor") or "").lower():
            return False
        if grn and grn.lower() not in str(row.get("grn_ref") or "").lower():
            return False
        if jwo and jwo.lower() not in str(row.get("jwo_ref") or row.get("original_jwo") or "").lower():
            return False
        return True

    qc_rows = []
    for q in qcs:
        if not ok(q):
            continue
        held = _r(float(q["reprocess_qty"] or 0) + float(q["permanent_qty"] or 0))
        base = held
        qc_rows.append({
            **q,
            "rejected_qty": held,
            "bucket": _age(q.get("qc_date") or ""),
            "rejection_pct": round(held / base * 100, 1) if base else 0,
        })
    inhouse = [
        b for b in bals
        if float(b.get("inhouse_qty") or 0) > _EPS and ok(b, "created_at")
    ]
    pending_dispatch = [b for b in inhouse]
    vendor_stock = [b for b in bals if float(b.get("vendor_qty") or 0) > _EPS and ok(b, "created_at")]
    today = _day()
    rp_rows = []
    for r in rps:
        if not ok(r, "created_at"):
            continue
        pending = _r(float(r["issued_qty"] or 0) - float(r["received_qty"] or 0))
        overdue = bool(r.get("expected_date") and r["expected_date"] < today and pending > _EPS)
        rp_rows.append({**r, "pending_qty": pending, "overdue": overdue})
    by_vendor: dict[str, dict] = {}
    for q in qc_rows:
        v = q.get("vendor") or "(no vendor)"
        g = by_vendor.setdefault(v, {"vendor": v, "rejected_qty": 0.0, "checked_qty": 0.0})
        g["rejected_qty"] = _r(g["rejected_qty"] + q["rejected_qty"])
        g["checked_qty"] = _r(g["checked_qty"] + float(q.get("passed_qty") or 0))
    vendor_summary = []
    for g in by_vendor.values():
        base = g["rejected_qty"] + g["checked_qty"]
        g["rejection_pct"] = round(g["rejected_qty"] / base * 100, 1) if base else 0
        vendor_summary.append(g)
    return {
        "qc": qc_rows,
        "rejected_inhouse": inhouse,
        "pending_dispatch": pending_dispatch,
        "reprocess": rp_rows,
        "with_vendor": vendor_stock,
        "returns": [r for r in rets if ok(r, "created_at")],
        "debit_notes": [n for n in notes if ok(n, "debit_date")],
        "aging": _aging(qc_rows),
        "vendor_summary": vendor_summary,
        "history": [m for m in moves if ok(m, "doc_date")],
        "note": (
            "QC rejection is held in rejected stock. "
            "Item Master is reduced only when dispatch is confirmed."
        ),
    }


def _aging(rows: list[dict]) -> list[dict]:
    buckets: dict[str, float] = {}
    for r in rows:
        if float(r.get("rejected_qty") or 0) <= _EPS:
            continue
        buckets[r["bucket"]] = _r(buckets.get(r["bucket"], 0) + float(r["rejected_qty"]))
    return [{"bucket": k, "qty": v} for k, v in buckets.items()]


def settle_historical_qc_rejects() -> dict:
    """Park QC metres that are still inside today's free stock.

    A later stock-count OUT already removed some historical GRNs from Item Master.
    Those are recorded on the QC row and are not put back into rejected stock,
    and no new Item Master adjustment is posted.
    """
    conn = grey_db._connect()
    parked = []
    settled = []
    clamped = []
    try:
        ensure_tables(conn)
        rows = conn.execute(
            """SELECT * FROM printed_fabric_stock
               WHERE COALESCE(failed_qty,0) > 0.05"""
        ).fetchall()
        ic = item_db._connect()
        try:
            for row in rows:
                code = row["fabric_code"]
                failed = float(row["failed_qty"] or 0)
                already = conn.execute(
                    "SELECT id FROM fabric_qc_records WHERE source_stock_id=?",
                    (int(row["id"]),),
                ).fetchone()
                if already:
                    continue
                qc_date = (row["qc_date"] or "")[:10]
                later_out = ic.execute(
                    """SELECT COALESCE(SUM(qty),0) q FROM item_stock_adjustments
                       WHERE item_code=? AND direction='OUT' AND entry_date>=?""",
                    (code, qc_date or "9999"),
                ).fetchone()
                later = float(later_out["q"] or 0) if later_out else 0.0
                item = ic.execute(
                    "SELECT stock FROM items WHERE item_code=?", (code,)
                ).fetchone()
                im = float(item["stock"] or 0) if item else 0.0
                chk = conn.execute(
                    """SELECT id, checked_qty, reserved_qty, available_qty
                       FROM printed_fabric_checked_stock WHERE fabric_code=? ORDER BY id LIMIT 1""",
                    (code,),
                ).fetchone()
                available = float(chk["available_qty"] or 0) if chk else 0.0
                reserved = float(chk["reserved_qty"] or 0) if chk else 0.0
                free_above_reserve = max(0.0, available - reserved)
                # Hold only when the metres are still in free stock and no later
                # stock-count OUT has already taken them off Item Master.
                hold = failed if later <= _EPS and free_above_reserve + _EPS >= failed else 0.0
                record_qc_hold(
                    conn,
                    fabric_code=code,
                    fabric_name=row["fabric_name"] or "",
                    qc_date=row["qc_date"] or "",
                    qc_by=row["qc_by"] or "",
                    passed_qty=float(row["passed_qty"] or 0),
                    reprocess_qty=hold,
                    permanent_qty=0,
                    reason=(
                        "Historical QC rejection — held in rejected stock"
                        if hold > _EPS
                        else f"Historical QC of {failed} m already removed by a stock count — not held again"
                    ),
                    vendor=row["printer"] or "",
                    jwo_ref=row["jwo_ref"] or "",
                    grn_ref=row["grn_ref"] or "",
                    source_stock_id=int(row["id"]),
                    force=True,
                )
                if hold > _EPS and chk:
                    new_checked = _r(max(0.0, float(chk["checked_qty"] or 0) - hold))
                    new_available = _r(max(0.0, available - hold))
                    conn.execute(
                        """UPDATE printed_fabric_checked_stock
                           SET checked_qty = ?, available_qty = ?
                           WHERE id=?""",
                        (new_checked, new_available, int(chk["id"])),
                    )
                    parked.append({"fabric_code": code, "qty": hold, "grn_ref": row["grn_ref"]})
                else:
                    settled.append({
                        "fabric_code": code, "failed_qty": failed, "grn_ref": row["grn_ref"],
                        "reason": "Already removed by a stock count. Not held again.",
                    })
                    # Warehouse checked can still be above Item Master by this failed qty.
                    if chk and available > im + _EPS and reserved <= im + _EPS:
                        conn.execute(
                            """UPDATE printed_fabric_checked_stock
                               SET checked_qty=?, available_qty=?
                               WHERE id=?""",
                            (im, max(0.0, im - reserved), int(chk["id"])),
                        )
                        clamped.append({"fabric_code": code, "checked_now": im})
        finally:
            ic.close()
        conn.commit()
        return {"ok": True, "parked": parked, "settled_without_stock": settled, "clamped_to_item_master": clamped}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

"""Read-only fabric operations reports.

Checking, aging, printing job orders, grey issue pending, and processor stock
are calculated from Sales Orders, BOM, Printing Job Orders, Material Issue,
GRN and fabric stock. Nothing here posts stock.

A grey requirement is counted once: printed metres still not allocated on the
Sales Order, converted by the P-Code BOM. An existing Job Order reduces that
pending figure by grey already issued. It is not added again.

Advance grey is only the quantity the store marked as advance on the Material Issue.
Extra metres assigned to the current job increase expected printed output and are not advance.
Advance is shown, and it is not deducted from the purchase requirement.
"""
from __future__ import annotations

import csv
import io
import sqlite3
from datetime import date, datetime
from typing import Any, Iterable

from ..db import grey_db, item_db, purchase_db, sales_db

BUCKETS = ("0-7 Days", "8-15 Days", "16-30 Days", "Above 30 Days", "Undated")
ISSUED_MIN = ("Confirmed", "Issued")
OPEN_RES = ("Active", "JO Created", "CUTTING_ISSUED", "Issued", "Consumed")
_EPS = 0.05


def _r(n: float) -> float:
    return round(float(n or 0), 3)


def _today() -> date:
    return date.today()


def _parse(d: str) -> date | None:
    s = (d or "").strip()[:10]
    if len(s) < 10:
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        return None


def _days(start: str, today: date | None = None) -> int | None:
    d = _parse(start)
    if not d:
        return None
    return max(0, ((today or _today()) - d).days)


def bucket_for(days: int | None) -> str:
    if days is None:
        return "Undated"
    if days <= 7:
        return "0-7 Days"
    if days <= 15:
        return "8-15 Days"
    if days <= 30:
        return "16-30 Days"
    return "Above 30 Days"


_STATUS_ALIAS = {
    "issue pending": "issue pending",
    "partially issued": "partially issued",
    "under processing": "issued to processor",
    "in process": "issued to processor",
    "issued to processor": "issued to processor",
    "partial received": "partially received",
    "partially received": "partially received",
    "received": "completed",
    "closed": "completed",
    "complete": "completed",
    "completed": "completed",
    "delayed": "delayed",
}


def _status_matches(want: str, display: str, state: str) -> bool:
    key = _STATUS_ALIAS.get((want or "").strip().lower(), (want or "").strip().lower())
    return key in {(display or "").strip().lower(), (state or "").strip().lower()}


def _like(q: str, *vals: str) -> bool:
    needle = (q or "").strip().lower()
    if not needle:
        return True
    return any(needle in (v or "").lower() for v in vals)


def _rows(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> list[dict]:
    try:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]
    except sqlite3.Error:
        return []


# ── Checking ────────────────────────────────────────────────────────────────

def _check_lines() -> list[dict]:
    out: list[dict] = []
    conn = grey_db._connect()
    try:
        for r in _rows(
            conn,
            """SELECT check_date AS txn_date, fabric_code, fabric_name, printer,
                      checked_qty, passed_qty, rejected_qty, remarks, 'Grey QC' AS source
               FROM fabric_check_log""",
        ):
            if float(r.get("checked_qty") or 0) <= 0 and float(r.get("passed_qty") or 0) <= 0:
                continue
            out.append(r)
        for r in _rows(
            conn,
            """SELECT qc_date AS txn_date, fabric_code, fabric_name, printer,
                      passed_qty AS checked_qty, passed_qty, failed_qty AS rejected_qty,
                      grn_ref, jwo_ref, 'Printed QC' AS source
               FROM printed_fabric_stock
               WHERE COALESCE(qc_date,'') != '' AND COALESCE(passed_qty,0) > 0.001""",
        ):
            out.append(r)
    finally:
        conn.close()
    return out


def checking_report(*, from_date: str = "", to_date: str = "", pcode: str = "", view: str = "date") -> dict:
    lines = []
    for r in _check_lines():
        day = (r.get("txn_date") or "")[:10]
        if from_date and day and day < from_date:
            continue
        if to_date and day and day > to_date:
            continue
        if not _like(pcode, r.get("fabric_code") or "", r.get("fabric_name") or ""):
            continue
        lines.append({
            "date": day,
            "fabric_code": r.get("fabric_code") or "",
            "fabric_name": r.get("fabric_name") or "",
            "printer": r.get("printer") or "",
            "checked_qty": _r(r.get("checked_qty") or 0),
            "passed_qty": _r(r.get("passed_qty") or 0),
            "rejected_qty": _r(r.get("rejected_qty") or 0),
            "source": r.get("source") or "",
            "grn_ref": r.get("grn_ref") or "",
            "jwo_ref": r.get("jwo_ref") or "",
            "remarks": r.get("remarks") or "",
        })
    if view == "pcode":
        grouped: dict[str, dict] = {}
        for ln in lines:
            g = grouped.setdefault(ln["fabric_code"], {
                "fabric_code": ln["fabric_code"],
                "fabric_name": ln["fabric_name"],
                "checked_qty": 0.0,
                "passed_qty": 0.0,
                "rejected_qty": 0.0,
                "lines": 0,
            })
            g["checked_qty"] = _r(g["checked_qty"] + ln["checked_qty"])
            g["passed_qty"] = _r(g["passed_qty"] + ln["passed_qty"])
            g["rejected_qty"] = _r(g["rejected_qty"] + ln["rejected_qty"])
            g["lines"] += 1
        rows = sorted(grouped.values(), key=lambda x: x["fabric_code"])
    else:
        grouped = {}
        for ln in lines:
            g = grouped.setdefault(ln["date"] or "Undated", {
                "date": ln["date"] or "Undated",
                "checked_qty": 0.0,
                "passed_qty": 0.0,
                "rejected_qty": 0.0,
                "fabrics": 0,
            })
            g["checked_qty"] = _r(g["checked_qty"] + ln["checked_qty"])
            g["passed_qty"] = _r(g["passed_qty"] + ln["passed_qty"])
            g["rejected_qty"] = _r(g["rejected_qty"] + ln["rejected_qty"])
            g["fabrics"] += 1
        rows = sorted(grouped.values(), key=lambda x: x["date"], reverse=True)
    return {
        "view": view,
        "rows": rows,
        "lines": lines,
        "totals": {
            "checked_qty": _r(sum(x["checked_qty"] for x in lines)),
            "passed_qty": _r(sum(x["passed_qty"] for x in lines)),
            "rejected_qty": _r(sum(x["rejected_qty"] for x in lines)),
        },
    }


def live_checked_unchecked(pcode: str = "") -> list[dict]:
    """Current checked and unchecked metres from the stock tables.

    This is a direct read. It does not rebuild the warehouse ledger, so the
    Checking tab stays usable as the number of fabrics grows.
    """
    needle = (pcode or "").strip()
    filt = ""
    params: tuple = ()
    if needle:
        filt = " AND (fabric_code LIKE ? OR COALESCE(fabric_name,'') LIKE ?)"
        params = (f"%{needle}%", f"%{needle}%")
    conn = grey_db._connect()
    try:
        checked = _rows(
            conn,
            f"""SELECT fabric_code, fabric_name,
                       COALESCE(passed_qty, checked_qty, 0) AS qty, 'printed' AS category
                FROM printed_fabric_checked_stock
                WHERE COALESCE(passed_qty, checked_qty, 0) > 0.001{filt}""",
            params,
        )
        checked += _rows(
            conn,
            f"""SELECT fabric_code, fabric_name,
                       COALESCE(passed_qty, checked_qty, 0) AS qty, 'grey' AS category
                FROM fabric_checked_stock
                WHERE COALESCE(passed_qty, checked_qty, 0) > 0.001{filt}""",
            params,
        )
        unchecked = _rows(
            conn,
            f"""SELECT fabric_code, fabric_name, qty, 'printed' AS category
                FROM printed_fabric_stock
                WHERE status='Unchecked' AND COALESCE(qty,0) > 0.001{filt}""",
            params,
        )
        unchecked += _rows(
            conn,
            f"""SELECT fabric_code, fabric_name, qty, 'grey' AS category
                FROM grey_unchecked_stock
                WHERE COALESCE(qty,0) > 0.001{filt}""",
            params,
        )
    finally:
        conn.close()
    merged: dict[str, dict] = {}
    for r in checked:
        code = r.get("fabric_code") or ""
        row = merged.setdefault(code, {
            "fabric_code": code,
            "fabric_name": r.get("fabric_name") or code,
            "checked_qty": 0.0,
            "unchecked_qty": 0.0,
            "category": r.get("category") or "",
        })
        row["checked_qty"] = _r(row["checked_qty"] + float(r.get("qty") or 0))
    for r in unchecked:
        code = r.get("fabric_code") or ""
        row = merged.setdefault(code, {
            "fabric_code": code,
            "fabric_name": r.get("fabric_name") or code,
            "checked_qty": 0.0,
            "unchecked_qty": 0.0,
            "category": r.get("category") or "",
        })
        row["unchecked_qty"] = _r(row["unchecked_qty"] + float(r.get("qty") or 0))
    return [r for r in merged.values() if r["checked_qty"] > _EPS or r["unchecked_qty"] > _EPS]


# ── Aging ────────────────────────────────────────────────────────────────────

def _unchecked_lines() -> list[dict]:
    conn = grey_db._connect()
    try:
        rows = _rows(
            conn,
            """SELECT fabric_code, fabric_name, qty, receive_date, printer, jwo_ref, grn_ref,
                      'Unchecked' AS stage
               FROM printed_fabric_stock
               WHERE status='Unchecked' AND COALESCE(qty,0) > 0.001""",
        )
        rows += _rows(
            conn,
            """SELECT fabric_code, fabric_name, qty, receive_date, printer, jwo_ref, '' AS grn_ref,
                      'Unchecked' AS stage
               FROM grey_unchecked_stock
               WHERE COALESCE(qty,0) > 0.001""",
        )
    finally:
        conn.close()
    return rows


def _checked_lines() -> list[dict]:
    """Current checked balance, aged from the latest QC / check date for that code."""
    conn = grey_db._connect()
    try:
        printed_dates = {
            r["fabric_code"]: r["d"]
            for r in _rows(
                conn,
                """SELECT fabric_code, MAX(qc_date) AS d FROM printed_fabric_stock
                   WHERE COALESCE(qc_date,'') != '' GROUP BY fabric_code""",
            )
        }
        grey_dates = {
            r["fabric_code"]: r["d"]
            for r in _rows(
                conn,
                """SELECT fabric_code, MAX(check_date) AS d FROM fabric_check_log
                   GROUP BY fabric_code""",
            )
        }
        checked = _rows(
            conn,
            """SELECT fabric_code, fabric_name,
                      COALESCE(passed_qty, checked_qty, 0) AS qty
               FROM printed_fabric_checked_stock
               WHERE COALESCE(passed_qty, checked_qty, 0) > 0.001""",
        )
        for r in checked:
            r["stage"] = "Checked"
            r["as_of"] = printed_dates.get(r["fabric_code"]) or ""
            r["ref"] = ""
        grey = _rows(
            conn,
            """SELECT fabric_code, fabric_name,
                      COALESCE(passed_qty, checked_qty, 0) AS qty
               FROM fabric_checked_stock
               WHERE COALESCE(passed_qty, checked_qty, 0) > 0.001""",
        )
        for r in grey:
            r["stage"] = "Checked"
            r["as_of"] = grey_dates.get(r["fabric_code"]) or ""
            r["ref"] = ""
    finally:
        conn.close()
    return checked + grey


def _ready_lines() -> list[dict]:
    conn = grey_db._connect()
    try:
        return _rows(
            conn,
            """SELECT fabric_code, fabric_name, qty, reserved_date AS as_of,
                      so_number, sku, 'Ready to Cut' AS stage
               FROM printed_fabric_reservations
               WHERE status='Active'
                 AND COALESCE(reservation_kind,'so') != 'advance'
                 AND TRIM(COALESCE(so_number,'')) != ''
                 AND COALESCE(qty,0) > 0.001""",
        )
    finally:
        conn.close()


def aging_report(*, stage: str = "unchecked", bucket: str = "", pcode: str = "") -> dict:
    stage = (stage or "unchecked").lower()
    today = _today()
    if stage == "checked":
        raw = _checked_lines()
        date_key = "as_of"
    elif stage == "ready":
        raw = _ready_lines()
        date_key = "as_of"
    else:
        stage = "unchecked"
        raw = _unchecked_lines()
        date_key = "receive_date"
    lines = []
    for r in raw:
        if not _like(pcode, r.get("fabric_code") or "", r.get("fabric_name") or ""):
            continue
        days = _days(r.get(date_key) or "", today)
        b = bucket_for(days)
        if bucket and b != bucket:
            continue
        lines.append({
            "stage": stage,
            "fabric_code": r.get("fabric_code") or "",
            "fabric_name": r.get("fabric_name") or "",
            "qty": _r(r.get("qty") or 0),
            "as_of": (r.get(date_key) or "")[:10],
            "age_days": days if days is not None else "",
            "bucket": b,
            "printer": r.get("printer") or "",
            "so_number": r.get("so_number") or "",
            "sku": r.get("sku") or "",
            "jwo_ref": r.get("jwo_ref") or "",
            "grn_ref": r.get("grn_ref") or "",
        })
    grouped: dict[str, dict] = {}
    for ln in lines:
        g = grouped.setdefault(ln["bucket"], {"bucket": ln["bucket"], "qty": 0.0, "fabrics": 0})
        g["qty"] = _r(g["qty"] + ln["qty"])
        g["fabrics"] += 1
    order = {b: i for i, b in enumerate(BUCKETS)}
    rows = sorted(grouped.values(), key=lambda x: order.get(x["bucket"], 99))
    return {
        "stage": stage,
        "buckets": rows,
        "lines": lines,
        "total_qty": _r(sum(x["qty"] for x in lines)),
    }


# ── Printing job orders ──────────────────────────────────────────────────────

def _empty_issue() -> dict:
    return {"qty": 0.0, "advance": 0.0, "bom": 0.0, "date": "", "refs": []}


def _add_issue(slot: dict, r: dict) -> None:
    qty = float(r.get("issue_qty") or 0)
    adv = float(r.get("advance_qty") or 0)
    bom = r.get("bom_issue_qty")
    slot["qty"] = _r(slot["qty"] + qty)
    slot["advance"] = _r(slot["advance"] + adv)
    if bom is not None:
        slot["bom"] = _r(slot["bom"] + float(bom))
    day = (r.get("min_date") or "")[:10]
    if day and (not slot["date"] or day < slot["date"]):
        slot["date"] = day
    if r.get("min_number") and r["min_number"] not in slot["refs"]:
        slot["refs"].append(r["min_number"])


def _issued_by_jwo() -> dict[str, dict]:
    """Confirmed grey issue per Job Order, grey code and P-Code.

    A MIN line belongs to one P-Code (``output_material``). The same grey on
    two P-Codes must not each receive the whole MIN.
    """
    conn = purchase_db._connect()
    try:
        from .jwo_min_notes import _ensure_min_schema

        _ensure_min_schema(conn)
        rows = _rows(
            conn,
            """SELECT mn.jwo_reference, mn.min_date, mn.min_number,
                      ml.material_code, ml.issue_qty,
                      COALESCE(ml.output_material,'') AS output_material,
                      COALESCE(ml.advance_qty,0) AS advance_qty,
                      ml.bom_issue_qty
               FROM material_issue_notes mn
               JOIN min_lines ml ON ml.min_id = mn.id
               WHERE mn.status IN ('Confirmed','Issued')""",
        )
    finally:
        conn.close()
    by_pcode: dict[tuple[str, str, str], dict] = {}
    blank: dict[tuple[str, str], dict] = {}
    for r in rows:
        jwo = (r.get("jwo_reference") or "").strip()
        grey = (r.get("material_code") or "").strip()
        pcode = (r.get("output_material") or "").strip()
        if pcode:
            slot = by_pcode.setdefault((jwo, grey, pcode), _empty_issue())
        else:
            slot = blank.setdefault((jwo, grey), _empty_issue())
        _add_issue(slot, r)
    return {"by_pcode": by_pcode, "blank": blank}


def _share_issue(slot: dict, share: float) -> dict:
    if share >= 1 - 1e-9:
        return slot
    out = dict(slot)
    out["qty"] = _r(float(slot["qty"]) * share)
    out["advance"] = _r(float(slot["advance"]) * share)
    out["bom"] = _r(float(slot["bom"]) * share)
    return out


def _grn_by_jwo() -> dict[tuple[str, str], float]:
    conn = purchase_db._connect()
    try:
        rows = _rows(
            conn,
            """SELECT gh.reference_number AS jwo, gl.material_code, SUM(gl.accepted_qty) AS qty
               FROM grn_lines gl
               JOIN grn_headers gh ON gh.id = gl.grn_id
               WHERE gh.grn_type='JWO Receipt' AND gh.status NOT IN ('Cancelled','Rejected')
               GROUP BY gh.reference_number, gl.material_code""",
        )
    finally:
        conn.close()
    return {((r.get("jwo") or "").strip(), (r.get("material_code") or "").strip()): _r(r.get("qty") or 0) for r in rows}


def printing_jo_lines(
    *,
    from_date: str = "",
    to_date: str = "",
    processor: str = "",
    grey_code: str = "",
    pcode: str = "",
    status: str = "",
) -> list[dict]:
    today = _today()
    issued = _issued_by_jwo()
    received_map = _grn_by_jwo()
    conn = purchase_db._connect()
    try:
        headers = _rows(conn, "SELECT * FROM jwo_headers WHERE COALESCE(status,'') != 'Cancelled'")
        line_rows = _rows(conn, "SELECT * FROM jwo_lines")
    finally:
        conn.close()
    by_jwo: dict[int, list[dict]] = {}
    for ln in line_rows:
        by_jwo.setdefault(int(ln["jwo_id"]), []).append(ln)
    want = (status or "").strip().lower()
    out = []
    for h in headers:
        jwo_date = (h.get("jwo_date") or "")[:10]
        if from_date and jwo_date and jwo_date < from_date:
            continue
        if to_date and jwo_date and jwo_date > to_date:
            continue
        if not _like(processor, h.get("processor_name") or ""):
            continue
        header_lines = by_jwo.get(int(h["id"]), [])
        for ln in header_lines:
            grey = (ln.get("input_material") or "").strip()
            printed = (ln.get("output_material") or "").strip()
            if not _like(grey_code, grey):
                continue
            if not _like(pcode, printed):
                continue
            required = float(ln.get("input_qty") or 0)
            output = float(ln.get("output_qty") or 0)
            jwo_no = h.get("jwo_number") or ""
            iss = issued["by_pcode"].get((jwo_no, grey, printed))
            if iss is None:
                pool = issued["blank"].get((jwo_no, grey), _empty_issue())
                siblings = [
                    x for x in header_lines
                    if (x.get("input_material") or "").strip() == grey
                ]
                inputs = sum(float(x.get("input_qty") or 0) for x in siblings) or float(len(siblings) or 1)
                share = (float(ln.get("input_qty") or 0) / inputs) if len(siblings) > 1 else 1.0
                iss = _share_issue(pool, share)
            issued_qty = float(iss["qty"])
            advance_qty = min(issued_qty, float(iss.get("advance") or 0))
            for_job = _r(max(0.0, issued_qty - advance_qty))
            original = ln.get("original_input_qty")
            bom_grey = float(iss["bom"]) if float(iss.get("bom") or 0) > _EPS else (
                float(original) if original is not None else required
            )
            extra_printing = _r(max(0.0, for_job - bom_grey))
            received = float(received_map.get((jwo_no, printed), 0))
            balance_issue = _r(max(0.0, required - for_job))
            pending_recv = _r(max(0.0, output - received))
            header_status = (h.get("status") or "").strip()
            # Status follows the Material Issue and the printing receipt.
            # A manual header status does not hide a confirmed issue.
            # Closed is a short closure and stays Completed only when the
            # expected print is fully received; otherwise the transactions win,
            # except a Cancelled header which is excluded before this loop.
            if output > 0 and received + _EPS >= output:
                state = "Completed"
            elif for_job <= _EPS:
                state = "Issue Pending"
            elif for_job + _EPS < required:
                state = "Partially Issued"
            elif received > _EPS:
                state = "Partially Received"
            else:
                state = "Issued to Processor"
            due = (h.get("expected_return_date") or "")[:10]
            overdue = 0
            delayed = False
            if state != "Completed" and due:
                gap = _days(due, today)
                if gap is not None and _parse(due) and _parse(due) < today:
                    overdue = gap
                    delayed = overdue > 0
            if delayed and state not in ("Completed",):
                display = "Delayed"
            else:
                display = state
            if want and not _status_matches(want, display, state):
                continue
            pending_days = _days(jwo_date, today)
            out.append({
                "jwo_number": h.get("jwo_number") or "",
                "jwo_date": jwo_date,
                "processor_name": h.get("processor_name") or "",
                "so_reference": h.get("so_reference") or "",
                "expected_return_date": due,
                "header_status": header_status,
                "grey_code": grey,
                "pcode": printed,
                "bom_grey": _r(bom_grey),
                "grey_required": _r(required),
                "grey_issued": _r(issued_qty),
                "grey_for_job": for_job,
                "extra_printing": extra_printing,
                "advance_grey": _r(advance_qty),
                "grey_balance": balance_issue,
                "issue_date": iss.get("date") or "",
                "min_refs": ", ".join(iss.get("refs") or []),
                "output_qty": _r(output),
                "printed_received": _r(received),
                "printed_pending": pending_recv,
                "under_processing": _r(pending_recv if for_job > _EPS and state != "Completed" else 0),
                "state": state,
                "display_status": display,
                "delayed": delayed,
                "pending_days": pending_days if pending_days is not None else "",
                "overdue_days": overdue,
            })
    return out


def printing_jo_report(**kwargs) -> dict:
    lines = printing_jo_lines(**kwargs)
    return {
        "rows": lines,
        "totals": {
            "job_orders": len({r["jwo_number"] for r in lines}),
            "bom_grey": _r(sum(r["bom_grey"] for r in lines)),
            "grey_required": _r(sum(r["grey_required"] for r in lines)),
            "grey_issued": _r(sum(r["grey_issued"] for r in lines)),
            "grey_for_job": _r(sum(r["grey_for_job"] for r in lines)),
            "extra_printing": _r(sum(r["extra_printing"] for r in lines)),
            "advance_grey": _r(sum(r["advance_grey"] for r in lines)),
            "grey_balance": _r(sum(r["grey_balance"] for r in lines)),
            "printed_received": _r(sum(r["printed_received"] for r in lines)),
            "printed_pending": _r(sum(r["printed_pending"] for r in lines)),
            "issue_pending": sum(1 for r in lines if r["state"] == "Issue Pending"),
            "partially_issued": sum(1 for r in lines if r["state"] == "Partially Issued"),
            "under_processing": sum(1 for r in lines if r["state"] == "Issued to Processor"),
            "partially_received": sum(1 for r in lines if r["state"] == "Partially Received"),
            "completed": sum(1 for r in lines if r["state"] == "Completed"),
            "delayed": sum(1 for r in lines if r["delayed"]),
        },
    }


def printing_jo_detail(jwo_number: str) -> dict:
    num = (jwo_number or "").strip()
    lines = [r for r in printing_jo_lines() if r["jwo_number"] == num]
    return {"jwo_number": num, "rows": lines}


# ── Grey issue pending (counted once) ────────────────────────────────────────

def _item_conn():
    return item_db._connect()


def _components(conn, item_id: int) -> list[dict]:
    bom = conn.execute(
        "SELECT id FROM bom_headers WHERE item_id=? AND is_default=1 LIMIT 1", (item_id,)
    ).fetchone() or conn.execute(
        "SELECT id FROM bom_headers WHERE item_id=? LIMIT 1", (item_id,)
    ).fetchone()
    if not bom:
        return []
    types = {int(r["id"]): (r["code"] or "").upper() for r in conn.execute("SELECT id, code FROM item_types")}
    out = []
    for ln in conn.execute("SELECT * FROM bom_lines WHERE bom_id=?", (int(bom["id"]),)).fetchall():
        ctype = (ln["component_type"] or "RM").upper()
        if ctype in ("SVC", "SERVICE", "PROCESS"):
            continue
        code, name, tcode, stock = "", "", "", 0.0
        if ln["component_item_id"]:
            it = conn.execute(
                "SELECT item_code, item_name, item_type_id, stock FROM items WHERE id=?",
                (int(ln["component_item_id"]),),
            ).fetchone()
            if it:
                code = it["item_code"] or ""
                name = it["item_name"] or ""
                tcode = types.get(int(it["item_type_id"] or 0), "")
                stock = float(it["stock"] or 0)
        if not code:
            raw = ln["component_name"] or ""
            code = raw.split(" — ")[0].strip() if " — " in raw else raw
        factor = float(ln["quantity"] or 0) * (
            1 + float(ln["shrinkage_pct"] or 0) / 100 + float(ln["wastage_pct"] or 0) / 100
        )
        out.append({
            "code": code,
            "name": name or code,
            "type": tcode or ctype,
            "per": factor,
            "stock": stock,
        })
    return out


def _printed_allocated() -> dict[tuple[str, str], float]:
    conn = grey_db._connect()
    try:
        rows = _rows(
            conn,
            f"""SELECT so_number, fabric_code, SUM(qty) AS qty
                FROM printed_fabric_reservations
                WHERE status IN ({','.join('?' * len(OPEN_RES))})
                GROUP BY so_number, fabric_code""",
            OPEN_RES,
        )
    finally:
        conn.close()
    return {((r.get("so_number") or "").strip(), (r.get("fabric_code") or "").strip()): _r(r.get("qty") or 0) for r in rows}


def _style_for_sku(items: dict[str, dict], sku: str) -> dict | None:
    """Sales Orders are raised on a size. The fabric BOM sits on the style."""
    code = (sku or "").strip()
    if not code:
        return None
    direct = items.get(code)
    if direct and direct.get("has_bom"):
        return direct
    if "-" in code:
        parent = items.get(code.rsplit("-", 1)[0])
        if parent and parent.get("has_bom"):
            return parent
    if direct:
        named = items.get((direct.get("item_name") or "").strip())
        if named and named.get("has_bom") and named.get("id") != direct.get("id"):
            return named
    return direct


def _open_pr_by_code() -> dict[str, float]:
    conn = purchase_db._connect()
    try:
        rows = _rows(
            conn,
            """SELECT pl.material_code,
                      SUM(CASE WHEN COALESCE(pl.required_qty,0) > COALESCE(pl.po_qty,0)
                               THEN COALESCE(pl.required_qty,0) - COALESCE(pl.po_qty,0) ELSE 0 END) AS qty
               FROM pr_lines pl
               JOIN pr_headers ph ON ph.id = pl.pr_id
               WHERE COALESCE(ph.status,'') NOT IN ('Rejected','Cancelled','Closed','PO Created')
               GROUP BY pl.material_code""",
        )
    finally:
        conn.close()
    return {(r.get("material_code") or "").strip(): _r(r.get("qty") or 0) for r in rows}


def _open_pr_refs() -> dict[str, list[dict]]:
    """Open requisitions by grey code, with the SO they were raised against."""
    conn = purchase_db._connect()
    try:
        rows = _rows(
            conn,
            """SELECT ph.pr_number, COALESCE(ph.so_reference,'') AS so_reference,
                      pl.material_code
               FROM pr_lines pl
               JOIN pr_headers ph ON ph.id = pl.pr_id
               WHERE COALESCE(ph.status,'') NOT IN ('Rejected','Cancelled','Closed')
                 AND TRIM(COALESCE(pl.material_code,'')) != ''""",
        )
    finally:
        conn.close()
    out: dict[str, list[dict]] = {}
    for r in rows:
        code = (r.get("material_code") or "").strip()
        out.setdefault(code, []).append({
            "pr_number": r.get("pr_number") or "",
            "so_reference": r.get("so_reference") or "",
        })
    return out


def _so_matches(so_reference: str, so_number: str) -> bool:
    ref = (so_reference or "").strip()
    so = (so_number or "").strip()
    if not so:
        return False
    if ref == so:
        return True
    parts = [p.strip() for p in ref.replace(";", ",").split(",")]
    return so in parts


def grey_issue_pending(
    *,
    from_date: str = "",
    to_date: str = "",
    so_number: str = "",
    grey_code: str = "",
    pcode: str = "",
    processor: str = "",
    jo_created: str = "",
    availability: str = "",
    pending_kind: str = "",
) -> dict:
    """One row per Sales Order + P-Code + grey. Job Orders do not add a second row."""
    alloc = _printed_allocated()
    jo = printing_jo_lines()
    pr = _open_pr_by_code()
    pr_refs = _open_pr_refs()
    try:
        orders = sales_db.get_open_orders()
    except Exception:
        orders = []
    ic = _item_conn()
    try:
        bom_ids = {int(r[0]) for r in ic.execute("SELECT DISTINCT item_id FROM bom_headers")}
        items: dict[str, dict] = {}
        for r in ic.execute("SELECT id, item_code, item_name, stock FROM items"):
            code = (r["item_code"] or "").strip()
            if not code:
                continue
            items[code] = {
                "id": int(r["id"]),
                "item_code": code,
                "item_name": (r["item_name"] or "").strip(),
                "stock": float(r["stock"] or 0),
                "has_bom": int(r["id"]) in bom_ids,
            }
        bom_cache: dict[int, list] = {}

        def comps(item_id: int) -> list:
            if item_id not in bom_cache:
                bom_cache[item_id] = _components(ic, item_id)
            return bom_cache[item_id]

        # printed_req / grey_per accumulated per SO + P-Code
        acc: dict[tuple[str, str], dict] = {}
        for line in orders:
            so = (line.get("so_number") or "").strip()
            so_date = (line.get("so_date") or "")[:10]
            if from_date and so_date and so_date < from_date:
                continue
            if to_date and so_date and so_date > to_date:
                continue
            if so_number and so_number.strip().lower() not in so.lower():
                continue
            sku = (line.get("sku") or "").strip()
            fg = _style_for_sku(items, sku)
            if not fg:
                continue
            remain = float(line.get("qty") or 0) - float(line.get("produced_qty") or 0)
            if remain <= _EPS:
                continue
            for comp in comps(int(fg["id"])):
                if comp["type"] not in ("SFG", "PRINTED", "PF"):
                    continue
                printed_req = comp["per"] * remain
                child = items.get(comp["code"])
                greys = comps(int(child["id"])) if child else []
                greys = [g for g in greys if g["type"] in ("GF", "GREY", "GREIGE")]
                if not greys:
                    continue
                grey = max(greys, key=lambda g: g["per"])
                key = (so, comp["code"])
                slot = acc.setdefault(key, {
                    "so_number": so,
                    "so_date": so_date,
                    "pcode": comp["code"],
                    "pcode_name": comp["name"],
                    "grey_code": grey["code"],
                    "grey_name": grey["name"],
                    "printed_required": 0.0,
                    "grey_per_printed": grey["per"],
                    "inhouse_stock": float(grey["stock"]),
                })
                slot["printed_required"] = _r(slot["printed_required"] + printed_req)
    finally:
        ic.close()

    # Advance pool: grey issued above the job input, by processor + grey. Not deducted.
    adv: dict[str, list[dict]] = {}
    by_proc_grey: dict[tuple[str, str], float] = {}
    for r in jo:
        extra = float(r.get("advance_grey") or 0)
        if extra <= _EPS or not r["grey_code"]:
            continue
        key = (r["processor_name"], r["grey_code"])
        by_proc_grey[key] = by_proc_grey.get(key, 0.0) + extra
    for (proc, grey), extra in by_proc_grey.items():
        adv.setdefault(grey, []).append({"processor": proc, "qty": _r(extra)})

    rows = []
    for (so, pcode_code), slot in acc.items():
        if not _like(pcode, slot["pcode"], slot["pcode_name"]):
            continue
        if not _like(grey_code, slot["grey_code"], slot["grey_name"]):
            continue
        printed_alloc = float(alloc.get((so, pcode_code), 0))
        printed_balance = _r(max(0.0, slot["printed_required"] - printed_alloc))
        grey_required = _r(printed_balance * float(slot["grey_per_printed"] or 1))
        matched = [
            r for r in jo
            if r["pcode"] == pcode_code and _so_matches(r["so_reference"], so)
            and (not slot["grey_code"] or r["grey_code"] == slot["grey_code"])
        ]
        issued = _r(sum(r["grey_issued"] for r in matched))
        # Issued grey covers the requirement once. Do not add the JO input again.
        pending = _r(max(0.0, grey_required - issued))
        if pending <= _EPS:
            continue
        jo_yes = bool(matched)
        if processor.strip() and not any(_like(processor, r["processor_name"]) for r in matched):
            continue
        rows.append({
            **slot,
            "printed_required": _r(slot["printed_required"]),
            "printed_allocated": _r(min(printed_alloc, slot["printed_required"])),
            "printed_balance": printed_balance,
            "grey_required": grey_required,
            "jo_created": "Created" if jo_yes else "Not created",
            "jwo_numbers": ", ".join(sorted({r["jwo_number"] for r in matched})),
            "processor_name": ", ".join(sorted({r["processor_name"] for r in matched if r["processor_name"]})),
            "grey_issued": issued,
            "advance_allocated": 0.0,
            "grey_issue_pending": pending,
            "processor_advance": adv.get(slot["grey_code"], []),
            "processor_advance_qty": _r(sum(a["qty"] for a in adv.get(slot["grey_code"], []))),
            "pending_days": _days(slot["so_date"]) if slot["so_date"] else "",
            "pending_pr": pr.get(slot["grey_code"], 0.0),
            "pr_numbers": ", ".join(sorted({
                x["pr_number"] for x in pr_refs.get(slot["grey_code"], [])
                if x.get("pr_number") and (
                    not (x.get("so_reference") or "").strip()
                    or _so_matches(x.get("so_reference") or "", so)
                )
            })),
        })

    # Waterfall in-house stock so the same metres are not issuable twice.
    rows.sort(key=lambda r: (r["so_date"] or "9999", r["so_number"], r["pcode"]))
    pool: dict[str, float] = {}
    for r in rows:
        code = r["grey_code"]
        if code not in pool:
            pool[code] = max(0.0, float(r["inhouse_stock"] or 0))
        take = _r(min(r["grey_issue_pending"], pool.get(code, 0)))
        pool[code] = _r(pool.get(code, 0) - take)
        r["inhouse_available"] = _r(r["inhouse_stock"])
        r["immediately_issuable"] = take
        r["balance_shortage"] = _r(r["grey_issue_pending"] - take)
        r["purchase_requirement"] = r["balance_shortage"]
        if r["immediately_issuable"] + _EPS >= r["grey_issue_pending"]:
            r["availability"] = "Fully available"
        elif r["immediately_issuable"] > _EPS:
            r["availability"] = "Partially available"
        else:
            r["availability"] = "Not available"
    jo_flag = jo_created.strip().lower()
    if jo_flag in ("yes", "created"):
        rows = [r for r in rows if r["jo_created"] == "Created"]
    elif jo_flag in ("no", "not created"):
        rows = [r for r in rows if r["jo_created"] == "Not created"]
    want_av = (availability or "").strip().lower()
    if want_av:
        rows = [r for r in rows if want_av in r["availability"].lower()]
    kind = (pending_kind or "").strip().lower()
    if kind in ("available", "against available"):
        rows = [r for r in rows if r["immediately_issuable"] > _EPS]
    elif kind in ("shortage", "material shortage"):
        rows = [r for r in rows if r["balance_shortage"] > _EPS]

    summary: dict[str, dict] = {}
    for r in rows:
        g = summary.setdefault(r["grey_code"] or "(no grey)", {
            "grey_code": r["grey_code"],
            "grey_name": r["grey_name"],
            "grey_issue_pending": 0.0,
            "inhouse_available": _r(r["inhouse_stock"]),
            "immediately_issuable": 0.0,
            "balance_shortage": 0.0,
            "processor_advance_qty": r["processor_advance_qty"],
            "purchase_requirement": 0.0,
            "pending_pr": r["pending_pr"],
            "lines": 0,
        })
        g["grey_issue_pending"] = _r(g["grey_issue_pending"] + r["grey_issue_pending"])
        g["immediately_issuable"] = _r(g["immediately_issuable"] + r["immediately_issuable"])
        g["balance_shortage"] = _r(g["balance_shortage"] + r["balance_shortage"])
        g["purchase_requirement"] = _r(g["purchase_requirement"] + r["purchase_requirement"])
        g["lines"] += 1
    summary_rows = sorted(summary.values(), key=lambda x: x["grey_code"])
    totals = {
        "grey_issue_pending": _r(sum(r["grey_issue_pending"] for r in summary_rows)),
        "inhouse_available": _r(sum(r["inhouse_available"] for r in summary_rows)),
        "immediately_issuable": _r(sum(r["immediately_issuable"] for r in summary_rows)),
        "balance_shortage": _r(sum(r["balance_shortage"] for r in summary_rows)),
        "purchase_requirement": _r(sum(r["purchase_requirement"] for r in summary_rows)),
        "processor_advance_qty": _r(sum(r["processor_advance_qty"] for r in summary_rows)),
    }
    return {
        "rows": rows,
        "summary": summary_rows,
        "totals": totals,
        "date_scope": "sales_order_date" if (from_date or to_date) else "",
        "note": (
            "Each Sales Order and P-Code is counted once, whether or not a Requisition or Job Order exists. "
            "A size on the Sales Order uses the style BOM. "
            "Printed fabric already allocated, and grey confirmed on the current job, are taken off. "
            "In-house grey is applied to the oldest Sales Order first and is not used twice. "
            "Advance grey with a processor is shown and is not deducted from the purchase requirement. "
            "The warehouse dashboard date does not filter this report. "
            "The date boxes on this tab filter the Sales Order date. Leave them blank to include every open order."
        ),
    }


# ── Processor ────────────────────────────────────────────────────────────────

def processor_report(*, processor: str = "", grey_code: str = "", pcode: str = "") -> dict:
    lines = printing_jo_lines(processor=processor, grey_code=grey_code, pcode=pcode)
    grouped: dict[str, dict] = {}
    for r in lines:
        name = r["processor_name"] or "(no processor)"
        g = grouped.setdefault(name, {
            "processor_name": name,
            "grey_issued": 0.0,
            "bom_grey": 0.0,
            "grey_required": 0.0,
            "extra_printing": 0.0,
            "printed_received": 0.0,
            "printed_pending": 0.0,
            "under_processing": 0.0,
            "open_orders": 0,
            "delayed_orders": 0,
            "job_orders": set(),
            "oldest_issue": "",
        })
        g["grey_issued"] = _r(g["grey_issued"] + r["grey_issued"])
        g["bom_grey"] = _r(g["bom_grey"] + r["bom_grey"])
        g["grey_required"] = _r(g["grey_required"] + r["grey_required"])
        g["extra_printing"] = _r(g["extra_printing"] + r["extra_printing"])
        g["advance_grey"] = _r(g.get("advance_grey", 0) + r["advance_grey"])
        g["allocated_to_jobs"] = _r(g.get("allocated_to_jobs", 0) + r["grey_for_job"])
        g["printed_received"] = _r(g["printed_received"] + r["printed_received"])
        g["printed_pending"] = _r(g["printed_pending"] + r["printed_pending"])
        g["under_processing"] = _r(g["under_processing"] + r["under_processing"])
        if r["jwo_number"] not in g["job_orders"]:
            g["job_orders"].add(r["jwo_number"])
            if r["state"] != "Completed":
                g["open_orders"] += 1
            if r["delayed"]:
                g["delayed_orders"] += 1
        if r["issue_date"] and (not g["oldest_issue"] or r["issue_date"] < g["oldest_issue"]):
            g["oldest_issue"] = r["issue_date"]
    rows = []
    for g in grouped.values():
        issued = g["grey_issued"]
        allocated = _r(g.get("allocated_to_jobs") or 0)
        advance = _r(g.get("advance_grey") or 0)
        days = _days(g["oldest_issue"]) if g["oldest_issue"] else ""
        rows.append({
            "processor_name": g["processor_name"],
            "grey_issued": issued,
            "bom_grey": g["bom_grey"],
            "extra_printing": g["extra_printing"],
            "allocated_to_jobs": allocated,
            "advance_grey": advance,
            "advance_rfd": 0.0,
            "under_processing": g["under_processing"],
            "printed_received": g["printed_received"],
            "printed_pending": g["printed_pending"],
            "open_orders": g["open_orders"],
            "delayed_orders": g["delayed_orders"],
            "days_with_processor": days,
            "advance_bucket": bucket_for(days if isinstance(days, int) and advance > _EPS else None) if advance > _EPS else "",
        })
    rows.sort(key=lambda r: r["processor_name"])
    return {
        "rows": rows,
        "lines": lines,
        "note": (
            "Grey issued is the confirmed Material Issue, once per P-Code. "
            "On current jobs is the part assigned to this Job Order. "
            "Extra printing is issue above the original BOM that still belongs to this job. "
            "Advance grey is only the quantity marked as advance on the Material Issue. "
            "Under process, received and pending receive are printed metres, not grey. "
            "Using advance grey on a future Job Order is not posted yet."
        ),
    }


def processor_detail(processor: str) -> dict:
    name = (processor or "").strip()
    rep = processor_report(processor=name)
    lines = [r for r in rep["lines"] if (r["processor_name"] or "") == name or name.lower() in (r["processor_name"] or "").lower()]
    return {"processor_name": name, "rows": lines}


def ops_summary() -> dict:
    live = live_checked_unchecked()
    pending = grey_issue_pending()
    jo = printing_jo_report()
    return {
        "checked_qty": _r(sum(r["checked_qty"] for r in live)),
        "unchecked_qty": _r(sum(r["unchecked_qty"] for r in live)),
        "grey_issue_pending": pending["totals"]["grey_issue_pending"],
        "immediately_issuable": pending["totals"]["immediately_issuable"],
        "purchase_requirement": pending["totals"]["purchase_requirement"],
        "processor_advance_qty": pending["totals"]["processor_advance_qty"],
        "open_job_orders": jo["totals"]["job_orders"] - jo["totals"]["completed"],
        "delayed_job_orders": jo["totals"]["delayed"],
        "printing_pending_receive": jo["totals"]["printed_pending"],
    }


def export_table(rows: Iterable[dict], title: str = "Report") -> tuple[bytes, bytes]:
    data = list(rows)
    headers = list(data[0].keys()) if data else ["empty"]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(headers)
    for r in data:
        w.writerow([r.get(h, "") if not isinstance(r.get(h), (list, dict)) else "" for h in headers])
    csv_bytes = ("\ufeff" + buf.getvalue()).encode("utf-8")
    from openpyxl import Workbook
    from openpyxl.styles import Font

    wb = Workbook()
    ws = wb.active
    ws.title = (title or "Report")[:31]
    ws.append(headers)
    for c in ws[1]:
        c.font = Font(bold=True)
    for r in data:
        ws.append([r.get(h, "") if not isinstance(r.get(h), (list, dict)) else "" for h in headers])
    out = io.BytesIO()
    wb.save(out)
    return csv_bytes, out.getvalue()

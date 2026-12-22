"""Excess receiving rules and requisition coverage.

Printing and dyeing job orders may receive more than the expected output when
shrinkage is lower than the BOM. Purchase orders use a configurable excess
tolerance, and anything beyond that tolerance waits for approval before stock
is updated. Requisition lines stay linked to the purchase orders and job orders
already raised against them.
"""
from __future__ import annotations

from ..db import purchase_db as P

DEFAULT_PO_EXCESS_PCT = 10.0
MIN_PO_EXCESS_PCT = 10.0
MAX_PO_EXCESS_PCT = 15.0
_EPS = 1e-6


def _ensure_settings(conn) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS purchase_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )"""
    )
    conn.execute(
        "INSERT OR IGNORE INTO purchase_settings(key, value) VALUES ('po_excess_tolerance_pct', ?)",
        (str(DEFAULT_PO_EXCESS_PCT),),
    )


def get_po_excess_tolerance_pct() -> float:
    conn = P._connect()
    try:
        _ensure_settings(conn)
        row = conn.execute(
            "SELECT value FROM purchase_settings WHERE key='po_excess_tolerance_pct'"
        ).fetchone()
        conn.commit()
        try:
            pct = float(row["value"] if row else DEFAULT_PO_EXCESS_PCT)
        except (TypeError, ValueError):
            pct = DEFAULT_PO_EXCESS_PCT
        return min(MAX_PO_EXCESS_PCT, max(MIN_PO_EXCESS_PCT, pct))
    finally:
        conn.close()


def set_po_excess_tolerance_pct(pct: float) -> float:
    value = float(pct)
    if value < MIN_PO_EXCESS_PCT or value > MAX_PO_EXCESS_PCT:
        raise ValueError("Purchase excess tolerance must be between 10% and 15%.")
    conn = P._connect()
    try:
        _ensure_settings(conn)
        conn.execute(
            "INSERT INTO purchase_settings(key, value) VALUES ('po_excess_tolerance_pct', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (str(value),),
        )
        conn.commit()
    finally:
        conn.close()
    return value


def po_receive_picture(ordered: float, already: float, incoming: float, tolerance_pct: float) -> dict:
    ordered = float(ordered or 0)
    already = float(already or 0)
    incoming = float(incoming or 0)
    cumulative = already + incoming
    excess = max(0.0, cumulative - ordered)
    excess_pct = (excess / ordered * 100.0) if ordered > 0 else 0.0
    cap = ordered * (1.0 + float(tolerance_pct) / 100.0) if ordered > 0 else 0.0
    return {
        "ordered_qty": round(ordered, 3),
        "already_received_qty": round(already, 3),
        "incoming_qty": round(incoming, 3),
        "actual_received_qty": round(cumulative, 3),
        "excess_qty": round(excess, 3),
        "excess_pct": round(excess_pct, 2),
        "tolerance_pct": float(tolerance_pct),
        "within_tolerance": cumulative <= cap + _EPS,
        "needs_approval": cumulative > cap + _EPS,
    }


def jwo_receive_picture(
    *,
    expected: float,
    received: float,
    grey_issued: float,
) -> dict:
    expected = float(expected or 0)
    received = float(received or 0)
    grey_issued = float(grey_issued or 0)
    excess_short = received - expected
    shrink_qty = grey_issued - received if grey_issued > 0 else 0.0
    shrink_pct = (shrink_qty / grey_issued * 100.0) if grey_issued > 0 else None
    return {
        "expected_output_qty": round(expected, 3),
        "actual_received_qty": round(received, 3),
        "excess_short_qty": round(excess_short, 3),
        "grey_issued_qty": round(grey_issued, 3),
        "actual_shrinkage_qty": round(shrink_qty, 3),
        "actual_shrinkage_pct": round(shrink_pct, 2) if shrink_pct is not None else None,
    }


def _active_doc_qty(conn, so_number: str, material_code: str, *, exclude_pr: str = "") -> dict:
    so = (so_number or "").strip()
    code = (material_code or "").strip()
    po_rows = conn.execute(
        """SELECT ph.po_number AS doc_number, COALESCE(SUM(pl.po_qty),0) AS qty
           FROM po_lines pl JOIN po_headers ph ON ph.id = pl.po_id
           WHERE ph.so_reference=? AND pl.material_code=?
             AND COALESCE(ph.status,'') NOT IN ('Cancelled')
           GROUP BY ph.po_number""",
        (so, code),
    ).fetchall()
    jwo_rows = conn.execute(
        """SELECT jh.jwo_number AS doc_number, COALESCE(SUM(jl.output_qty),0) AS qty
           FROM jwo_lines jl JOIN jwo_headers jh ON jh.id = jl.jwo_id
           WHERE jh.so_reference=? AND jl.output_material=?
             AND COALESCE(jh.status,'') NOT IN ('Cancelled')
           GROUP BY jh.jwo_number""",
        (so, code),
    ).fetchall()
    po_qty = sum(float(r["qty"] or 0) for r in po_rows)
    jwo_qty = sum(float(r["qty"] or 0) for r in jwo_rows)
    return {"po_qty": po_qty, "jwo_qty": jwo_qty, "po_docs": [dict(r) for r in po_rows], "jwo_docs": [dict(r) for r in jwo_rows]}


def open_requisition_qty(so_number: str, material_code: str, *, exclude_pr_id: int | None = None) -> float:
    """Unconverted quantity still sitting on requisitions for this sales order and material."""
    so = (so_number or "").strip()
    code = (material_code or "").strip()
    if not so or not code:
        return 0.0
    conn = P._connect()
    try:
        rows = conn.execute(
            """SELECT ph.id, ph.pr_number, pl.required_qty
               FROM pr_lines pl JOIN pr_headers ph ON ph.id = pl.pr_id
               WHERE ph.so_reference=? AND pl.material_code=?
                 AND COALESCE(ph.status,'') NOT IN ('Rejected','Cancelled')""",
            (so, code),
        ).fetchall()
        total = 0.0
        for row in rows:
            if exclude_pr_id and int(row["id"]) == int(exclude_pr_id):
                continue
            converted = _converted_for_pr(conn, row["pr_number"], code)
            total += max(0.0, float(row["required_qty"] or 0) - converted)
        return round(total, 3)
    finally:
        conn.close()


def _converted_for_pr(conn, pr_number: str, material_code: str) -> float:
    po = conn.execute(
        """SELECT COALESCE(SUM(pl.po_qty),0) FROM po_lines pl
           JOIN po_headers ph ON ph.id = pl.po_id
           WHERE ph.pr_reference=? AND pl.material_code=?
             AND COALESCE(ph.status,'') NOT IN ('Cancelled')""",
        (pr_number, material_code),
    ).fetchone()
    jwo = conn.execute(
        """SELECT COALESCE(SUM(jl.output_qty),0) FROM jwo_lines jl
           JOIN jwo_headers jh ON jh.id = jl.jwo_id
           WHERE jh.pr_reference=? AND jl.output_material=?
             AND COALESCE(jh.status,'') NOT IN ('Cancelled')""",
        (pr_number, material_code),
    ).fetchone()
    return float(po[0] or 0) + float(jwo[0] or 0)


def linked_docs_for_pr_line(conn, pr_number: str, material_code: str) -> list[dict]:
    docs = []
    for row in conn.execute(
        """SELECT ph.po_number AS doc_number, COALESCE(SUM(pl.po_qty),0) AS qty, ph.status
           FROM po_lines pl JOIN po_headers ph ON ph.id = pl.po_id
           WHERE ph.pr_reference=? AND pl.material_code=?
           GROUP BY ph.po_number, ph.status""",
        (pr_number, material_code),
    ):
        docs.append({"doc_type": "PO", "doc_number": row["doc_number"], "qty": float(row["qty"] or 0), "status": row["status"]})
    for row in conn.execute(
        """SELECT jh.jwo_number AS doc_number, COALESCE(SUM(jl.output_qty),0) AS qty, jh.status
           FROM jwo_lines jl JOIN jwo_headers jh ON jh.id = jl.jwo_id
           WHERE jh.pr_reference=? AND jl.output_material=?
           GROUP BY jh.jwo_number, jh.status""",
        (pr_number, material_code),
    ):
        docs.append({"doc_type": "JWO", "doc_number": row["doc_number"], "qty": float(row["qty"] or 0), "status": row["status"]})
    return docs


def line_status(required: float, converted: float) -> str:
    required = float(required or 0)
    converted = float(converted or 0)
    if converted <= _EPS:
        return "Open"
    if converted + _EPS >= required:
        return "Fully Converted"
    return "Partially Converted"


def enrich_pr(pr: dict) -> dict:
    conn = P._connect()
    try:
        for line in pr.get("lines") or []:
            code = line.get("material_code") or ""
            docs = linked_docs_for_pr_line(conn, pr.get("pr_number") or "", code)
            converted = _converted_for_pr(conn, pr.get("pr_number") or "", code)
            required = float(line.get("required_qty") or 0)
            line["converted_qty"] = round(converted, 3)
            line["po_qty"] = round(converted, 3)
            line["pending_qty"] = round(max(0.0, required - converted), 3)
            line["line_status"] = line_status(required, converted)
            line["linked_docs"] = docs
        return pr
    finally:
        conn.close()


def refresh_pr_conversion(pr_number: str) -> None:
    pr_number = (pr_number or "").strip()
    if not pr_number:
        return
    conn = P._connect()
    try:
        header = conn.execute("SELECT id, status FROM pr_headers WHERE pr_number=?", (pr_number,)).fetchone()
        if not header:
            return
        lines = conn.execute("SELECT id, material_code, required_qty FROM pr_lines WHERE pr_id=?", (header["id"],)).fetchall()
        all_done = True
        any_done = False
        for line in lines:
            converted = _converted_for_pr(conn, pr_number, line["material_code"])
            conn.execute("UPDATE pr_lines SET po_qty=? WHERE id=?", (converted, line["id"]))
            if converted > _EPS:
                any_done = True
            if converted + _EPS < float(line["required_qty"] or 0):
                all_done = False
        if (header["status"] or "") not in ("Rejected", "Cancelled", "Pending Approval"):
            if all_done and lines:
                status = "Fully Converted"
            elif any_done:
                status = "Partially Converted"
            elif (header["status"] or "") in ("Fully Converted", "Partially Converted", "PO Created", "Partial PO"):
                status = "Approved"
            else:
                status = header["status"]
            conn.execute("UPDATE pr_headers SET status=? WHERE id=?", (status, header["id"]))
        conn.commit()
    finally:
        conn.close()


def uncovered_qty(so_number: str, material_code: str, mrp_qty: float, *, exclude_pr_id: int | None = None) -> float:
    """Requirement still free after active POs, job orders, and open requisitions."""
    so = (so_number or "").strip()
    code = (material_code or "").strip()
    if not so or not code:
        return max(0.0, float(mrp_qty or 0))
    conn = P._connect()
    try:
        covered = _active_doc_qty(conn, so, code)
    finally:
        conn.close()
    open_pr = open_requisition_qty(so, code, exclude_pr_id=exclude_pr_id)
    left = float(mrp_qty or 0) - covered["po_qty"] - covered["jwo_qty"] - open_pr
    return round(max(0.0, left), 3)


def assert_requisition_qty_available(
    so_number: str,
    material_code: str,
    qty: float,
    mrp_qty: float | None = None,
    *,
    exclude_pr_id: int | None = None,
) -> None:
    so = (so_number or "").strip()
    if not so:
        return
    need = float(qty or 0)
    if need <= 0:
        return
    if mrp_qty is None:
        from ..db.production_db import get_mrp_commitments_for_so

        rows = [r for r in get_mrp_commitments_for_so(so) if r.get("material_code") == material_code]
        mrp_qty = float(rows[0]["mrp_qty"]) if rows else None
    if mrp_qty is None:
        return
    left = uncovered_qty(so, material_code, mrp_qty, exclude_pr_id=exclude_pr_id)
    if need > left + 1e-6:
        raise ValueError(
            f"{material_code} on {so}: only {left:.3f} is still uncovered. "
            f"Existing purchase orders, job orders, and open requisitions already cover the rest."
        )

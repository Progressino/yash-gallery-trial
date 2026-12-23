"""Piece barcodes, finishing scan-and-verify, and finished-goods warehouse receiving.

A barcode is one garment. Scanning builds a temporary receiving document.
Job Order receipts and Item Master stock are posted only after an operator
confirms, and finished-goods stock moves only when the warehouse confirms.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from ..db import item_db, production_db, sales_db
from .document_barcode import code128_svg_data_url, qr_svg_data_url
from .print_brand import brand_header_html

_IST = ZoneInfo("Asia/Kolkata")

WAREHOUSES = ("VDN", "Tatiawas")
_SIZES = {
    "XS", "S", "M", "L", "XL", "XXL", "XXXL", "2XL", "3XL", "4XL", "5XL",
    "6XL", "7XL", "8XL", "FREE", "FS",
}


def _now() -> str:
    return datetime.now(_IST).strftime("%Y-%m-%d %H:%M:%S")


def _today() -> str:
    return datetime.now(_IST).date().isoformat()


def _ist_label(value: str) -> str:
    text = (value or "").strip()
    if not text:
        return "—"
    if text.upper().endswith("IST"):
        return text
    return f"{text} IST"


def _size_of(sku: str) -> str:
    code = (sku or "").strip()
    if "-" not in code:
        return ""
    suffix = code.rsplit("-", 1)[1].strip().upper()
    if suffix in _SIZES or (suffix.isdigit() and len(suffix) <= 3):
        return suffix
    return ""


def _norm_code(raw: str) -> str:
    text = (raw or "").strip().upper().replace(" ", "")
    if text.startswith("PC:"):
        text = text[3:]
    return text


def ensure_tables() -> None:
    conn = production_db._connect()
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS piece_barcodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                piece_code TEXT UNIQUE NOT NULL,
                jo_id INTEGER NOT NULL,
                jo_number TEXT NOT NULL,
                jo_line_id INTEGER,
                so_number TEXT DEFAULT '',
                sku TEXT NOT NULL,
                size TEXT DEFAULT '',
                status TEXT DEFAULT 'Generated',
                created_by TEXT DEFAULT '',
                created_at TEXT DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS finishing_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_no TEXT UNIQUE NOT NULL,
                status TEXT DEFAULT 'Open',
                scanned_by TEXT DEFAULT '',
                verified_by TEXT DEFAULT '',
                confirmed_by TEXT DEFAULT '',
                created_at TEXT DEFAULT (datetime('now')),
                submitted_at TEXT DEFAULT '',
                verified_at TEXT DEFAULT '',
                confirmed_at TEXT DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS finishing_scan_lines (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                piece_id INTEGER NOT NULL,
                piece_code TEXT NOT NULL,
                jo_id INTEGER NOT NULL,
                jo_number TEXT NOT NULL,
                jo_line_id INTEGER,
                finishing_jo_id INTEGER,
                finishing_line_id INTEGER,
                so_number TEXT DEFAULT '',
                sku TEXT NOT NULL,
                size TEXT DEFAULT '',
                scanned_by TEXT DEFAULT '',
                scanned_at TEXT DEFAULT (datetime('now')),
                voided INTEGER DEFAULT 0,
                posted INTEGER DEFAULT 0
            );
            CREATE UNIQUE INDEX IF NOT EXISTS ux_finishing_piece_active
                ON finishing_scan_lines(piece_id) WHERE voided=0;
            CREATE TABLE IF NOT EXISTS finishing_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                action TEXT NOT NULL,
                piece_code TEXT DEFAULT '',
                user_name TEXT DEFAULT '',
                detail TEXT DEFAULT '',
                created_at TEXT DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS fg_allotments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                allot_no TEXT UNIQUE NOT NULL,
                session_id INTEGER,
                status TEXT DEFAULT 'Sent',
                created_by TEXT DEFAULT '',
                created_at TEXT DEFAULT (datetime('now')),
                note TEXT DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS fg_allot_pieces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                allot_id INTEGER NOT NULL,
                doc_no TEXT NOT NULL,
                warehouse TEXT NOT NULL,
                piece_id INTEGER NOT NULL,
                sku TEXT NOT NULL,
                size TEXT DEFAULT '',
                received INTEGER DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS fg_warehouse_docs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_no TEXT UNIQUE NOT NULL,
                allot_id INTEGER NOT NULL,
                warehouse TEXT NOT NULL,
                status TEXT DEFAULT 'Pending',
                created_by TEXT DEFAULT '',
                created_at TEXT DEFAULT (datetime('now')),
                confirmed_by TEXT DEFAULT '',
                confirmed_at TEXT DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS fg_warehouse_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_no TEXT NOT NULL,
                action TEXT NOT NULL,
                user_name TEXT DEFAULT '',
                detail TEXT DEFAULT '',
                created_at TEXT DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS fg_warehouse_stock (
                warehouse TEXT NOT NULL,
                sku TEXT NOT NULL,
                qty INTEGER DEFAULT 0,
                updated_at TEXT DEFAULT (datetime('now')),
                PRIMARY KEY (warehouse, sku)
            );
            CREATE INDEX IF NOT EXISTS ix_finishing_sessions_status
                ON finishing_sessions(status, id);
            CREATE INDEX IF NOT EXISTS ix_finishing_sessions_open
                ON finishing_sessions(scanned_by, status);
            CREATE INDEX IF NOT EXISTS ix_finishing_scan_session
                ON finishing_scan_lines(session_id, voided);
            CREATE INDEX IF NOT EXISTS ix_finishing_scan_line
                ON finishing_scan_lines(finishing_line_id, voided, posted);
            CREATE INDEX IF NOT EXISTS ix_piece_barcodes_status
                ON piece_barcodes(status, sku);
            CREATE INDEX IF NOT EXISTS ix_fg_allot_pieces_doc
                ON fg_allot_pieces(doc_no, received);
            CREATE INDEX IF NOT EXISTS ix_fg_warehouse_docs_status
                ON fg_warehouse_docs(status, warehouse);
            """
        )
        conn.commit()
    finally:
        conn.close()


def _next_no(conn, table: str, column: str, prefix: str, width: int = 4) -> str:
    row = conn.execute(f"SELECT {column} FROM {table} ORDER BY id DESC LIMIT 1").fetchone()
    n = 0
    if row and row[0]:
        tail = str(row[0]).rsplit("-", 1)[-1]
        if tail.isdigit():
            n = int(tail)
    return f"{prefix}-{n + 1:0{width}d}"


def _event(conn, session_id: int, action: str, user: str, piece_code: str = "", detail: str = "") -> None:
    conn.execute(
        """INSERT INTO finishing_events(session_id, action, piece_code, user_name, detail, created_at)
           VALUES(?,?,?,?,?,?)""",
        (session_id, action, piece_code, user or "", detail or "", _now()),
    )


def generate_barcodes(jo_number: str, *, user: str = "", line_id: int | None = None) -> dict:
    """Create one barcode per planned piece that does not already have one."""
    ensure_tables()
    conn = production_db._connect()
    try:
        jo = conn.execute(
            "SELECT * FROM job_orders WHERE jo_number=?", ((jo_number or "").strip(),)
        ).fetchone()
        if not jo:
            raise ValueError(f"Job Order {jo_number} not found")
        if str(jo["status"] or "") in ("Cancelled",):
            raise ValueError("Cancelled Job Orders cannot have new piece barcodes")
        q = "SELECT * FROM jo_lines WHERE jo_id=?"
        params: list = [int(jo["id"])]
        if line_id:
            q += " AND id=?"
            params.append(int(line_id))
        lines = [dict(r) for r in conn.execute(q, params).fetchall()]
        if not lines:
            raise ValueError("This Job Order has no lines to tag")
        created: list[dict] = []
        for ln in lines:
            planned = int(ln.get("planned_qty") or 0)
            have = int(conn.execute(
                "SELECT COUNT(*) FROM piece_barcodes WHERE jo_line_id=?", (ln["id"],)
            ).fetchone()[0])
            need = planned - have
            sku = (ln.get("sku") or jo["sku"] or "").strip()
            so = (ln.get("so_number") or jo["so_number"] or "").strip()
            for _ in range(max(0, need)):
                seq = int(conn.execute("SELECT COALESCE(MAX(id),0)+1 FROM piece_barcodes").fetchone()[0])
                code = f"PC{seq:08d}"
                conn.execute(
                    """INSERT INTO piece_barcodes(
                        piece_code, jo_id, jo_number, jo_line_id, so_number, sku, size, status, created_by, created_at)
                       VALUES(?,?,?,?,?,?,?,'Generated',?,?)""",
                    (code, int(jo["id"]), jo["jo_number"], int(ln["id"]), so, sku, _size_of(sku), user or "", _now()),
                )
                created.append({
                    "piece_code": code, "jo_number": jo["jo_number"], "so_number": so,
                    "sku": sku, "size": _size_of(sku),
                })
        conn.commit()
        return {
            "jo_number": jo["jo_number"],
            "created": len(created),
            "pieces": created,
            "already": sum(
                int(conn.execute("SELECT COUNT(*) FROM piece_barcodes WHERE jo_line_id=?", (ln["id"],)).fetchone()[0])
                for ln in lines
            ),
        }
    finally:
        conn.close()


def list_barcodes(jo_number: str) -> list[dict]:
    ensure_tables()
    conn = production_db._connect()
    try:
        rows = conn.execute(
            """SELECT piece_code, jo_number, so_number, sku, size, status, created_at
               FROM piece_barcodes WHERE jo_number=? ORDER BY id""",
            ((jo_number or "").strip(),),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _finishing_target(conn, so_number: str, sku: str) -> dict | None:
    rows = conn.execute(
        """SELECT j.id AS jo_id, j.jo_number, j.so_number, l.id AS line_id, l.sku,
                  COALESCE(l.planned_qty,0) AS planned,
                  COALESCE(l.received_qty,0) AS received
           FROM job_orders j
           JOIN jo_lines l ON l.jo_id = j.id
           WHERE lower(j.process)='finishing'
             AND COALESCE(j.status,'') NOT IN ('Cancelled','Closed')
             AND upper(l.sku)=upper(?)
           ORDER BY j.id""",
        (sku,),
    ).fetchall()
    best = None
    so = (so_number or "").strip().upper()
    for r in rows:
        d = dict(r)
        open_scans = int(conn.execute(
            """SELECT COUNT(*) FROM finishing_scan_lines
               WHERE voided=0 AND posted=0 AND finishing_line_id=?""",
            (d["line_id"],),
        ).fetchone()[0])
        pending = int(d["planned"]) - int(d["received"]) - open_scans
        d["pending"] = pending
        if pending <= 0:
            continue
        same_so = so and (str(d["so_number"] or "").strip().upper() == so)
        rank = (1 if same_so else 0, pending)
        if best is None or rank > best[0]:
            best = (rank, d)
    return best[1] if best else None


def _finishing_lookup(conn, line_ids: list[int]) -> dict[int, dict]:
    ids = [int(i) for i in line_ids if i]
    if not ids:
        return {}
    marks = ",".join("?" * len(ids))
    rows = conn.execute(
        f"""SELECT l.id, j.jo_number, COALESCE(l.planned_qty,0) planned, COALESCE(l.received_qty,0) received
            FROM jo_lines l JOIN job_orders j ON j.id=l.jo_id WHERE l.id IN ({marks})""",
        ids,
    ).fetchall()
    return {int(r["id"]): dict(r) for r in rows}


def _groups_from_rows(conn, rows: list[dict]) -> list[dict]:
    groups: dict[tuple, dict] = {}
    for ln in rows:
        key = (ln.get("session_id"), ln["jo_number"], ln["sku"])
        g = groups.setdefault(key, {
            "session_id": ln.get("session_id"),
            "source_jo": ln["jo_number"],
            "so_number": ln["so_number"],
            "sku": ln["sku"],
            "size": ln["size"],
            "scanned": 0,
            "finishing_jo_id": ln["finishing_jo_id"],
            "finishing_line_id": ln["finishing_line_id"],
        })
        g["scanned"] += int(ln.get("scanned") or 1)
    lookup = _finishing_lookup(conn, [g["finishing_line_id"] for g in groups.values()])
    out = []
    for g in groups.values():
        info = lookup.get(int(g["finishing_line_id"] or 0)) or {}
        planned = int(info.get("planned") or 0)
        received = int(info.get("received") or 0)
        g["finishing_jo"] = info.get("jo_number") or ""
        g["job_qty"] = planned
        g["previously_received"] = received
        g["pending"] = max(0, planned - received - g["scanned"])
        out.append(g)
    return out


def _session_groups(conn, session_id: int) -> list[dict]:
    rows = [dict(r) for r in conn.execute(
        """SELECT session_id, jo_number, so_number, sku, size, finishing_jo_id, finishing_line_id,
                  COUNT(*) AS scanned
           FROM finishing_scan_lines
           WHERE session_id=? AND voided=0
           GROUP BY session_id, jo_number, so_number, sku, size, finishing_jo_id, finishing_line_id
           ORDER BY sku""",
        (session_id,),
    ).fetchall()]
    return _groups_from_rows(conn, rows)


def _session_view(conn, session_id: int, *, include_lines: bool = True) -> dict:
    sess = dict(conn.execute("SELECT * FROM finishing_sessions WHERE id=?", (session_id,)).fetchone())
    groups = _session_groups(conn, session_id)
    scanned_qty = sum(int(g["scanned"]) for g in groups)
    lines = []
    if include_lines:
        lines = [dict(r) for r in conn.execute(
            """SELECT piece_code, sku, size, jo_number, so_number, scanned_by, scanned_at
               FROM finishing_scan_lines WHERE session_id=? AND voided=0 ORDER BY id""",
            (session_id,),
        ).fetchall()]
    events = [dict(r) for r in conn.execute(
        "SELECT action, piece_code, user_name, detail, created_at FROM finishing_events WHERE session_id=? ORDER BY id",
        (session_id,),
    ).fetchall()]
    return {**sess, "lines": lines, "groups": groups, "events": events, "scanned_qty": scanned_qty}


def _open_session(conn, user: str) -> dict:
    row = conn.execute(
        """SELECT * FROM finishing_sessions
           WHERE status='Open' AND lower(scanned_by)=lower(?) ORDER BY id DESC LIMIT 1""",
        (user.strip(),),
    ).fetchone()
    if row:
        return dict(row)
    no = _next_no(conn, "finishing_sessions", "session_no", "FRS")
    conn.execute(
        "INSERT INTO finishing_sessions(session_no, status, scanned_by, created_at) VALUES(?,?,?,?)",
        (no, "Open", user.strip(), _now()),
    )
    sid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    _event(conn, sid, "opened", user, detail="Scanning session started")
    return dict(conn.execute("SELECT * FROM finishing_sessions WHERE id=?", (sid,)).fetchone())


def scan_piece(code: str, *, user: str) -> dict:
    ensure_tables()
    who = (user or "").strip()
    if not who:
        raise ValueError("Scanner name is required")
    piece_code = _norm_code(code)
    if not piece_code:
        raise ValueError("Scan a piece barcode")
    conn = production_db._connect()
    try:
        piece = conn.execute(
            "SELECT * FROM piece_barcodes WHERE piece_code=?", (piece_code,)
        ).fetchone()
        if not piece:
            raise ValueError(f"Unknown barcode {piece_code}")
        piece = dict(piece)
        if piece["status"] != "Generated":
            raise ValueError(f"{piece_code} is already {piece['status']} and cannot be received again at Finishing")
        active = conn.execute(
            "SELECT session_id FROM finishing_scan_lines WHERE piece_id=? AND voided=0",
            (piece["id"],),
        ).fetchone()
        if active:
            raise ValueError(f"{piece_code} is already in a finishing receiving document")
        target = _finishing_target(conn, piece["so_number"], piece["sku"])
        if not target:
            raise ValueError(
                f"{piece['sku']} on {piece['so_number'] or 'this order'} has no pending Finishing Job Order"
            )
        sess = _open_session(conn, who)
        conn.execute(
            """INSERT INTO finishing_scan_lines(
                session_id, piece_id, piece_code, jo_id, jo_number, jo_line_id,
                finishing_jo_id, finishing_line_id, so_number, sku, size, scanned_by, scanned_at)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                sess["id"], piece["id"], piece["piece_code"], piece["jo_id"], piece["jo_number"],
                piece["jo_line_id"], target["jo_id"], target["line_id"], piece["so_number"],
                piece["sku"], piece["size"], who, _now(),
            ),
        )
        _event(conn, int(sess["id"]), "scanned", who, piece["piece_code"], f"Matched {target['jo_number']}")
        conn.commit()
        view = _session_view(conn, int(sess["id"]), include_lines=False)
        view["last_piece"] = {
            "piece_code": piece["piece_code"],
            "sku": piece["sku"],
            "size": piece["size"],
            "jo_number": piece["jo_number"],
        }
        return view
    finally:
        conn.close()


def current_session(user: str) -> dict | None:
    ensure_tables()
    who = (user or "").strip()
    if not who:
        return None
    conn = production_db._connect()
    try:
        row = conn.execute(
            """SELECT id FROM finishing_sessions
               WHERE status='Open' AND lower(scanned_by)=lower(?) ORDER BY id DESC LIMIT 1""",
            (who,),
        ).fetchone()
        if not row:
            return None
        return _session_view(conn, int(row["id"]))
    finally:
        conn.close()


def list_sessions(status: str = "") -> list[dict]:
    ensure_tables()
    conn = production_db._connect()
    try:
        if status:
            rows = [dict(r) for r in conn.execute(
                "SELECT * FROM finishing_sessions WHERE status=? ORDER BY id DESC", (status,)
            ).fetchall()]
        else:
            rows = [dict(r) for r in conn.execute(
                "SELECT * FROM finishing_sessions ORDER BY id DESC LIMIT 50"
            ).fetchall()]
        ids = [int(r["id"]) for r in rows]
        grouped: dict[int, list] = {i: [] for i in ids}
        if ids:
            marks = ",".join("?" * len(ids))
            scan_rows = [dict(r) for r in conn.execute(
                f"""SELECT session_id, jo_number, so_number, sku, size, finishing_jo_id, finishing_line_id,
                           COUNT(*) AS scanned
                    FROM finishing_scan_lines
                    WHERE voided=0 AND session_id IN ({marks})
                    GROUP BY session_id, jo_number, so_number, sku, size, finishing_jo_id, finishing_line_id""",
                ids,
            ).fetchall()]
            for g in _groups_from_rows(conn, scan_rows):
                grouped.setdefault(int(g["session_id"]), []).append(g)
        out = []
        for sess in rows:
            groups = grouped.get(int(sess["id"]), [])
            out.append({
                "id": sess["id"],
                "session_no": sess["session_no"],
                "status": sess["status"],
                "scanned_by": sess["scanned_by"],
                "verified_by": sess["verified_by"],
                "confirmed_by": sess["confirmed_by"],
                "created_at": sess["created_at"],
                "submitted_at": sess["submitted_at"],
                "verified_at": sess["verified_at"],
                "confirmed_at": sess["confirmed_at"],
                "scanned_qty": sum(int(g["scanned"]) for g in groups),
                "groups": groups,
            })
        return out
    finally:
        conn.close()


def get_session(session_id: int) -> dict:
    ensure_tables()
    conn = production_db._connect()
    try:
        row = conn.execute("SELECT id FROM finishing_sessions WHERE id=?", (int(session_id),)).fetchone()
        if not row:
            raise ValueError("Receiving document not found")
        return _session_view(conn, int(session_id))
    finally:
        conn.close()


def remove_scan(session_id: int, piece_code: str, *, user: str, reason: str = "") -> dict:
    ensure_tables()
    who = (user or "").strip()
    if not who:
        raise ValueError("User name is required")
    if not (reason or "").strip():
        raise ValueError("A reason is required to remove a scanned piece")
    conn = production_db._connect()
    try:
        sess = conn.execute("SELECT * FROM finishing_sessions WHERE id=?", (int(session_id),)).fetchone()
        if not sess:
            raise ValueError("Receiving document not found")
        if sess["status"] != "Open":
            raise ValueError("Pieces can be added or removed only before verification. Return the document for correction first.")
        code = _norm_code(piece_code)
        line = conn.execute(
            """SELECT * FROM finishing_scan_lines
               WHERE session_id=? AND piece_code=? AND voided=0""",
            (int(session_id), code),
        ).fetchone()
        if not line:
            raise ValueError(f"{code} is not on this document")
        conn.execute("UPDATE finishing_scan_lines SET voided=1 WHERE id=?", (line["id"],))
        _event(conn, int(session_id), "removed", who, code, reason.strip())
        conn.commit()
        return _session_view(conn, int(session_id))
    finally:
        conn.close()


def return_for_correction(session_id: int, *, user: str, reason: str = "") -> dict:
    """Send a document back to the counting operator. Original scans stay in the history."""
    ensure_tables()
    who = (user or "").strip()
    if not who:
        raise ValueError("User name is required")
    if not (reason or "").strip():
        raise ValueError("A reason is required to return the document for correction")
    conn = production_db._connect()
    try:
        sess = conn.execute("SELECT * FROM finishing_sessions WHERE id=?", (int(session_id),)).fetchone()
        if not sess:
            raise ValueError("Receiving document not found")
        if sess["status"] not in ("Pending Verification", "Verified"):
            raise ValueError("Only a document waiting for verification or confirmation can be returned")
        other = conn.execute(
            """SELECT session_no FROM finishing_sessions
               WHERE status='Open' AND lower(scanned_by)=lower(?) AND id<>? LIMIT 1""",
            (sess["scanned_by"], int(session_id)),
        ).fetchone()
        if other:
            raise ValueError(
                f"{sess['scanned_by']} already has open document {other['session_no']}. "
                "Submit or finish that count before returning this one."
            )
        conn.execute(
            """UPDATE finishing_sessions
               SET status='Open', verified_by='', verified_at=''
               WHERE id=?""",
            (int(session_id),),
        )
        _event(conn, int(session_id), "returned", who, detail=reason.strip())
        conn.commit()
        return _session_view(conn, int(session_id))
    finally:
        conn.close()


def submit_session(session_id: int, *, user: str) -> dict:
    ensure_tables()
    conn = production_db._connect()
    try:
        sess = conn.execute("SELECT * FROM finishing_sessions WHERE id=?", (int(session_id),)).fetchone()
        if not sess:
            raise ValueError("Receiving document not found")
        if sess["status"] != "Open":
            raise ValueError("Only an open scanning session can be submitted")
        n = conn.execute(
            "SELECT COUNT(*) FROM finishing_scan_lines WHERE session_id=? AND voided=0",
            (int(session_id),),
        ).fetchone()[0]
        if int(n) <= 0:
            raise ValueError("Scan at least one piece before submitting")
        conn.execute(
            "UPDATE finishing_sessions SET status='Pending Verification', submitted_at=? WHERE id=?",
            (_now(), int(session_id)),
        )
        _event(conn, int(session_id), "submitted", user or sess["scanned_by"], detail=f"{n} pieces")
        conn.commit()
        return _session_view(conn, int(session_id))
    finally:
        conn.close()


def verify_session(session_id: int, *, user: str) -> dict:
    ensure_tables()
    who = (user or "").strip()
    if not who:
        raise ValueError("Verifier name is required")
    conn = production_db._connect()
    try:
        sess = conn.execute("SELECT * FROM finishing_sessions WHERE id=?", (int(session_id),)).fetchone()
        if not sess:
            raise ValueError("Receiving document not found")
        if sess["status"] != "Pending Verification":
            raise ValueError("This document is not waiting for verification")
        if who.lower() == str(sess["scanned_by"] or "").strip().lower():
            raise ValueError("The verifying operator must be a different person from the one who counted")
        conn.execute(
            "UPDATE finishing_sessions SET status='Verified', verified_by=?, verified_at=? WHERE id=?",
            (who, _now(), int(session_id)),
        )
        _event(conn, int(session_id), "verified", who, detail="Quantities accepted for confirmation")
        conn.commit()
        return _session_view(conn, int(session_id))
    finally:
        conn.close()


def confirm_session(session_id: int, *, user: str) -> dict:
    """Post finishing receipts. Item Master stock is not changed here."""
    ensure_tables()
    who = (user or "").strip()
    if not who:
        raise ValueError("Confirming operator name is required")
    conn = production_db._connect()
    try:
        sess_row = conn.execute("SELECT * FROM finishing_sessions WHERE id=?", (int(session_id),)).fetchone()
        if not sess_row:
            raise ValueError("Receiving document not found")
        sess = dict(sess_row)
        if sess["status"] == "Confirmed":
            return _session_view(conn, int(session_id))
        if sess["status"] != "Verified":
            raise ValueError("Verify the document before confirming the receiving")
        if who.lower() == str(sess["scanned_by"] or "").strip().lower():
            raise ValueError("The person who counted cannot confirm the receiving")
        lines = [dict(r) for r in conn.execute(
            """SELECT * FROM finishing_scan_lines
               WHERE session_id=? AND voided=0 AND posted=0""",
            (int(session_id),),
        ).fetchall()]
        buckets: dict[tuple, list] = {}
        for ln in lines:
            buckets.setdefault((int(ln["finishing_jo_id"]), int(ln["finishing_line_id"]), ln["sku"]), []).append(ln)
        # Post outside this write by committing the posted flag after each receipt,
        # so a retry cannot receive the same pieces twice.
        conn.commit()
    finally:
        conn.close()

    for (jo_id, line_id, sku), group in buckets.items():
        production_db.receive_pieces(jo_id, {
            "received_qty": len(group),
            "jo_line_id": line_id,
            "process": "Finishing",
            "sku": sku,
            "received_by": who,
            "remarks": f"Finishing scan {sess['session_no']}",
        })
        mark = production_db._connect()
        try:
            ids = [int(ln["id"]) for ln in group]
            mark.execute(
                f"UPDATE finishing_scan_lines SET posted=1 WHERE id IN ({','.join('?' * len(ids))})",
                ids,
            )
            piece_ids = [int(ln["piece_id"]) for ln in group]
            mark.execute(
                f"UPDATE piece_barcodes SET status='Finishing Received' WHERE id IN ({','.join('?' * len(piece_ids))})",
                piece_ids,
            )
            mark.commit()
        finally:
            mark.close()

    conn = production_db._connect()
    try:
        conn.execute(
            """UPDATE finishing_sessions
               SET status='Confirmed', confirmed_by=?, confirmed_at=? WHERE id=?""",
            (who, _now(), int(session_id)),
        )
        _event(conn, int(session_id), "confirmed", who, detail="Finishing receipt posted to the Job Orders")
        conn.commit()
        return _session_view(conn, int(session_id))
    finally:
        conn.close()


def _sales_90(sku: str) -> float:
    try:
        conn = sales_db._connect()
    except Exception:
        return 0.0
    try:
        since = (date.today() - timedelta(days=90)).isoformat()
        row = conn.execute(
            """SELECT COALESCE(SUM(sl.qty),0)
               FROM so_lines sl JOIN sales_orders so ON so.id = sl.so_id
               WHERE upper(sl.sku)=upper(?) AND COALESCE(so.so_date,'')>=?
                 AND COALESCE(so.status,'') NOT IN ('Cancelled')""",
            (sku, since),
        ).fetchone()
        return float(row[0] or 0)
    except Exception:
        return 0.0
    finally:
        conn.close()


def _wh_stock(conn, warehouse: str, sku: str) -> int:
    row = conn.execute(
        "SELECT qty FROM fg_warehouse_stock WHERE warehouse=? AND upper(sku)=upper(?)",
        (warehouse, sku),
    ).fetchone()
    return int(row[0] if row else 0)


def recommend_allotment(sku: str, qty: int) -> dict:
    """Suggestion only. Nothing is posted. A style with no recent sales goes to VDN."""
    ensure_tables()
    qty = int(qty or 0)
    if qty <= 0:
        raise ValueError("Quantity must be greater than zero")
    sales = _sales_90(sku)
    conn = production_db._connect()
    try:
        stock = {w: _wh_stock(conn, w, sku) for w in WAREHOUSES}
    finally:
        conn.close()
    daily = sales / 90.0 if sales > 0 else 0.0
    days = {w: (round(stock[w] / daily, 1) if daily else None) for w in WAREHOUSES}
    if sales <= 0:
        split = {"VDN": qty, "Tatiawas": 0}
        reason = "No sales in the last 90 days. VDN is the default warehouse for a new style."
    else:
        # More pieces go to the warehouse with fewer days of cover.
        weight = {w: 1.0 / (stock[w] + 1) for w in WAREHOUSES}
        total_w = sum(weight.values())
        vdn = int(round(qty * weight["VDN"] / total_w))
        vdn = max(0, min(qty, vdn))
        split = {"VDN": vdn, "Tatiawas": qty - vdn}
        reason = (
            f"Last 90 days demand {sales:g} pcs. "
            f"VDN has {stock['VDN']} pcs ({days['VDN']} days), "
            f"Tatiawas has {stock['Tatiawas']} pcs ({days['Tatiawas']} days)."
        )
    return {
        "sku": sku,
        "qty": qty,
        "sales_90": sales,
        "stock": stock,
        "inventory_days": days,
        "suggested": split,
        "reason": reason,
        "posted": False,
    }


def unallotted_summary(session_id: int | None = None) -> list[dict]:
    ensure_tables()
    conn = production_db._connect()
    try:
        q = """SELECT s.id session_id, s.session_no, p.sku, p.size, COUNT(*) qty
               FROM piece_barcodes p
               JOIN finishing_scan_lines l ON l.piece_id=p.id AND l.voided=0 AND l.posted=1
               JOIN finishing_sessions s ON s.id=l.session_id
               WHERE p.status='Finishing Received' AND s.status='Confirmed'"""
        params: tuple = ()
        if session_id:
            q += " AND s.id=?"
            params = (int(session_id),)
        q += " GROUP BY s.id, p.sku, p.size ORDER BY s.id, p.sku"
        return [dict(r) for r in conn.execute(q, params).fetchall()]
    finally:
        conn.close()


def allotment_board() -> dict:
    """Waiting pieces plus warehouse-wise allotted and remaining totals."""
    ensure_tables()
    rows = unallotted_summary()
    conn = production_db._connect()
    try:
        allotted_rows = [dict(r) for r in conn.execute(
            """SELECT l.session_id, p.warehouse, COUNT(*) qty
               FROM fg_allot_pieces p
               JOIN fg_allotments a ON a.id=p.allot_id
               JOIN finishing_scan_lines l ON l.piece_id=p.piece_id AND l.voided=0
               GROUP BY l.session_id, p.warehouse"""
        ).fetchall()]
    finally:
        conn.close()
    sessions: dict[int, dict] = {}
    for r in rows:
        sid = int(r["session_id"])
        sess = sessions.setdefault(sid, {
            "session_id": sid,
            "session_no": r["session_no"],
            "remaining": 0,
            "allotted": {w: 0 for w in WAREHOUSES},
            "lines": [],
        })
        sess["remaining"] += int(r["qty"])
        sess["lines"].append(r)
    for r in allotted_rows:
        sid = int(r["session_id"])
        sess = sessions.setdefault(sid, {
            "session_id": sid,
            "session_no": "",
            "remaining": 0,
            "allotted": {w: 0 for w in WAREHOUSES},
            "lines": [],
        })
        wh = r["warehouse"] if r["warehouse"] in WAREHOUSES else "VDN"
        sess["allotted"][wh] = sess["allotted"].get(wh, 0) + int(r["qty"])
    waiting = [s for s in sessions.values() if s["remaining"] > 0]
    totals = {
        "remaining": sum(s["remaining"] for s in waiting),
        "allotted": {w: sum(s["allotted"].get(w, 0) for s in sessions.values()) for w in WAREHOUSES},
    }
    return {"sessions": waiting, "rows": rows, "totals": totals}


def fg_inventory() -> dict:
    """SKU and size-wise finished goods after warehouse confirmation."""
    ensure_tables()
    conn = production_db._connect()
    try:
        rows = [dict(r) for r in conn.execute(
            """SELECT p.warehouse, p.sku, COALESCE(p.size,'') AS size, COUNT(*) AS qty
               FROM fg_allot_pieces p
               JOIN piece_barcodes b ON b.id=p.piece_id
               WHERE p.received=1 AND b.status='Warehouse Received'
               GROUP BY p.warehouse, p.sku, p.size
               ORDER BY p.sku, p.size, p.warehouse"""
        ).fetchall()]
    finally:
        conn.close()
    by_wh = {w: [] for w in WAREHOUSES}
    combined: dict[tuple, dict] = {}
    for r in rows:
        wh = r["warehouse"] if r["warehouse"] in WAREHOUSES else "VDN"
        item = {"sku": r["sku"], "size": r["size"] or _size_of(r["sku"]), "qty": int(r["qty"])}
        by_wh[wh].append(item)
        key = (item["sku"], item["size"])
        slot = combined.setdefault(key, {"sku": item["sku"], "size": item["size"], "qty": 0, "VDN": 0, "Tatiawas": 0})
        slot["qty"] += item["qty"]
        slot[wh] += item["qty"]
    return {
        "warehouses": by_wh,
        "combined": list(combined.values()),
        "totals": {
            "VDN": sum(i["qty"] for i in by_wh["VDN"]),
            "Tatiawas": sum(i["qty"] for i in by_wh["Tatiawas"]),
            "combined": sum(i["qty"] for i in combined.values()),
        },
    }


def create_allotment(session_id: int, splits: list[dict], *, user: str) -> dict:
    """splits: [{sku, size, warehouse, qty}]. The same SKU may be split across both warehouses."""
    ensure_tables()
    who = (user or "").strip()
    if not who:
        raise ValueError("User name is required")
    if not splits:
        raise ValueError("Enter a quantity for at least one warehouse")
    conn = production_db._connect()
    try:
        available: dict[tuple, list] = {}
        rows = conn.execute(
            """SELECT p.* FROM piece_barcodes p
               JOIN finishing_scan_lines l ON l.piece_id=p.id AND l.voided=0 AND l.posted=1
               WHERE l.session_id=? AND p.status='Finishing Received'
               ORDER BY p.id""",
            (int(session_id),),
        ).fetchall()
        if not rows:
            raise ValueError("This receiving document has no finished pieces left to allot")
        for r in rows:
            available.setdefault(((r["sku"] or "").upper(), (r["size"] or "").upper()), []).append(dict(r))
        taken: dict[tuple, int] = {}
        plan = []
        for raw in splits:
            sku = (raw.get("sku") or "").strip()
            size = (raw.get("size") or "").strip().upper()
            wh = (raw.get("warehouse") or "").strip()
            qty = int(raw.get("qty") or 0)
            if qty <= 0:
                continue
            if wh not in WAREHOUSES:
                raise ValueError("Warehouse must be VDN or Tatiawas")
            key = (sku.upper(), size)
            pool = available.get(key) or []
            used = taken.get(key, 0)
            if used + qty > len(pool):
                raise ValueError(f"{sku} {size} has only {len(pool) - used} pieces left to allot")
            plan.append((sku, size, wh, pool[used:used + qty]))
            taken[key] = used + qty
        if not plan:
            raise ValueError("Enter a quantity for at least one warehouse")
        allot_no = _next_no(conn, "fg_allotments", "allot_no", "FGA")
        conn.execute(
            "INSERT INTO fg_allotments(allot_no, session_id, status, created_by, created_at) VALUES(?,?,?,?,?)",
            (allot_no, int(session_id), "Sent", who, _now()),
        )
        allot_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        docs = {}
        for sku, size, wh, pieces in plan:
            if wh not in docs:
                doc_no = _next_no(conn, "fg_warehouse_docs", "doc_no", f"WHR-{wh}")
                conn.execute(
                    """INSERT INTO fg_warehouse_docs(doc_no, allot_id, warehouse, status, created_by, created_at)
                       VALUES(?,?,?,'Pending',?,?)""",
                    (doc_no, allot_id, wh, who, _now()),
                )
                docs[wh] = doc_no
            for p in pieces:
                conn.execute(
                    """INSERT INTO fg_allot_pieces(allot_id, doc_no, warehouse, piece_id, sku, size)
                       VALUES(?,?,?,?,?,?)""",
                    (allot_id, docs[wh], wh, p["id"], p["sku"], p["size"]),
                )
                conn.execute(
                    "UPDATE piece_barcodes SET status='Allotted' WHERE id=?", (p["id"],)
                )
        conn.execute(
            "INSERT INTO fg_warehouse_events(doc_no, action, user_name, detail, created_at) VALUES(?,?,?,?,?)",
            (allot_no, "allotted", who, json.dumps({w: docs[w] for w in docs}), _now()),
        )
        conn.commit()
        return {"allot_no": allot_no, "documents": [{"warehouse": w, "doc_no": n} for w, n in docs.items()]}
    finally:
        conn.close()


def list_warehouse_docs(warehouse: str = "", status: str = "") -> list[dict]:
    ensure_tables()
    conn = production_db._connect()
    try:
        q = "SELECT * FROM fg_warehouse_docs WHERE 1=1"
        params: list = []
        if warehouse:
            q += " AND warehouse=?"
            params.append(warehouse)
        if status == "Open":
            q += " AND status IN ('Pending','Partial')"
        elif status:
            q += " AND status=?"
            params.append(status)
        q += " ORDER BY id DESC"
        docs = [dict(r) for r in conn.execute(q, params).fetchall()]
        if not docs:
            return []
        nos = [d["doc_no"] for d in docs]
        marks = ",".join("?" * len(nos))
        line_rows = conn.execute(
            f"""SELECT doc_no, sku, size,
                       COUNT(*) allotted,
                       SUM(CASE WHEN received=1 THEN 1 ELSE 0 END) received
                FROM fg_allot_pieces WHERE doc_no IN ({marks})
                GROUP BY doc_no, sku, size ORDER BY sku""",
            nos,
        ).fetchall()
        by_doc: dict[str, list] = {n: [] for n in nos}
        for r in line_rows:
            allotted = int(r["allotted"])
            received = int(r["received"])
            by_doc[r["doc_no"]].append({
                "sku": r["sku"], "size": r["size"] or "",
                "allotted": allotted, "received": received,
                "pending": allotted - received,
            })
        for d in docs:
            d["lines"] = by_doc.get(d["doc_no"], [])
        return docs
    finally:
        conn.close()


def _doc_lines(conn, doc_no: str) -> list[dict]:
    rows = conn.execute(
        """SELECT sku, size,
                  COUNT(*) allotted,
                  SUM(CASE WHEN received=1 THEN 1 ELSE 0 END) received
           FROM fg_allot_pieces WHERE doc_no=?
           GROUP BY sku, size ORDER BY sku""",
        (doc_no,),
    ).fetchall()
    out = []
    for r in rows:
        allotted = int(r["allotted"])
        received = int(r["received"])
        out.append({
            "sku": r["sku"], "size": r["size"] or "",
            "allotted": allotted, "received": received,
            "pending": allotted - received,
        })
    return out


def confirm_warehouse(doc_no: str, lines: list[dict], *, user: str, short_close: bool = False) -> dict:
    """Increase finished-goods stock only for the quantity the warehouse confirms."""
    ensure_tables()
    who = (user or "").strip()
    if not who:
        raise ValueError("Warehouse user name is required")
    conn = production_db._connect()
    try:
        doc_row = conn.execute("SELECT * FROM fg_warehouse_docs WHERE doc_no=?", (doc_no.strip(),)).fetchone()
        if not doc_row:
            raise ValueError("Warehouse document not found")
        doc = dict(doc_row)
        if doc["status"] == "Confirmed":
            raise ValueError("This warehouse document is already complete")
        want = {}
        for raw in lines or []:
            key = ((raw.get("sku") or "").strip().upper(), (raw.get("size") or "").strip().upper())
            qty = int(raw.get("qty") or 0)
            if qty < 0:
                raise ValueError("Received quantity cannot be negative")
            want[key] = want.get(key, 0) + qty
        pending_rows = [dict(r) for r in conn.execute(
            "SELECT * FROM fg_allot_pieces WHERE doc_no=? AND received=0 ORDER BY id",
            (doc["doc_no"],),
        ).fetchall()]
        by_key: dict[tuple, list] = {}
        for r in pending_rows:
            by_key.setdefault(((r["sku"] or "").upper(), (r["size"] or "").upper()), []).append(r)
        to_receive: list[dict] = []
        to_release: list[dict] = []
        for key, pool in by_key.items():
            qty = int(want.get(key, 0))
            if qty > len(pool):
                raise ValueError(f"{key[0]} {key[1]} pending is {len(pool)}, not {qty}")
            to_receive.extend(pool[:qty])
            if short_close:
                to_release.extend(pool[qty:])
        if not to_receive and not (short_close and to_release):
            raise ValueError("Enter the quantity physically received")
        # Item Master must exist before anything is posted.
        item_ids = {}
        for piece in to_receive:
            sku = piece["sku"]
            if sku in item_ids:
                continue
            item = item_db.get_item_by_code(sku) or item_db.get_item_by_code_ci(sku)
            if not item:
                raise ValueError(f"{sku} is not on the Item Master, so finished-goods stock cannot be posted")
            item_ids[sku] = int(item["id"])
        for piece in to_receive:
            conn.execute("UPDATE fg_allot_pieces SET received=1 WHERE id=?", (piece["id"],))
            conn.execute(
                "UPDATE piece_barcodes SET status='Warehouse Received' WHERE id=?", (piece["piece_id"],)
            )
        for piece in to_release:
            conn.execute("DELETE FROM fg_allot_pieces WHERE id=?", (piece["id"],))
            conn.execute(
                "UPDATE piece_barcodes SET status='Finishing Received' WHERE id=?", (piece["piece_id"],)
            )
        sku_qty: dict[str, int] = {}
        for piece in to_receive:
            sku_qty[piece["sku"]] = sku_qty.get(piece["sku"], 0) + 1
        for sku, qty in sku_qty.items():
            conn.execute(
                """INSERT INTO fg_warehouse_stock(warehouse, sku, qty, updated_at) VALUES(?,?,?,?)
                   ON CONFLICT(warehouse, sku) DO UPDATE SET
                     qty = qty + excluded.qty, updated_at = excluded.updated_at""",
                (doc["warehouse"], sku, qty, _now()),
            )
        left = int(conn.execute(
            "SELECT COUNT(*) FROM fg_allot_pieces WHERE doc_no=? AND received=0", (doc["doc_no"],)
        ).fetchone()[0])
        status = "Confirmed" if left == 0 else "Partial"
        conn.execute(
            "UPDATE fg_warehouse_docs SET status=?, confirmed_by=?, confirmed_at=? WHERE id=?",
            (status, who, _now(), doc["id"]),
        )
        conn.execute(
            "INSERT INTO fg_warehouse_events(doc_no, action, user_name, detail, created_at) VALUES(?,?,?,?,?)",
            (doc["doc_no"], "received", who, json.dumps({"qty": sum(sku_qty.values()), "short_close": short_close, "status": status}), _now()),
        )
        for sku, qty in sku_qty.items():
            item_db.adjust_item_stock(
                item_ids[sku], qty, "IN",
                entry_date=_today(),
                reason="Finished goods warehouse receiving",
                reference_no=doc["doc_no"],
                unit="PCS",
                created_by=who,
            )
        conn.commit()
        saved_no = doc["doc_no"]
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    return _one_doc(saved_no)


def _one_doc(doc_no: str) -> dict:
    conn = production_db._connect()
    try:
        d = dict(conn.execute("SELECT * FROM fg_warehouse_docs WHERE doc_no=?", (doc_no,)).fetchone())
        d["lines"] = _doc_lines(conn, doc_no)
        return d
    finally:
        conn.close()


def tag_sheet_html(jo_number: str) -> str:
    pieces = list_barcodes(jo_number)
    if not pieces:
        raise ValueError("Generate barcodes for this Job Order before printing")
    cards = []
    for p in pieces:
        payload = f"PC:{p['piece_code']}"
        img = code128_svg_data_url(payload) or qr_svg_data_url(payload)
        cards.append(
            f"""<div class="tag">
              <img src="{img}" alt="{p['piece_code']}" />
              <div class="code">{p['piece_code']}</div>
              <div>SO {p['so_number'] or '—'} · JO {p['jo_number']}</div>
              <div>{p['sku']}{(' · ' + p['size']) if p['size'] else ''}</div>
            </div>"""
        )
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Piece tags {jo_number}</title>
    <style>
      body {{ font-family: Arial, sans-serif; margin: 12px; }}
      .tag {{ width: 240px; border: 1px solid #ccc; padding: 8px; margin: 6px; display: inline-block; vertical-align: top; }}
      img {{ width: 220px; height: 56px; }}
      .code {{ font-weight: 700; letter-spacing: 0.5px; }}
      div {{ font-size: 12px; }}
    </style></head><body><h3>Piece tags · {jo_number}</h3>{''.join(cards)}</body></html>"""


def invoice_html(session_id: int) -> str:
    view = get_session(session_id)
    rows = "".join(
        f"<tr><td>{g['finishing_jo'] or g['source_jo']}</td><td>{g['so_number']}</td><td>{g['sku']}</td>"
        f"<td>{g['size']}</td><td style='text-align:right'>{g['scanned']}</td></tr>"
        for g in view["groups"]
    )
    total = int(view["scanned_qty"] or 0)
    counted_at = view.get("submitted_at") or view.get("created_at") or ""
    header = brand_header_html(
        doc_title="Temporary finishing receipt",
        doc_number=view["session_no"],
        department="Finishing & Warehouse",
    )
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{view['session_no']}</title>
    <style>body{{font-family:Arial,sans-serif;margin:24px;color:#0f172a}} table{{border-collapse:collapse;width:100%}}
    td,th{{border:1px solid #ccc;padding:6px;font-size:13px;text-align:left}}
    tfoot td{{font-weight:700}}</style></head><body>
    {header}
    <p>Status: {view['status']}</p>
    <table style="margin-bottom:16px">
      <tr><th>Counted by</th><td>{view['scanned_by'] or '—'}</td><th>Date / time</th><td>{_ist_label(counted_at)}</td></tr>
      <tr><th>Verified by</th><td>{view['verified_by'] or '—'}</td><th>Date / time</th><td>{_ist_label(view.get('verified_at') or '')}</td></tr>
      <tr><th>Confirmed by</th><td>{view['confirmed_by'] or '—'}</td><th>Date / time</th><td>{_ist_label(view.get('confirmed_at') or '')}</td></tr>
    </table>
    <table><thead><tr><th>Finishing JO</th><th>Sales Order</th><th>SKU</th><th>Size</th><th>Scanned (PCS)</th></tr></thead>
    <tbody>{rows}</tbody>
    <tfoot><tr><td colspan="4">Grand total</td><td style="text-align:right">{total} PCS</td></tr></tfoot>
    </table>
    <p>This document does not post stock. Job Order receiving is posted only after confirmation. All times are IST.</p>
    </body></html>"""

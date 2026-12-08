"""Grey Fabric Module DB — lifecycle: PO → transit → transport → factory/printer → QC → job work."""
import os
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional

_DB = os.environ.get("GREY_DB_PATH", os.path.join(os.path.dirname(__file__), "..", "grey.db"))
_PRODUCTION_DB = os.environ.get(
    "PRODUCTION_DB_PATH",
    os.path.join(os.path.dirname(__file__), "..", "production.db"),
)


def _connect():
    conn = sqlite3.connect(_DB, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=10000")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA temp_store=MEMORY")
    return conn


def _fetchall_retry(conn: sqlite3.Connection, query: str, params: tuple = (), *, retries: int = 2):
    last_err = None
    for _ in range(retries + 1):
        try:
            return conn.execute(query, params).fetchall()
        except sqlite3.OperationalError as e:
            # Transient sqlite lock/contention; retry quickly before failing.
            last_err = e
    if last_err:
        raise last_err
    return []


def _table_cols(conn, table: str) -> set:
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _add_col(conn, table: str, name: str, decl: str) -> None:
    if name not in _table_cols(conn, table):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")


GREY_STATUSES = [
    "PO Created", "Vendor Dispatch", "In Transit", "At Transport Location",
    "Sent to Factory", "At Factory", "Sent to Printer", "At Printer",
    "Printed Fabric Received", "QC Pending", "QC Done", "Rejected",
    "Return to Vendor", "Rework", "Closed",
]

STATUSES = GREY_STATUSES


def init_db():
    conn = _connect()
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS grey_tracker (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        tracker_key      TEXT UNIQUE NOT NULL,
        po_number        TEXT, material_code TEXT, material_name TEXT,
        supplier TEXT, so_reference TEXT,
        ordered_qty REAL DEFAULT 0, dispatched_qty REAL DEFAULT 0,
        received_qty REAL DEFAULT 0, transport_qty REAL DEFAULT 0,
        factory_qty REAL DEFAULT 0, printer_qty REAL DEFAULT 0,
        checked_qty REAL DEFAULT 0, rejected_qty REAL DEFAULT 0,
        rework_qty REAL DEFAULT 0, dispatch_date TEXT, bilty_no TEXT,
        vendor_invoice TEXT, vendor_challan TEXT, vehicle_no TEXT,
        transporter TEXT, expected_arrival TEXT,
        status TEXT DEFAULT 'PO Created', qc_status TEXT DEFAULT 'Pending',
        qc_checked_by TEXT, qc_date TEXT, qc_remarks TEXT,
        created_at TEXT DEFAULT (datetime('now')),
        updated_at TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS grey_ledger (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        entry_date TEXT NOT NULL, tracker_id INTEGER REFERENCES grey_tracker(id),
        material_code TEXT, material_name TEXT, transaction_type TEXT,
        qty REAL DEFAULT 0, unit TEXT DEFAULT 'MTR',
        from_location TEXT, to_location TEXT, reference_no TEXT, remarks TEXT,
        created_at TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS hard_reservations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        fabric_code TEXT NOT NULL, fabric_name TEXT, so_number TEXT, sku TEXT,
        qty REAL DEFAULT 0, unit TEXT DEFAULT 'MTR',
        reserved_date TEXT DEFAULT (datetime('now')),
        status TEXT DEFAULT 'Active', remarks TEXT
    );
    CREATE TABLE IF NOT EXISTS grey_mrp_requirement (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_label TEXT DEFAULT '', material_code TEXT NOT NULL,
        material_name TEXT DEFAULT '', so_number TEXT DEFAULT '',
        sku TEXT DEFAULT '', qty_required REAL NOT NULL DEFAULT 0,
        notes TEXT DEFAULT '', created_at TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS grey_printer_issue (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        tracker_id INTEGER REFERENCES grey_tracker(id),
        job_order_no TEXT NOT NULL DEFAULT '', material_code TEXT DEFAULT '',
        issue_qty REAL DEFAULT 0, from_location TEXT DEFAULT '',
        to_vendor TEXT DEFAULT '', issue_date TEXT DEFAULT '',
        challan_no TEXT DEFAULT '', gate_pass TEXT DEFAULT '',
        received_back_qty REAL DEFAULT 0, remarks TEXT DEFAULT '',
        created_at TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS grey_conversion (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        tracker_id INTEGER REFERENCES grey_tracker(id),
        printer_issue_id INTEGER REFERENCES grey_printer_issue(id),
        grey_input_mtr REAL DEFAULT 0, printed_item_code TEXT DEFAULT '',
        printed_output_mtr REAL DEFAULT 0, wastage_mtr REAL DEFAULT 0,
        conversion_date TEXT DEFAULT '', remarks TEXT DEFAULT '',
        created_at TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS grey_qc_event (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        tracker_id INTEGER NOT NULL REFERENCES grey_tracker(id),
        received_qty REAL DEFAULT 0, checked_qty REAL DEFAULT 0,
        passed_qty REAL DEFAULT 0, rejected_qty REAL DEFAULT 0,
        rework_qty REAL DEFAULT 0, outcome TEXT DEFAULT '',
        qc_remarks TEXT DEFAULT '', qc_by TEXT DEFAULT '', qc_date TEXT DEFAULT '',
        created_at TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS grey_return_vendor (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        tracker_id INTEGER NOT NULL REFERENCES grey_tracker(id),
        return_qty REAL DEFAULT 0, debit_note_no TEXT DEFAULT '',
        return_challan TEXT DEFAULT '', return_date TEXT DEFAULT '',
        remarks TEXT DEFAULT '', created_at TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS fabric_check_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        fabric_code TEXT NOT NULL, fabric_name TEXT DEFAULT '',
        printer TEXT DEFAULT '', check_date TEXT DEFAULT '',
        checked_by TEXT DEFAULT '', checked_qty REAL DEFAULT 0,
        passed_qty REAL DEFAULT 0, rejected_qty REAL DEFAULT 0,
        rework_qty REAL DEFAULT 0, remarks TEXT DEFAULT '',
        created_at TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS fabric_checked_stock (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        fabric_code TEXT UNIQUE NOT NULL, fabric_name TEXT DEFAULT '',
        checked_qty REAL DEFAULT 0, passed_qty REAL DEFAULT 0,
        rejected_qty REAL DEFAULT 0, rework_qty REAL DEFAULT 0,
        reserved_qty REAL DEFAULT 0, available_qty REAL DEFAULT 0,
        created_at TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS grey_unchecked_stock (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        fabric_code TEXT NOT NULL, fabric_name TEXT DEFAULT '',
        printer TEXT DEFAULT '', qty REAL DEFAULT 0,
        jwo_ref TEXT DEFAULT '', receive_date TEXT DEFAULT '',
        min_ref TEXT DEFAULT '', created_at TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS printed_fabric_stock (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        fabric_code TEXT NOT NULL, fabric_name TEXT DEFAULT '',
        printer TEXT DEFAULT '', qty REAL DEFAULT 0,
        jwo_ref TEXT DEFAULT '', grn_ref TEXT DEFAULT '',
        receive_date TEXT DEFAULT '', status TEXT DEFAULT 'Unchecked',
        passed_qty REAL DEFAULT 0, failed_qty REAL DEFAULT 0,
        qc_by TEXT DEFAULT '', qc_date TEXT DEFAULT '',
        created_at TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS printed_fabric_checked_stock (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        fabric_code TEXT UNIQUE NOT NULL, fabric_name TEXT DEFAULT '',
        checked_qty REAL DEFAULT 0, passed_qty REAL DEFAULT 0,
        rejected_qty REAL DEFAULT 0, reserved_qty REAL DEFAULT 0,
        available_qty REAL DEFAULT 0, created_at TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS printed_fabric_reservations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        fabric_code TEXT NOT NULL, fabric_name TEXT DEFAULT '',
        so_number TEXT DEFAULT '', sku TEXT DEFAULT '',
        qty REAL DEFAULT 0, unit TEXT DEFAULT 'MTR',
        reserved_date TEXT DEFAULT (datetime('now')),
        status TEXT DEFAULT 'Active', remarks TEXT DEFAULT ''
    );
    """)

    for name, decl in [
        ("delivery_location", "TEXT DEFAULT ''"),
        ("rate", "REAL DEFAULT 0"),
        ("in_transit_qty", "REAL DEFAULT 0"),
        ("passed_qty", "REAL DEFAULT 0"),
        ("return_to_vendor_qty", "REAL DEFAULT 0"),
        ("rework_issue_qty", "REAL DEFAULT 0"),
        ("rework_receive_qty", "REAL DEFAULT 0"),
        ("debit_note_no", "TEXT DEFAULT ''"),
        ("return_challan_no", "TEXT DEFAULT ''"),
        ("gate_pass_no", "TEXT DEFAULT ''"),
        ("job_work_order_no", "TEXT DEFAULT ''"),
        ("printed_fabric_qty", "REAL DEFAULT 0"),
    ]:
        _add_col(conn, "grey_tracker", name, decl)

    _add_col(conn, "grey_ledger", "tracker_id", "INTEGER")
    
    # Migrate fabric_checked_stock
    for name, decl in [
        ("reserved_qty", "REAL DEFAULT 0"),
        ("rework_qty", "REAL DEFAULT 0"),
    ]:
        _add_col(conn, "fabric_checked_stock", name, decl)

    # ── Grey / Printed Fabric planning & allocation spine ─────────────────
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS grey_fabric_allocations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            grey_code TEXT NOT NULL,
            grey_name TEXT DEFAULT '',
            printed_code TEXT NOT NULL,
            printed_name TEXT DEFAULT '',
            so_number TEXT DEFAULT '',
            fg_sku TEXT DEFAULT '',
            qty REAL NOT NULL DEFAULT 0,
            unit TEXT DEFAULT 'MTR',
            stage TEXT DEFAULT 'GREY_ALLOCATED',
            status TEXT DEFAULT 'Active',
            jwo_ref TEXT DEFAULT '',
            tracker_id INTEGER,
            created_by TEXT DEFAULT '',
            created_at TEXT DEFAULT (datetime('now')),
            remarks TEXT DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS fabric_allocation_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_type TEXT NOT NULL,
            entity_type TEXT DEFAULT '',
            entity_id INTEGER,
            grey_code TEXT DEFAULT '',
            printed_code TEXT DEFAULT '',
            from_so TEXT DEFAULT '',
            from_sku TEXT DEFAULT '',
            to_so TEXT DEFAULT '',
            to_sku TEXT DEFAULT '',
            qty REAL DEFAULT 0,
            old_status TEXT DEFAULT '',
            new_status TEXT DEFAULT '',
            user_name TEXT DEFAULT '',
            reason TEXT DEFAULT '',
            document_ref TEXT DEFAULT '',
            created_at TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS printed_fabric_opening_conversions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fabric_code TEXT NOT NULL,
            qty REAL NOT NULL,
            opening_net_qty REAL DEFAULT 0,
            item_stock_qty REAL DEFAULT 0,
            user_name TEXT DEFAULT '',
            reason TEXT DEFAULT '',
            created_at TEXT DEFAULT (datetime('now'))
        );
        CREATE INDEX IF NOT EXISTS idx_pfoc_code ON printed_fabric_opening_conversions(fabric_code);
        CREATE INDEX IF NOT EXISTS idx_gfa_grey ON grey_fabric_allocations(grey_code, status);
        CREATE INDEX IF NOT EXISTS idx_gfa_printed ON grey_fabric_allocations(printed_code, status);
        CREATE INDEX IF NOT EXISTS idx_fah_printed ON fabric_allocation_history(printed_code, id DESC);
        """
    )
    for name, decl in [
        ("stage", "TEXT DEFAULT 'RESERVED'"),
        ("locked_at", "TEXT DEFAULT ''"),
        ("locked_reason", "TEXT DEFAULT ''"),
        ("jo_id", "INTEGER"),
        ("cutting_issued_qty", "REAL DEFAULT 0"),
        ("reservation_kind", "TEXT DEFAULT 'so'"),
        ("style_code", "TEXT DEFAULT ''"),
        ("reserved_by", "TEXT DEFAULT ''"),
    ]:
        _add_col(conn, "printed_fabric_reservations", name, decl)
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS cutting_plan_revisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            so_number TEXT DEFAULT '',
            fabric_code TEXT DEFAULT '',
            style_code TEXT DEFAULT '',
            reason TEXT DEFAULT '',
            user_name TEXT DEFAULT '',
            jo_numbers TEXT DEFAULT '',
            original_metres REAL DEFAULT 0,
            revised_metres REAL DEFAULT 0,
            reserved_metres REAL DEFAULT 0,
            topped_up_metres REAL DEFAULT 0,
            created_at TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS cutting_plan_revision_lines (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            revision_id INTEGER NOT NULL,
            sku TEXT DEFAULT '',
            so_qty REAL DEFAULT 0,
            revised_qty REAL DEFAULT 0,
            bom_per_pc REAL DEFAULT 0,
            fabric_metres REAL DEFAULT 0
        );
        """
    )

    _repair_printed_fabric_partial_qc_rows(conn)
    from ..services.fabric_rejection import ensure_tables
    ensure_tables(conn)
    conn.executescript(
        """
        CREATE INDEX IF NOT EXISTS idx_grey_tracker_status ON grey_tracker(status);
        CREATE INDEX IF NOT EXISTS idx_grey_tracker_material ON grey_tracker(material_code);
        CREATE INDEX IF NOT EXISTS idx_grey_ledger_material ON grey_ledger(material_code, id DESC);
        CREATE INDEX IF NOT EXISTS idx_printed_stock_unchecked ON printed_fabric_stock(status, fabric_code, jwo_ref, receive_date);
        CREATE INDEX IF NOT EXISTS idx_printed_reserve_active ON printed_fabric_reservations(status, so_number, fabric_code);
        """
    )
    conn.commit()
    conn.close()


def _next_key(conn, po_number, material_code):
    existing = conn.execute(
        "SELECT id FROM grey_tracker WHERE po_number=? AND material_code=?",
        (po_number, material_code),
    ).fetchone()
    if existing:
        return None
    row = conn.execute("SELECT COUNT(*) FROM grey_tracker").fetchone()
    return f"GT-{int(row[0]) + 1:04d}"


def _ledger_exists(conn, tracker_id: int, txn_type: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM grey_ledger WHERE tracker_id=? AND transaction_type=? LIMIT 1",
        (tracker_id, txn_type),
    ).fetchone()
    return row is not None


def _add_ledger_entry(conn, tracker_id, material_code, material_name,
                       txn_type, qty, unit, from_loc, to_loc, ref, remarks, *, once: bool = False):
    """Append ledger row. If once=True, skip when same tracker_id + transaction_type exists."""
    if once and _ledger_exists(conn, tracker_id, txn_type):
        return False
    conn.execute(
        """INSERT INTO grey_ledger(entry_date,tracker_id,material_code,material_name,
        transaction_type,qty,unit,from_location,to_location,reference_no,remarks)
        VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
        (datetime.now().strftime("%Y-%m-%d"), tracker_id, material_code, material_name,
         txn_type, qty, unit, from_loc, to_loc, ref, remarks),
    )
    return True


def list_grey(status=None):
    conn = _connect()
    q = ("SELECT * FROM grey_tracker WHERE status=? ORDER BY id DESC" if status
         else "SELECT * FROM grey_tracker ORDER BY id DESC")
    rows = conn.execute(q, (status,) if status else ()).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_grey(gid: int) -> Optional[Dict[str, Any]]:
    conn = _connect()
    row = conn.execute("SELECT * FROM grey_tracker WHERE id=?", (gid,)).fetchone()
    conn.close()
    return dict(row) if row else None


def create_grey_entry(data: dict):
    conn = _connect()
    key = _next_key(conn, data.get("po_number", ""), data.get("material_code", ""))
    if not key:
        conn.close()
        return None
    conn.execute(
        """INSERT INTO grey_tracker(tracker_key,po_number,material_code,material_name,
        supplier,so_reference,ordered_qty,rate,delivery_location,status) VALUES(?,?,?,?,?,?,?,?,?,?)""",
        (key, data.get("po_number", ""), data.get("material_code", ""),
         data.get("material_name", ""), data.get("supplier", ""),
         data.get("so_reference", ""), float(data.get("ordered_qty", 0) or 0),
         float(data.get("rate", 0) or 0), data.get("delivery_location", ""), "PO Created"),
    )
    tid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    _add_ledger_entry(conn, tid, data.get("material_code", ""), data.get("material_name", ""),
                       "PO Created", float(data.get("ordered_qty", 0) or 0), "MTR",
                       "", "Ordered", data.get("po_number", ""), "PO created")
    conn.commit()
    conn.close()
    return key


_TRACKER_PATCHABLE = {
    "status", "dispatched_qty", "received_qty", "transport_qty", "factory_qty",
    "printer_qty", "checked_qty", "rejected_qty", "rework_qty", "passed_qty",
    "dispatch_date", "bilty_no", "vendor_invoice", "vendor_challan", "vehicle_no",
    "transporter", "expected_arrival", "qc_status", "qc_checked_by", "qc_date",
    "qc_remarks", "delivery_location", "rate", "in_transit_qty", "return_to_vendor_qty",
    "rework_issue_qty", "rework_receive_qty", "debit_note_no", "return_challan_no",
    "gate_pass_no", "job_work_order_no", "printed_fabric_qty",
}


def update_grey_status(gid: int, data: dict):
    allowed = {k: v for k, v in data.items() if k in _TRACKER_PATCHABLE and v is not None}
    if not allowed:
        return
    sets = ", ".join(f"{k}=?" for k in allowed)
    vals = list(allowed.values()) + [datetime.now().strftime("%Y-%m-%d %H:%M:%S"), gid]
    conn = _connect()
    conn.execute(f"UPDATE grey_tracker SET {sets}, updated_at=? WHERE id=?", vals)
    conn.commit()
    conn.close()


def vendor_dispatch(gid, bilty_no, transporter, dispatch_date, expected_arrival, dispatched_qty, vehicle_no=""):
    conn = _connect()
    row = conn.execute("SELECT * FROM grey_tracker WHERE id=?", (gid,)).fetchone()
    if not row:
        conn.close()
        return False
    q = float(dispatched_qty or 0)
    if q <= 0:
        conn.close()
        raise ValueError("Dispatched quantity must be greater than zero")
    in_transit = float(row["in_transit_qty"] or 0)
    status = (row["status"] or "").strip()
    # Idempotent: same bilty already dispatched — do not post inventory again
    if status == "In Transit" and in_transit > 0 and (row["bilty_no"] or "").strip() == (bilty_no or "").strip():
        conn.close()
        return True
    if status not in ("PO Created", "Vendor Dispatch", ""):
        conn.close()
        raise ValueError(
            f"Cannot dispatch — tracker is already '{status}'. "
            "Use cancel/reverse workflow instead of dispatching again."
        )
    conn.execute(
        """UPDATE grey_tracker SET bilty_no=?, transporter=?, dispatch_date=?, expected_arrival=?,
        vehicle_no=?, dispatched_qty=?, in_transit_qty=?, status=?, updated_at=? WHERE id=?""",
        (bilty_no, transporter, dispatch_date, expected_arrival, vehicle_no, q, q,
         "In Transit", datetime.now().strftime("%Y-%m-%d %H:%M:%S"), gid),
    )
    _add_ledger_entry(conn, gid, row["material_code"], row["material_name"],
                       "Vendor Dispatch / In Transit", q, "MTR", "Supplier", "In Transit",
                       bilty_no, f"Transporter: {transporter}", once=True)
    conn.commit()
    conn.close()
    return True


def arrive_at_transport(gid: int, qty: Optional[float] = None):
    conn = _connect()
    row = conn.execute("SELECT * FROM grey_tracker WHERE id=?", (gid,)).fetchone()
    if not row:
        conn.close()
        return False
    in_transit = float(row["in_transit_qty"] or 0)
    transport_qty = float(row["transport_qty"] or 0)
    status = (row["status"] or "").strip()
    if in_transit <= 0:
        conn.close()
        if transport_qty > 0 and status in ("At Transport Location", "Sent to Factory", "Sent to Printer"):
            raise ValueError(
                "Already received at transport — inventory was posted. "
                "Use cancel/reverse instead of receiving again."
            )
        raise ValueError("Nothing in transit to receive at transport hub")
    if status not in ("In Transit", "Vendor Dispatch"):
        conn.close()
        raise ValueError(f"Cannot receive at transport while status is '{status}'")
    move = float(qty if qty is not None else in_transit)
    if move <= 0:
        conn.close()
        raise ValueError("Receive quantity must be greater than zero")
    if move > in_transit + 1e-9:
        conn.close()
        raise ValueError(f"Cannot receive {move} MTR — only {in_transit} MTR in transit")
    new_trans = transport_qty + move
    new_it = max(in_transit - move, 0)
    new_status = "At Transport Location" if new_it <= 0 else "In Transit"
    conn.execute(
        "UPDATE grey_tracker SET transport_qty=?, in_transit_qty=?, status=?, updated_at=? WHERE id=?",
        (new_trans, new_it, new_status, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), gid),
    )
    _add_ledger_entry(conn, gid, row["material_code"], row["material_name"],
                       "At Transport Location", move, "MTR", "In Transit", "Transport Location", "", "Arrived",
                       once=(new_it <= 0))
    conn.commit()
    conn.close()
    return True


def reverse_arrive_transport(gid: int, qty: Optional[float] = None):
    """Reverse transport receive — move qty from transport back to in-transit."""
    conn = _connect()
    row = conn.execute("SELECT * FROM grey_tracker WHERE id=?", (gid,)).fetchone()
    if not row:
        conn.close()
        return False
    transport_qty = float(row["transport_qty"] or 0)
    if transport_qty <= 0:
        conn.close()
        raise ValueError("No transport stock to reverse")
    factory_qty = float(row["factory_qty"] or 0)
    printer_qty = float(row["printer_qty"] or 0)
    if factory_qty > 0 or printer_qty > 0:
        conn.close()
        raise ValueError(
            "Cannot reverse transport receive — material already transferred to factory/printer. "
            "Reverse those transfers first."
        )
    move = float(qty if qty is not None else transport_qty)
    if move <= 0:
        conn.close()
        raise ValueError("Reverse quantity must be greater than zero")
    if move > transport_qty + 1e-9:
        conn.close()
        raise ValueError(f"Cannot reverse {move} MTR — only {transport_qty} MTR at transport")
    new_trans = transport_qty - move
    new_it = float(row["in_transit_qty"] or 0) + move
    new_status = "In Transit" if new_it > 0 else "PO Created"
    if new_trans > 0:
        new_status = "At Transport Location"
    conn.execute(
        "UPDATE grey_tracker SET transport_qty=?, in_transit_qty=?, status=?, updated_at=? WHERE id=?",
        (new_trans, new_it, new_status, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), gid),
    )
    _add_ledger_entry(
        conn, gid, row["material_code"], row["material_name"],
        "Reverse: At Transport Location", move, "MTR",
        "Transport Location", "In Transit", "", f"Reversed {move} MTR",
    )
    conn.commit()
    conn.close()
    return True


def reverse_vendor_dispatch(gid: int):
    """Reverse vendor dispatch — return in-transit qty to PO Created (no factory/transport stock)."""
    conn = _connect()
    row = conn.execute("SELECT * FROM grey_tracker WHERE id=?", (gid,)).fetchone()
    if not row:
        conn.close()
        return False
    in_transit = float(row["in_transit_qty"] or 0)
    transport_qty = float(row["transport_qty"] or 0)
    if transport_qty > 0:
        conn.close()
        raise ValueError("Reverse transport receive before cancelling vendor dispatch")
    if in_transit <= 0:
        conn.close()
        raise ValueError("Nothing in transit to reverse")
    if float(row["factory_qty"] or 0) > 0 or float(row["printer_qty"] or 0) > 0:
        conn.close()
        raise ValueError("Cannot reverse dispatch — stock already at factory/printer")
    conn.execute(
        """UPDATE grey_tracker SET in_transit_qty=0, dispatched_qty=0, bilty_no='', transporter='',
        dispatch_date='', expected_arrival='', vehicle_no='', status='PO Created', updated_at=? WHERE id=?""",
        (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), gid),
    )
    _add_ledger_entry(
        conn, gid, row["material_code"], row["material_name"],
        "Reverse: Vendor Dispatch", in_transit, "MTR",
        "In Transit", "Supplier", row.get("bilty_no") or "", "Dispatch cancelled",
    )
    conn.commit()
    conn.close()
    return True


def transfer_qty(gid: int, to_location: str, qty: float):
    to_location = to_location.strip().lower()
    if to_location not in ("factory", "printer"):
        return False
    conn = _connect()
    row = conn.execute("SELECT * FROM grey_tracker WHERE id=?", (gid,)).fetchone()
    if not row:
        conn.close()
        return False
    q = float(qty or 0)
    tq = float(row["transport_qty"] or 0)
    if q > tq:
        conn.close()
        return False
    fq = float(row["factory_qty"] or 0)
    pq = float(row["printer_qty"] or 0)
    new_t = tq - q
    if to_location == "factory":
        fq += q; status = "Sent to Factory"; ledger_to = "Factory"
    else:
        pq += q; status = "Sent to Printer"; ledger_to = "Printer"
    conn.execute(
        "UPDATE grey_tracker SET transport_qty=?, factory_qty=?, printer_qty=?, status=?, updated_at=? WHERE id=?",
        (new_t, fq, pq, status, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), gid),
    )
    _add_ledger_entry(conn, gid, row["material_code"], row["material_name"],
                       status, q, "MTR", "Transport Location", ledger_to, "", f"Transfer to {ledger_to}")
    conn.commit()
    conn.close()
    return True


def record_qc(gid, received_qty, checked_qty, passed_qty, rejected_qty, rework_qty,
              outcome, qc_remarks, qc_by, qc_date):
    conn = _connect()
    row = conn.execute("SELECT * FROM grey_tracker WHERE id=?", (gid,)).fetchone()
    if not row:
        conn.close()
        return False
    conn.execute(
        """INSERT INTO grey_qc_event(tracker_id,received_qty,checked_qty,passed_qty,
        rejected_qty,rework_qty,outcome,qc_remarks,qc_by,qc_date) VALUES(?,?,?,?,?,?,?,?,?,?)""",
        (gid, received_qty, checked_qty, passed_qty, rejected_qty, rework_qty,
         outcome, qc_remarks, qc_by, qc_date),
    )
    st = "QC Done" if outcome in ("Pass", "QC Done", "Partial Pass") else (
         "Rejected" if outcome == "Reject" else "Rework" if outcome == "Rework" else row["status"])
    if outcome in ("Pass", "QC Done", "Partial Pass") and float(passed_qty or 0) > 0:
        st = "Closed"
    conn.execute(
        """UPDATE grey_tracker SET received_qty=?, checked_qty=?, passed_qty=?, rejected_qty=?,
        rework_qty=?, qc_status=?, qc_remarks=?, qc_checked_by=?, qc_date=?, status=?, updated_at=? WHERE id=?""",
        (received_qty, checked_qty, passed_qty, rejected_qty, rework_qty,
         outcome, qc_remarks, qc_by, qc_date, st, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), gid),
    )
    _add_ledger_entry(conn, gid, row["material_code"], row["material_name"],
                       f"QC: {outcome}", checked_qty, "MTR", "", "", "", qc_remarks or "")
    # Promote passed metres into fabric_checked_stock so Fabric Warehouse Free Stock updates.
    passed = float(passed_qty or 0)
    rejected = float(rejected_qty or 0)
    if outcome in ("Pass", "QC Done", "Partial Pass") and (passed > 0 or rejected > 0):
        code = str(row["material_code"] or "").strip()
        name = str(row["material_name"] or code).strip()
        conn.execute(
            """INSERT INTO fabric_check_log(
                fabric_code, fabric_name, printer, check_date, checked_by,
                checked_qty, passed_qty, rejected_qty, rework_qty, remarks)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                code, name, "",
                qc_date or datetime.now().strftime("%Y-%m-%d"),
                qc_by or "",
                float(checked_qty or 0) or (passed + rejected),
                passed, rejected, float(rework_qty or 0),
                qc_remarks or f"Tracker QC {outcome}",
            ),
        )
        if passed > 0:
            _upsert_grey_checked_stock(conn, code, name, passed)
    conn.commit()
    conn.close()
    return True


def _upsert_grey_checked_stock(conn, fabric_code: str, fabric_name: str, passed_qty: float) -> None:
    """Add passed metres to grey checked free stock (case-insensitive upsert)."""
    code = str(fabric_code or "").strip()
    qty = round(float(passed_qty or 0), 3)
    if not code or qty <= 0:
        return
    existing = conn.execute(
        """SELECT id, fabric_code FROM fabric_checked_stock
           WHERE UPPER(TRIM(fabric_code))=UPPER(TRIM(?)) ORDER BY id LIMIT 1""",
        (code,),
    ).fetchone()
    if existing:
        conn.execute(
            """UPDATE fabric_checked_stock
               SET checked_qty = COALESCE(checked_qty,0) + ?,
                   passed_qty = COALESCE(passed_qty,0) + ?,
                   available_qty = COALESCE(available_qty,0) + ?,
                   fabric_name = COALESCE(NULLIF(fabric_name,''), ?)
               WHERE id=?""",
            (qty, qty, qty, fabric_name or code, int(existing["id"])),
        )
    else:
        conn.execute(
            """INSERT INTO fabric_checked_stock(
                fabric_code, fabric_name, checked_qty, passed_qty, available_qty)
               VALUES (?,?,?,?,?)""",
            (code, fabric_name or code, qty, qty, qty),
        )


def sync_grey_tracker_qc_to_checked_stock(*, dry_run: bool = False) -> dict:
    """Backfill fabric_checked_stock / check_log from tracker rows already QC-passed.

    Fixes Fabric Warehouse 'Pending Unchecked' when Record QC updated the tracker
    but never wrote checked stock (pre-fix behaviour).
    """
    conn = _connect()
    report = {"ok": True, "synced": 0, "rows": [], "dry_run": dry_run}
    try:
        trackers = conn.execute(
            """SELECT id, material_code, material_name, received_qty, passed_qty, checked_qty,
                      rejected_qty, qc_status, status, qc_date, qc_checked_by, qc_remarks
               FROM grey_tracker
               WHERE COALESCE(passed_qty,0) > 0.001
                 AND (
                   UPPER(TRIM(COALESCE(qc_status,''))) IN ('PASS','QC DONE','PARTIAL PASS')
                   OR UPPER(TRIM(COALESCE(status,''))) IN ('CLOSED','QC DONE')
                 )"""
        ).fetchall()
        for t in trackers:
            code = str(t["material_code"] or "").strip()
            if not code:
                continue
            passed = round(float(t["passed_qty"] or 0), 3)
            logged = conn.execute(
                """SELECT COALESCE(SUM(passed_qty),0) q FROM fabric_check_log
                   WHERE UPPER(TRIM(fabric_code))=UPPER(TRIM(?))""",
                (code,),
            ).fetchone()["q"]
            logged = float(logged or 0)
            checked_now = conn.execute(
                """SELECT COALESCE(SUM(COALESCE(passed_qty,0)),0) q FROM fabric_checked_stock
                   WHERE UPPER(TRIM(fabric_code))=UPPER(TRIM(?))""",
                (code,),
            ).fetchone()["q"]
            checked_now = float(checked_now or 0)
            # Cap by Item Master physical when present so migration opening stays authoritative.
            im_stock = 0.0
            try:
                from ..db.item_db import get_item_by_code_ci
                im = get_item_by_code_ci(code)
                if im:
                    im_stock = float(im.get("stock") or 0)
            except Exception:
                im_stock = 0.0
            ceiling = min(passed, im_stock) if im_stock > 0.001 else passed
            need = round(max(0.0, ceiling - max(logged, checked_now)), 3)
            if need <= 0.001:
                continue
            detail = {
                "fabric_code": code, "tracker_id": int(t["id"]), "passed": passed,
                "already_logged": logged, "im_stock": im_stock, "sync_qty": need,
            }
            report["rows"].append(detail)
            if dry_run:
                continue
            conn.execute(
                """INSERT INTO fabric_check_log(
                    fabric_code, fabric_name, printer, check_date, checked_by,
                    checked_qty, passed_qty, rejected_qty, rework_qty, remarks)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    code, t["material_name"] or code, "",
                    t["qc_date"] or datetime.now().strftime("%Y-%m-%d"),
                    t["qc_checked_by"] or "",
                    need, need, 0, 0,
                    t["qc_remarks"] or "Backfill from tracker QC",
                ),
            )
            _upsert_grey_checked_stock(conn, code, t["material_name"] or code, need)
            report["synced"] += 1
        if not dry_run and report["synced"]:
            conn.commit()
    except Exception as e:
        report["ok"] = False
        report["error"] = str(e)
        try:
            conn.rollback()
        except Exception:
            pass
    finally:
        conn.close()
    return report


def convert_grey_opening_to_checked(
    fabric_code: str, qty: float | None = None, *, user_name: str = "", reason: str = "",
) -> dict:
    """Set grey checked free stock to match Item Master physical / a target qty.

    Used when opening stock is already physically verified and should appear as Free
    in Fabric Warehouse without a new GRN/QC cycle. Does not change Item Master stock.
    Reserved metres are preserved; available = max(0, target − reserved).
    """
    from ..db.item_db import opening_stock_for_code, get_item_by_code_ci

    code = str(fabric_code or "").strip()
    if not code:
        raise ValueError("Fabric code is required")
    im = opening_stock_for_code(code)
    item = get_item_by_code_ci(code)
    if not im.get("found") and not item:
        raise ValueError(f"Item Master has no grey fabric {code}")
    canonical = str(im.get("item_code") or (item or {}).get("item_code") or code).strip()
    stock = float(im.get("stock") if im.get("found") else (item or {}).get("stock") or 0)
    target = round(stock if qty is None else float(qty), 3)
    if target < 0:
        raise ValueError("Target qty cannot be negative")
    why = reason or "Opening stock treated as checked (grey)"
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute(
            """SELECT id, fabric_code, COALESCE(reserved_qty,0) reserved_qty,
                      COALESCE(passed_qty,0) passed_qty, COALESCE(available_qty,0) available_qty
               FROM fabric_checked_stock
               WHERE UPPER(TRIM(fabric_code))=UPPER(TRIM(?)) ORDER BY id""",
            (canonical,),
        ).fetchall()
        reserved = round(sum(float(r["reserved_qty"] or 0) for r in existing), 3)
        available = round(max(0.0, target - reserved), 3)
        prev_passed = round(sum(float(r["passed_qty"] or 0) for r in existing), 3)
        delta = round(target - prev_passed, 3)
        if existing:
            sid = int(existing[0]["id"])
            conn.execute(
                """UPDATE fabric_checked_stock
                   SET fabric_code=?, fabric_name=?, checked_qty=?, passed_qty=?,
                       reserved_qty=?, available_qty=?
                   WHERE id=?""",
                (canonical, canonical, target, target, reserved, available, sid),
            )
            for r in existing[1:]:
                conn.execute("DELETE FROM fabric_checked_stock WHERE id=?", (int(r["id"]),))
        else:
            conn.execute(
                """INSERT INTO fabric_checked_stock(
                    fabric_code, fabric_name, checked_qty, passed_qty, reserved_qty, available_qty)
                   VALUES (?,?,?,?,?,?)""",
                (canonical, canonical, target, target, reserved, available),
            )
        if abs(delta) > 0.001:
            conn.execute(
                """INSERT INTO fabric_check_log(
                    fabric_code, fabric_name, printer, check_date, checked_by,
                    checked_qty, passed_qty, rejected_qty, rework_qty, remarks)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    canonical, canonical, "",
                    datetime.now().strftime("%Y-%m-%d"), user_name or "",
                    abs(delta), max(delta, 0.0), max(-delta, 0.0), 0, why,
                ),
            )
        conn.commit()
        return {
            "ok": True,
            "fabric_code": canonical,
            "converted_qty": delta,
            "checked_total": target,
            "available_qty": available,
            "reserved_qty": reserved,
        }
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def set_printed_opening_to_checked(
    fabric_code: str, qty: float, *, user_name: str = "", reason: str = "",
) -> dict:
    """Set SFG/printed fabric checked free stock to a target qty (opening stock migration).

    Analogous to convert_grey_opening_to_checked but for printed_fabric_checked_stock.
    Does NOT touch Item Master stock. Reserved metres are preserved;
    available_qty = max(0, target - reserved_qty).
    """
    code = str(fabric_code or "").strip()
    if not code:
        raise ValueError("Fabric code is required")
    target = round(float(qty), 3)
    if target < 0:
        raise ValueError("Target qty cannot be negative")
    why = reason or "Opening stock treated as checked (printed fabric)"
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute(
            """SELECT id, fabric_code, COALESCE(reserved_qty,0) reserved_qty,
                      COALESCE(passed_qty,0) passed_qty, COALESCE(available_qty,0) available_qty
               FROM printed_fabric_checked_stock
               WHERE UPPER(TRIM(fabric_code))=UPPER(TRIM(?)) ORDER BY id""",
            (code,),
        ).fetchall()
        # Use canonical code from existing row if present (avoid case-variant twins).
        if existing:
            code = str(existing[0]["fabric_code"] or code).strip() or code
        reserved = round(sum(float(r["reserved_qty"] or 0) for r in existing), 3)
        available = round(max(0.0, target - reserved), 3)
        if existing:
            sid = int(existing[0]["id"])
            conn.execute(
                """UPDATE printed_fabric_checked_stock
                   SET checked_qty=?, passed_qty=?, available_qty=?
                   WHERE id=?""",
                (target, target, available, sid),
            )
            for r in existing[1:]:
                conn.execute("DELETE FROM printed_fabric_checked_stock WHERE id=?", (int(r["id"]),))
        else:
            conn.execute(
                """INSERT INTO printed_fabric_checked_stock(
                    fabric_code, fabric_name, checked_qty, passed_qty, reserved_qty, available_qty)
                   VALUES (?,?,?,?,?,?)""",
                (code, code, target, target, 0.0, available),
            )
        conn.commit()
        return {
            "ok": True,
            "fabric_code": code,
            "checked_total": target,
            "available_qty": available,
            "reserved_qty": reserved,
        }
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def return_to_vendor(gid, return_qty, debit_note_no, return_challan, return_date, remarks=""):
    conn = _connect()
    row = conn.execute("SELECT * FROM grey_tracker WHERE id=?", (gid,)).fetchone()
    if not row:
        conn.close()
        return False
    rq = float(return_qty or 0)
    conn.execute(
        """INSERT INTO grey_return_vendor(tracker_id,return_qty,debit_note_no,return_challan,return_date,remarks)
        VALUES(?,?,?,?,?,?)""", (gid, rq, debit_note_no, return_challan, return_date, remarks),
    )
    prev = float(row["return_to_vendor_qty"] or 0)
    conn.execute(
        """UPDATE grey_tracker SET return_to_vendor_qty=?, debit_note_no=?, return_challan_no=?,
        status=?, updated_at=? WHERE id=?""",
        (prev + rq, debit_note_no, return_challan, "Return to Vendor",
         datetime.now().strftime("%Y-%m-%d %H:%M:%S"), gid),
    )
    _add_ledger_entry(conn, gid, row["material_code"], row["material_name"],
                       "Return to Vendor", rq, "MTR", "Internal", "Vendor", debit_note_no, remarks)
    conn.commit()
    conn.close()
    return True


def create_printer_issue(data: dict) -> int:
    conn = _connect()
    cur = conn.execute(
        """INSERT INTO grey_printer_issue(tracker_id,job_order_no,material_code,issue_qty,
        from_location,to_vendor,issue_date,challan_no,gate_pass,remarks) VALUES(?,?,?,?,?,?,?,?,?,?)""",
        (int(data["tracker_id"]), data.get("job_order_no", ""), data.get("material_code", ""),
         float(data.get("issue_qty", 0) or 0), data.get("from_location", "Transport Location"),
         data.get("to_vendor", ""), data.get("issue_date", ""), data.get("challan_no", ""),
         data.get("gate_pass", ""), data.get("remarks", "")),
    )
    iid = cur.lastrowid
    row = conn.execute("SELECT * FROM grey_tracker WHERE id=?", (int(data["tracker_id"]),)).fetchone()
    if row:
        conn.execute(
            "UPDATE grey_tracker SET job_work_order_no=?, gate_pass_no=?, status=?, updated_at=? WHERE id=?",
            (data.get("job_order_no", ""), data.get("gate_pass", ""), "At Printer",
             datetime.now().strftime("%Y-%m-%d %H:%M:%S"), int(data["tracker_id"])),
        )
        _add_ledger_entry(conn, int(data["tracker_id"]), row["material_code"], row["material_name"],
                           "Grey Issue to Printer", float(data.get("issue_qty", 0) or 0), "MTR",
                           data.get("from_location", ""), data.get("to_vendor", ""),
                           data.get("challan_no", ""), data.get("remarks", ""))
    conn.commit()
    conn.close()
    return iid


def list_printer_issues(tracker_id: Optional[int] = None):
    conn = _connect()
    if tracker_id:
        rows = conn.execute("SELECT * FROM grey_printer_issue WHERE tracker_id=? ORDER BY id DESC", (tracker_id,)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM grey_printer_issue ORDER BY id DESC LIMIT 500").fetchall()
    conn.close()
    out = []
    for r in rows:
        d = dict(r)
        d["balance_qty"] = float(d.get("issue_qty") or 0) - float(d.get("received_back_qty") or 0)
        out.append(d)
    return out


def receive_printed_fabric(issue_id: int, received_back_qty: float, conversion: Optional[dict] = None):
    conn = _connect()
    iss = conn.execute("SELECT * FROM grey_printer_issue WHERE id=?", (issue_id,)).fetchone()
    if not iss:
        conn.close()
        return False
    new_rb = float(iss["received_back_qty"] or 0) + float(received_back_qty or 0)
    conn.execute("UPDATE grey_printer_issue SET received_back_qty=? WHERE id=?", (new_rb, issue_id))
    tid = iss["tracker_id"]
    if conversion:
        conn.execute(
            """INSERT INTO grey_conversion(tracker_id,printer_issue_id,grey_input_mtr,printed_item_code,
            printed_output_mtr,wastage_mtr,conversion_date,remarks) VALUES(?,?,?,?,?,?,?,?)""",
            (tid, issue_id, float(conversion.get("grey_input_mtr", 0) or 0),
             conversion.get("printed_item_code", ""), float(conversion.get("printed_output_mtr", 0) or 0),
             float(conversion.get("wastage_mtr", 0) or 0), conversion.get("conversion_date", ""),
             conversion.get("remarks", "")),
        )
        pf = conn.execute("SELECT printed_fabric_qty FROM grey_tracker WHERE id=?", (tid,)).fetchone()
        prev_pf = float(pf["printed_fabric_qty"] or 0) if pf else 0
        conn.execute(
            "UPDATE grey_tracker SET printed_fabric_qty=?, status=?, updated_at=? WHERE id=?",
            (prev_pf + float(conversion.get("printed_output_mtr", 0) or 0), "Printed Fabric Received",
             datetime.now().strftime("%Y-%m-%d %H:%M:%S"), tid),
        )
    row = conn.execute("SELECT * FROM grey_tracker WHERE id=?", (tid,)).fetchone()
    if row:
        _add_ledger_entry(conn, tid, row["material_code"], row["material_name"],
                           "Printed Fabric Received", float(received_back_qty or 0),
                           "MTR", dict(iss).get("to_vendor") or "", "Stock",
                           dict(iss).get("challan_no") or "", "")
    conn.commit()
    conn.close()
    return True


def list_conversions(tracker_id: Optional[int] = None):
    conn = _connect()
    if tracker_id:
        rows = conn.execute("SELECT * FROM grey_conversion WHERE tracker_id=? ORDER BY id DESC", (tracker_id,)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM grey_conversion ORDER BY id DESC LIMIT 300").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def list_qc_events(tracker_id: Optional[int] = None):
    conn = _connect()
    if tracker_id:
        rows = conn.execute("SELECT * FROM grey_qc_event WHERE tracker_id=? ORDER BY id DESC", (tracker_id,)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM grey_qc_event ORDER BY id DESC LIMIT 300").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def list_mrp_requirements(material_code: Optional[str] = None):
    conn = _connect()
    if material_code:
        rows = conn.execute("SELECT * FROM grey_mrp_requirement WHERE material_code=? ORDER BY id DESC", (material_code,)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM grey_mrp_requirement ORDER BY id DESC LIMIT 1000").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def create_mrp_requirement(data: dict) -> int:
    conn = _connect()
    cur = conn.execute(
        """INSERT INTO grey_mrp_requirement(run_label,material_code,material_name,so_number,sku,qty_required,notes)
        VALUES(?,?,?,?,?,?,?)""",
        (data.get("run_label", ""), data["material_code"], data.get("material_name", ""),
         data.get("so_number", ""), data.get("sku", ""), float(data.get("qty_required", 0) or 0),
         data.get("notes", "")),
    )
    iid = cur.lastrowid
    conn.commit()
    conn.close()
    return iid


def mrp_drilldown_by_material(material_code: str):
    conn = _connect()
    rows = conn.execute(
        "SELECT * FROM grey_mrp_requirement WHERE material_code=? ORDER BY so_number, sku", (material_code,)
    ).fetchall()
    conn.close()
    lines = [dict(r) for r in rows]
    total = sum(float(x["qty_required"] or 0) for x in lines)
    return {"material_code": material_code, "total_qty_required": total, "lines": lines}


def mrp_totals_by_material():
    conn = _connect()
    rows = conn.execute(
        """SELECT material_code, MAX(material_name) AS material_name, SUM(qty_required) AS total_required
        FROM grey_mrp_requirement GROUP BY material_code ORDER BY total_required DESC"""
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def list_hard_reservations(status="Active"):
    conn = _connect()
    rows = conn.execute("SELECT * FROM hard_reservations WHERE status=? ORDER BY id DESC", (status,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def reserved_qty_for_fabric(fabric_code: str) -> float:
    conn = _connect()
    row = conn.execute(
        "SELECT COALESCE(SUM(qty),0) FROM hard_reservations WHERE fabric_code=? AND status='Active'", (fabric_code,)
    ).fetchone()
    conn.close()
    return float(row[0] or 0)


def available_for_other_so(fabric_code: str) -> dict:
    loc = get_location_summary()
    by_mat = loc.get("by_material", {}).get(fabric_code, {})
    total_phys = sum(float(by_mat.get(k, 0) or 0) for k in ("in_transit_qty", "transport_qty", "factory_qty", "printer_qty"))
    res = reserved_qty_for_fabric(fabric_code)
    return {
        "fabric_code": fabric_code,
        "physical_pipeline_mtr": round(total_phys, 3),
        "hard_reserved_mtr": round(res, 3),
        "unreserved_pipeline_mtr": round(max(total_phys - res, 0), 3),
    }


def create_hard_reservation(data: dict):
    conn = _connect()
    conn.execute(
        """INSERT INTO hard_reservations(fabric_code,fabric_name,so_number,sku,qty,unit,status,remarks)
        VALUES(?,?,?,?,?,?,?,?)""",
        (data["fabric_code"], data.get("fabric_name", ""), data.get("so_number", ""),
         data.get("sku", ""), data.get("qty", 0), data.get("unit", "MTR"), "Active", data.get("remarks", "")),
    )
    conn.commit()
    conn.close()


def release_hard_reservation(rid: int):
    conn = _connect()
    conn.execute("UPDATE hard_reservations SET status='Released' WHERE id=?", (rid,))
    conn.commit()
    conn.close()


def list_ledger(material_code=None):
    conn = _connect()
    if material_code:
        rows = conn.execute("SELECT * FROM grey_ledger WHERE material_code=? ORDER BY id DESC", (material_code,)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM grey_ledger ORDER BY id DESC LIMIT 500").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_location_summary():
    conn = _connect()
    rows = conn.execute("SELECT * FROM grey_tracker").fetchall()
    conn.close()
    agg = {"in_transit_mtr": 0.0, "transport_mtr": 0.0, "factory_mtr": 0.0,
           "printer_mtr": 0.0, "rejected_recorded_mtr": 0.0, "return_vendor_mtr": 0.0,
           "rework_mtr": 0.0, "printed_fabric_mtr": 0.0}
    by_material: Dict[str, Dict[str, float]] = {}
    for r in rows:
        d = dict(r)
        code = d.get("material_code") or ""
        agg["in_transit_mtr"] += float(d.get("in_transit_qty") or 0)
        agg["transport_mtr"] += float(d.get("transport_qty") or 0)
        agg["factory_mtr"] += float(d.get("factory_qty") or 0)
        agg["printer_mtr"] += float(d.get("printer_qty") or 0)
        agg["rejected_recorded_mtr"] += float(d.get("rejected_qty") or 0)
        agg["return_vendor_mtr"] += float(d.get("return_to_vendor_qty") or 0)
        agg["rework_mtr"] += float(d.get("rework_qty") or 0)
        agg["printed_fabric_mtr"] += float(d.get("printed_fabric_qty") or 0)
        if code:
            if code not in by_material:
                by_material[code] = {"in_transit_qty": 0.0, "transport_qty": 0.0,
                                     "factory_qty": 0.0, "printer_qty": 0.0,
                                     "rejected_qty": 0.0, "return_to_vendor_qty": 0.0}
            bm = by_material[code]
            for k in ("in_transit_qty", "transport_qty", "factory_qty", "printer_qty", "rejected_qty", "return_to_vendor_qty"):
                bm[k] += float(d.get(k) or 0)
    return {"totals": agg, "by_material": by_material}


def get_grey_stats():
    conn = _connect()
    loc = get_location_summary()
    stats = {
        "total_trackers": conn.execute("SELECT COUNT(*) FROM grey_tracker").fetchone()[0],
        "in_transit": conn.execute("SELECT COUNT(*) FROM grey_tracker WHERE status='In Transit'").fetchone()[0],
        "at_transport": conn.execute("SELECT COUNT(*) FROM grey_tracker WHERE status='At Transport Location'").fetchone()[0],
        "at_factory": conn.execute("SELECT COUNT(*) FROM grey_tracker WHERE status IN ('At Factory','Sent to Factory')").fetchone()[0],
        "at_printer": conn.execute("SELECT COUNT(*) FROM grey_tracker WHERE status IN ('At Printer','Sent to Printer','Printed Fabric Received')").fetchone()[0],
        "pending_qc": conn.execute("SELECT COUNT(*) FROM grey_tracker WHERE qc_status='Pending' OR status='QC Pending'").fetchone()[0],
        "hard_reserved": conn.execute("SELECT COUNT(*) FROM hard_reservations WHERE status='Active'").fetchone()[0],
        "transit_meters": loc["totals"]["in_transit_mtr"],
        "location_totals": loc["totals"],
    }
    conn.close()
    return stats


def report_transit():
    return list_grey("In Transit")


def report_stock_by_location():
    return get_location_summary()


def report_qc():
    conn = _connect()
    rows = conn.execute("SELECT * FROM grey_qc_event ORDER BY id DESC LIMIT 500").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def report_rejects_returns():
    conn = _connect()
    r1 = conn.execute("SELECT * FROM grey_tracker WHERE status IN ('Rejected','Return to Vendor') ORDER BY id DESC").fetchall()
    r2 = conn.execute("SELECT * FROM grey_return_vendor ORDER BY id DESC LIMIT 200").fetchall()
    conn.close()
    return {"trackers": [dict(r) for r in r1], "return_documents": [dict(r) for r in r2]}


def report_printer_issues():
    return list_printer_issues(None)


def report_grey_consumption():
    conn = _connect()
    rows = conn.execute(
        """SELECT material_code, SUM(qty) AS total_mtr FROM grey_ledger
        WHERE transaction_type LIKE '%Printer%' OR transaction_type LIKE '%Factory%'
        GROUP BY material_code ORDER BY total_mtr DESC LIMIT 200"""
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def mrp_stock_snapshot():
    loc = get_location_summary()
    conn = _connect()
    res = conn.execute(
        "SELECT fabric_code, SUM(qty) AS reserved FROM hard_reservations WHERE status='Active' GROUP BY fabric_code"
    ).fetchall()
    conn.close()
    res_map = {r["fabric_code"]: float(r["reserved"] or 0) for r in res}
    materials = set(loc["by_material"].keys()) | set(res_map.keys())
    out = []
    for m in sorted(materials):
        bm = loc["by_material"].get(m, {})
        out.append({
            "material_code": m,
            "in_transit": bm.get("in_transit_qty", 0),
            "transport": bm.get("transport_qty", 0),
            "factory": bm.get("factory_qty", 0),
            "printer_job_work": bm.get("printer_qty", 0),
            "hard_reserved": res_map.get(m, 0),
        })
    return out


# ── Grey Fabric Check (Grey fabric ki physical checking) ──────────────────────

def save_fabric_check(data: dict):
    """Grey fabric ki checking entry save karo."""
    conn = _connect()
    conn.execute(
        """INSERT INTO fabric_check_log(fabric_code, fabric_name, printer, check_date,
        checked_by, checked_qty, passed_qty, rejected_qty, rework_qty, remarks)
        VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (data['fabric_code'], data.get('fabric_name', ''), data.get('printer', ''),
         data.get('check_date', ''), data.get('checked_by', ''),
         data['checked_qty'], data['passed_qty'], data['rejected_qty'],
         data['rework_qty'], data.get('remarks', ''))
    )
    conn.execute(
        """INSERT INTO fabric_checked_stock(fabric_code, fabric_name, checked_qty, passed_qty, rejected_qty, rework_qty, available_qty)
        VALUES (?,?,?,?,?,?,?)
        ON CONFLICT(fabric_code) DO UPDATE SET
        checked_qty = checked_qty + excluded.checked_qty,
        passed_qty = passed_qty + excluded.passed_qty,
        rejected_qty = rejected_qty + excluded.rejected_qty,
        rework_qty = rework_qty + excluded.rework_qty,
        available_qty = available_qty + excluded.passed_qty""",
        (data['fabric_code'], data.get('fabric_name', ''), data['checked_qty'],
         data['passed_qty'], data['rejected_qty'], data['rework_qty'], data['passed_qty'])
    )
    conn.commit()
    conn.close()


def list_unchecked_fabric():
    """Grey unchecked stock list karo."""
    conn = _connect()
    try:
        rows = conn.execute(
            """SELECT fabric_code, fabric_name, printer, SUM(qty) as qty,
            jwo_ref, MAX(receive_date) as receive_date
            FROM grey_unchecked_stock GROUP BY fabric_code"""
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception:
        conn.close()
        return []


def list_checked_fabric():
    """Grey checked stock list karo."""
    conn = _connect()
    try:
        rows = conn.execute("SELECT * FROM fabric_checked_stock ORDER BY fabric_code").fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception:
        conn.close()
        return []


def reserve_checked_fabric(data: dict):
    """Grey checked fabric reserve karo against SO."""
    conn = _connect()
    conn.execute(
        """UPDATE fabric_checked_stock
        SET reserved_qty = COALESCE(reserved_qty, 0) + ?,
            available_qty = available_qty - ?
        WHERE fabric_code = ?""",
        (float(data.get('qty', 0)), float(data.get('qty', 0)), data['fabric_code'])
    )
    conn.execute(
        """INSERT INTO hard_reservations(fabric_code, fabric_name, so_number, sku, qty, unit, status, remarks)
        VALUES (?,?,?,?,?,?,?,?)""",
        (data['fabric_code'], data.get('fabric_name', ''), data.get('so_number', ''),
         data.get('sku', ''), float(data.get('qty', 0)), 'MTR', 'Active', data.get('remarks', ''))
    )
    conn.commit()
    conn.close()


def list_ready_to_cut():
    """Grey fabric ready to cut — checked + reserved against SO."""
    conn = _connect()
    try:
        rows = conn.execute("""
            SELECT h.so_number, h.sku, h.fabric_code, h.fabric_name,
                   h.qty as reserved_qty, f.available_qty, f.passed_qty,
                   CASE WHEN f.available_qty >= 0 THEN 'Ready to Cut' ELSE 'Shortage' END as cut_status
            FROM hard_reservations h
            LEFT JOIN fabric_checked_stock f ON f.fabric_code = h.fabric_code
            WHERE h.status = 'Active'
            ORDER BY h.so_number
        """).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception:
        conn.close()
        return []


# ── Printed Fabric (JWO GRN ke baad aata hai) ─────────────────────────────────

def list_printed_fabric_unchecked():
    """Printed fabric jo abhi tak check nahi hua (pending qty > 0)."""
    conn = _connect()
    try:
        _repair_printed_fabric_partial_qc_rows(conn)
        conn.commit()
        rows = _fetchall_retry(conn, """
            SELECT fabric_code, fabric_name, printer,
            SUM(qty) as qty, jwo_ref,
            MAX(grn_ref) as grn_ref,
            MAX(receive_date) as receive_date
            FROM printed_fabric_stock
            WHERE status = 'Unchecked' AND COALESCE(qty, 0) > 0.001
            GROUP BY fabric_code, jwo_ref
            HAVING SUM(qty) > 0.001
            ORDER BY receive_date DESC
        """)
        conn.close()
        return [dict(r) for r in rows]
    except sqlite3.Error:
        conn.close()
        return []


def _repair_printed_fabric_partial_qc_rows(conn) -> None:
    """Rows wrongly marked QC Done while qty still pending (legacy full-line close bug)."""
    conn.execute(
        """UPDATE printed_fabric_stock SET status = 'Unchecked'
           WHERE status = 'QC Done' AND COALESCE(qty, 0) > 0.001"""
    )


def insert_printed_fabric_unchecked(
    fabric_code: str,
    qty: float,
    *,
    fabric_name: str = "",
    printer: str = "",
    jwo_ref: str = "",
    grn_ref: str = "",
    receive_date: str | None = None,
) -> int:
    """Add JWO GRN receipt into printed-fabric unchecked warehouse."""
    conn = _connect()
    cur = conn.execute(
        """INSERT INTO printed_fabric_stock(
            fabric_code, fabric_name, printer, qty, jwo_ref, grn_ref, receive_date, status)
           VALUES (?,?,?,?,?,?,?,'Unchecked')""",
        (
            fabric_code.strip(),
            fabric_name or "",
            printer or "",
            float(qty or 0),
            jwo_ref or "",
            grn_ref or "",
            receive_date or datetime.now().strftime("%Y-%m-%d"),
        ),
    )
    row_id = int(cur.lastrowid)
    conn.commit()
    conn.close()
    return row_id


def do_printed_fabric_qc(data: dict) -> dict:
    """Printed fabric QC — partial pass/fail reduces unchecked qty; remainder stays in Unchecked."""
    fabric_code = (data.get("fabric_code") or "").strip()
    jwo_ref = (data.get("jwo_ref") or "").strip()
    passed = float(data.get("passed_qty", 0) or 0)
    reprocess = float(data.get("reprocess_qty", 0) or 0)
    permanent = float(data.get("permanent_qty", 0) or 0)
    failed = float(data.get("failed_qty", 0) or 0)
    if reprocess + permanent > 0.001:
        failed = reprocess + permanent
    else:
        # Older screens send one failed qty. That stays in rejected stock for reprocessing.
        reprocess = failed
        permanent = 0.0
    processed = passed + failed
    if not fabric_code or not jwo_ref:
        raise ValueError("Fabric code and JWO reference are required")
    if processed <= 0:
        raise ValueError("Pass + Fail qty must be greater than 0")

    conn = _connect()
    _repair_printed_fabric_partial_qc_rows(conn)

    rows = conn.execute(
        """SELECT id, qty, grn_ref, printer, fabric_name FROM printed_fabric_stock
           WHERE fabric_code = ? AND jwo_ref = ? AND status = 'Unchecked' AND COALESCE(qty, 0) > 0.001
           ORDER BY id ASC""",
        (fabric_code, jwo_ref),
    ).fetchall()
    pending = sum(float(r["qty"] or 0) for r in rows)
    if pending <= 0:
        conn.close()
        raise ValueError(f"No unchecked qty pending for {fabric_code} / {jwo_ref}")
    if processed > pending + 0.001:
        conn.close()
        raise ValueError(f"Cannot QC {processed} m — only {pending:.3f} m pending in Unchecked")

    qc_by = data.get("qc_by", "") or ""
    qc_date = data.get("qc_date") or datetime.now().strftime("%Y-%m-%d")
    remaining = processed
    for row in rows:
        if remaining <= 0.001:
            break
        rid = int(row["id"])
        row_qty = float(row["qty"] or 0)
        take = min(row_qty, remaining)
        share_pass = passed * (take / processed) if processed else 0.0
        share_fail = take - share_pass
        new_qty = round(row_qty - take, 3)
        new_status = "Unchecked" if new_qty > 0.001 else "QC Done"
        conn.execute(
            """UPDATE printed_fabric_stock SET
               qty = ?,
               passed_qty = COALESCE(passed_qty, 0) + ?,
               failed_qty = COALESCE(failed_qty, 0) + ?,
               qc_by = ?, qc_date = ?, status = ?
               WHERE id = ?""",
            (new_qty, share_pass, share_fail, qc_by, qc_date, new_status, rid),
        )
        remaining = round(remaining - take, 3)

    if passed > 0:
        conn.execute(
            """INSERT INTO printed_fabric_checked_stock(
                fabric_code, fabric_name, checked_qty, passed_qty, available_qty)
               VALUES (?,?,?,?,?)
               ON CONFLICT(fabric_code) DO UPDATE SET
               checked_qty = checked_qty + excluded.checked_qty,
               passed_qty = passed_qty + excluded.passed_qty,
               available_qty = available_qty + excluded.passed_qty""",
            (
                fabric_code,
                data.get("fabric_name", "") or "",
                passed,
                passed,
                passed,
            ),
        )
    qc_id = None
    if reprocess + permanent > 0.001:
        from ..services.fabric_rejection import record_qc_hold
        first = rows[0]
        held = record_qc_hold(
            conn,
            fabric_code=fabric_code,
            fabric_name=data.get("fabric_name") or first["fabric_name"] or "",
            qc_date=qc_date,
            qc_by=qc_by,
            passed_qty=passed,
            reprocess_qty=reprocess,
            permanent_qty=permanent,
            reason=data.get("reason") or "",
            defect=data.get("defect") or "",
            vendor=data.get("vendor") or first["printer"] or "",
            jwo_ref=jwo_ref,
            grn_ref=data.get("grn_ref") or first["grn_ref"] or "",
            image_note=data.get("image_note") or "",
            source_stock_id=int(first["id"]),
        )
        qc_id = held.get("qc_id")
    conn.commit()
    pending_after = conn.execute(
        """SELECT COALESCE(SUM(qty), 0) FROM printed_fabric_stock
           WHERE fabric_code = ? AND jwo_ref = ? AND status = 'Unchecked'""",
        (fabric_code, jwo_ref),
    ).fetchone()[0]
    conn.close()
    return {
        "ok": True,
        "processed_qty": processed,
        "passed_qty": passed,
        "failed_qty": failed,
        "reprocess_qty": reprocess,
        "permanent_qty": permanent,
        "qc_id": qc_id,
        "pending_qty": float(pending_after or 0),
    }


def list_printed_fabric_checked():
    """Printed fabric jo QC pass ho gaya."""
    conn = _connect()
    try:
        rows = _fetchall_retry(conn, "SELECT * FROM printed_fabric_checked_stock ORDER BY fabric_code")
        conn.close()
        return [dict(r) for r in rows]
    except sqlite3.Error:
        conn.close()
        return []


def list_printed_fabric_checked_available():
    """Checked printed fabric with stock available to reserve (available_qty > 0)."""
    conn = _connect()
    try:
        rows = conn.execute(
            """SELECT * FROM printed_fabric_checked_stock
               WHERE COALESCE(available_qty, 0) > 0
               ORDER BY fabric_code"""
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception:
        conn.close()
        return []


def _cutting_jo_planned_by_so_sku() -> Dict[tuple, float]:
    """Sum of planned Cutting JO qty per (so_number, sku), excluding cancelled.

    A component Cutting JO (``STYLE-S-TOP``) also counts against the main size
    SKU so the size leaves Ready to Cut once cutting has started.
    """
    if not os.path.isfile(_PRODUCTION_DB):
        return {}
    try:
        conn = sqlite3.connect(_PRODUCTION_DB, timeout=5.0)
        rows = conn.execute(
            """SELECT TRIM(so_number) AS so_number, TRIM(sku) AS sku,
                      COALESCE(SUM(planned_qty), 0) AS planned
               FROM job_orders
               WHERE process = 'Cutting' AND status NOT IN ('Cancelled')
                 AND TRIM(COALESCE(so_number, '')) != ''
                 AND TRIM(COALESCE(sku, '')) != ''
               GROUP BY TRIM(so_number), TRIM(sku)"""
        ).fetchall()
        conn.close()
        out: Dict[tuple, float] = {}
        try:
            from ..services.set_components import parse_component_sku
        except Exception:
            parse_component_sku = None  # type: ignore
        for r in rows:
            so, sku, planned = str(r[0]), str(r[1]), float(r[2] or 0)
            out[(so, sku)] = out.get((so, sku), 0.0) + planned
            if parse_component_sku is None:
                continue
            main, comp = parse_component_sku(sku)
            if main and comp:
                out[(so, main)] = out.get((so, main), 0.0) + planned
        return out
    except Exception:
        return {}


def _active_printed_reserve_so_sku(fabric_code: str = "") -> set:
    """(so_number, sku) pairs with an Active printed-fabric reservation.

    When ``fabric_code`` is set, only reservations of that fabric count, so a
    second BOM fabric on the same size can still be allocated.
    """
    conn = _connect()
    try:
        sql = """SELECT DISTINCT TRIM(so_number), TRIM(sku)
               FROM printed_fabric_reservations
               WHERE status = 'Active'
                 AND TRIM(COALESCE(so_number, '')) != ''
                 AND TRIM(COALESCE(sku, '')) != ''"""
        params: tuple = ()
        fabric_code = (fabric_code or "").strip()
        if fabric_code:
            sql += " AND TRIM(fabric_code) = ?"
            params = (fabric_code,)
        rows = _fetchall_retry(conn, sql, params)
        conn.close()
        return {(str(r[0]), str(r[1])) for r in rows}
    except sqlite3.Error:
        conn.close()
        return set()


def close_printed_reservations_when_fully_planned(
    so_number: str, sku: "str | list[str] | tuple[str, ...]", fabric_code: str = ""
) -> None:
    """Mark Active reservations as JO Created once a Cutting job order exists.

    ``sku`` may be one SKU or the list of every SKU on the JO (header + all size lines): each
    size's reservation on that SO/fabric is flipped, not just the header SKU's.
    """
    so_number = (so_number or "").strip()
    fabric_code = (fabric_code or "").strip()
    if isinstance(sku, str):
        sku = [sku]
    skus: list[str] = []
    for x in sku or []:
        t = str(x or "").strip()
        if t and t not in skus:
            skus.append(t)
    if not so_number or not skus:
        return
    planned = _cutting_jo_planned_by_so_sku()
    # Header SKU carries the planned qty; once any SKU of the JO is planned, every size line of
    # the same Cutting JO is considered planned too.
    if not any(planned.get((so_number, x), 0.0) > 0 for x in skus):
        return
    conn = _connect()
    try:
        ph = ",".join("?" for _ in skus)
        params: list = [so_number, *skus]
        q = f"""UPDATE printed_fabric_reservations SET status = 'JO Created'
               WHERE status = 'Active' AND TRIM(so_number) = ? AND TRIM(sku) IN ({ph})"""
        if fabric_code:
            q += " AND TRIM(fabric_code) = ?"
            params.append(fabric_code)
        conn.execute(q, tuple(params))
        conn.commit()
    finally:
        conn.close()


def printed_fabric_reserve_options(fabric_code: str | None = None) -> dict:
    """Dropdown data: checked fabrics + open sales orders with line SKUs.

    When ``fabric_code`` is set, SO lines are filtered to SKUs that use that fabric
    (Item Master BOM / Set BOM). When the fabric has no BOM mapping, all open SO
    lines remain available (backward compatible for shops without BOM).
    """
    fabrics = list_printed_fabric_checked_available()
    jo_planned = _cutting_jo_planned_by_so_sku()
    fabric_filter = (fabric_code or "").strip()
    active_reserved = _active_printed_reserve_so_sku(fabric_filter)
    allowed_skus: set[str] | None = None
    fabric_mapping_active = False
    if fabric_filter:
        try:
            from ..services.fabric_sku_matching import skus_using_fabric

            allowed_skus = skus_using_fabric(fabric_filter)
            fabric_mapping_active = bool(allowed_skus)
        except Exception:
            allowed_skus = None
            fabric_mapping_active = False
    try:
        from .sales_db import list_orders

        orders_raw = list_orders()
    except Exception:
        orders_raw = []
    sales_orders = []
    for so in orders_raw:
        status = (so.get("status") or "").strip()
        if status in ("Closed", "Cancelled"):
            continue
        so_number = (so.get("so_number") or "").strip()
        lines = []
        for ln in so.get("lines") or []:
            sku = (ln.get("sku") or "").strip()
            if not sku:
                continue
            key = (so_number, sku)
            if jo_planned.get(key, 0) > 0:
                continue
            reserved_here = key in active_reserved
            # Unfiltered list stays allocation-only. Once a fabric is selected,
            # keep already-reserved sizes visible so the user can see they are
            # on this order and continue from Ready to Cut.
            if reserved_here and not fabric_filter:
                continue
            if fabric_mapping_active and allowed_skus is not None:
                try:
                    from ..services.fabric_sku_matching import sku_in_fabric_map

                    # Reuse the precomputed fabric→SKU map (do not rescan BOMs per line).
                    if not sku_in_fabric_map(sku, allowed_skus):
                        continue
                except Exception:
                    pass
            lines.append(
                {
                    "id": ln.get("id"),
                    "sku": sku,
                    "sku_name": ln.get("sku_name") or "",
                    "qty": ln.get("qty") or 0,
                    "unit": ln.get("unit") or "PCS",
                    "already_reserved": bool(reserved_here),
                }
            )
        if not lines:
            continue
        sales_orders.append(
            {
                "so_number": so_number,
                "buyer": so.get("buyer") or "",
                "status": status,
                "delivery_date": so.get("delivery_date") or "",
                "lines": lines,
            }
        )
    return {
        "fabrics": fabrics,
        "sales_orders": sales_orders,
        "fabric_code": fabric_filter or None,
        "fabric_filter_active": fabric_mapping_active,
    }


def reserve_printed_fabric(data: dict):
    """Printed checked fabric reserve karo against SO — Ready to Cut ke liye."""
    fabric_code = (data.get("fabric_code") or "").strip()
    so_number = (data.get("so_number") or "").strip()
    sku = (data.get("sku") or "").strip()
    qty = float(data.get("qty") or 0)
    if not fabric_code:
        raise ValueError("fabric_code is required")
    if not so_number:
        raise ValueError("so_number is required")
    if not sku:
        raise ValueError("sku is required")
    if qty <= 0:
        raise ValueError("qty must be greater than 0")

    try:
        from ..services.fabric_sku_matching import sku_uses_fabric, skus_using_fabric

        if skus_using_fabric(fabric_code) and not sku_uses_fabric(sku, fabric_code):
            raise ValueError(
                f"SKU {sku} does not use fabric {fabric_code} per BOM / Set BOM. "
                "Choose a SKU that consumes this fabric."
            )
    except ValueError:
        raise
    except Exception:
        pass

    # per_fabric (MRP allocation): one Active row per SO + SKU + fabric, so a set SKU
    # can hold TOP and PANT fabrics; a repeat allocation tops up the same row.
    per_fabric = bool(data.get("per_fabric"))
    key = (so_number, sku)
    if not per_fabric and key in _active_printed_reserve_so_sku(fabric_code):
        raise ValueError(
            f"{sku} is already reserved on {so_number} for {fabric_code}. Use Ready to Cut to create a job order."
        )
    if _cutting_jo_planned_by_so_sku().get(key, 0) > 0:
        raise ValueError(
            f"A Cutting job order already exists for {sku} on {so_number}. "
            "Create any additional cutting from Ready to Cut, not a new reservation."
        )

    conn = _connect()
    row = conn.execute(
        "SELECT fabric_name, available_qty FROM printed_fabric_checked_stock WHERE fabric_code=?",
        (fabric_code,),
    ).fetchone()
    if not row:
        conn.close()
        raise ValueError(f"Fabric {fabric_code} is not in checked stock")
    available = float(row["available_qty"] or 0)
    if qty > available + 0.001:
        conn.close()
        raise ValueError(f"Cannot reserve {qty}m — only {available:.1f}m available")

    existing = None
    if per_fabric:
        existing = conn.execute(
            """SELECT id FROM printed_fabric_reservations
               WHERE status='Active' AND TRIM(fabric_code)=? AND TRIM(so_number)=? AND TRIM(sku)=?
               ORDER BY id DESC LIMIT 1""",
            (fabric_code, so_number, sku),
        ).fetchone()

    fabric_name = data.get("fabric_name") or row["fabric_name"] or ""
    cur = conn.execute(
        """UPDATE printed_fabric_checked_stock
        SET reserved_qty = COALESCE(reserved_qty, 0) + ?,
            available_qty = available_qty - ?
        WHERE fabric_code = ? AND available_qty >= ? - 0.001""",
        (qty, qty, fabric_code, qty)
    )
    if cur.rowcount != 1:
        conn.rollback()
        conn.close()
        raise ValueError(f"Cannot reserve {qty}m of {fabric_code} — free stock changed, refresh and retry")
    if existing:
        rid = int(existing["id"])
        conn.execute(
            "UPDATE printed_fabric_reservations SET qty = qty + ? WHERE id=?",
            (qty, rid),
        )
    else:
        cur = conn.execute(
            """INSERT INTO printed_fabric_reservations(fabric_code, fabric_name, so_number, sku, qty, unit, status, remarks)
            VALUES (?,?,?,?,?,?,?,?)""",
            (fabric_code, fabric_name, so_number, sku, qty, 'MTR', 'Active', data.get('remarks', ''))
        )
        rid = int(cur.lastrowid)
    conn.commit()
    conn.close()
    return rid


def list_printed_fabric_ready_to_cut():
    """Printed fabric reserved vs SO — Ready to Cut (component-aware)."""
    conn = _connect()
    try:
        rows = _fetchall_retry(conn, """
            SELECT r.so_number, r.sku, r.fabric_code, r.fabric_name,
                   r.qty as reserved_qty, s.available_qty,
                   CASE WHEN s.available_qty >= 0 THEN 'Ready to Cut' ELSE 'Shortage' END as cut_status
            FROM printed_fabric_reservations r
            LEFT JOIN printed_fabric_checked_stock s ON s.fabric_code = r.fabric_code
            WHERE r.status = 'Active'
              AND COALESCE(r.reservation_kind, 'so') != 'advance'
              AND TRIM(COALESCE(r.so_number, '')) != ''
            ORDER BY r.so_number
        """)
        conn.close()
        raw = [dict(r) for r in rows]
        jo_planned = _cutting_jo_planned_by_so_sku()
        try:
            from ..services.ready_to_cut_eligibility import expand_ready_to_cut_rows

            return expand_ready_to_cut_rows(raw, jo_planned=jo_planned, hide_if_jo=True)
        except Exception:
            result: List[Dict[str, Any]] = []
            for d in raw:
                so = (d.get("so_number") or "").strip()
                sku = (d.get("sku") or "").strip()
                if jo_planned.get((so, sku), 0) > 0:
                    continue
                result.append(d)
            return result
    except sqlite3.Error:
        conn.close()
        return []


def _audit_fabric(conn, *, event_type: str, fabric_code: str, qty: float, reason: str,
                  user_name: str = "", from_so: str = "", to_so: str = "",
                  from_sku: str = "", to_sku: str = "", status_to: str = "") -> None:
    conn.execute(
        """INSERT INTO fabric_allocation_history(
            event_type, entity_type, printed_code, from_so, to_so, from_sku, to_sku,
            qty, new_status, user_name, reason)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (
            event_type, "printed", fabric_code, from_so, to_so, from_sku, to_sku,
            float(qty or 0), status_to, user_name or "", reason or "",
        ),
    )


def printed_stock_visibility(fabric_code: str = "", *, include_zero: bool = False) -> List[Dict[str, Any]]:
    """Total checked, SO allocated, style advance, and free metres — one stock row per P-Code.

    Rows that differ only by fabric_code casing are coalesced (Item Master casing preferred).
    Free includes Item Master Opening Stock that has not yet been converted into
    checked stock (same pool MRP allocation uses). Opening is never double-counted
    with checked free.
    """
    from ..services.fabric_allocation_engine import printed_opening_allocatable
    from ..services.fabric_code_normalize import canonical_printed_fabric_code

    conn = _connect()
    code = (fabric_code or "").strip().upper()
    where = "WHERE UPPER(TRIM(s.fabric_code))=?" if code else ""
    params: tuple = (code,) if code else ()
    stocks = conn.execute(
        f"""SELECT fabric_code, fabric_name,
                   COALESCE(checked_qty,0) checked_qty,
                   COALESCE(passed_qty,0) passed_qty,
                   COALESCE(reserved_qty,0) reserved_qty,
                   COALESCE(available_qty,0) available_qty
            FROM printed_fabric_checked_stock s {where} ORDER BY fabric_code""",
        params,
    ).fetchall()
    # Coalesce case-variants into one bucket keyed by UPPER(TRIM).
    buckets: dict[str, dict[str, Any]] = {}
    for s in stocks:
        fc = str(s["fabric_code"] or "")
        uk = fc.upper().strip()
        if not uk:
            continue
        b = buckets.get(uk)
        if not b:
            try:
                canon = canonical_printed_fabric_code(fc, conn=conn)
            except Exception:
                canon = fc
            buckets[uk] = {
                "fabric_code": canon or fc,
                "fabric_name": s["fabric_name"] or canon or fc,
                "checked_qty": 0.0,
                "reserved_qty": 0.0,
                "available_qty": 0.0,
            }
            b = buckets[uk]
        b["checked_qty"] += float(s["checked_qty"] or 0)
        b["reserved_qty"] += float(s["reserved_qty"] or 0)
        b["available_qty"] += float(s["available_qty"] or 0)
        if s["fabric_name"] and not b.get("fabric_name"):
            b["fabric_name"] = s["fabric_name"]

    out: list[dict] = []
    seen: set[str] = set()
    for uk, b in buckets.items():
        fc = str(b["fabric_code"])
        seen.add(uk)
        so_row = conn.execute(
            """SELECT COALESCE(SUM(qty),0) q FROM printed_fabric_reservations
               WHERE UPPER(TRIM(fabric_code))=? AND status IN ('Active','JO Created')
                 AND COALESCE(reservation_kind,'so')!='advance'
                 AND TRIM(COALESCE(so_number,''))!=''""",
            (uk,),
        ).fetchone()
        adv_row = conn.execute(
            """SELECT COALESCE(SUM(qty),0) q FROM printed_fabric_reservations
               WHERE UPPER(TRIM(fabric_code))=? AND status IN ('Active','JO Created')
                 AND COALESCE(reservation_kind,'so')='advance'""",
            (uk,),
        ).fetchone()
        checked_free = round(float(b["available_qty"] or 0), 3)
        opening_free = 0.0
        try:
            opening_free = round(float(printed_opening_allocatable(fc).get("allocatable") or 0), 3)
        except Exception:
            opening_free = 0.0
        out.append({
            "fabric_code": fc,
            "fabric_name": b.get("fabric_name") or fc,
            "total_stock": round(checked_free + float(b["reserved_qty"] or 0) + opening_free, 3),
            "so_allocated": round(float(so_row["q"] or 0), 3),
            "advance_reserved": round(float(adv_row["q"] or 0), 3),
            "free_available": round(checked_free + opening_free, 3),
            "checked_free": checked_free,
            "opening_free": opening_free,
            "reserved_qty": round(float(b["reserved_qty"] or 0), 3),
        })
    conn.close()
    # Opening-only / Item Master fabrics (never QC'd) still appear.
    opening_codes: list[str] = []
    if code:
        if code not in seen:
            canonical = code
            try:
                from ..db.item_db import opening_stock_for_code
                im = opening_stock_for_code(code)
                if im.get("found") and im.get("item_code"):
                    canonical = str(im["item_code"])
            except Exception:
                pass
            opening_codes = [canonical]
    else:
        try:
            from ..db.item_db import list_opening_printed_fabric_codes, list_items
            opening_codes = list(list_opening_printed_fabric_codes() or [])
            if include_zero:
                # All active SFG parents for complete warehouse visibility (GF handled separately).
                for it in list_items(parent_only=True, limit=20000, active_only=True) or []:
                    tcode = str(it.get("item_type_code") or "").upper()
                    if tcode == "SFG":
                        opening_codes.append(str(it.get("item_code") or ""))
        except Exception:
            pass
    for fc in opening_codes:
        if not fc or fc.upper() in seen:
            continue
        seen.add(fc.upper())
        try:
            opening_free = round(float(printed_opening_allocatable(fc).get("allocatable") or 0), 3)
        except Exception:
            opening_free = 0.0
        if opening_free <= 0 and not include_zero:
            continue
        out.append({
            "fabric_code": fc,
            "fabric_name": fc,
            "total_stock": opening_free,
            "so_allocated": 0.0,
            "advance_reserved": 0.0,
            "free_available": opening_free,
            "checked_free": 0.0,
            "opening_free": opening_free,
            "reserved_qty": 0.0,
        })
    out.sort(key=lambda r: str(r.get("fabric_code") or ""))
    return out
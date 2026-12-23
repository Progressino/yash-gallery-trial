"""Purchase Module DB — Suppliers, Processors, PR, PO, JWO, GRN"""
import logging
import os
import sqlite3
from datetime import datetime

_DB = os.environ.get("PURCHASE_DB_PATH", os.path.join(os.path.dirname(__file__), "..", "purchase.db"))

_log = logging.getLogger(__name__)


def _connect():
    conn = sqlite3.connect(_DB)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def _grey_db_path() -> str:
    return os.environ.get(
        "GREY_DB_PATH",
        os.path.join(os.path.dirname(__file__), "..", "grey.db"),
    )


def _item_db_path() -> str:
    return os.environ.get(
        "ITEM_DB_PATH",
        os.path.join(os.path.dirname(__file__), "..", "items.db"),
    )


def _sync_item_master_stock(
    lines: list[dict],
    *,
    grn_or_min_number: str,
    entry_date: str,
    direction: str,
    qty_field: str,
    reason: str,
) -> None:
    """Apply IN/OUT to Item Master stock for material lines (no ADJ ledger row)."""
    from ..db.item_db import apply_document_stock_delta, get_item_by_code

    dir_u = str(direction or "").strip().upper()
    if dir_u not in ("IN", "OUT"):
        return
    for ln in lines:
        code = str(ln.get("material_code") or "").strip()
        qty = float(ln.get(qty_field) or 0)
        if not code or qty <= 0:
            continue
        item = get_item_by_code(code)
        if not item:
            _log.warning("Item Master stock skip — unknown code %s (%s)", code, grn_or_min_number)
            continue
        try:
            apply_document_stock_delta(int(item["id"]), qty, dir_u)
        except Exception as exc:
            _log.warning("Item Master stock %s failed for %s: %s", dir_u, code, exc)


def _post_min_grey_ledger(
    note: dict, lines: list[dict], *, reverse: bool = False, txn: str | None = None
) -> None:
    """Grey-fabric tracker ledger — only when a confirmed MIN is posted or reversed."""
    jwo_ref = str(note.get("jwo_reference") or "").strip()
    so_ref = str(note.get("so_reference") or "").strip()
    min_num = str(note.get("min_number") or "")
    try:
        gconn = sqlite3.connect(_grey_db_path())
        gconn.row_factory = sqlite3.Row
        for ln in lines:
            mat_code = str(ln.get("material_code") or "").strip()
            qty = float(ln.get("issue_qty") or 0)
            if not mat_code or qty <= 0:
                continue
            tracker = gconn.execute(
                """SELECT id, material_code, material_name FROM grey_tracker
                   WHERE material_code=? AND (job_work_order_no=? OR so_reference=? OR so_reference='')
                   ORDER BY CASE WHEN job_work_order_no=? THEN 0 ELSE 1 END, id DESC LIMIT 1""",
                (mat_code, jwo_ref, so_ref, jwo_ref),
            ).fetchone()
            if not tracker:
                continue
            txn_type = txn or ("Reverse: MIN Cancelled" if reverse else "MIN Confirmed - Material Issue")
            gconn.execute(
                """INSERT INTO grey_ledger(entry_date,tracker_id,material_code,
                   material_name,transaction_type,qty,unit,from_location,to_location,reference_no,remarks)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    datetime.now().strftime("%Y-%m-%d") if txn else (note.get("min_date") or datetime.now().strftime("%Y-%m-%d")),
                    tracker["id"],
                    tracker["material_code"],
                    tracker["material_name"],
                    txn_type,
                    qty,
                    str(ln.get("unit") or "MTR"),
                    "Factory/Warehouse",
                    note.get("to_location") or "Processor",
                    min_num,
                    f"MIN: {min_num}" + (f" — {txn}" if txn else (" (reversed)" if reverse else "")),
                ),
            )
            if not reverse and not txn:
                gconn.execute(
                    """UPDATE grey_tracker SET status=?, updated_at=? WHERE id=?""",
                    (
                        "Sent to Printer",
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        tracker["id"],
                    ),
                )
        gconn.commit()
        gconn.close()
    except Exception as exc:
        _log.warning("MIN grey ledger sync failed: %s", exc)


_GREY_HINT_TOKENS = ("grey", "gray", "greige", "fabric", "knit", "woven")
_GREY_ITEM_TYPE_NAMES = {"grey fabric", "greige", "greige fabric"}
_GREY_ITEM_TYPE_CODES = {"GF", "GREY", "GREIGE"}


def _item_master_is_grey(material_code: str) -> bool:
    """Look up the material in Item Master; True iff its item_type is ``Grey Fabric``.

    This is the authoritative signal — operators sometimes pick ``RM`` in the PR/PO
    dropdown for items that are catalogued as grey fabric in the Item Master.
    """
    code = (material_code or "").strip()
    if not code:
        return False
    path = _item_db_path()
    if not os.path.exists(path):
        return False
    try:
        ic = sqlite3.connect(path)
        ic.row_factory = sqlite3.Row
        row = ic.execute(
            "SELECT t.name AS type_name, t.code AS type_code "
            "FROM items i JOIN item_types t ON t.id = i.item_type_id "
            "WHERE i.item_code = ? LIMIT 1",
            (code,),
        ).fetchone()
        ic.close()
    except Exception:
        return False
    if not row:
        return False
    type_name = str(row["type_name"] or "").strip().lower()
    type_code = str(row["type_code"] or "").strip().upper()
    return type_name in _GREY_ITEM_TYPE_NAMES or type_code in _GREY_ITEM_TYPE_CODES


def _is_grey_line(line: dict) -> bool:
    """Detect grey-fabric PO lines, even when the dropdown was left as ``RM``.

    Order of checks (cheapest → strongest):
      1. ``material_type`` containing GF / GREY / GREIGE.
      2. material code prefix ``GF-`` / ``GREY-`` / ``FAB-`` etc.
      3. ``material_name`` mentioning grey/gray/greige/fabric/knit/woven, optionally
         in combination with a MTR-style unit.
      4. **Authoritative**: Item Master lookup — when the material's item type in
         the items DB is ``Grey Fabric`` the PO line IS a grey-fabric line,
         regardless of what the PR/PO dropdown said.
    """
    if not isinstance(line, dict):
        return False
    mt = str(line.get("material_type") or "").strip().upper()
    if mt in {"GF", "GREY", "GREIGE", "GREY FABRIC"}:
        return True
    if mt.startswith("GF") or "GREY" in mt or "GREIGE" in mt:
        return True

    code = str(line.get("material_code") or "").strip().upper()
    if code.startswith(("GF-", "GREY-", "GREIGE-", "FAB-")):
        return True

    name = str(line.get("material_name") or "").lower()
    if any(tok in name for tok in _GREY_HINT_TOKENS):
        return True
    unit = str(line.get("unit") or "").strip().upper()
    if unit in {"MTR", "METER", "METRE", "METERS", "METRES"} and any(
        tok in name for tok in _GREY_HINT_TOKENS
    ):
        return True

    if _item_master_is_grey(line.get("material_code") or ""):
        return True
    return False


def _ensure_grey_trackers(po_number: str, lines: list, supplier_name: str = "",
                          so_reference: str = "", delivery_location: str = "") -> int:
    """Create grey_tracker rows for every grey-fabric line on a PO. Idempotent.

    Returns the number of new tracker rows actually inserted.
    """
    grey_lines = [ln for ln in (lines or []) if _is_grey_line(ln)]
    if not grey_lines:
        return 0
    path = _grey_db_path()
    if not os.path.exists(path):
        _log.warning("grey.db not found at %s — skipping tracker auto-create for PO %s", path, po_number)
        return 0
    created = 0
    try:
        gconn = sqlite3.connect(path)
        gconn.row_factory = sqlite3.Row
        for ln in grey_lines:
            mat_code = str(ln.get("material_code") or "")
            existing = gconn.execute(
                "SELECT id FROM grey_tracker WHERE po_number=? AND material_code=?",
                (po_number, mat_code),
            ).fetchone()
            if existing:
                continue
            cnt = gconn.execute("SELECT COUNT(*) FROM grey_tracker").fetchone()[0]
            gt_key = f"GT-{int(cnt) + 1:04d}"
            qty = float(ln.get("po_qty") or ln.get("qty") or 0)
            rate = float(ln.get("rate") or 0)
            gconn.execute(
                """INSERT INTO grey_tracker(tracker_key,po_number,material_code,
                   material_name,supplier,so_reference,ordered_qty,rate,delivery_location,status)
                   VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (gt_key, po_number, mat_code, ln.get("material_name", ""),
                 supplier_name or "", so_reference or "", qty, rate,
                 delivery_location or "", "PO Created"),
            )
            tid = gconn.execute("SELECT last_insert_rowid()").fetchone()[0]
            gconn.execute(
                """INSERT INTO grey_ledger(entry_date,tracker_id,material_code,
                   material_name,transaction_type,qty,unit,from_location,
                   to_location,reference_no,remarks)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                (datetime.now().strftime("%Y-%m-%d"), tid, mat_code,
                 ln.get("material_name", ""), "PO Created", qty,
                 ln.get("unit", "MTR"), "", "Ordered", po_number, "Auto from PO"),
            )
            created += 1
        gconn.commit()
        gconn.close()
    except Exception as e:
        _log.exception("Failed to sync grey tracker for PO %s: %s", po_number, e)
        return created
    return created


def sync_grey_trackers_from_existing_pos() -> dict:
    """Backfill: walk every PO + line and create missing grey trackers.

    Use after the auto-create rule broadens — covers POs that were saved before
    operators began picking the right material_type. Idempotent; returns counts.
    """
    conn = _connect()
    rows = conn.execute(
        """SELECT h.po_number, h.supplier_name, h.so_reference, h.delivery_location,
                  l.material_code, l.material_name, l.material_type, l.po_qty,
                  l.unit, l.rate
             FROM po_headers h JOIN po_lines l ON l.po_id = h.id
            WHERE h.status NOT IN ('Cancelled')""",
    ).fetchall()
    conn.close()

    by_po: dict[tuple, dict] = {}
    for r in rows:
        d = dict(r)
        key = (d["po_number"], d.get("supplier_name") or "",
               d.get("so_reference") or "", d.get("delivery_location") or "")
        by_po.setdefault(key, {"lines": []})["lines"].append(d)

    pos_scanned = len(by_po)
    trackers_created = 0
    for (po_number, supplier_name, so_reference, delivery_location), data in by_po.items():
        trackers_created += _ensure_grey_trackers(
            po_number, data["lines"], supplier_name, so_reference, delivery_location,
        )
    return {"pos_scanned": pos_scanned, "trackers_created": trackers_created}

def init_db():
    conn = _connect()
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS suppliers (
        id             INTEGER PRIMARY KEY AUTOINCREMENT,
        supplier_code  TEXT UNIQUE NOT NULL,
        supplier_name  TEXT NOT NULL,
        supplier_type  TEXT DEFAULT 'Others',
        contact_person TEXT, email TEXT, phone TEXT,
        address TEXT, gst_number TEXT,
        payment_terms  TEXT DEFAULT 'Net 30',
        active         INTEGER DEFAULT 1,
        created_at     TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS processors (
        id             INTEGER PRIMARY KEY AUTOINCREMENT,
        processor_code TEXT UNIQUE NOT NULL,
        processor_name TEXT NOT NULL,
        processor_type TEXT DEFAULT 'Others',
        contact_person TEXT, email TEXT, phone TEXT,
        address TEXT,
        active         INTEGER DEFAULT 1,
        created_at     TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS pr_headers (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        pr_number        TEXT UNIQUE NOT NULL,
        pr_date          TEXT NOT NULL,
        requested_by     TEXT,
        department       TEXT DEFAULT 'Production',
        priority         TEXT DEFAULT 'Normal',
        status           TEXT DEFAULT 'Pending Approval',
        so_reference     TEXT,
        pr_type          TEXT DEFAULT 'Purchase',
        source           TEXT DEFAULT 'Manual',
        required_by_date TEXT,
        approver         TEXT, approval_date TEXT, approval_remarks TEXT,
        notes            TEXT,
        created_at       TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS pr_lines (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        pr_id            INTEGER NOT NULL REFERENCES pr_headers(id) ON DELETE CASCADE,
        material_code    TEXT NOT NULL,
        material_name    TEXT,
        material_type    TEXT DEFAULT 'RM',
        required_qty     REAL DEFAULT 0,
        po_qty           REAL DEFAULT 0,
        unit             TEXT DEFAULT 'PCS',
        required_by_date TEXT,
        purpose          TEXT,
        remarks          TEXT
    );
    CREATE TABLE IF NOT EXISTS po_headers (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        po_number       TEXT UNIQUE NOT NULL,
        po_date         TEXT NOT NULL,
        supplier_id     INTEGER REFERENCES suppliers(id),
        supplier_name   TEXT,
        currency        TEXT DEFAULT 'INR',
        payment_terms   TEXT,
        delivery_location TEXT,
        delivery_date   TEXT,
        pr_reference    TEXT,
        so_reference    TEXT,
        status          TEXT DEFAULT 'Draft',
        subtotal        REAL DEFAULT 0,
        gst_amount      REAL DEFAULT 0,
        total           REAL DEFAULT 0,
        remarks         TEXT,
        created_at      TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS po_lines (
        id             INTEGER PRIMARY KEY AUTOINCREMENT,
        po_id          INTEGER NOT NULL REFERENCES po_headers(id) ON DELETE CASCADE,
        material_code  TEXT NOT NULL,
        material_name  TEXT,
        material_type  TEXT DEFAULT 'RM',
        po_qty         REAL DEFAULT 0,
        unit           TEXT DEFAULT 'PCS',
        rate           REAL DEFAULT 0,
        gst_pct        INTEGER DEFAULT 0,
        amount         REAL DEFAULT 0,
        remarks        TEXT
    );
    CREATE TABLE IF NOT EXISTS jwo_headers (
        id                   INTEGER PRIMARY KEY AUTOINCREMENT,
        jwo_number           TEXT UNIQUE NOT NULL,
        jwo_date             TEXT NOT NULL,
        processor_id         INTEGER REFERENCES processors(id),
        processor_name       TEXT,
        pr_reference         TEXT,
        so_reference         TEXT,
        expected_return_date TEXT,
        status               TEXT DEFAULT 'Draft',
        total                REAL DEFAULT 0,
        remarks              TEXT,
        issued_by            TEXT,
        created_at           TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS jwo_lines (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        jwo_id           INTEGER NOT NULL REFERENCES jwo_headers(id) ON DELETE CASCADE,
        input_material   TEXT NOT NULL,
        input_qty        REAL DEFAULT 0,
        input_unit       TEXT DEFAULT 'MTR',
        output_material  TEXT NOT NULL,
        output_qty       REAL DEFAULT 0,
        output_unit      TEXT DEFAULT 'MTR',
        process_type     TEXT DEFAULT 'Printing',
        rate             REAL DEFAULT 0,
        amount           REAL DEFAULT 0,
        remarks          TEXT
    );
    CREATE TABLE IF NOT EXISTS grn_headers (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        grn_number       TEXT UNIQUE NOT NULL,
        grn_date         TEXT NOT NULL,
        grn_type         TEXT DEFAULT 'PO Receipt',
        reference_number TEXT,
        party_name       TEXT,
        challan_no       TEXT,
        invoice_no       TEXT,
        invoice_date     TEXT,
        vehicle_no       TEXT,
        transporter      TEXT,
        warehouse        TEXT,
        so_reference     TEXT,
        total_value      REAL DEFAULT 0,
        status           TEXT DEFAULT 'Draft',
        qc_checked_by    TEXT, qc_date TEXT,
        remarks          TEXT,
        created_at       TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS grn_lines (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        grn_id          INTEGER NOT NULL REFERENCES grn_headers(id) ON DELETE CASCADE,
        material_code   TEXT NOT NULL,
        material_name   TEXT,
        material_type   TEXT DEFAULT 'RM',
        po_qty          REAL DEFAULT 0,
        received_qty    REAL DEFAULT 0,
        accepted_qty    REAL DEFAULT 0,
        rejected_qty    REAL DEFAULT 0,
        unit            TEXT DEFAULT 'PCS',
        rate            REAL DEFAULT 0,
        amount          REAL DEFAULT 0,
        qc_status       TEXT DEFAULT 'Pending',
        rejection_reason TEXT
    );
    CREATE TABLE IF NOT EXISTS material_issue_notes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        min_number TEXT UNIQUE NOT NULL,
        min_date TEXT NOT NULL,
        jwo_reference TEXT, so_reference TEXT,
        from_location TEXT DEFAULT 'Grey Warehouse',
        to_location TEXT, to_vendor TEXT,
        issued_by TEXT, status TEXT DEFAULT 'Draft',
        remarks TEXT, created_at TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS min_lines (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        min_id INTEGER NOT NULL REFERENCES material_issue_notes(id) ON DELETE CASCADE,
        material_code TEXT NOT NULL, material_name TEXT,
        material_type TEXT DEFAULT 'GF', issue_qty REAL DEFAULT 0,
        unit TEXT DEFAULT 'MTR', rate REAL DEFAULT 0,
        amount REAL DEFAULT 0, remarks TEXT
    );
    CREATE TABLE IF NOT EXISTS gate_passes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        gp_number TEXT UNIQUE NOT NULL,
        gp_date TEXT NOT NULL,
        min_reference TEXT, jwo_reference TEXT,
        from_location TEXT DEFAULT 'Factory',
        to_location TEXT, party_name TEXT,
        vehicle_no TEXT, driver_name TEXT,
        material_desc TEXT, total_qty REAL DEFAULT 0,
        unit TEXT DEFAULT 'MTR',
        purpose TEXT DEFAULT 'Job Work',
        status TEXT DEFAULT 'Open',
        remarks TEXT, created_at TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS gate_pass_lines (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        gp_id INTEGER NOT NULL REFERENCES gate_passes(id) ON DELETE CASCADE,
        material_code TEXT NOT NULL, material_name TEXT,
        qty REAL DEFAULT 0, unit TEXT DEFAULT 'MTR', remarks TEXT
    );
    """)
    conn.commit()
    for sql in [
        "ALTER TABLE pr_headers ADD COLUMN pr_type TEXT DEFAULT 'Purchase'",
        "ALTER TABLE pr_headers ADD COLUMN source TEXT DEFAULT 'Manual'",
        "ALTER TABLE pr_headers ADD COLUMN required_by_date TEXT",
        "ALTER TABLE pr_lines ADD COLUMN po_qty REAL DEFAULT 0",
        "ALTER TABLE po_lines ADD COLUMN grn_accepted_qty REAL DEFAULT 0",
        "ALTER TABLE grn_headers ADD COLUMN inventory_posted INTEGER DEFAULT 0",
        "ALTER TABLE grn_headers ADD COLUMN item_stock_posted INTEGER DEFAULT 0",
        "ALTER TABLE material_issue_notes ADD COLUMN stock_posted INTEGER DEFAULT 0",
        "ALTER TABLE material_issue_notes ADD COLUMN approval_required INTEGER DEFAULT 0",
        "ALTER TABLE material_issue_notes ADD COLUMN approved_by TEXT DEFAULT ''",
        "ALTER TABLE material_issue_notes ADD COLUMN approved_at TEXT DEFAULT ''",
        "ALTER TABLE po_headers ADD COLUMN bill_to_name TEXT DEFAULT ''",
        "ALTER TABLE po_headers ADD COLUMN bill_to_address TEXT DEFAULT ''",
        "ALTER TABLE po_headers ADD COLUMN bill_to_gst TEXT DEFAULT ''",
        "ALTER TABLE po_headers ADD COLUMN ship_to_name TEXT DEFAULT ''",
        "ALTER TABLE po_headers ADD COLUMN ship_to_address TEXT DEFAULT ''",
        "ALTER TABLE po_headers ADD COLUMN ship_to_contact TEXT DEFAULT ''",
        "ALTER TABLE po_headers ADD COLUMN ship_to_phone TEXT DEFAULT ''",
        "ALTER TABLE po_headers ADD COLUMN ship_to_gst TEXT DEFAULT ''",
        "ALTER TABLE grn_headers ADD COLUMN gin_id INTEGER",
        "ALTER TABLE jwo_lines ADD COLUMN original_input_qty REAL",
        "ALTER TABLE jwo_lines ADD COLUMN original_output_qty REAL",
        "ALTER TABLE jwo_lines ADD COLUMN variance_reason TEXT DEFAULT ''",
        "ALTER TABLE jwo_lines ADD COLUMN variance_remarks TEXT DEFAULT ''",
        "ALTER TABLE grn_headers ADD COLUMN excess_reason TEXT DEFAULT ''",
        "ALTER TABLE grn_headers ADD COLUMN excess_approved_by TEXT DEFAULT ''",
        "ALTER TABLE grn_headers ADD COLUMN excess_approved_at TEXT DEFAULT ''",
    ]:
        try: conn.execute(sql)
        except: pass
    conn.execute("""
    CREATE TABLE IF NOT EXISTS min_qty_adjustments (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        min_id           INTEGER NOT NULL,
        min_number       TEXT DEFAULT '',
        jwo_id           INTEGER,
        jwo_number       TEXT DEFAULT '',
        material_code    TEXT DEFAULT '',
        output_material  TEXT DEFAULT '',
        phase            TEXT NOT NULL,
        old_issue_qty    REAL DEFAULT 0,
        new_issue_qty    REAL DEFAULT 0,
        delta_qty        REAL DEFAULT 0,
        old_output_qty   REAL DEFAULT 0,
        new_output_qty   REAL DEFAULT 0,
        reason           TEXT DEFAULT '',
        remarks          TEXT DEFAULT '',
        stock_posted     INTEGER DEFAULT 0,
        user_name        TEXT DEFAULT '',
        created_at       TEXT DEFAULT (datetime('now'))
    )
    """)
    conn.execute("""
    CREATE TABLE IF NOT EXISTS gin_headers (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        gin_number       TEXT UNIQUE NOT NULL,
        gin_date         TEXT NOT NULL,
        source_type      TEXT NOT NULL,
        source_number    TEXT NOT NULL,
        party_name       TEXT DEFAULT '',
        stage            TEXT DEFAULT '',
        vehicle_no       TEXT DEFAULT '',
        challan_no       TEXT DEFAULT '',
        status           TEXT DEFAULT 'Completed',
        grn_id           INTEGER,
        jo_id            INTEGER,
        barcode_payload  TEXT DEFAULT '',
        created_by       TEXT DEFAULT '',
        remarks          TEXT DEFAULT '',
        created_at       TEXT DEFAULT (datetime('now'))
    )
    """)
    conn.execute("""
    CREATE TABLE IF NOT EXISTS gin_lines (
        id                   INTEGER PRIMARY KEY AUTOINCREMENT,
        gin_id               INTEGER NOT NULL REFERENCES gin_headers(id) ON DELETE CASCADE,
        line_key             TEXT DEFAULT '',
        material_code        TEXT DEFAULT '',
        material_name        TEXT DEFAULT '',
        sku                  TEXT DEFAULT '',
        planned_qty          REAL DEFAULT 0,
        already_received_qty REAL DEFAULT 0,
        pending_qty          REAL DEFAULT 0,
        received_qty         REAL DEFAULT 0,
        unit                 TEXT DEFAULT 'PCS',
        jo_id                INTEGER,
        jo_line_id           INTEGER,
        jo_receipt_id        INTEGER
    )
    """)
    from ..services.jwo_min_notes import _ensure_min_schema

    _ensure_min_schema(conn)
    conn.commit()
    conn.close()

def _next_num(conn, table, col, prefix):
    row = conn.execute(f"SELECT {col} FROM {table} ORDER BY id DESC LIMIT 1").fetchone()
    n = 1
    if row:
        try: n = int(row[0].split('-')[-1]) + 1
        except: pass
    return f"{prefix}-{n:04d}"

# ── Suppliers ──────────────────────────────────────────────────────────────────
def list_suppliers(active_only=True):
    conn = _connect()
    q = "SELECT * FROM suppliers WHERE active=1 ORDER BY supplier_name" if active_only else "SELECT * FROM suppliers ORDER BY supplier_name"
    rows = conn.execute(q).fetchall()
    conn.close(); return [dict(r) for r in rows]

def create_supplier(data: dict):
    conn = _connect()
    code = data.get('supplier_code') or f"SUP-{conn.execute('SELECT COUNT(*)+1 FROM suppliers').fetchone()[0]:03d}"
    conn.execute("""INSERT INTO suppliers(supplier_code,supplier_name,supplier_type,contact_person,email,phone,address,gst_number,payment_terms)
        VALUES(?,?,?,?,?,?,?,?,?)""",
        (code, data['supplier_name'], data.get('supplier_type','Others'),
        data.get('contact_person',''), data.get('email',''), data.get('phone',''),
        data.get('address',''), data.get('gst_number',''), data.get('payment_terms','Net 30')))
    conn.commit(); conn.close()

def update_supplier(sid: int, data: dict):
    allowed = ['supplier_name','supplier_type','contact_person','email','phone','address','gst_number','payment_terms','active']
    sets = ', '.join(f"{k}=?" for k in data if k in allowed)
    vals = [data[k] for k in data if k in allowed] + [sid]
    if not sets: return
    conn = _connect(); conn.execute(f"UPDATE suppliers SET {sets} WHERE id=?", vals)
    conn.commit(); conn.close()

# ── Processors ────────────────────────────────────────────────────────────────
def list_processors(active_only=True):
    conn = _connect()
    q = "SELECT * FROM processors WHERE active=1 ORDER BY processor_name" if active_only else "SELECT * FROM processors ORDER BY processor_name"
    rows = conn.execute(q).fetchall()
    conn.close(); return [dict(r) for r in rows]

def create_processor(data: dict):
    conn = _connect()
    code = data.get('processor_code') or f"PRC-{conn.execute('SELECT COUNT(*)+1 FROM processors').fetchone()[0]:03d}"
    conn.execute("""INSERT INTO processors(processor_code,processor_name,processor_type,contact_person,email,phone,address)
        VALUES(?,?,?,?,?,?,?)""",
        (code, data['processor_name'], data.get('processor_type','Others'),
        data.get('contact_person',''), data.get('email',''), data.get('phone',''), data.get('address','')))
    conn.commit(); conn.close()

# ── Purchase Requisitions ─────────────────────────────────────────────────────
def list_prs(status=None):
    conn = _connect()
    q = "SELECT * FROM pr_headers WHERE status=? ORDER BY id DESC" if status else "SELECT * FROM pr_headers ORDER BY id DESC"
    rows = conn.execute(q, (status,) if status else ()).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        d['lines'] = [dict(l) for l in conn.execute("SELECT * FROM pr_lines WHERE pr_id=?", (d['id'],)).fetchall()]
        result.append(d)
    conn.close()
    from ..services.receive_control import enrich_pr
    return [enrich_pr(d) for d in result]

def create_pr(data: dict):
    so_ref = (data.get("so_reference") or "").strip()
    if so_ref:
        from ..services.receive_control import assert_requisition_qty_available

        for ln in data.get("lines") or []:
            assert_requisition_qty_available(so_ref, ln.get("material_code", ""), float(ln.get("required_qty") or 0))
    conn = _connect()
    num = _next_num(conn, 'pr_headers', 'pr_number', 'PR')
    conn.execute("""INSERT INTO pr_headers(pr_number,pr_date,requested_by,department,priority,status,so_reference,pr_type,source,required_by_date,notes)
        VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
        (num, data.get('pr_date') or datetime.now().strftime('%Y-%m-%d'),
        data.get('requested_by') or '', data.get('department') or 'Production',
        data.get('priority') or 'Normal', 'Pending Approval',
        data.get('so_reference') or '',
        data.get('pr_type') or 'Purchase',
        data.get('source') or 'Manual',
        data.get('required_by_date') or '',
        data.get('notes') or ''))
    prid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    for ln in data.get('lines', []):
        conn.execute("""INSERT INTO pr_lines(pr_id,material_code,material_name,material_type,required_qty,unit,required_by_date,purpose,remarks)
            VALUES(?,?,?,?,?,?,?,?,?)""",
            (prid, ln['material_code'], ln.get('material_name',''), ln.get('material_type','RM'),
            ln.get('required_qty',0), ln.get('unit','PCS'),
            ln.get('required_by_date', data.get('required_by_date', '')),
            ln.get('purpose',''), ln.get('remarks','')))
    conn.commit(); conn.close(); return num

def approve_pr(prid: int, approver: str, remarks: str = ''):
    conn = _connect()
    conn.execute("UPDATE pr_headers SET status='Approved',approver=?,approval_date=?,approval_remarks=? WHERE id=?",
        (approver, datetime.now().strftime('%Y-%m-%d'), remarks, prid))
    conn.commit(); conn.close()

def reject_pr(prid: int, remarks: str = ''):
    conn = _connect()
    conn.execute("UPDATE pr_headers SET status='Rejected',approval_remarks=?,approval_date=? WHERE id=?",
        (remarks, datetime.now().strftime('%Y-%m-%d'), prid))
    conn.commit(); conn.close()

def update_pr_status(prid: int, status: str):
    conn = _connect(); conn.execute("UPDATE pr_headers SET status=? WHERE id=?", (status, prid))
    conn.commit(); conn.close()

def create_pos_from_pr(pr_id: int, lines_data: list, delivery_date: str = '', payment_terms: str = 'Immediate') -> list:
    from collections import defaultdict
    by_supplier: dict = defaultdict(list)
    for ld in lines_data:
        sup_name = (ld.get('supplier_name') or '').strip()
        sup_id = ld.get('supplier_id') or None
        if not sup_name and not sup_id:
            continue
        key = (sup_id, sup_name)
        by_supplier[key].append(ld)
    if not by_supplier:
        return []
    conn = _connect()
    pr = conn.execute("SELECT * FROM pr_headers WHERE id=?", (pr_id,)).fetchone()
    if not pr:
        conn.close(); return []
    pr = dict(pr)
    so_ref = (pr.get("so_reference") or "").strip()
    if so_ref:
        from ..services.receive_control import assert_requisition_qty_available

        for ld in lines_data:
            assert_requisition_qty_available(
                so_ref,
                ld.get("material_code", ""),
                float(ld.get("qty") or 0),
                exclude_pr_id=int(pr_id),
            )
    po_numbers = []
    for (sup_id, sup_name), lines in by_supplier.items():
        num = _next_num(conn, 'po_headers', 'po_number', 'PO')
        subtotal = sum(l.get('qty', 0) * l.get('rate', 0) for l in lines)
        gst = sum(l.get('qty', 0) * l.get('rate', 0) * (l.get('gst_pct') or 0) / 100 for l in lines)
        conn.execute("""INSERT INTO po_headers(po_number,po_date,supplier_id,supplier_name,currency,payment_terms,
            delivery_date,pr_reference,so_reference,status,subtotal,gst_amount,total,remarks)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (num, datetime.now().strftime('%Y-%m-%d'), sup_id, sup_name, 'INR',
            payment_terms or 'Immediate', delivery_date or '',
            pr['pr_number'], pr.get('so_reference') or '',
            'Draft', subtotal, gst, subtotal + gst, ''))
        poid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        for ln in lines:
            qty = ln.get('qty', 0); rate = ln.get('rate', 0)
            conn.execute("""INSERT INTO po_lines(po_id,material_code,material_name,material_type,po_qty,unit,rate,gst_pct,amount)
                VALUES(?,?,?,?,?,?,?,?,?)""",
                (poid, ln['material_code'], ln.get('material_name', ''), ln.get('material_type', 'RM'),
                qty, ln.get('unit', 'PCS'), rate, ln.get('gst_pct', 0), qty * rate))
            conn.execute("UPDATE pr_lines SET po_qty = po_qty + ? WHERE pr_id=? AND material_code=?",
                (qty, pr_id, ln['material_code']))
        po_numbers.append(num)
        _ensure_grey_trackers(
            num, lines,
            supplier_name=sup_name or pr.get("supplier_name", ""),
            so_reference=pr.get("so_reference", "") or "",
            delivery_location=pr.get("delivery_location", "") or "",
        )
        try:
            from ..db import document_audit_db as _audit

            _audit.enroll_document(
                "PO",
                int(poid),
                doc_number=num,
                module="purchase",
                so_reference=pr.get("so_reference") or "",
                party_name=sup_name or "",
                doc_date=datetime.now().strftime("%Y-%m-%d"),
            )
        except Exception:
            pass
    all_lines = conn.execute("SELECT required_qty, po_qty FROM pr_lines WHERE pr_id=?", (pr_id,)).fetchall()
    all_covered = all((l['po_qty'] or 0) >= (l['required_qty'] or 0) for l in all_lines)
    conn.execute("UPDATE pr_headers SET status=? WHERE id=?", ('PO Created' if all_covered else 'Partial PO', pr_id))
    conn.commit()
    conn.close()
    from ..services.receive_control import refresh_pr_conversion

    refresh_pr_conversion(pr.get("pr_number") or "")
    if so_ref:
        from ..db.production_db import record_mrp_po_commitment

        po_lines = [
            {"material_code": ld.get("material_code"), "material_name": ld.get("material_name", ""), "po_qty": ld.get("qty", 0), "unit": ld.get("unit", "PCS")}
            for ld in lines_data
        ]
        record_mrp_po_commitment(so_ref, po_lines)
    return po_numbers

# ── Purchase Orders ───────────────────────────────────────────────────────────
def list_pos(status=None):
    conn = _connect()
    q = "SELECT * FROM po_headers WHERE status=? ORDER BY id DESC" if status else "SELECT * FROM po_headers ORDER BY id DESC"
    rows = conn.execute(q, (status,) if status else ()).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        d['lines'] = [dict(l) for l in conn.execute("SELECT * FROM po_lines WHERE po_id=?", (d['id'],)).fetchall()]
        result.append(d)
    conn.close()
    try:
        from ..db.document_audit_db import is_verified
        for d in result:
            d['accounts_verified'] = bool(is_verified('PO', int(d['id'])))
    except Exception:
        for d in result:
            d.setdefault('accounts_verified', False)
    return result


def update_po_status(poid: int, status: str):
    try:
        from ..db.document_audit_db import assert_doc_editable

        assert_doc_editable("PO", int(poid))
    except ValueError:
        raise
    except Exception:
        pass
    conn = _connect()
    prev = conn.execute("SELECT po_number, status, so_reference, pr_reference FROM po_headers WHERE id=?", (poid,)).fetchone()
    lines = [dict(r) for r in conn.execute("SELECT material_code, po_qty FROM po_lines WHERE po_id=?", (poid,)).fetchall()] if prev else []
    conn.execute("UPDATE po_headers SET status=? WHERE id=?", (status, poid))
    conn.commit(); conn.close()
    if prev and status == "Cancelled" and (prev["status"] or "") != "Cancelled":
        from ..services.receive_control import refresh_pr_conversion
        from ..db.production_db import release_mrp_po_commitment

        so_ref = (prev["so_reference"] or "").strip()
        for ln in lines:
            if so_ref:
                release_mrp_po_commitment(so_ref, ln.get("material_code") or "", float(ln.get("po_qty") or 0))
        refresh_pr_conversion(prev["pr_reference"] or "")

def create_po(data: dict):
    so_ref = (data.get("so_reference") or "").strip()
    lines = data.get("lines", [])
    pr_ref = (data.get("pr_reference") or "").strip()
    exclude_pr_id = None
    if pr_ref:
        conn = _connect()
        prow = conn.execute("SELECT id FROM pr_headers WHERE pr_number=?", (pr_ref,)).fetchone()
        conn.close()
        exclude_pr_id = int(prow["id"]) if prow else None
    if so_ref:
        from ..services.receive_control import assert_requisition_qty_available

        for ln in lines:
            assert_requisition_qty_available(
                so_ref,
                ln.get("material_code", ""),
                float(ln.get("po_qty") or 0),
                exclude_pr_id=exclude_pr_id,
            )
    conn = _connect()
    num = _next_num(conn, 'po_headers', 'po_number', 'PO')

    def _line_amount(l: dict) -> float:
        amt = l.get('amount')
        if amt in (None, '', 0, 0.0):
            return float(l.get('po_qty') or 0) * float(l.get('rate') or 0)
        return float(amt)

    subtotal = sum(_line_amount(l) for l in lines)
    gst = sum(_line_amount(l) * float(l.get('gst_pct') or 0) / 100 for l in lines)
    conn.execute("""INSERT INTO po_headers(po_number,po_date,supplier_id,supplier_name,currency,payment_terms,
        delivery_location,delivery_date,pr_reference,so_reference,status,subtotal,gst_amount,total,remarks,
        bill_to_name,bill_to_address,bill_to_gst,ship_to_name,ship_to_address,ship_to_contact,ship_to_phone,ship_to_gst)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (num, data.get('po_date') or datetime.now().strftime('%Y-%m-%d'),
        data.get('supplier_id'), data.get('supplier_name') or '',
        data.get('currency') or 'INR', data.get('payment_terms') or '',
        data.get('delivery_location') or '', data.get('delivery_date') or '',
        data.get('pr_reference') or '', data.get('so_reference') or '',
        'Draft', subtotal, gst, subtotal+gst, data.get('remarks') or '',
        data.get('bill_to_name') or '', data.get('bill_to_address') or '',
        data.get('bill_to_gst') or '', data.get('ship_to_name') or '',
        data.get('ship_to_address') or '', data.get('ship_to_contact') or '',
        data.get('ship_to_phone') or '', data.get('ship_to_gst') or ''))
    poid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    for ln in lines:
        amt = _line_amount(ln)
        conn.execute("""INSERT INTO po_lines(po_id,material_code,material_name,material_type,po_qty,unit,rate,gst_pct,amount,remarks)
            VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (poid, ln['material_code'], ln.get('material_name',''), ln.get('material_type','RM'),
            ln.get('po_qty',0), ln.get('unit','PCS'), ln.get('rate',0), ln.get('gst_pct',0), amt, ln.get('remarks','')))
    _ensure_grey_trackers(
        num, lines,
        supplier_name=data.get("supplier_name", "") or "",
        so_reference=data.get("so_reference", "") or "",
        delivery_location=data.get("delivery_location", "") or "",
    )
    conn.commit()
    conn.close()
    if so_ref:
        from ..db.production_db import record_mrp_po_commitment

        record_mrp_po_commitment(so_ref, lines, doc_ref=num)
    if data.get("pr_reference"):
        from ..services.receive_control import refresh_pr_conversion

        refresh_pr_conversion(str(data.get("pr_reference") or ""))
    try:
        from ..db import document_audit_db as _audit

        _audit.enroll_document(
            "PO",
            int(poid),
            doc_number=num,
            module="purchase",
            so_reference=data.get("so_reference") or "",
            party_name=data.get("supplier_name") or "",
            doc_date=data.get("po_date") or "",
        )
    except Exception:
        pass
    return num

def update_po(poid: int, data: dict):
    try:
        from ..db.document_audit_db import assert_doc_editable, record_edit_event

        assert_doc_editable("PO", int(poid))
    except ValueError:
        raise
    except Exception:
        pass
    conn = _connect()
    allowed = [
        'supplier_id', 'supplier_name', 'payment_terms', 'delivery_location', 'delivery_date',
        'so_reference', 'remarks', 'bill_to_name', 'bill_to_address', 'bill_to_gst',
        'ship_to_name', 'ship_to_address', 'ship_to_contact', 'ship_to_phone', 'ship_to_gst',
    ]
    sets = ', '.join(f"{k}=?" for k in data if k in allowed)
    vals = [data[k] for k in data if k in allowed]
    if sets:
        conn.execute(f"UPDATE po_headers SET {sets} WHERE id=? AND status='Draft'", vals + [poid])
    if 'lines' in data:
        conn.execute("DELETE FROM po_lines WHERE po_id=?", (poid,))
        subtotal = 0; gst_total = 0
        for ln in data['lines']:
            qty = ln.get('po_qty', 0); rate = ln.get('rate', 0)
            amt = qty * rate; gst = amt * (ln.get('gst_pct', 0) / 100)
            subtotal += amt; gst_total += gst
            conn.execute("""INSERT INTO po_lines(po_id,material_code,material_name,material_type,po_qty,unit,rate,gst_pct,amount,remarks)
                VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (poid, ln['material_code'], ln.get('material_name',''), ln.get('material_type','RM'),
                qty, ln.get('unit','PCS'), rate, ln.get('gst_pct',0), amt, ln.get('remarks','')))
        conn.execute("UPDATE po_headers SET subtotal=?,gst_amount=?,total=? WHERE id=?",
            (subtotal, gst_total, subtotal + gst_total, poid))
    conn.commit(); conn.close()
    try:
        from ..db.document_audit_db import record_edit_event

        record_edit_event("PO", int(poid), detail="update_po")
    except Exception:
        pass

def mark_pr_lines_ordered(pr_id: int, updates: list):
    conn = _connect()
    pr = conn.execute("SELECT pr_number FROM pr_headers WHERE id=?", (pr_id,)).fetchone()
    conn.close()
    if pr:
        from ..services.receive_control import refresh_pr_conversion

        refresh_pr_conversion(pr["pr_number"] or "")

# ── Job Work Orders ───────────────────────────────────────────────────────────
def list_jwos(status=None):
    conn = _connect()
    if status == "Issue Pending":
        q = "SELECT * FROM jwo_headers WHERE status IN ('Issue Pending','Draft') ORDER BY id DESC"
        status = None
    else:
        q = "SELECT * FROM jwo_headers WHERE status=? ORDER BY id DESC" if status else "SELECT * FROM jwo_headers ORDER BY id DESC"
    rows = conn.execute(q, (status,) if status else ()).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        d['lines'] = [dict(l) for l in conn.execute("SELECT * FROM jwo_lines WHERE jwo_id=?", (d['id'],)).fetchall()]
        result.append(d)
    conn.close(); return result


# ── BOM resolver for JWO input materials ──────────────────────────────────────
def _resolve_jwo_input_from_bom(output_material: str, output_qty: float) -> dict | None:
    """Look up the default BOM for ``output_material`` (an SFG/finished item)
    and return the primary issuable input the processor receives.

    Used inside ``create_jwo`` / ``update_jwo`` whenever the UI submits a line
    with ``input_material`` empty or equal to ``output_material`` — the legacy
    "From MRP/PR" wizard set both to the SFG code because at the PR stage we
    only know the output. The correct issuable is the grey fabric / RM that
    feeds the SFG, which is recorded on the BOM.

    Preference order for inputs:
      1. Component item with ``item_type`` mapped to Grey Fabric (GF / Greige).
      2. First non-service BOM line (``RM`` / fabric / accessory).

    Returns a dict ``{input_material, input_qty, input_unit}`` or ``None`` when
    no BOM exists. ``input_qty`` is the BOM ratio (× shrinkage/wastage) scaled
    by ``output_qty`` so the processor receives the right quantity.
    """
    code = (output_material or "").strip()
    if not code:
        return None
    path = _item_db_path()
    if not os.path.exists(path):
        return None
    try:
        ic = sqlite3.connect(path)
        ic.row_factory = sqlite3.Row
        row = ic.execute(
            "SELECT id FROM items WHERE item_code=? LIMIT 1", (code,)
        ).fetchone()
        if not row:
            ic.close()
            return None
        item_id = int(row["id"])
        bom = ic.execute(
            "SELECT id FROM bom_headers WHERE item_id=? AND is_default=1 LIMIT 1",
            (item_id,),
        ).fetchone() or ic.execute(
            "SELECT id FROM bom_headers WHERE item_id=? LIMIT 1", (item_id,)
        ).fetchone()
        if not bom:
            ic.close()
            return None
        lines = ic.execute(
            "SELECT * FROM bom_lines WHERE bom_id=?", (int(bom["id"]),)
        ).fetchall()
        # Resolve each BOM line's component item info so we can prefer GF.
        candidates: list[dict] = []
        for ln in lines:
            ld = dict(ln)
            ctype = str(ld.get("component_type") or "RM").upper()
            if ctype in ("SVC", "SERVICE", "PROCESS"):
                continue
            comp_id = ld.get("component_item_id")
            comp_code = ""
            comp_unit = ld.get("unit") or "MTR"
            comp_type_name = ""
            comp_type_code = ""
            if comp_id:
                cr = ic.execute(
                    "SELECT i.item_code, i.uom AS unit, t.name AS type_name, t.code AS type_code "
                    "FROM items i JOIN item_types t ON t.id = i.item_type_id WHERE i.id=?",
                    (int(comp_id),),
                ).fetchone()
                if cr:
                    comp_code = cr["item_code"] or ""
                    comp_unit = cr["unit"] or comp_unit
                    comp_type_name = str(cr["type_name"] or "").strip().lower()
                    comp_type_code = str(cr["type_code"] or "").strip().upper()
            if not comp_code:
                raw = str(ld.get("component_name") or "")
                comp_code = raw.split(" — ")[0].strip() if " — " in raw else raw
            if not comp_code or comp_code == code:
                continue
            bom_qty = float(ld.get("quantity") or 0)
            shrink = float(ld.get("shrinkage_pct") or 0) / 100.0
            waste = float(ld.get("wastage_pct") or 0) / 100.0
            try:
                out_qty = float(output_qty or 0)
            except (TypeError, ValueError):
                out_qty = 0.0
            adj_qty = round(bom_qty * (1.0 + shrink + waste) * out_qty, 3)
            candidates.append({
                "input_material": comp_code,
                "input_qty": adj_qty,
                "input_unit": comp_unit or "MTR",
                "_grey": comp_type_name in _GREY_ITEM_TYPE_NAMES
                        or comp_type_code in _GREY_ITEM_TYPE_CODES
                        or ctype in {"GF", "GREY", "GREIGE", "GREY FABRIC"},
                "_qty_sort": adj_qty,
            })
        ic.close()
    except Exception:
        return None
    if not candidates:
        return None
    # Prefer grey-fabric input (the issuable to the printer); else largest qty.
    candidates.sort(key=lambda c: (not c["_grey"], -c["_qty_sort"]))
    pick = candidates[0]
    return {
        "input_material": pick["input_material"],
        "input_qty": pick["input_qty"],
        "input_unit": pick["input_unit"],
    }


def _patch_jwo_line_with_bom(line: dict) -> dict:
    """If a JWO line has the legacy ``input == output`` placeholder (or no
    input), fill ``input_material`` / ``input_qty`` / ``input_unit`` from the
    default BOM of ``output_material``. Returns the same dict for chaining.
    """
    if not isinstance(line, dict):
        return line
    inp = str(line.get("input_material") or "").strip()
    out = str(line.get("output_material") or "").strip()
    if not out:
        return line
    needs_resolve = (not inp) or (inp == out)
    if not needs_resolve:
        return line
    out_qty = line.get("output_qty", 0) or 0
    resolved = _resolve_jwo_input_from_bom(out, float(out_qty))
    if not resolved:
        return line
    line["input_material"] = resolved["input_material"]
    # Preserve a non-default input_qty (e.g. operator wanted to issue more grey
    # to absorb shrinkage manually); otherwise fall back to the BOM-derived qty.
    cur_qty = float(line.get("input_qty") or 0)
    if cur_qty <= 0 or abs(cur_qty - float(out_qty)) < 1e-6:
        line["input_qty"] = resolved["input_qty"]
    if not line.get("input_unit"):
        line["input_unit"] = resolved["input_unit"]
    return line


def create_jwo(data: dict):
    so_ref = (data.get("so_reference") or "").strip()
    pr_ref = (data.get("pr_reference") or "").strip()
    exclude_pr_id = None
    if pr_ref:
        conn = _connect()
        prow = conn.execute("SELECT id FROM pr_headers WHERE pr_number=?", (pr_ref,)).fetchone()
        conn.close()
        exclude_pr_id = int(prow["id"]) if prow else None
    if so_ref:
        from ..services.receive_control import assert_requisition_qty_available

        for ln in data.get("lines") or []:
            assert_requisition_qty_available(
                so_ref,
                ln.get("output_material") or "",
                float(ln.get("output_qty") or 0),
                exclude_pr_id=exclude_pr_id,
            )
    conn = _connect()
    num = _next_num(conn, 'jwo_headers', 'jwo_number', 'JWO')
    lines = data.get('lines', [])
    total = sum((l.get('amount') if l.get('amount') is not None else l.get('output_qty',0)*l.get('rate',0)) for l in lines)
    conn.execute("""INSERT INTO jwo_headers(jwo_number,jwo_date,processor_id,processor_name,pr_reference,so_reference,
        expected_return_date,status,total,remarks,issued_by) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
        (num, data.get('jwo_date') or datetime.now().strftime('%Y-%m-%d'),
        data.get('processor_id'), data.get('processor_name') or '',
        data.get('pr_reference') or '', data.get('so_reference') or '',
        data.get('expected_return_date') or '', 'Draft', total,
        data.get('remarks') or '', data.get('issued_by') or ''))
    jwoid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    for ln in lines:
        _patch_jwo_line_with_bom(ln)
        amt = ln.get('amount') if ln.get('amount') is not None else ln.get('output_qty',0)*ln.get('rate',0)
        conn.execute("""INSERT INTO jwo_lines(jwo_id,input_material,input_qty,input_unit,output_material,output_qty,output_unit,process_type,rate,amount,remarks,
            original_input_qty,original_output_qty)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (jwoid, ln['input_material'], ln.get('input_qty',0), ln.get('input_unit','MTR'),
            ln['output_material'], ln.get('output_qty',0), ln.get('output_unit','MTR'),
            ln.get('process_type','Printing'), ln.get('rate',0), amt, ln.get('remarks',''),
            ln.get('input_qty',0), ln.get('output_qty',0)))
    if lines:
        try:
            import os as _os
            _grey_db = _os.environ.get("GREY_DB_PATH",
                _os.path.join(_os.path.dirname(__file__), "..", "grey.db"))
            gconn = sqlite3.connect(_grey_db)
            gconn.row_factory = sqlite3.Row
            so_ref = data.get('so_reference','')
            for ln in lines:
                input_mat = ln.get('input_material','')
                tracker = gconn.execute("""
                    SELECT id, material_code, material_name FROM grey_tracker
                    WHERE material_code=? AND (so_reference=? OR so_reference='')
                    AND status NOT IN ('Closed','QC Done','Return to Vendor')
                    ORDER BY id DESC LIMIT 1""",
                    (input_mat, so_ref)).fetchone()
                if tracker:
                    gconn.execute("""UPDATE grey_tracker SET job_work_order_no=?, status=?, updated_at=? WHERE id=?""",
                        (num, 'Job Work Ordered', datetime.now().strftime('%Y-%m-%d %H:%M:%S'), tracker['id']))
            gconn.commit(); gconn.close()
        except Exception: pass
    line_snapshots = [
        dict(ln)
        for ln in conn.execute("SELECT * FROM jwo_lines WHERE jwo_id=?", (jwoid,)).fetchall()
    ]
    jwo_header = dict(conn.execute("SELECT * FROM jwo_headers WHERE id=?", (jwoid,)).fetchone())
    conn.commit()
    conn.close()
    try:
        from ..services.jwo_min_notes import create_min_for_jwo

        create_min_for_jwo(jwoid, num, jwo_header, line_snapshots)
    except Exception:
        pass
    try:
        from ..db import document_audit_db as _audit

        _audit.enroll_document(
            "JWO",
            int(jwoid),
            doc_number=num,
            module="purchase",
            so_reference=(jwo_header.get("so_reference") or ""),
            party_name=(jwo_header.get("processor_name") or ""),
            doc_date=(jwo_header.get("jwo_date") or ""),
            process_name="Printing",
        )
    except Exception:
        pass
    if so_ref:
        from ..db.production_db import record_mrp_jo_commitment

        for ln in lines:
            record_mrp_jo_commitment(so_ref, ln.get("output_material") or "", float(ln.get("output_qty") or 0))
    if pr_ref:
        from ..services.receive_control import refresh_pr_conversion

        refresh_pr_conversion(pr_ref)
    return num

def sync_jwo_status(conn, jwo_id: int) -> str:
    """Set the Job Order status from the confirmed issue and the printed receipt.

    Draft stays Draft until grey is confirmed, so the order can still be edited.
    The reports show that Draft as Issue Pending. Cancelled is left alone.
    A short closure (Closed) stays Closed until the expected print is fully received.
    """
    row = conn.execute("SELECT * FROM jwo_headers WHERE id=?", (int(jwo_id),)).fetchone()
    if not row:
        return ""
    current = (row["status"] or "").strip()
    if current == "Cancelled":
        return current
    lines = [dict(r) for r in conn.execute("SELECT * FROM jwo_lines WHERE jwo_id=?", (int(jwo_id),))]
    if not lines:
        return current
    has_advance = any(c[1] == "advance_qty" for c in conn.execute("PRAGMA table_info(min_lines)"))
    adv = "COALESCE(ml.advance_qty,0)" if has_advance else "0"
    issued_rows = [dict(r) for r in conn.execute(
        f"""SELECT COALESCE(ml.output_material,'') AS output_material,
                   COALESCE(ml.material_code,'') AS material_code,
                   COALESCE(ml.issue_qty,0) AS issue_qty,
                   {adv} AS advance_qty
            FROM min_lines ml
            JOIN material_issue_notes m ON m.id = ml.min_id
            WHERE m.status IN ('Confirmed','Issued')
              AND (m.jwo_id=? OR m.jwo_reference=?)""",
        (int(jwo_id), row["jwo_number"]),
    )]
    received = {
        (r["material_code"] or ""): float(r["qty"] or 0)
        for r in conn.execute(
            """SELECT gl.material_code AS material_code,
                      SUM(COALESCE(gl.accepted_qty,0)) AS qty
               FROM grn_lines gl
               JOIN grn_headers gh ON gh.id = gl.grn_id
               WHERE gh.grn_type='JWO Receipt' AND gh.reference_number=?
                 AND COALESCE(gh.status,'') NOT IN ('Cancelled','Rejected')
               GROUP BY gl.material_code""",
            (row["jwo_number"],),
        )
    }
    any_issued = False
    full_issue = True
    any_recv = False
    full_recv = True
    has_need = False
    for ln in lines:
        req = float(ln.get("input_qty") or 0)
        out_code = (ln.get("output_material") or "").strip()
        grey = (ln.get("input_material") or "").strip()
        got = 0.0
        for iss in issued_rows:
            om = (iss.get("output_material") or "").strip()
            mc = (iss.get("material_code") or "").strip()
            qty = max(0.0, float(iss.get("issue_qty") or 0) - float(iss.get("advance_qty") or 0))
            if om and om == out_code:
                got += qty
            elif not om and mc == grey and len(lines) == 1:
                got += qty
        if got > 0.05:
            any_issued = True
        if req > 0.05:
            has_need = True
            if got + 0.05 < req:
                full_issue = False
        rec = float(received.get(out_code, 0))
        exp = float(ln.get("expected_output_qty") or ln.get("output_qty") or 0)
        if rec > 0.05:
            any_recv = True
        if exp > 0.05 and rec + 0.05 < exp:
            full_recv = False
    if not has_need:
        full_issue = any_issued
    if any_recv and full_recv:
        target = "Completed"
    elif any_recv:
        target = "Partially Received"
    elif any_issued and full_issue:
        target = "Issued to Processor"
    elif any_issued:
        target = "Partially Issued"
    else:
        target = "Draft"
    if current == "Closed" and target != "Completed":
        return current
    if target != current:
        conn.execute("UPDATE jwo_headers SET status=? WHERE id=?", (target, int(jwo_id)))
    return target


def refresh_jwo_status(jwo_id: int) -> str:
    conn = _connect()
    try:
        status = sync_jwo_status(conn, int(jwo_id))
        conn.commit()
        return status
    finally:
        conn.close()


def refresh_open_jwo_statuses() -> int:
    """Bring existing Job Orders in line with their issue and receipt. Cancelled orders are skipped."""
    conn = _connect()
    try:
        ids = [int(r[0]) for r in conn.execute(
            "SELECT id FROM jwo_headers WHERE COALESCE(status,'') != 'Cancelled'"
        )]
        for jid in ids:
            sync_jwo_status(conn, jid)
        conn.commit()
        return len(ids)
    finally:
        conn.close()


def update_jwo_status(jwoid: int, status: str):
    new = (status or "").strip()
    if new in ("Cancelled", "Closed"):
        try:
            from .document_audit_db import assert_doc_editable, dependency_blockers

            assert_doc_editable("JWO", int(jwoid))
            if new == "Cancelled":
                blockers = list(dependency_blockers("JWO", int(jwoid)))
                conn = _connect()
                confirmed = conn.execute(
                    """SELECT COUNT(*) FROM material_issue_notes
                       WHERE jwo_id=? AND status IN ('Confirmed','Issued')""",
                    (int(jwoid),),
                ).fetchone()[0]
                conn.close()
                if int(confirmed or 0) > 0:
                    blockers.append("a Material Issue is confirmed — cancel that issue before cancelling the Job Order")
                if blockers:
                    raise ValueError("Cannot cancel this Job Order: " + "; ".join(blockers))
        except ValueError:
            raise
        except Exception:
            pass
    conn = _connect()
    prev = conn.execute("SELECT jwo_number, status, so_reference, pr_reference FROM jwo_headers WHERE id=?", (jwoid,)).fetchone()
    lines = [dict(r) for r in conn.execute("SELECT output_material, output_qty FROM jwo_lines WHERE jwo_id=?", (jwoid,)).fetchall()] if prev else []
    conn.execute("UPDATE jwo_headers SET status=? WHERE id=?", (new, jwoid))
    conn.commit()
    conn.close()
    if prev and new == "Cancelled" and (prev["status"] or "") != "Cancelled":
        from ..services.receive_control import refresh_pr_conversion
        from ..db.production_db import release_mrp_jo_commitment

        so_ref = (prev["so_reference"] or "").strip()
        for ln in lines:
            if so_ref:
                release_mrp_jo_commitment(so_ref, ln.get("output_material") or "", float(ln.get("output_qty") or 0))
        refresh_pr_conversion(prev["pr_reference"] or "")


def _ensure_jwo_cancel_audit(conn) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS jwo_cancel_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            jwo_id INTEGER,
            jwo_number TEXT DEFAULT '',
            reason TEXT DEFAULT '',
            actor TEXT DEFAULT '',
            material_returned INTEGER DEFAULT 0,
            receipts_reversed INTEGER DEFAULT 0,
            detail TEXT DEFAULT '',
            created_at TEXT DEFAULT (datetime('now'))
        )"""
    )


def cancel_duplicate_jwo(
    jwoid: int,
    *,
    reason: str,
    actor: str = "",
    material_returned: bool = False,
    reverse_receipts: bool = False,
) -> dict:
    """Cancel a duplicate Job Order and reverse its MIN / GRN without touching other orders."""
    reason = (reason or "").strip()
    if not reason:
        raise ValueError("A cancellation reason is required")
    conn = _connect()
    try:
        _ensure_jwo_cancel_audit(conn)
        jwo = conn.execute("SELECT * FROM jwo_headers WHERE id=?", (int(jwoid),)).fetchone()
        if not jwo:
            raise ValueError("Job Order not found")
        if (jwo["status"] or "") == "Cancelled":
            raise ValueError("This Job Order is already cancelled")
        mins = [dict(r) for r in conn.execute(
            """SELECT * FROM material_issue_notes
               WHERE jwo_id=? OR jwo_reference=?""",
            (int(jwoid), jwo["jwo_number"]),
        ).fetchall()]
        grns = [dict(r) for r in conn.execute(
            """SELECT * FROM grn_headers
               WHERE grn_type='JWO Receipt' AND reference_number=?
                 AND IFNULL(status,'') NOT IN ('Cancelled','Rejected')""",
            (jwo["jwo_number"],),
        ).fetchall()]
        conn.commit()
    finally:
        conn.close()

    confirmed_mins = [m for m in mins if (m.get("status") or "") in ("Confirmed", "Issued")]
    if confirmed_mins and not material_returned:
        raise ValueError(
            "A Material Issue is confirmed on this Job Order. "
            "Confirm that the grey fabric was not issued, or that it has been returned, before stock is restored."
        )
    if grns and not reverse_receipts:
        names = ", ".join(g.get("grn_number") or str(g["id"]) for g in grns[:5])
        raise ValueError(
            f"Receipt {names} is already posted against this Job Order. "
            "Confirm reversal of those receipts before cancelling."
        )

    reversed_grns = []
    if reverse_receipts:
        for grn in grns:
            update_grn_status(int(grn["id"]), "Cancelled")
            reversed_grns.append(grn.get("grn_number") or str(grn["id"]))

    reversed_mins = []
    for note in mins:
        status = note.get("status") or ""
        if status == "Cancelled":
            continue
        update_min_status(int(note["id"]), "Cancelled")
        reversed_mins.append(note.get("min_number") or str(note["id"]))

    update_jwo_status(int(jwoid), "Cancelled")

    detail = {
        "reversed_mins": reversed_mins,
        "reversed_grns": reversed_grns,
        "material_returned": bool(material_returned),
        "receipts_reversed": bool(reverse_receipts),
    }
    conn = _connect()
    try:
        _ensure_jwo_cancel_audit(conn)
        conn.execute(
            """INSERT INTO jwo_cancel_audit(
                jwo_id, jwo_number, reason, actor, material_returned, receipts_reversed, detail)
               VALUES(?,?,?,?,?,?,?)""",
            (
                int(jwoid), jwo["jwo_number"], reason, actor or "",
                1 if material_returned else 0, 1 if reverse_receipts else 0,
                __import__("json").dumps(detail),
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return {
        "ok": True,
        "jwo_number": jwo["jwo_number"],
        "status": "Cancelled",
        "reason": reason,
        **detail,
    }


def list_jwo_cancel_audit(jwoid: int) -> list[dict]:
    conn = _connect()
    try:
        _ensure_jwo_cancel_audit(conn)
        rows = conn.execute(
            "SELECT * FROM jwo_cancel_audit WHERE jwo_id=? ORDER BY id", (int(jwoid),)
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()

def update_jwo(jwoid: int, data: dict):
    try:
        from ..db.document_audit_db import assert_doc_editable

        assert_doc_editable("JWO", int(jwoid))
    except ValueError:
        raise
    except Exception:
        pass
    conn = _connect()
    allowed = ['processor_id','processor_name','pr_reference','so_reference','expected_return_date','remarks','issued_by']
    sets = ', '.join(f"{k}=?" for k in data if k in allowed)
    vals = [data[k] for k in data if k in allowed]
    if sets:
        conn.execute(f"UPDATE jwo_headers SET {sets} WHERE id=? AND status='Draft'", vals + [jwoid])
    revisions: list[dict] = []
    if 'lines' in data:
        from ..services.jwo_issue_variance import carry_jwo_line_variance

        old_lines = [dict(r) for r in conn.execute("SELECT * FROM jwo_lines WHERE jwo_id=?", (jwoid,)).fetchall()]
        old_by_out = {str(o['output_material'] or '').strip(): o for o in old_lines}
        for ln in data['lines']:
            _patch_jwo_line_with_bom(ln)
        try:
            prepared = [
                carry_jwo_line_variance(ln, old_by_out.get(str(ln.get('output_material') or '').strip()))
                for ln in data['lines']
            ]
            min_row = conn.execute(
                "SELECT status FROM material_issue_notes WHERE jwo_id=? ORDER BY id DESC LIMIT 1", (jwoid,)
            ).fetchone()
        except ValueError:
            conn.close()
            raise
        if min_row and str(min_row['status'] or '') == 'Confirmed':
            def _qty_key(rows):
                return sorted(
                    (str(r.get('output_material') or '').strip(), round(float(r.get('output_qty') or 0), 3),
                     round(float(r.get('input_qty') or 0), 3))
                    for r in rows
                )
            if _qty_key(old_lines) != _qty_key(prepared):
                conn.close()
                raise ValueError(
                    "Material Issue is confirmed — quantities can't be edited directly. "
                    "Use Issue Qty Correction on the Material Issue Note."
                )
        conn.execute("DELETE FROM jwo_lines WHERE jwo_id=?", (jwoid,))
        total = 0
        for ln in prepared:
            out_qty = ln.get('output_qty', 0); rate = ln.get('rate', 0)
            amt = out_qty * rate if ln.get('_revised') or ln.get('amount') is None else ln.get('amount')
            total += amt
            conn.execute("""INSERT INTO jwo_lines(jwo_id,input_material,input_qty,input_unit,
                output_material,output_qty,output_unit,process_type,rate,amount,remarks,
                original_input_qty,original_output_qty,variance_reason,variance_remarks)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (jwoid, ln['input_material'], ln.get('input_qty',0), ln.get('input_unit','MTR'),
                ln['output_material'], out_qty, ln.get('output_unit','MTR'),
                ln.get('process_type','Printing'), rate, amt, ln.get('remarks',''),
                ln.get('original_input_qty'), ln.get('original_output_qty'),
                ln.get('variance_reason') or '', ln.get('variance_remarks') or ''))
            if ln.get('_revised'):
                revisions.append(ln)
        conn.execute("UPDATE jwo_headers SET total=? WHERE id=?", (total, jwoid))
    jwo_header = dict(conn.execute("SELECT * FROM jwo_headers WHERE id=?", (jwoid,)).fetchone())
    jwo_num = jwo_header.get("jwo_number", "")
    line_snapshots = [
        dict(l) for l in conn.execute("SELECT * FROM jwo_lines WHERE jwo_id=?", (jwoid,)).fetchall()
    ]
    conn.commit()
    conn.close()
    if line_snapshots:
        try:
            from ..services.jwo_min_notes import create_min_for_jwo

            create_min_for_jwo(jwoid, jwo_num, jwo_header, line_snapshots)
        except Exception:
            pass
    if revisions:
        try:
            from ..services.jwo_issue_variance import log_jwo_form_revisions

            log_jwo_form_revisions(jwoid, jwo_num, revisions, user_name=str(data.get('user_name') or data.get('issued_by') or ''))
        except Exception:
            pass
    return

# ── GRN quantity control ──────────────────────────────────────────────────────

def _grn_accepted_for_po_line(conn, po_number: str, material_code: str, exclude_grn_id: int | None = None) -> float:
    sql = """SELECT COALESCE(SUM(gl.accepted_qty),0) FROM grn_lines gl
        JOIN grn_headers gh ON gh.id = gl.grn_id
        WHERE gh.reference_number=? AND gl.material_code=?
        AND gh.grn_type='PO Receipt' AND gh.status NOT IN ('Cancelled','Rejected')"""
    params: list = [po_number, material_code]
    if exclude_grn_id:
        sql += " AND gh.id != ?"
        params.append(exclude_grn_id)
    row = conn.execute(sql, params).fetchone()
    return float(row[0] if row else 0)


def _grn_accepted_for_jwo_line(conn, jwo_number: str, output_material: str, exclude_grn_id: int | None = None) -> float:
    sql = """SELECT COALESCE(SUM(gl.accepted_qty),0) FROM grn_lines gl
        JOIN grn_headers gh ON gh.id = gl.grn_id
        WHERE gh.reference_number=? AND gl.material_code=?
        AND gh.grn_type='JWO Receipt' AND gh.status NOT IN ('Cancelled','Rejected')"""
    params: list = [jwo_number, output_material]
    if exclude_grn_id:
        sql += " AND gh.id != ?"
        params.append(exclude_grn_id)
    row = conn.execute(sql, params).fetchone()
    return float(row[0] if row else 0)


def _validate_jwo_grn(conn, jwo_number: str, lines: list, exclude_grn_id: int | None = None) -> None:
    from ..services.document_qty_control import tolerance_pct, validate_receive_qty

    jwo = conn.execute("SELECT * FROM jwo_headers WHERE jwo_number=?", (jwo_number,)).fetchone()
    if not jwo:
        raise ValueError(f"JWO {jwo_number} not found")
    if (jwo["status"] or "") in ("Closed", "Cancelled"):
        raise ValueError(f"JWO {jwo_number} is {jwo['status']} — further GRN not allowed")
    jwo_lines = {}
    for r in conn.execute("SELECT * FROM jwo_lines WHERE jwo_id=?", (jwo["id"],)).fetchall():
        jwo_lines[r["output_material"]] = dict(r)
    for ln in lines or []:
        code = ln.get("material_code", "")
        if code not in jwo_lines:
            raise ValueError(f"Output material {code} is not on JWO {jwo_number}")
        jl = jwo_lines[code]
        incoming = float(ln.get("accepted_qty") or ln.get("received_qty") or 0)
        if incoming <= 0:
            raise ValueError("Receive quantity must be greater than zero")
        # Printed and dyed output may exceed the expected quantity when shrinkage
        # is lower than the BOM. The job order quantity itself is not changed.


def _maybe_close_jwo_after_grn(conn, jwo_number: str) -> None:
    jwo = conn.execute("SELECT id FROM jwo_headers WHERE jwo_number=?", (jwo_number,)).fetchone()
    if jwo:
        sync_jwo_status(conn, int(jwo["id"]))


def _reverse_grn_inventory_sync(conn, grn_id: int, grn_number: str, data: dict) -> None:
    """Undo grey / printed stock posted by this GRN."""
    row = conn.execute("SELECT inventory_posted FROM grn_headers WHERE id=?", (grn_id,)).fetchone()
    if not row or not int(row["inventory_posted"] or 0):
        return
    lines = data.get("lines", [])
    if data.get("grn_type") == "PO Receipt":
        try:
            gconn = sqlite3.connect(_grey_db_path())
            gconn.row_factory = sqlite3.Row
            ref = data.get("reference_number", "")
            for ln in lines:
                mat_code = ln.get("material_code", "")
                tracker = gconn.execute(
                    """SELECT id, material_code, material_name FROM grey_tracker
                    WHERE po_number=? AND material_code=? ORDER BY id DESC LIMIT 1""",
                    (ref, mat_code),
                ).fetchone()
                if tracker:
                    accepted = float(ln.get("accepted_qty", 0))
                    gconn.execute(
                        """UPDATE grey_tracker SET
                        factory_qty = MAX(0, COALESCE(factory_qty,0) - ?),
                        received_qty = MAX(0, COALESCE(received_qty,0) - ?),
                        updated_at = ? WHERE id=?""",
                        (accepted, accepted, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), tracker["id"]),
                    )
                    gconn.execute(
                        """INSERT INTO grey_ledger(entry_date,tracker_id,material_code,
                        material_name,transaction_type,qty,unit,from_location,to_location,reference_no,remarks)
                        VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            datetime.now().strftime("%Y-%m-%d"),
                            tracker["id"],
                            tracker["material_code"],
                            tracker["material_name"],
                            "Reverse: GRN - Factory Receipt",
                            accepted,
                            "MTR",
                            "Factory",
                            "Supplier",
                            grn_number,
                            f"GRN cancelled: {grn_number}",
                        ),
                    )
            gconn.commit()
            gconn.close()
        except Exception as e:
            _log.warning("PO GRN reverse sync error: %s", e)
    if data.get("grn_type") == "JWO Receipt":
        try:
            gconn = sqlite3.connect(_grey_db_path())
            gconn.row_factory = sqlite3.Row
            ref = data.get("reference_number", "")
            for ln in lines:
                mat_code = ln.get("material_code", "")
                accepted = float(ln.get("accepted_qty", 0))
                tracker = gconn.execute(
                    """SELECT id, material_code, material_name FROM grey_tracker
                    WHERE job_work_order_no=? OR material_code=?
                    ORDER BY id DESC LIMIT 1""",
                    (ref, mat_code),
                ).fetchone()
                if tracker:
                    gconn.execute(
                        """UPDATE grey_tracker SET
                        printed_fabric_qty = MAX(0, COALESCE(printed_fabric_qty,0) - ?),
                        updated_at=? WHERE id=?""",
                        (accepted, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), tracker["id"]),
                    )
                    gconn.execute(
                        """INSERT INTO grey_ledger(entry_date,tracker_id,material_code,
                        material_name,transaction_type,qty,unit,from_location,to_location,reference_no,remarks)
                        VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            datetime.now().strftime("%Y-%m-%d"),
                            tracker["id"],
                            tracker["material_code"],
                            tracker["material_name"],
                            "Reverse: Printed Fabric GRN",
                            accepted,
                            "MTR",
                            "Checking Warehouse",
                            "Printer",
                            grn_number,
                            f"GRN cancelled: {grn_number}",
                        ),
                    )
            gconn.commit()
            gconn.close()
        except Exception as e:
            _log.warning("JWO GRN reverse sync error: %s", e)


def _validate_po_grn(conn, po_number: str, lines: list, exclude_grn_id: int | None = None) -> bool:
    """Return True when any line is beyond the purchase excess tolerance and needs approval."""
    from ..services.receive_control import get_po_excess_tolerance_pct, po_receive_picture

    po = conn.execute("SELECT * FROM po_headers WHERE po_number=?", (po_number,)).fetchone()
    if not po:
        raise ValueError(f"PO {po_number} not found")
    if (po["status"] or "") == "Cancelled":
        raise ValueError(f"PO {po_number} is Cancelled — further GRN not allowed")
    po_lines = {
        r["material_code"]: dict(r)
        for r in conn.execute("SELECT * FROM po_lines WHERE po_id=?", (po["id"],)).fetchall()
    }
    tol = get_po_excess_tolerance_pct()
    needs_approval = False
    for ln in lines or []:
        code = ln.get("material_code", "")
        if code not in po_lines:
            raise ValueError(f"Material {code} is not on PO {po_number}")
        pl = po_lines[code]
        ordered = float(pl.get("po_qty") or 0)
        already = _grn_accepted_for_po_line(conn, po_number, code, exclude_grn_id)
        incoming = float(ln.get("accepted_qty") or ln.get("received_qty") or 0)
        if incoming <= 0:
            raise ValueError("Receive quantity must be greater than zero")
        picture = po_receive_picture(ordered, already, incoming, tol)
        if picture["needs_approval"]:
            needs_approval = True
    return needs_approval


def _apply_po_grn_accepted(conn, po_number: str, lines: list, *, subtract: bool = False) -> None:
    po = conn.execute("SELECT id, status FROM po_headers WHERE po_number=?", (po_number,)).fetchone()
    if not po:
        return
    sign = -1 if subtract else 1
    for ln in lines or []:
        code = ln.get("material_code", "")
        qty = float(ln.get("accepted_qty") or ln.get("received_qty") or 0) * sign
        conn.execute(
            "UPDATE po_lines SET grn_accepted_qty = MAX(0, COALESCE(grn_accepted_qty,0) + ?) WHERE po_id=? AND material_code=?",
            (qty, po["id"], code),
        )


def _maybe_close_po_after_grn(conn, po_number: str) -> None:
    from ..services.document_qty_control import po_should_auto_close, tolerance_pct

    po = conn.execute("SELECT * FROM po_headers WHERE po_number=?", (po_number,)).fetchone()
    if not po:
        return
    lines = conn.execute("SELECT * FROM po_lines WHERE po_id=?", (po["id"],)).fetchall()
    if not lines:
        return
    all_done = True
    has_qty_line = False
    for pl in lines:
        ordered = float(pl["po_qty"] or 0)
        if ordered <= 0:
            continue
        has_qty_line = True
        received = float(pl["grn_accepted_qty"] or 0)
        if received + 1e-6 < ordered:
            all_done = False
            break
    if all_done and has_qty_line:
        conn.execute("UPDATE po_headers SET status='Closed' WHERE id=?", (po["id"],))


def _post_grn_inventory_sync(conn, grn_id: int, grn_number: str, data: dict) -> None:
    """Grey / printed stock sync — runs once per GRN (inventory_posted guard)."""
    row = conn.execute("SELECT inventory_posted FROM grn_headers WHERE id=?", (grn_id,)).fetchone()
    if row and int(row["inventory_posted"] or 0):
        return
    lines = data.get("lines", [])
    # ── PO Receipt → Grey Tracker sync ────────────────────────────────────────
    if data.get("grn_type") == "PO Receipt":
        try:
            gconn = sqlite3.connect(_grey_db_path())
            gconn.row_factory = sqlite3.Row
            ref = data.get("reference_number", "")
            for ln in lines:
                mat_code = ln.get("material_code", "")
                tracker = gconn.execute(
                    """SELECT id, material_code, material_name FROM grey_tracker
                    WHERE po_number=? AND material_code=? ORDER BY id DESC LIMIT 1""",
                    (ref, mat_code),
                ).fetchone()
                if tracker:
                    accepted = float(ln.get("accepted_qty", 0))
                    gconn.execute(
                        """UPDATE grey_tracker SET
                        factory_qty = COALESCE(factory_qty,0) + ?,
                        received_qty = COALESCE(received_qty,0) + ?,
                        status = 'At Factory', updated_at = ? WHERE id=?""",
                        (accepted, accepted, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), tracker["id"]),
                    )
                    gconn.execute(
                        """INSERT INTO grey_ledger(entry_date,tracker_id,material_code,
                        material_name,transaction_type,qty,unit,from_location,to_location,reference_no,remarks)
                        VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            datetime.now().strftime("%Y-%m-%d"),
                            tracker["id"],
                            tracker["material_code"],
                            tracker["material_name"],
                            "GRN - Received at Factory",
                            accepted,
                            "MTR",
                            "Supplier",
                            "Factory",
                            grn_number,
                            f"GRN: {grn_number}",
                        ),
                    )
            gconn.commit()
            gconn.close()
        except Exception as e:
            _log.warning("PO GRN sync error: %s", e)

    if data.get("grn_type") == "JWO Receipt":
        try:
            gconn = sqlite3.connect(_grey_db_path())
            gconn.row_factory = sqlite3.Row
            ref = data.get("reference_number", "")
            gconn.execute(
                """CREATE TABLE IF NOT EXISTS printed_fabric_stock (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fabric_code TEXT NOT NULL, fabric_name TEXT DEFAULT '',
                printer TEXT DEFAULT '', qty REAL DEFAULT 0,
                jwo_ref TEXT DEFAULT '', grn_ref TEXT DEFAULT '',
                receive_date TEXT DEFAULT '', status TEXT DEFAULT 'Unchecked',
                created_at TEXT DEFAULT (datetime('now')))"""
            )
            for ln in lines:
                mat_code = ln.get("material_code", "")
                tracker = gconn.execute(
                    """SELECT id, material_code, material_name FROM grey_tracker
                    WHERE job_work_order_no=? OR material_code=?
                    ORDER BY id DESC LIMIT 1""",
                    (ref, mat_code),
                ).fetchone()
                if tracker:
                    gconn.execute(
                        """UPDATE grey_tracker SET
                        printed_fabric_qty = COALESCE(printed_fabric_qty,0) + ?,
                        status='Printed Fabric Received', updated_at=? WHERE id=?""",
                        (
                            float(ln.get("accepted_qty", 0)),
                            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            tracker["id"],
                        ),
                    )
                    gconn.execute(
                        """INSERT INTO grey_ledger(entry_date,tracker_id,material_code,
                        material_name,transaction_type,qty,unit,from_location,to_location,reference_no,remarks)
                        VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            datetime.now().strftime("%Y-%m-%d"),
                            tracker["id"],
                            tracker["material_code"],
                            tracker["material_name"],
                            "Printed Fabric Received",
                            float(ln.get("accepted_qty", 0)),
                            "MTR",
                            "Printer",
                            "Checking Warehouse",
                            grn_number,
                            f"GRN: {grn_number}",
                        ),
                    )
                gconn.execute(
                    """INSERT INTO printed_fabric_stock
                    (fabric_code, fabric_name, printer, qty, jwo_ref, grn_ref, receive_date)
                    VALUES (?,?,?,?,?,?,?)""",
                    (
                        ln.get("material_code", ""),
                        ln.get("material_name", ""),
                        data.get("party_name", ""),
                        float(ln.get("accepted_qty", 0)),
                        ref,
                        grn_number,
                        datetime.now().strftime("%Y-%m-%d"),
                    ),
                )
            gconn.commit()
            gconn.close()
        except Exception as e:
            _log.warning("JWO GRN sync error: %s", e)

    conn.execute("UPDATE grn_headers SET inventory_posted=1 WHERE id=?", (grn_id,))


def get_po_receive_balance(po_number: str) -> dict | None:
    from ..services.receive_control import get_po_excess_tolerance_pct, po_receive_picture

    conn = _connect()
    po = conn.execute("SELECT * FROM po_headers WHERE po_number=?", (po_number,)).fetchone()
    if not po:
        conn.close()
        return None
    tol = get_po_excess_tolerance_pct()
    lines_out = []
    for pl in conn.execute("SELECT * FROM po_lines WHERE po_id=?", (po["id"],)).fetchall():
        pl = dict(pl)
        ordered = float(pl.get("po_qty") or 0)
        accepted = _grn_accepted_for_po_line(conn, po_number, pl["material_code"])
        picture = po_receive_picture(ordered, accepted, 0, tol)
        lines_out.append({
            **pl,
            "grn_accepted_qty": accepted,
            "ordered_qty": ordered,
            "actual_received_qty": accepted,
            "excess_qty": picture["excess_qty"],
            "excess_pct": picture["excess_pct"],
            "max_receive_qty": None,
            "balance_qty": round(max(0.0, ordered - accepted), 6),
            "tolerance_pct": tol,
        })
    conn.close()
    return {
        "po_number": po_number,
        "status": po["status"],
        "lines": lines_out,
        "tolerance_pct": tol,
        "grn_blocked": (po["status"] or "") == "Cancelled",
    }


def _jwo_grey_issued(conn, jwo_id: int, jwo_number: str, output_material: str, input_material: str, line_count: int) -> float:
    has_advance = any(c[1] == "advance_qty" for c in conn.execute("PRAGMA table_info(min_lines)"))
    adv = "COALESCE(ml.advance_qty,0)" if has_advance else "0"
    rows = conn.execute(
        f"""SELECT COALESCE(ml.output_material,'') AS output_material,
                   COALESCE(ml.material_code,'') AS material_code,
                   COALESCE(ml.issue_qty,0) AS issue_qty,
                   {adv} AS advance_qty
            FROM min_lines ml
            JOIN material_issue_notes m ON m.id = ml.min_id
            WHERE m.status IN ('Confirmed','Issued')
              AND (m.jwo_id=? OR m.jwo_reference=?)""",
        (int(jwo_id), jwo_number),
    ).fetchall()
    got = 0.0
    for iss in rows:
        om = (iss["output_material"] or "").strip()
        mc = (iss["material_code"] or "").strip()
        qty = max(0.0, float(iss["issue_qty"] or 0) - float(iss["advance_qty"] or 0))
        if om and om == output_material:
            got += qty
        elif not om and mc == input_material and line_count == 1:
            got += qty
    return got


def get_jwo_receive_balance(jwo_number: str) -> dict | None:
    from ..services.receive_control import jwo_receive_picture

    conn = _connect()
    jwo = conn.execute("SELECT * FROM jwo_headers WHERE jwo_number=?", (jwo_number,)).fetchone()
    if not jwo:
        conn.close()
        return None
    jwo_lines = conn.execute("SELECT * FROM jwo_lines WHERE jwo_id=?", (jwo["id"],)).fetchall()
    lines_out = []
    for jl in jwo_lines:
        jl = dict(jl)
        code = jl["output_material"]
        expected = float(jl.get("expected_output_qty") or jl.get("output_qty") or 0)
        accepted = _grn_accepted_for_jwo_line(conn, jwo_number, code)
        issued = _jwo_grey_issued(
            conn, int(jwo["id"]), jwo_number, code, jl.get("input_material") or "", len(jwo_lines)
        )
        picture = jwo_receive_picture(expected=expected, received=accepted, grey_issued=issued)
        lines_out.append({
            "material_code": code,
            "output_material": code,
            "output_qty": float(jl.get("output_qty") or 0),
            "input_material": jl.get("input_material"),
            "grn_accepted_qty": accepted,
            "max_receive_qty": None,
            "balance_qty": round(max(0.0, expected - accepted), 6),
            "tolerance_pct": None,
            **picture,
        })
    conn.close()
    return {
        "jwo_number": jwo_number,
        "status": jwo["status"],
        "lines": lines_out,
        "grn_blocked": (jwo["status"] or "") in ("Closed", "Cancelled"),
    }


# ── GRN ───────────────────────────────────────────────────────────────────────
def list_grns(status=None):
    conn = _connect()
    q = "SELECT * FROM grn_headers WHERE status=? ORDER BY id DESC" if status else "SELECT * FROM grn_headers ORDER BY id DESC"
    rows = conn.execute(q, (status,) if status else ()).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        d['lines'] = [dict(l) for l in conn.execute("SELECT * FROM grn_lines WHERE grn_id=?", (d['id'],)).fetchall()]
        result.append(d)
    conn.close(); return result

def create_grn(data: dict):
    conn = _connect()
    lines = data.get("lines", [])
    ref = (data.get("reference_number") or "").strip()
    needs_approval = False
    if data.get("grn_type") == "PO Receipt" and ref:
        needs_approval = _validate_po_grn(conn, ref, lines)
        if needs_approval and not str(data.get("excess_reason") or "").strip():
            conn.close()
            raise ValueError("Excess beyond the purchase tolerance needs a reason before this receipt can be saved.")
    elif data.get("grn_type") == "JWO Receipt" and ref:
        _validate_jwo_grn(conn, ref, lines)
    num = _next_num(conn, "grn_headers", "grn_number", "GRN")
    total = sum(
        float(l.get("amount") or 0)
        if l.get("amount") not in (None, "")
        else float(l.get("accepted_qty") or 0) * float(l.get("rate") or 0)
        for l in lines
    )
    conn.execute(
        """INSERT INTO grn_headers(grn_number,grn_date,grn_type,reference_number,party_name,challan_no,
        invoice_no,invoice_date,vehicle_no,transporter,warehouse,so_reference,total_value,status,remarks,inventory_posted,gin_id)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,?)""",
        (
            num,
            data.get("grn_date") or datetime.now().strftime("%Y-%m-%d"),
            data.get("grn_type") or "PO Receipt",
            ref,
            data.get("party_name") or "",
            data.get("challan_no") or "",
            data.get("invoice_no") or "",
            data.get("invoice_date") or "",
            data.get("vehicle_no") or "",
            data.get("transporter") or "",
            data.get("warehouse") or "",
            data.get("so_reference") or "",
            total,
            "Pending Approval" if needs_approval else "Draft",
            data.get("remarks") or "",
            data.get("gin_id"),
        ),
    )
    grnid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    if needs_approval:
        conn.execute(
            "UPDATE grn_headers SET excess_reason=? WHERE id=?",
            (str(data.get("excess_reason") or "").strip(), grnid),
        )
    for ln in lines:
        amt = ln.get("amount", ln.get("accepted_qty", 0) * ln.get("rate", 0))
        conn.execute(
            """INSERT INTO grn_lines(grn_id,material_code,material_name,material_type,po_qty,received_qty,accepted_qty,rejected_qty,unit,rate,amount,qc_status,rejection_reason)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                grnid,
                ln["material_code"],
                ln.get("material_name", ""),
                ln.get("material_type", "RM"),
                ln.get("po_qty", 0),
                ln.get("received_qty", 0),
                ln.get("accepted_qty", 0),
                ln.get("rejected_qty", 0),
                ln.get("unit", "PCS"),
                ln.get("rate", 0),
                amt,
                ln.get("qc_status", "Pending"),
                ln.get("rejection_reason", ""),
            ),
        )
    if not needs_approval:
        if data.get("grn_type") == "PO Receipt" and ref:
            _apply_po_grn_accepted(conn, ref, lines)
            _maybe_close_po_after_grn(conn, ref)
        elif data.get("grn_type") == "JWO Receipt" and ref:
            _maybe_close_jwo_after_grn(conn, ref)
        _post_grn_inventory_sync(conn, grnid, num, data)
        grn_date = data.get("grn_date") or datetime.now().strftime("%Y-%m-%d")
        _sync_item_master_stock(
            lines,
            grn_or_min_number=num,
            entry_date=grn_date,
            direction="IN",
            qty_field="accepted_qty",
            reason="GRN Receipt",
        )
        conn.execute("UPDATE grn_headers SET item_stock_posted=1 WHERE id=?", (grnid,))
    conn.commit()
    conn.close()
    if data.get("return_id"):
        return {"grn_number": num, "grn_id": grnid}
    try:
        from ..db import document_audit_db as _audit

        _audit.enroll_document(
            "GRN",
            int(grnid),
            doc_number=num,
            module="purchase",
            so_reference=data.get("so_reference") or "",
            party_name=data.get("party_name") or "",
            doc_date=data.get("grn_date") or "",
        )
    except Exception:
        pass
    return num


def update_grn_status(grnid: int, status: str, qc_by: str = ""):
    try:
        from ..db.document_audit_db import assert_doc_editable

        # Allow verify/cancel transitions; block other status edits when Accounts-locked
        if str(status or "") not in ("Verified", "Cancelled", "Draft"):
            assert_doc_editable("GRN", int(grnid))
    except ValueError:
        raise
    except Exception:
        pass
    conn = _connect()
    hdr = conn.execute("SELECT * FROM grn_headers WHERE id=?", (grnid,)).fetchone()
    if not hdr:
        conn.close()
        return
    prev_status = hdr["status"] or ""
    if prev_status == "Pending Approval" and status in ("Verified", "Posted"):
        conn.close()
        raise ValueError("Approve the excess receipt before confirming it.")
    if prev_status == "Approved" and status in ("Verified", "Posted"):
        conn.close()
        raise ValueError("Confirm the approved excess receipt before stock is updated.")
    lines = [dict(l) for l in conn.execute("SELECT * FROM grn_lines WHERE grn_id=?", (grnid,)).fetchall()]
    ref = (hdr["reference_number"] or "").strip()
    if status in ("Cancelled", "Rejected") and prev_status not in ("Cancelled", "Rejected"):
        data = dict(hdr)
        data["lines"] = lines
        if int(hdr["inventory_posted"] or 0):
            _reverse_grn_inventory_sync(conn, grnid, hdr["grn_number"], data)
        if int(hdr["item_stock_posted"] or 0):
            _sync_item_master_stock(
                lines,
                grn_or_min_number=hdr["grn_number"],
                entry_date=hdr["grn_date"] or datetime.now().strftime("%Y-%m-%d"),
                direction="OUT",
                qty_field="accepted_qty",
                reason="Reverse: GRN Cancelled",
            )
            conn.execute("UPDATE grn_headers SET item_stock_posted=0 WHERE id=?", (grnid,))
        if hdr["grn_type"] == "PO Receipt" and ref:
            _apply_po_grn_accepted(conn, ref, lines, subtract=True)
            conn.execute(
                "UPDATE po_headers SET status='Draft' WHERE po_number=? AND status='Closed'",
                (ref,),
            )
        conn.execute("UPDATE grn_headers SET inventory_posted=0 WHERE id=?", (grnid,))
    conn.execute(
        "UPDATE grn_headers SET status=?,qc_checked_by=?,qc_date=? WHERE id=?",
        (status, qc_by, datetime.now().strftime("%Y-%m-%d"), grnid),
    )
    if hdr["grn_type"] == "JWO Receipt" and ref:
        jwo = conn.execute("SELECT id FROM jwo_headers WHERE jwo_number=?", (ref,)).fetchone()
        if jwo:
            sync_jwo_status(conn, int(jwo["id"]))
    if status in ("Posted", "Verified") and int(hdr["inventory_posted"] or 0) == 0:
        data = dict(hdr)
        data["lines"] = lines
        _post_grn_inventory_sync(conn, grnid, hdr["grn_number"], data)
    conn.commit()
    conn.close()


def approve_excess_grn(grnid: int, approver: str) -> None:
    """Approve a purchase receipt that is beyond the excess tolerance. Stock waits for confirmation."""
    conn = _connect()
    hdr = conn.execute("SELECT * FROM grn_headers WHERE id=?", (int(grnid),)).fetchone()
    if not hdr:
        conn.close()
        raise ValueError("GRN not found")
    if (hdr["status"] or "") != "Pending Approval":
        conn.close()
        raise ValueError("Only a receipt waiting for excess approval can be approved.")
    if not str(hdr["excess_reason"] or "").strip():
        conn.close()
        raise ValueError("This excess receipt has no reason.")
    conn.execute(
        """UPDATE grn_headers
           SET status='Approved', excess_approved_by=?, excess_approved_at=?
           WHERE id=?""",
        (approver or "", datetime.now().strftime("%Y-%m-%d %H:%M:%S"), int(grnid)),
    )
    conn.commit()
    conn.close()


def confirm_excess_grn(grnid: int, qc_by: str = "") -> None:
    """Confirm an approved excess receipt and post the actual quantity to stock."""
    conn = _connect()
    hdr = conn.execute("SELECT * FROM grn_headers WHERE id=?", (int(grnid),)).fetchone()
    if not hdr:
        conn.close()
        raise ValueError("GRN not found")
    if (hdr["status"] or "") != "Approved":
        conn.close()
        raise ValueError("Confirm the receipt only after the excess quantity is approved.")
    lines = [dict(l) for l in conn.execute("SELECT * FROM grn_lines WHERE grn_id=?", (int(grnid),)).fetchall()]
    ref = (hdr["reference_number"] or "").strip()
    data = dict(hdr)
    data["lines"] = lines
    if hdr["grn_type"] == "PO Receipt" and ref and int(hdr["inventory_posted"] or 0) == 0:
        _apply_po_grn_accepted(conn, ref, lines)
        _maybe_close_po_after_grn(conn, ref)
    if int(hdr["inventory_posted"] or 0) == 0:
        _post_grn_inventory_sync(conn, int(grnid), hdr["grn_number"], data)
    if int(hdr["item_stock_posted"] or 0) == 0:
        _sync_item_master_stock(
            lines,
            grn_or_min_number=hdr["grn_number"],
            entry_date=hdr["grn_date"] or datetime.now().strftime("%Y-%m-%d"),
            direction="IN",
            qty_field="accepted_qty",
            reason="GRN Receipt",
        )
        conn.execute("UPDATE grn_headers SET item_stock_posted=1 WHERE id=?", (int(grnid),))
    conn.execute(
        "UPDATE grn_headers SET status='Verified', qc_checked_by=?, qc_date=? WHERE id=?",
        (qc_by or "", datetime.now().strftime("%Y-%m-%d"), int(grnid)),
    )
    conn.commit()
    conn.close()

def get_purchase_stats():
    conn = _connect()
    stats = {
        'open_prs': conn.execute("SELECT COUNT(*) FROM pr_headers WHERE status NOT IN ('Closed','Rejected')").fetchone()[0],
        'open_pos': conn.execute("SELECT COUNT(*) FROM po_headers WHERE status NOT IN ('Closed','Cancelled')").fetchone()[0],
        'open_jwos': conn.execute("SELECT COUNT(*) FROM jwo_headers WHERE status NOT IN ('Closed','Cancelled','Completed')").fetchone()[0],
        'pending_grns': conn.execute("SELECT COUNT(*) FROM grn_headers WHERE status='Draft'").fetchone()[0],
        'total_suppliers': conn.execute("SELECT COUNT(*) FROM suppliers WHERE active=1").fetchone()[0],
        'total_processors': conn.execute("SELECT COUNT(*) FROM processors WHERE active=1").fetchone()[0],
    }
    conn.close(); return stats

def get_po_by_number(po_number: str):
    conn = _connect()
    row = conn.execute("SELECT * FROM po_headers WHERE po_number=?", (po_number,)).fetchone()
    if not row: conn.close(); return None
    d = dict(row)
    d['lines'] = [dict(l) for l in conn.execute("SELECT * FROM po_lines WHERE po_id=?", (d['id'],)).fetchall()]
    conn.close(); return d

def get_jwo_by_number(jwo_number: str):
    conn = _connect()
    row = conn.execute("SELECT * FROM jwo_headers WHERE jwo_number=?", (jwo_number,)).fetchone()
    if not row: conn.close(); return None
    d = dict(row)
    d['lines'] = [dict(l) for l in conn.execute("SELECT * FROM jwo_lines WHERE jwo_id=?", (d['id'],)).fetchall()]
    conn.close()
    try:
        from ..services.jwo_min_notes import get_min_by_jwo_id

        d['issue_note'] = get_min_by_jwo_id(d['id'])
    except Exception:
        d['issue_note'] = None
    return d


def get_jwo_by_id(jwoid: int):
    conn = _connect()
    row = conn.execute("SELECT * FROM jwo_headers WHERE id=?", (jwoid,)).fetchone()
    if not row:
        conn.close()
        return None
    d = dict(row)
    d['lines'] = [dict(l) for l in conn.execute("SELECT * FROM jwo_lines WHERE jwo_id=?", (jwoid,)).fetchall()]
    conn.close()
    try:
        from ..services.jwo_min_notes import get_min_by_jwo_id

        d['issue_note'] = get_min_by_jwo_id(jwoid)
    except Exception:
        d['issue_note'] = None
    return d

# ── Material Issue Note (MIN) ─────────────────────────────────────────────────
def init_min_table():
    conn = _connect()
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS material_issue_notes (
        id INTEGER PRIMARY KEY AUTOINCREMENT, min_number TEXT UNIQUE NOT NULL,
        min_date TEXT NOT NULL, jwo_reference TEXT, so_reference TEXT,
        from_location TEXT DEFAULT 'Grey Warehouse', to_location TEXT,
        to_vendor TEXT, issued_by TEXT, status TEXT DEFAULT 'Draft',
        remarks TEXT, created_at TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS min_lines (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        min_id INTEGER NOT NULL REFERENCES material_issue_notes(id) ON DELETE CASCADE,
        material_code TEXT NOT NULL, material_name TEXT,
        material_type TEXT DEFAULT 'GF', issue_qty REAL DEFAULT 0,
        unit TEXT DEFAULT 'MTR', rate REAL DEFAULT 0, amount REAL DEFAULT 0, remarks TEXT
    );
    """)
    conn.commit(); conn.close()

def list_mins(status=None):
    conn = _connect()
    q = "SELECT * FROM material_issue_notes WHERE status=? ORDER BY id DESC" if status else "SELECT * FROM material_issue_notes ORDER BY id DESC"
    rows = conn.execute(q, (status,) if status else ()).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        d['lines'] = [dict(l) for l in conn.execute("SELECT * FROM min_lines WHERE min_id=?", (d['id'],)).fetchall()]
        result.append(d)
    conn.close(); return result

def create_min(data: dict):
    conn = _connect()
    conn.execute("""CREATE TABLE IF NOT EXISTS material_issue_notes (
        id INTEGER PRIMARY KEY AUTOINCREMENT, min_number TEXT UNIQUE NOT NULL,
        min_date TEXT NOT NULL, jwo_reference TEXT, so_reference TEXT,
        from_location TEXT DEFAULT 'Grey Warehouse', to_location TEXT,
        to_vendor TEXT, issued_by TEXT, status TEXT DEFAULT 'Draft',
        remarks TEXT, created_at TEXT DEFAULT (datetime('now')))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS min_lines (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        min_id INTEGER NOT NULL REFERENCES material_issue_notes(id) ON DELETE CASCADE,
        material_code TEXT NOT NULL, material_name TEXT,
        material_type TEXT DEFAULT 'GF', issue_qty REAL DEFAULT 0,
        unit TEXT DEFAULT 'MTR', rate REAL DEFAULT 0, amount REAL DEFAULT 0, remarks TEXT)""")
    num = _next_num(conn, 'material_issue_notes', 'min_number', 'MIN')
    lines = data.get('lines', [])
    conn.execute("""INSERT INTO material_issue_notes(min_number,min_date,jwo_reference,
        so_reference,from_location,to_location,to_vendor,issued_by,status,remarks)
        VALUES(?,?,?,?,?,?,?,?,?,?)""",
        (num, data.get('min_date') or datetime.now().strftime('%Y-%m-%d'),
        data.get('jwo_reference',''), data.get('so_reference',''),
        data.get('from_location','Grey Warehouse'), data.get('to_location',''),
        data.get('to_vendor',''), data.get('issued_by',''), 'Draft', data.get('remarks','')))
    minid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    for ln in lines:
        amt = ln.get('issue_qty',0) * ln.get('rate',0)
        conn.execute("""INSERT INTO min_lines(min_id,material_code,material_name,
            material_type,issue_qty,unit,rate,amount,remarks)
            VALUES(?,?,?,?,?,?,?,?,?)""",
            (minid, ln['material_code'], ln.get('material_name',''),
            ln.get('material_type','GF'), ln.get('issue_qty',0),
            ln.get('unit','MTR'), ln.get('rate',0), amt, ln.get('remarks','')))
    conn.commit(); conn.close()
    try:
        from ..db import document_audit_db as _audit

        _audit.enroll_document(
            "MIN",
            int(minid),
            doc_number=num,
            module="purchase",
            so_reference=str(data.get("so_reference") or data.get("jwo_reference") or ""),
            party_name=str(data.get("to_vendor") or ""),
            process_name="Material Issue",
            doc_date=str(data.get("min_date") or ""),
        )
    except Exception:
        pass
    return num

def update_min_status(minid: int, status: str):
    try:
        from ..db import document_audit_db as _audit

        _audit.assert_doc_editable("MIN", int(minid))
    except ValueError:
        raise
    except Exception:
        pass
    conn = _connect()
    row = conn.execute("SELECT * FROM material_issue_notes WHERE id=?", (minid,)).fetchone()
    if not row:
        conn.close()
        raise ValueError("Material issue note not found")
    note = dict(row)
    lines = [dict(l) for l in conn.execute("SELECT * FROM min_lines WHERE min_id=?", (minid,)).fetchall()]
    cur_status = str(note.get("status") or "")
    new_status = str(status or "").strip()

    if new_status == "Confirmed":
        if cur_status == "Pending Approval":
            conn.close()
            raise ValueError(
                "Issue qty is outside the BOM tolerance — a Manager / Admin must approve before this can be confirmed"
            )
        if cur_status == "Cancelled":
            conn.close()
            raise ValueError(
                "This Material Issue is Cancelled — restore to Draft or regenerate from BOM first"
            )
        if cur_status != "Draft":
            conn.close()
            raise ValueError("Only Draft issue notes can be confirmed")
        if int(note.get("stock_posted") or 0):
            conn.close()
            raise ValueError("Stock already posted for this issue note")
        # Tolerance gate: route over-tolerance Draft → Pending Approval (so Approve appears),
        # instead of only returning an error while leaving status as Draft.
        if not str(note.get("approved_by") or "").strip():
            from ..services import min_tolerance
            from ..services.jwo_issue_variance import _line_basis, refresh_approval_state

            over = any(
                min_tolerance.exceeds_tolerance(
                    _line_basis(ln)[0], float(ln.get("issue_qty") or 0)
                )
                for ln in lines
            )
            if over:
                conn.close()
                state = refresh_approval_state(minid)
                raise ValueError(
                    f"Issue qty is outside the {min_tolerance.get_tolerance_pct():g}% BOM tolerance — "
                    f"status set to {state.get('status') or 'Pending Approval'}. "
                    "A Manager / Admin must approve before this can be confirmed."
                )
        _sync_item_master_stock(
            lines,
            grn_or_min_number=note.get("min_number") or "",
            entry_date=note.get("min_date") or datetime.now().strftime("%Y-%m-%d"),
            direction="OUT",
            qty_field="issue_qty",
            reason="Material Issue Note",
        )
        _post_min_grey_ledger(note, lines, reverse=False)
        conn.execute(
            "UPDATE material_issue_notes SET status='Confirmed', stock_posted=1 WHERE id=?",
            (minid,),
        )
    elif new_status == "Cancelled":
        if cur_status == "Confirmed" and int(note.get("stock_posted") or 0):
            _sync_item_master_stock(
                lines,
                grn_or_min_number=note.get("min_number") or "",
                entry_date=note.get("min_date") or datetime.now().strftime("%Y-%m-%d"),
                direction="IN",
                qty_field="issue_qty",
                reason="Reverse: MIN Cancelled",
            )
            _post_min_grey_ledger(note, lines, reverse=True)
            conn.execute(
                """UPDATE material_issue_notes
                   SET status='Cancelled', stock_posted=0,
                       approval_required=0, approved_by='', approved_at=''
                   WHERE id=?""",
                (minid,),
            )
        else:
            # Draft / Pending Approval cancel — clear pending approval so regenerate is clean.
            conn.execute(
                """UPDATE material_issue_notes
                   SET status='Cancelled', approval_required=0, approved_by='', approved_at=''
                   WHERE id=?""",
                (minid,),
            )
    elif new_status == "Draft" and cur_status == "Cancelled":
        # Restore cancelled (unposted) MIN so the same JWO can proceed without a new JO.
        if int(note.get("stock_posted") or 0):
            conn.close()
            raise ValueError("Cannot restore a cancelled MIN that had stock posted — regenerate instead")
        conn.execute(
            """UPDATE material_issue_notes
               SET status='Draft', approval_required=0, approved_by='', approved_at=''
               WHERE id=?""",
            (minid,),
        )
    else:
        conn.execute("UPDATE material_issue_notes SET status=? WHERE id=?", (new_status, minid))
    jwo_id = note.get("jwo_id")
    if not jwo_id and note.get("jwo_reference"):
        found = conn.execute(
            "SELECT id FROM jwo_headers WHERE jwo_number=?", (note.get("jwo_reference"),)
        ).fetchone()
        jwo_id = found["id"] if found else None
    if jwo_id:
        sync_jwo_status(conn, int(jwo_id))
    conn.commit()
    conn.close()

def get_min_by_number(min_number: str):
    conn = _connect()
    row = conn.execute("SELECT * FROM material_issue_notes WHERE min_number=?", (min_number,)).fetchone()
    if not row: conn.close(); return None
    d = dict(row)
    d['lines'] = [dict(l) for l in conn.execute("SELECT * FROM min_lines WHERE min_id=?", (d['id'],)).fetchall()]
    conn.close(); return d

# ── Gate Pass ──────────────────────────────────────────────────────────────
def create_gate_pass(data: dict):
    conn = _connect()
    conn.execute("""CREATE TABLE IF NOT EXISTS gate_passes (
        id INTEGER PRIMARY KEY AUTOINCREMENT, gp_number TEXT UNIQUE NOT NULL,
        gp_date TEXT NOT NULL, min_reference TEXT, jwo_reference TEXT,
        from_location TEXT DEFAULT 'Factory', to_location TEXT, party_name TEXT,
        vehicle_no TEXT, driver_name TEXT, material_desc TEXT, total_qty REAL DEFAULT 0,
        unit TEXT DEFAULT 'MTR', purpose TEXT DEFAULT 'Job Work',
        status TEXT DEFAULT 'Open', remarks TEXT, created_at TEXT DEFAULT (datetime('now')))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS gate_pass_lines (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        gp_id INTEGER NOT NULL REFERENCES gate_passes(id) ON DELETE CASCADE,
        material_code TEXT NOT NULL, material_name TEXT,
        qty REAL DEFAULT 0, unit TEXT DEFAULT 'MTR', remarks TEXT)""")
    num = _next_num(conn, 'gate_passes', 'gp_number', 'GP')
    lines = data.get('lines', [])
    total = sum(l.get('qty', 0) for l in lines)
    conn.execute("""INSERT INTO gate_passes(gp_number,gp_date,min_reference,jwo_reference,
        from_location,to_location,party_name,vehicle_no,driver_name,
        material_desc,total_qty,unit,purpose,status,remarks)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (num, data.get('gp_date') or datetime.now().strftime('%Y-%m-%d'),
        data.get('min_reference',''), data.get('jwo_reference',''),
        data.get('from_location','Factory'), data.get('to_location',''),
        data.get('party_name',''), data.get('vehicle_no',''),
        data.get('driver_name',''), data.get('material_desc',''),
        total, data.get('unit','MTR'), data.get('purpose','Job Work'), 'Open', data.get('remarks','')))
    gpid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    for ln in lines:
        conn.execute("""INSERT INTO gate_pass_lines(gp_id,material_code,material_name,qty,unit,remarks)
            VALUES(?,?,?,?,?,?)""",
            (gpid, ln['material_code'], ln.get('material_name',''),
            ln.get('qty',0), ln.get('unit','MTR'), ln.get('remarks','')))
    conn.commit(); conn.close(); return num

def list_gate_passes():
    conn = _connect()
    try:
        rows = conn.execute("SELECT * FROM gate_passes ORDER BY id DESC").fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d['lines'] = [dict(l) for l in conn.execute(
                "SELECT * FROM gate_pass_lines WHERE gp_id=?", (d['id'],)).fetchall()]
            result.append(d)
        conn.close(); return result
    except Exception:
        conn.close(); return []

def get_gate_pass_by_number(gp_number: str):
    conn = _connect()
    try:
        row = conn.execute("SELECT * FROM gate_passes WHERE gp_number=?", (gp_number,)).fetchone()
        if not row: conn.close(); return None
        d = dict(row)
        d['lines'] = [dict(l) for l in conn.execute(
            "SELECT * FROM gate_pass_lines WHERE gp_id=?", (d['id'],)).fetchall()]
        conn.close(); return d
    except Exception:
        conn.close(); return None

# ── Gate Inward Note (GIN) ─────────────────────────────────────────────────────

def list_gins(status: str | None = None, limit: int = 100):
    conn = _connect()
    if status:
        rows = conn.execute(
            "SELECT * FROM gin_headers WHERE status=? ORDER BY id DESC LIMIT ?",
            (status, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM gin_headers ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        d["lines"] = [
            dict(l)
            for l in conn.execute(
                "SELECT * FROM gin_lines WHERE gin_id=?", (d["id"],)
            ).fetchall()
        ]
        result.append(d)
    conn.close()
    return result


def get_gin(gin_id: int):
    conn = _connect()
    row = conn.execute("SELECT * FROM gin_headers WHERE id=?", (gin_id,)).fetchone()
    if not row:
        conn.close()
        return None
    d = dict(row)
    d["lines"] = [
        dict(l)
        for l in conn.execute("SELECT * FROM gin_lines WHERE gin_id=?", (d["id"],)).fetchall()
    ]
    if d.get("grn_id"):
        grn = conn.execute("SELECT grn_number, status FROM grn_headers WHERE id=?", (d["grn_id"],)).fetchone()
        if grn:
            d["grn_number"] = grn["grn_number"]
            d["grn_status"] = grn["status"]
    conn.close()
    return d


def get_gin_by_number(gin_number: str):
    conn = _connect()
    row = conn.execute(
        "SELECT id FROM gin_headers WHERE gin_number=?", (gin_number,)
    ).fetchone()
    conn.close()
    if not row:
        return None
    return get_gin(int(row["id"]))


def create_gin_record(header: dict, lines: list[dict]) -> dict:
    """Insert GIN header+lines (status Completed). Caller links GRN/JO after."""
    conn = _connect()
    num = _next_num(conn, "gin_headers", "gin_number", "GIN")
    payload = header.get("barcode_payload") or f"{header.get('source_type')}:{header.get('source_number')}"
    conn.execute(
        """INSERT INTO gin_headers(
            gin_number, gin_date, source_type, source_number, party_name, stage,
            vehicle_no, challan_no, status, grn_id, jo_id, barcode_payload, created_by, remarks
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            num,
            header.get("gin_date") or datetime.now().strftime("%Y-%m-%d"),
            header["source_type"],
            header["source_number"],
            header.get("party_name") or "",
            header.get("stage") or "",
            header.get("vehicle_no") or "",
            header.get("challan_no") or "",
            header.get("status") or "Completed",
            header.get("grn_id"),
            header.get("jo_id"),
            payload,
            header.get("created_by") or "",
            header.get("remarks") or "",
        ),
    )
    gin_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    for ln in lines:
        conn.execute(
            """INSERT INTO gin_lines(
                gin_id, line_key, material_code, material_name, sku,
                planned_qty, already_received_qty, pending_qty, received_qty,
                unit, jo_id, jo_line_id, jo_receipt_id
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                gin_id,
                ln.get("line_key") or "",
                ln.get("material_code") or ln.get("sku") or "",
                ln.get("material_name") or "",
                ln.get("sku") or ln.get("material_code") or "",
                float(ln.get("planned_qty") or 0),
                float(ln.get("already_received_qty") or 0),
                float(ln.get("pending_qty") or 0),
                float(ln.get("received_qty") or 0),
                ln.get("unit") or "PCS",
                ln.get("jo_id"),
                ln.get("jo_line_id"),
                ln.get("jo_receipt_id"),
            ),
        )
    conn.commit()
    conn.close()
    gin = get_gin(gin_id)
    try:
        from ..db import document_audit_db as _audit

        _audit.enroll_document(
            "GIN",
            int(gin_id),
            doc_number=num,
            module="gate",
            so_reference=str(header.get("source_number") or ""),
            party_name=str(header.get("party_name") or ""),
            process_name=str(header.get("stage") or "Gate Inward"),
            doc_date=str(header.get("gin_date") or ""),
            created_by=str(header.get("created_by") or ""),
        )
    except Exception:
        pass
    return gin


def link_gin_grn(gin_id: int, grn_id: int):
    conn = _connect()
    conn.execute("UPDATE gin_headers SET grn_id=? WHERE id=?", (grn_id, gin_id))
    try:
        conn.execute("UPDATE grn_headers SET gin_id=? WHERE id=?", (gin_id, grn_id))
    except Exception:
        pass
    conn.commit()
    conn.close()


def update_gin_line_receipt(gin_line_id: int, jo_receipt_id: int):
    conn = _connect()
    conn.execute(
        "UPDATE gin_lines SET jo_receipt_id=? WHERE id=?",
        (jo_receipt_id, gin_line_id),
    )
    conn.commit()
    conn.close()

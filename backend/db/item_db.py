"""
SQLite persistence layer for Item Master & BOM module.
DB path: /data/items.db (env ITEM_DB_PATH), fallback ./items_dev.db for local dev.
"""
import json
import os
import sqlite3
from datetime import datetime
from typing import Optional

DB_PATH = os.environ.get("ITEM_DB_PATH", "/data/items.db")

_DEFAULT_TYPES = [
    ("Finished Goods",      "FG"),
    ("Semi-Finished Goods", "SFG"),
    ("Raw Material",        "RM"),
    ("Grey Fabric",         "GF"),
    ("Accessories",         "ACC"),
    ("Packing Materials",   "PKG"),
    ("Fuel & Lubricants",   "FUEL"),
    ("Service / Process",   "SVC"),
]

_DEFAULT_SIZE_GROUPS = [
    ("Standard",  ["S", "M", "L", "XL", "XXL", "3XL"]),
    ("Extended",  ["3XL", "4XL", "5XL", "6XL", "7XL", "8XL"]),
    ("Kids",      ["2Y", "4Y", "6Y", "8Y", "10Y", "12Y"]),
]

_DEFAULT_ROUTING = [
    ("Cutting",   "Fabric cutting as per pattern", 1),
    ("Printing",  "Screen / digital printing",     2),
    ("Embroidery","Partial panel / fabric embroidery", 3),
    ("Stitching", "Assembly and stitching",        4),
    # Canonical spelling — "Kaj Button" was a duplicate empty tab; keep Kajh Button.
    ("Kajh Button", "Kaj / button attaching",      5),
    ("Shirring (Bobbin Elastic)", "Bobbin elastic / shirring", 6),
    ("Handwork",  "Hand embroidery / extra work",  7),
    ("Finishing", "Quality check and ironing",     8),
    ("Packing",   "Tagging and packing",           9),
]


# ── Connection ────────────────────────────────────────────────────────────────

def _connect() -> sqlite3.Connection:
    try:
        conn = sqlite3.connect(DB_PATH)
    except Exception:
        conn = sqlite3.connect("./items_dev.db")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        conn.execute("PRAGMA journal_mode=WAL")
    except Exception:
        pass
    return conn


# ── Init ──────────────────────────────────────────────────────────────────────

def init_db() -> None:
    """Create all tables and seed default data. Called on app startup."""
    conn = _connect()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS item_types (
            id   INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            code TEXT NOT NULL UNIQUE
        );

        CREATE TABLE IF NOT EXISTS size_groups (
            id    INTEGER PRIMARY KEY AUTOINCREMENT,
            name  TEXT NOT NULL UNIQUE,
            sizes TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS routing_steps (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            name        TEXT NOT NULL UNIQUE,
            description TEXT DEFAULT '',
            sort_order  INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS items (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            item_code      TEXT NOT NULL UNIQUE,
            item_name      TEXT NOT NULL,
            item_type_id   INTEGER NOT NULL REFERENCES item_types(id),
            hsn_code       TEXT DEFAULT '',
            season         TEXT DEFAULT '',
            merchant_code  TEXT DEFAULT '',
            selling_price  REAL DEFAULT 0,
            purchase_price REAL DEFAULT 0,
            parent_id      INTEGER REFERENCES items(id),
            size_label     TEXT DEFAULT '',
            launch_date    TEXT DEFAULT '',
            uom            TEXT DEFAULT 'PCS',
            created_at     TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS bom_headers (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            item_id    INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
            bom_name   TEXT NOT NULL DEFAULT 'Default',
            applies_to TEXT NOT NULL DEFAULT 'all',
            is_default INTEGER DEFAULT 0,
            created_at TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS bom_lines (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            bom_id            INTEGER NOT NULL REFERENCES bom_headers(id) ON DELETE CASCADE,
            component_item_id INTEGER REFERENCES items(id),
            component_name    TEXT NOT NULL,
            component_type    TEXT NOT NULL DEFAULT 'RM',
            quantity          REAL NOT NULL DEFAULT 1,
            unit              TEXT DEFAULT 'PCS',
            rate              REAL DEFAULT 0,
            process_id        INTEGER REFERENCES routing_steps(id),
            shrinkage_pct     REAL DEFAULT 0,
            wastage_pct       REAL DEFAULT 0,
            remarks           TEXT DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS item_routing (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            item_id    INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
            step_id    INTEGER NOT NULL REFERENCES routing_steps(id),
            sort_order INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS merchants (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            merchant_code TEXT NOT NULL UNIQUE,
            merchant_name TEXT NOT NULL,
            created_at    TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS buyers (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            buyer_code TEXT NOT NULL UNIQUE,
            buyer_name TEXT NOT NULL,
            created_at TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS item_buyer_packaging (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            item_id           INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
            buyer_id          INTEGER NOT NULL REFERENCES buyers(id) ON DELETE CASCADE,
            packaging_item_id INTEGER NOT NULL REFERENCES items(id),
            quantity          REAL NOT NULL DEFAULT 1,
            unit              TEXT DEFAULT 'PCS',
            remarks           TEXT DEFAULT '',
            created_at        TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS item_stock_adjustments (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            item_id       INTEGER NOT NULL REFERENCES items(id),
            item_code     TEXT NOT NULL,
            entry_date    TEXT NOT NULL,
            direction     TEXT NOT NULL,
            qty           REAL NOT NULL,
            unit          TEXT DEFAULT 'PCS',
            reason        TEXT DEFAULT '',
            reference_no  TEXT DEFAULT '',
            balance_after REAL DEFAULT 0,
            created_by    TEXT DEFAULT '',
            created_at    TEXT DEFAULT (datetime('now'))
        );
    """)

    # Migrate existing items table — add columns if missing
    for col_ddl in [
        "ALTER TABLE items ADD COLUMN uom TEXT DEFAULT 'PCS'",
        "ALTER TABLE items ADD COLUMN alias TEXT DEFAULT ''",
        "ALTER TABLE items ADD COLUMN gst_applicability TEXT DEFAULT 'Applicable'",
        "ALTER TABLE items ADD COLUMN type_of_supply TEXT DEFAULT 'Goods'",
        "ALTER TABLE items ADD COLUMN gst_rate REAL DEFAULT 0",
        "ALTER TABLE items ADD COLUMN stock REAL DEFAULT 0",
        "ALTER TABLE items ADD COLUMN reserved REAL DEFAULT 0",
        "ALTER TABLE items ADD COLUMN procurement_type TEXT DEFAULT ''",
        "ALTER TABLE items ADD COLUMN image_path TEXT DEFAULT ''",
        "ALTER TABLE items ADD COLUMN image_updated_at TEXT DEFAULT ''",
    ]:
        try:
            conn.execute(col_ddl)
        except Exception:
            pass  # column already exists

    # Migrate existing bom_headers table — add columns if missing
    for col_ddl in [
        "ALTER TABLE bom_headers ADD COLUMN is_certified INTEGER DEFAULT 0",
        "ALTER TABLE bom_headers ADD COLUMN certified_by TEXT DEFAULT ''",
        "ALTER TABLE bom_headers ADD COLUMN certified_at TEXT DEFAULT ''",
        "ALTER TABLE bom_headers ADD COLUMN cmt_cost REAL DEFAULT 0",
        "ALTER TABLE bom_headers ADD COLUMN other_cost REAL DEFAULT 0",
    ]:
        try:
            conn.execute(col_ddl)
        except Exception:
            pass  # column already exists

    # Lookups by code (case-insensitive), variants by parent, and routing by item
    # run for every Item Master row / Ready-To stock row.
    for idx_ddl in [
        "CREATE INDEX IF NOT EXISTS idx_items_upper_code ON items(upper(item_code))",
        "CREATE INDEX IF NOT EXISTS idx_items_parent_id ON items(parent_id)",
        "CREATE INDEX IF NOT EXISTS idx_item_routing_item ON item_routing(item_id, sort_order)",
    ]:
        try:
            conn.execute(idx_ddl)
        except Exception:
            pass

    # Seed item types
    for name, code in _DEFAULT_TYPES:
        conn.execute(
            "INSERT OR IGNORE INTO item_types (name, code) VALUES (?, ?)", (name, code)
        )

    # Seed size groups
    for name, sizes in _DEFAULT_SIZE_GROUPS:
        conn.execute(
            "INSERT OR IGNORE INTO size_groups (name, sizes) VALUES (?, ?)",
            (name, json.dumps(sizes)),
        )

    # Seed routing steps
    for name, desc, order in _DEFAULT_ROUTING:
        conn.execute(
            "INSERT OR IGNORE INTO routing_steps (name, description, sort_order) VALUES (?, ?, ?)",
            (name, desc, order),
        )

    conn.commit()
    conn.close()


# ── Item Types ────────────────────────────────────────────────────────────────

def list_item_types() -> list[dict]:
    conn = _connect()
    rows = conn.execute("SELECT * FROM item_types ORDER BY id").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def create_item_type(name: str, code: str) -> int:
    conn = _connect()
    cur = conn.execute("INSERT INTO item_types (name, code) VALUES (?, ?)", (name, code.upper()))
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


# ── Size Groups ───────────────────────────────────────────────────────────────

def list_size_groups() -> list[dict]:
    conn = _connect()
    rows = conn.execute("SELECT * FROM size_groups ORDER BY id").fetchall()
    conn.close()
    result = []
    for r in rows:
        d = dict(r)
        d["sizes"] = json.loads(d["sizes"])
        result.append(d)
    return result


def create_size_group(name: str, sizes: list[str]) -> int:
    conn = _connect()
    cur = conn.execute(
        "INSERT INTO size_groups (name, sizes) VALUES (?, ?)", (name, json.dumps(sizes))
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


# ── Routing Steps ─────────────────────────────────────────────────────────────

def list_routing_steps() -> list[dict]:
    conn = _connect()
    rows = conn.execute("SELECT * FROM routing_steps ORDER BY sort_order, id").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def create_routing_step(name: str, description: str = "", sort_order: int = 0) -> int:
    conn = _connect()
    cur = conn.execute(
        "INSERT INTO routing_steps (name, description, sort_order) VALUES (?, ?, ?)",
        (name, description, sort_order),
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def delete_routing_step(step_id: int) -> bool:
    conn = _connect()
    cur = conn.execute("DELETE FROM routing_steps WHERE id = ?", (step_id,))
    conn.commit()
    deleted = cur.rowcount > 0
    conn.close()
    return deleted


# ── Merchants ──────────────────────────────────────────────────────────────────

def list_merchants() -> list[dict]:
    conn = _connect()
    rows = conn.execute("SELECT * FROM merchants ORDER BY merchant_name").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def create_merchant(merchant_code: str, merchant_name: str) -> int:
    conn = _connect()
    cur = conn.execute(
        "INSERT INTO merchants (merchant_code, merchant_name) VALUES (?, ?)",
        (merchant_code.strip().upper(), merchant_name.strip()),
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def delete_merchant(merchant_id: int) -> bool:
    conn = _connect()
    cur = conn.execute("DELETE FROM merchants WHERE id = ?", (merchant_id,))
    conn.commit()
    deleted = cur.rowcount > 0
    conn.close()
    return deleted


# ── Buyers ────────────────────────────────────────────────────────────────────

def list_buyers() -> list[dict]:
    conn = _connect()
    rows = conn.execute("SELECT * FROM buyers ORDER BY buyer_name").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def create_buyer(buyer_code: str, buyer_name: str) -> int:
    conn = _connect()
    cur = conn.execute(
        "INSERT INTO buyers (buyer_code, buyer_name) VALUES (?, ?)",
        (buyer_code.strip().upper(), buyer_name.strip()),
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def delete_buyer(buyer_id: int) -> bool:
    conn = _connect()
    cur = conn.execute("DELETE FROM buyers WHERE id = ?", (buyer_id,))
    conn.commit()
    deleted = cur.rowcount > 0
    conn.close()
    return deleted


# ── Buyer Packaging ───────────────────────────────────────────────────────────

def list_item_packaging(item_id: int) -> list[dict]:
    """All packaging lines for an item, across all buyers."""
    conn = _connect()
    rows = conn.execute(
        """SELECT p.*, b.buyer_code, b.buyer_name,
                  i.item_code AS pkg_item_code, i.item_name AS pkg_item_name
           FROM item_buyer_packaging p
           JOIN buyers b ON b.id = p.buyer_id
           JOIN items  i ON i.id = p.packaging_item_id
           WHERE p.item_id = ?
           ORDER BY b.buyer_name, p.id""",
        (item_id,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_buyer_packaging(item_id: int, buyer_id: int) -> list[dict]:
    """Packaging lines for a specific item + buyer."""
    conn = _connect()
    rows = conn.execute(
        """SELECT p.*, i.item_code AS pkg_item_code, i.item_name AS pkg_item_name,
                  i.item_type_code AS pkg_item_type
           FROM item_buyer_packaging p
           JOIN items i ON i.id = p.packaging_item_id
           WHERE p.item_id = ? AND p.buyer_id = ?
           ORDER BY p.id""",
        (item_id, buyer_id),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def add_packaging_line(
    item_id: int,
    buyer_id: int,
    packaging_item_id: int,
    quantity: float = 1.0,
    unit: str = "PCS",
    remarks: str = "",
) -> int:
    conn = _connect()
    cur = conn.execute(
        """INSERT INTO item_buyer_packaging
           (item_id, buyer_id, packaging_item_id, quantity, unit, remarks)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (item_id, buyer_id, packaging_item_id, quantity, unit, remarks),
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def delete_packaging_line(line_id: int) -> bool:
    conn = _connect()
    cur = conn.execute("DELETE FROM item_buyer_packaging WHERE id = ?", (line_id,))
    conn.commit()
    deleted = cur.rowcount > 0
    conn.close()
    return deleted


# ── Items ─────────────────────────────────────────────────────────────────────

INACTIVE_MARKER = "-INACTIVE-"


def is_inactive_item_code(code: str | None) -> bool:
    """Deactivate renames item_code with ``-INACTIVE-{timestamp}`` (no is_active column)."""
    return INACTIVE_MARKER in str(code or "").upper()


def is_retired_live_fabric_code(code: str | None) -> bool:
    """True when a fabric code should not contribute to live Physical/Free.

    Covers the inactive suffix itself, and the pre-rename code when Item Master was
    deactivated (tracker/check-log may still hold the old name until repaired).
    """
    raw = str(code or "").strip()
    if not raw:
        return True
    if is_inactive_item_code(raw):
        return True
    item = get_item_by_code_ci(raw)
    if item and not is_inactive_item_code(item.get("item_code")):
        return False
    conn = _connect()
    try:
        # Match "{code}-INACTIVE-…" without LIKE wildcards from the fabric code itself.
        prefix = raw.upper().replace("%", "").replace("_", "")
        pattern = prefix + INACTIVE_MARKER + "%"
        row = conn.execute(
            """SELECT 1 FROM items
               WHERE UPPER(item_code) LIKE ?
               LIMIT 1""",
            (pattern,),
        ).fetchone()
        return bool(row)
    finally:
        conn.close()


def list_items(
    type_id: Optional[int] = None,
    search: Optional[str] = None,
    parent_only: bool = False,
    *,
    limit: Optional[int] = None,
    rank_search: bool = False,
    active_only: bool = True,
) -> list[dict]:
    """Item Master rows.

    ``rank_search`` orders exact code, then code prefix, then other matches —
    used by pickers together with ``limit`` so typing "YK" does not ship 6k rows.
    ``active_only`` (default True) hides deactivated ``*-INACTIVE-*`` codes from pickers.
    """
    conn = _connect()
    # JOIN aggregated variant counts once — correlated COUNT per row was too slow on 7k+ items.
    q = """
        SELECT i.*, t.name AS item_type_name, t.code AS item_type_code,
               COALESCE(vc.variant_count, 0) AS variant_count,
               p.image_path AS _parent_image_path
        FROM items i
        JOIN item_types t ON i.item_type_id = t.id
        LEFT JOIN items p ON p.id = i.parent_id
        LEFT JOIN (
            SELECT parent_id, COUNT(*) AS variant_count
            FROM items
            WHERE parent_id IS NOT NULL
            GROUP BY parent_id
        ) vc ON vc.parent_id = i.id
        WHERE 1=1
    """
    params: list = []
    if active_only:
        q += " AND UPPER(i.item_code) NOT LIKE ?"
        params.append(f"%{INACTIVE_MARKER}%")
    if type_id is not None:
        q += " AND i.item_type_id = ?"
        params.append(type_id)
    needle = (search or "").strip()
    if needle:
        q += " AND (i.item_code LIKE ? OR i.item_name LIKE ?)"
        params += [f"%{needle}%", f"%{needle}%"]
    if parent_only:
        q += " AND i.parent_id IS NULL"
    if needle and rank_search:
        q += """ ORDER BY CASE
                     WHEN upper(i.item_code) = upper(?) THEN 0
                     WHEN i.item_code LIKE ? THEN 1
                     ELSE 2
                 END, i.item_code"""
        params += [needle, f"{needle}%"]
    else:
        q += " ORDER BY i.created_at DESC, i.id DESC"
    if limit is not None and limit > 0:
        q += " LIMIT ?"
        params.append(int(limit))
    rows = conn.execute(q, params).fetchall()
    conn.close()
    from ..services.item_images import enrich_item_image_fields_bulk

    return enrich_item_image_fields_bulk([dict(r) for r in rows])


def get_item(item_id: int) -> Optional[dict]:
    conn = _connect()
    row = conn.execute(
        """SELECT i.*, t.name AS item_type_name, t.code AS item_type_code
           FROM items i JOIN item_types t ON i.item_type_id = t.id
           WHERE i.id = ?""",
        (item_id,),
    ).fetchone()
    if row is None:
        conn.close()
        return None
    item = dict(row)
    # Size variants
    variants = conn.execute(
        "SELECT id, item_code, size_label FROM items WHERE parent_id = ? ORDER BY id",
        (item_id,),
    ).fetchall()
    item["variants"] = [dict(v) for v in variants]
    # Routing
    routing = conn.execute(
        """SELECT r.id, r.name, r.sort_order FROM routing_steps r
           JOIN item_routing ir ON ir.step_id = r.id
           WHERE ir.item_id = ? ORDER BY ir.sort_order""",
        (item_id,),
    ).fetchall()
    item["routing"] = [dict(r) for r in routing]
    conn.close()
    from ..services.item_images import enrich_item_image_fields

    return enrich_item_image_fields(item)


def create_item(
    item_code: str,
    item_name: str,
    item_type_id: int,
    hsn_code: str = "",
    season: str = "",
    merchant_code: str = "",
    selling_price: float = 0.0,
    purchase_price: float = 0.0,
    parent_id: Optional[int] = None,
    size_label: str = "",
    launch_date: str = "",
    uom: str = "PCS",
    alias: str = "",
    gst_applicability: str = "Applicable",
    type_of_supply: str = "Goods",
    gst_rate: float = 0.0,
    procurement_type: str = "",
) -> int:
    conn = _connect()
    cur = conn.execute(
        """INSERT INTO items
           (item_code, item_name, item_type_id, hsn_code, season, merchant_code,
            selling_price, purchase_price, parent_id, size_label, launch_date, uom,
            alias, gst_applicability, type_of_supply, gst_rate, procurement_type)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (item_code, item_name, item_type_id, hsn_code, season, merchant_code,
         selling_price, purchase_price, parent_id, size_label, launch_date, uom,
         alias or '', gst_applicability or 'Applicable', type_of_supply or 'Goods', gst_rate or 0.0,
         procurement_type or ''),
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def create_size_variants(parent_id: int, sizes: list[str]) -> list[int]:
    """Auto-generate size variant items linked to a parent item."""
    conn = _connect()
    parent = conn.execute(
        "SELECT item_code, item_name, item_type_id, hsn_code, season, merchant_code, selling_price, purchase_price, uom, procurement_type FROM items WHERE id = ?",
        (parent_id,),
    ).fetchone()
    if parent is None:
        conn.close()
        return []
    new_ids: list[int] = []
    for size in sizes:
        variant_code = f"{parent['item_code']}-{size}"
        # Skip if already exists
        existing = conn.execute(
            "SELECT id FROM items WHERE item_code = ?", (variant_code,)
        ).fetchone()
        if existing:
            new_ids.append(existing["id"])
            continue
        cur = conn.execute(
            """INSERT INTO items
               (item_code, item_name, item_type_id, hsn_code, season, merchant_code,
                selling_price, purchase_price, parent_id, size_label, uom, procurement_type)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (variant_code, parent["item_name"], parent["item_type_id"],
             parent["hsn_code"], parent["season"], parent["merchant_code"],
             parent["selling_price"], parent["purchase_price"],
             parent_id, size, parent["uom"] or "PCS",
             parent["procurement_type"] if parent["procurement_type"] is not None else ""),
        )
        new_ids.append(cur.lastrowid)
    conn.commit()
    conn.close()
    return new_ids


def update_item(item_id: int, **fields) -> bool:
    allowed = {"item_code", "item_name", "item_type_id", "hsn_code", "season",
               "merchant_code", "selling_price", "purchase_price", "launch_date", "uom",
               "alias", "gst_applicability", "type_of_supply", "gst_rate", "procurement_type"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return False
    set_clause = ", ".join(f"{k} = ?" for k in updates)
    conn = _connect()
    cur = conn.execute(
        f"UPDATE items SET {set_clause} WHERE id = ?",
        list(updates.values()) + [item_id],
    )
    conn.commit()
    updated = cur.rowcount > 0
    conn.close()
    return updated


def update_item_stock(item_id: int, stock: float) -> bool:
    conn = _connect()
    cur = conn.execute("UPDATE items SET stock = ? WHERE id = ?", (stock, item_id))
    conn.commit()
    updated = cur.rowcount > 0
    conn.close()
    return updated


def get_item_by_code(item_code: str) -> Optional[dict]:
    conn = _connect()
    row = conn.execute(
        """SELECT i.*, t.name AS item_type_name, t.code AS item_type_code
           FROM items i JOIN item_types t ON i.item_type_id = t.id
           WHERE i.item_code = ?""",
        (str(item_code or "").strip(),),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_item_by_code_ci(item_code: str) -> Optional[dict]:
    """Case-insensitive exact match on item_code."""
    code = str(item_code or "").strip()
    if not code:
        return None
    conn = _connect()
    row = conn.execute(
        """SELECT i.*, t.name AS item_type_name, t.code AS item_type_code
           FROM items i JOIN item_types t ON i.item_type_id = t.id
           WHERE LOWER(i.item_code) = LOWER(?)""",
        (code,),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def set_item_image_meta(item_id: int, image_path: str, image_updated_at: str) -> bool:
    conn = _connect()
    cur = conn.execute(
        "UPDATE items SET image_path = ?, image_updated_at = ? WHERE id = ?",
        (image_path or "", image_updated_at or "", int(item_id)),
    )
    conn.commit()
    ok = cur.rowcount > 0
    conn.close()
    return ok


def clear_item_image_meta(item_id: int) -> bool:
    return set_item_image_meta(item_id, "", "")


def apply_document_stock_delta(
    item_id: int,
    qty: float,
    direction: str,
) -> float:
    """
    Update items.stock for GRN/MIN document posts without writing an
    item_stock_adjustments row (documents already appear in Stock Tracking).
    """
    if qty <= 0:
        raise ValueError("Quantity must be greater than zero.")
    dir_u = str(direction or "").strip().upper()
    if dir_u not in ("IN", "OUT"):
        raise ValueError("Direction must be IN or OUT.")

    conn = _connect()
    try:
        row = conn.execute(
            "SELECT id, stock FROM items WHERE id = ?",
            (item_id,),
        ).fetchone()
        if row is None:
            raise ValueError("Item not found")
        current = float(row["stock"] or 0)
        delta = float(qty) if dir_u == "IN" else -float(qty)
        new_stock = round(current + delta, 3)
        if new_stock < -1e-9:
            raise ValueError(
                f"Insufficient stock — current {current:.3f}, cannot remove {qty:.3f}."
            )
        conn.execute("UPDATE items SET stock = ? WHERE id = ?", (new_stock, item_id))
        conn.commit()
        return new_stock
    finally:
        conn.close()


def is_document_auto_adjustment(reason: str, reference_no: str = "") -> bool:
    """True for ADJ rows auto-created from GRN/MIN (should not appear beside doc rows)."""
    r = str(reason or "").strip().lower()
    ref = str(reference_no or "").strip().upper()
    if ref.startswith("MIN-") or ref.startswith("GRN-"):
        return True
    auto_reasons = (
        "material issue note",
        "reverse: min cancelled",
        "grn receipt",
        "reverse: grn",
        "grn reverse",
    )
    return any(r.startswith(a) or a in r for a in auto_reasons)


def adjust_item_stock(
    item_id: int,
    qty: float,
    direction: str,
    *,
    entry_date: str,
    reason: str = "",
    reference_no: str = "",
    unit: str = "",
    created_by: str = "",
) -> dict:
    """Apply manual stock IN/OUT and append adjustment ledger row."""
    if qty <= 0:
        raise ValueError("Quantity must be greater than zero.")
    dir_u = str(direction or "").strip().upper()
    if dir_u not in ("IN", "OUT"):
        raise ValueError("Direction must be IN or OUT.")

    conn = _connect()
    try:
        row = conn.execute(
            "SELECT id, item_code, stock, uom FROM items WHERE id = ?",
            (item_id,),
        ).fetchone()
        if row is None:
            raise ValueError("Item not found")
        current = float(row["stock"] or 0)
        delta = float(qty) if dir_u == "IN" else -float(qty)
        new_stock = round(current + delta, 3)
        if new_stock < -1e-9:
            raise ValueError(
                f"Insufficient stock — current {current:.3f}, cannot remove {qty:.3f}."
            )
        item_code = str(row["item_code"])
        uom = (unit or row["uom"] or "PCS").strip() or "PCS"
        conn.execute("UPDATE items SET stock = ? WHERE id = ?", (new_stock, item_id))
        cur = conn.execute(
            """INSERT INTO item_stock_adjustments
               (item_id, item_code, entry_date, direction, qty, unit, reason,
                reference_no, balance_after, created_by)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                item_id,
                item_code,
                entry_date,
                dir_u,
                float(qty),
                uom,
                str(reason or "").strip(),
                str(reference_no or "").strip(),
                new_stock,
                str(created_by or "").strip(),
            ),
        )
        conn.commit()
        return {
            "id": int(cur.lastrowid),
            "item_id": item_id,
            "item_code": item_code,
            "direction": dir_u,
            "qty": float(qty),
            "stock_before": round(current, 3),
            "stock_after": new_stock,
            "reason": str(reason or "").strip(),
            "reference_no": str(reference_no or "").strip(),
            "entry_date": entry_date,
        }
    finally:
        conn.close()


def list_stock_adjustments(
    item_code: str,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
) -> list[dict]:
    code = str(item_code or "").strip()
    conn = _connect()
    q = """
        SELECT * FROM item_stock_adjustments
        WHERE item_code = ? OR item_code LIKE ?
    """
    params: list = [code, f"{code}-%"]
    if from_date:
        q += " AND entry_date >= ?"
        params.append(from_date)
    if to_date:
        q += " AND entry_date <= ?"
        params.append(to_date)
    q += " ORDER BY entry_date DESC, id DESC"
    rows = conn.execute(q, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


_OPENING_REASON_WORDS = ("opening", "existing")


def opening_stock_for_code(item_code: str) -> dict:
    """Net manual Opening/Existing Stock Adjustments + current stock for one item code.

    Match is case-insensitive on TRIM(item_code); returns the canonical item_code casing.
    """
    code = str(item_code or "").strip()
    out = {"item_code": code, "found": False, "stock": 0.0, "opening_net": 0.0}
    if not code:
        return out
    conn = _connect()
    try:
        row = conn.execute(
            """SELECT item_code, stock FROM items
               WHERE UPPER(TRIM(item_code)) = UPPER(TRIM(?)) LIMIT 1""",
            (code,),
        ).fetchone()
        if row is None:
            return out
        canonical = str(row["item_code"] or code).strip() or code
        out["item_code"] = canonical
        out["found"] = True
        out["stock"] = round(float(row["stock"] or 0), 3)
        net = 0.0
        for adj in conn.execute(
            """SELECT direction, qty, reason, reference_no FROM item_stock_adjustments
               WHERE UPPER(TRIM(item_code)) = UPPER(TRIM(?))""",
            (canonical,),
        ).fetchall():
            reason = str(adj["reason"] or "").strip().lower()
            if is_document_auto_adjustment(reason, adj["reference_no"] or ""):
                continue
            if not any(w in reason for w in _OPENING_REASON_WORDS):
                continue
            qty = float(adj["qty"] or 0)
            net += qty if str(adj["direction"] or "").upper() == "IN" else -qty
        out["opening_net"] = round(max(0.0, net), 3)
        return out
    except sqlite3.Error:
        return out
    finally:
        conn.close()


def list_opening_printed_fabric_codes() -> list[str]:
    """Item codes that have a manual Opening/Existing Stock Adjustment (for printed advance UI)."""
    conn = _connect()
    try:
        rows = conn.execute(
            """SELECT DISTINCT TRIM(item_code) AS item_code
               FROM item_stock_adjustments
               WHERE LOWER(COALESCE(reason,'')) LIKE '%opening%'
                  OR LOWER(COALESCE(reason,'')) LIKE '%existing%'
               ORDER BY item_code"""
        ).fetchall()
        return [str(r["item_code"]) for r in rows if str(r["item_code"] or "").strip()]
    except sqlite3.Error:
        return []
    finally:
        conn.close()


def book_stock_for_code(item_code: str) -> float:
    """Authoritative on-hand stock from items.stock (exact code + size variants)."""
    code = str(item_code or "").strip()
    conn = _connect()
    row = conn.execute(
        """SELECT COALESCE(SUM(stock), 0) AS total
           FROM items
           WHERE item_code = ? OR item_code LIKE ?""",
        (code, f"{code}-%"),
    ).fetchone()
    conn.close()
    return round(float(row["total"] if row else 0), 3)


def item_delete_blockers(item_id: int) -> list[str]:
    """Human-readable reasons an item cannot be hard-deleted (FK / history)."""
    conn = _connect()
    blockers: list[str] = []
    try:
        row = conn.execute("SELECT item_code, parent_id FROM items WHERE id=?", (item_id,)).fetchone()
        if not row:
            return ["Item not found"]
        code = str(row["item_code"] or "")
        n = conn.execute("SELECT COUNT(*) c FROM items WHERE parent_id=?", (item_id,)).fetchone()["c"]
        if n:
            blockers.append(f"{n} size variant(s) exist under this parent — delete or move variants first")
        n = conn.execute(
            "SELECT COUNT(*) c FROM bom_lines WHERE component_item_id=?", (item_id,)
        ).fetchone()["c"]
        if n:
            blockers.append(f"Used as a BOM component on {n} BOM line(s)")
        n = conn.execute(
            "SELECT COUNT(*) c FROM bom_headers WHERE item_id=?", (item_id,)
        ).fetchone()["c"]
        if n:
            blockers.append(f"{n} BOM header(s) belong to this item")
        n = conn.execute(
            "SELECT COUNT(*) c FROM item_stock_adjustments WHERE item_id=?", (item_id,)
        ).fetchone()["c"]
        if n:
            blockers.append(f"{n} stock adjustment / opening ledger row(s) — history must be kept")
        try:
            n = conn.execute(
                "SELECT COUNT(*) c FROM item_buyer_packaging WHERE packaging_item_id=? OR item_id=?",
                (item_id, item_id),
            ).fetchone()["c"]
            if n:
                blockers.append(f"Referenced by {n} packaging line(s)")
        except sqlite3.Error:
            pass
        # Soft hint: grey/printed operational refs (other DBs) — best-effort.
        try:
            from . import grey_db as gdb
            from . import purchase_db as pdb
            from . import sales_db as sdb

            g = gdb._connect()
            try:
                for tbl, col in (
                    ("grey_tracker", "material_code"),
                    ("fabric_checked_stock", "fabric_code"),
                    ("fabric_check_log", "fabric_code"),
                    ("printed_fabric_checked_stock", "fabric_code"),
                    ("printed_fabric_reservations", "fabric_code"),
                ):
                    try:
                        cn = g.execute(
                            f"SELECT COUNT(*) c FROM {tbl} WHERE UPPER(TRIM({col}))=UPPER(TRIM(?))",
                            (code,),
                        ).fetchone()["c"]
                        if cn:
                            blockers.append(f"Referenced in Grey/Fabric table {tbl} ({cn} row(s))")
                    except Exception:
                        pass
            finally:
                g.close()
            p = pdb._connect()
            try:
                for tbl, col in (("min_lines", "material_code"), ("jwo_lines", "input_material"), ("po_lines", "material_code")):
                    try:
                        cn = p.execute(
                            f"SELECT COUNT(*) c FROM {tbl} WHERE UPPER(TRIM({col}))=UPPER(TRIM(?))",
                            (code,),
                        ).fetchone()["c"]
                        if cn:
                            blockers.append(f"Referenced in Purchase {tbl} ({cn} row(s))")
                    except Exception:
                        pass
            finally:
                p.close()
        except Exception:
            pass
        return blockers
    finally:
        conn.close()


def delete_item(item_id: int) -> bool:
    blockers = item_delete_blockers(item_id)
    # Variants are deleted with the parent — don't treat them as a hard block here.
    blockers = [b for b in blockers if "size variant" not in b.lower()]
    if blockers:
        raise ValueError(
            "Cannot delete this item — it has existing references:\n- "
            + "\n- ".join(blockers)
            + "\nUse Deactivate for duplicates, or merge stock onto the correct code first."
        )
    conn = _connect()
    try:
        conn.execute("DELETE FROM items WHERE parent_id = ?", (item_id,))
        cur = conn.execute("DELETE FROM items WHERE id = ?", (item_id,))
        conn.commit()
        return cur.rowcount > 0
    except sqlite3.IntegrityError as e:
        conn.rollback()
        raise ValueError(
            "Cannot delete this item — a database reference still exists "
            f"({e}). Use Deactivate instead so history stays intact."
        ) from e
    finally:
        conn.close()


def deactivate_item(item_id: int, *, reason: str = "") -> dict:
    """Soft-retire a duplicate / unused item without deleting ledger history.

    Renames item_code with a unique ``-INACTIVE-`` suffix so the original code can be
    reused only after a controlled merge; keeps stock history and BOM links intact.
    Also retires live Fabric Warehouse checked/opening rows for the old code (qty → 0)
    so deactivated duplicates cannot inflate Physical / Free.
    """
    note = (reason or "Deactivated duplicate").strip()
    conn = _connect()
    try:
        row = conn.execute("SELECT * FROM items WHERE id=?", (item_id,)).fetchone()
        if not row:
            raise ValueError("Item not found")
        code = str(row["item_code"] or "").strip()
        if is_inactive_item_code(code):
            return {"ok": True, "item_id": item_id, "item_code": code, "already": True}
        suffix = datetime.now().strftime("%Y%m%d%H%M%S")
        new_code = f"{code}-INACTIVE-{suffix}"
        # Keep within typical code length; still unique.
        if len(new_code) > 120:
            new_code = f"{code[:80]}-INACTIVE-{suffix}"
        alias = str(row["alias"] or "")
        alias2 = (alias + f" | {note}").strip(" |")
        conn.execute(
            "UPDATE items SET item_code=?, alias=?, stock=0 WHERE id=?",
            (new_code, alias2[:500], item_id),
        )
        # Also retire size variants so they don't collide in pickers.
        variants = conn.execute("SELECT id, item_code FROM items WHERE parent_id=?", (item_id,)).fetchall()
        for v in variants:
            vc = str(v["item_code"] or "")
            if is_inactive_item_code(vc):
                continue
            conn.execute(
                "UPDATE items SET item_code=? WHERE id=?",
                (f"{vc}-INACTIVE-{suffix}"[:120], int(v["id"])),
            )
        conn.commit()
    finally:
        conn.close()

    fabric_retired = _retire_fabric_live_stock(code, new_code, reason=note)
    return {
        "ok": True,
        "item_id": item_id,
        "item_code": new_code,
        "previous_code": code,
        "fabric_stock": fabric_retired,
    }


def _retire_fabric_live_stock(old_code: str, new_code: str, *, reason: str = "") -> dict:
    """Rename + zero live grey/printed checked stock for a deactivated Item Master code.

    Historical ledger / GRN / MIN rows keep the old fabric_code text. Live Physical/Free
    must not keep metres on a retired duplicate.
    """
    old = str(old_code or "").strip()
    new = str(new_code or "").strip()
    if not old or not new or old.upper() == new.upper():
        return {"ok": True, "skipped": True}
    out: dict = {"ok": True, "old_code": old, "new_code": new, "grey": None, "printed": None}
    try:
        from . import grey_db as gdb

        conn = gdb._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            grey_n = 0
            for r in conn.execute(
                """SELECT id, COALESCE(reserved_qty,0) AS reserved_qty
                   FROM fabric_checked_stock
                   WHERE UPPER(TRIM(fabric_code))=UPPER(TRIM(?))""",
                (old,),
            ).fetchall():
                reserved = float(r["reserved_qty"] or 0)
                # Keep reserved visible under inactive code but free/available → 0.
                conn.execute(
                    """UPDATE fabric_checked_stock
                       SET fabric_code=?, fabric_name=?,
                           checked_qty=?, passed_qty=?, available_qty=0, reserved_qty=?
                       WHERE id=?""",
                    (new, new, reserved, reserved, reserved, int(r["id"])),
                )
                grey_n += 1
            printed_n = 0
            for r in conn.execute(
                """SELECT id, COALESCE(reserved_qty,0) AS reserved_qty
                   FROM printed_fabric_checked_stock
                   WHERE UPPER(TRIM(fabric_code))=UPPER(TRIM(?))""",
                (old,),
            ).fetchall():
                reserved = float(r["reserved_qty"] or 0)
                conn.execute(
                    """UPDATE printed_fabric_checked_stock
                       SET fabric_code=?, fabric_name=?,
                           checked_qty=?, passed_qty=?, available_qty=0, reserved_qty=?
                       WHERE id=?""",
                    (new, new, reserved, reserved, reserved, int(r["id"])),
                )
                printed_n += 1
            # Unchecked live rows: move code so they don't match active search as stock.
            try:
                conn.execute(
                    """UPDATE printed_fabric_stock SET fabric_code=?
                       WHERE UPPER(TRIM(fabric_code))=UPPER(TRIM(?)) AND status='Unchecked'""",
                    (new, old),
                )
            except Exception:
                pass
            # Rename tracker / check-log codes so QC fallback cannot resurrect free metres
            # under the old (active-looking) fabric name after checked stock was zeroed.
            tracker_n = conn.execute(
                """UPDATE grey_tracker SET material_code=?, material_name=?
                   WHERE UPPER(TRIM(material_code))=UPPER(TRIM(?))""",
                (new, new, old),
            ).rowcount
            log_n = conn.execute(
                """UPDATE fabric_check_log SET fabric_code=?, fabric_name=?
                   WHERE UPPER(TRIM(fabric_code))=UPPER(TRIM(?))""",
                (new, new, old),
            ).rowcount
            conn.commit()
            out["grey"] = {"rows": grey_n, "tracker_rows": tracker_n, "check_log_rows": log_n}
            out["printed"] = {"rows": printed_n}
            out["reason"] = reason or "deactivated"
        except Exception as e:
            try:
                conn.rollback()
            except Exception:
                pass
            out["ok"] = False
            out["error"] = str(e)
        finally:
            conn.close()
    except Exception as e:
        out["ok"] = False
        out["error"] = str(e)
    return out


def resolve_routing_step_names(names: list[str]) -> list[int]:
    """Map process names to routing_steps IDs; auto-create unknown steps."""
    if not names:
        return []
    conn = _connect()
    by_lower = {
        r["name"].lower(): int(r["id"])
        for r in conn.execute("SELECT id, name FROM routing_steps").fetchall()
    }
    step_ids: list[int] = []
    for i, raw in enumerate(names):
        name = (raw or "").strip()
        if not name:
            continue
        key = name.lower()
        if key in by_lower:
            step_ids.append(by_lower[key])
            continue
        cur = conn.execute(
            "INSERT INTO routing_steps (name, description, sort_order) VALUES (?, ?, ?)",
            (name, "Auto-created from import", 100 + i),
        )
        new_id = int(cur.lastrowid)
        by_lower[key] = new_id
        step_ids.append(new_id)
    conn.commit()
    conn.close()
    return step_ids


def set_item_routing(item_id: int, step_ids: list[int]) -> None:
    conn = _connect()
    conn.execute("DELETE FROM item_routing WHERE item_id = ?", (item_id,))
    for order, step_id in enumerate(step_ids):
        conn.execute(
            "INSERT INTO item_routing (item_id, step_id, sort_order) VALUES (?, ?, ?)",
            (item_id, step_id, order),
        )
    conn.commit()
    conn.close()


# ── BOM ───────────────────────────────────────────────────────────────────────

def _bom_is_certified(bom_id: int) -> bool:
    conn = _connect()
    row = conn.execute("SELECT is_certified FROM bom_headers WHERE id = ?", (bom_id,)).fetchone()
    conn.close()
    return bool(row and row["is_certified"])


def certify_bom(bom_id: int, certified_by: str = "admin") -> bool:
    conn = _connect()
    from datetime import datetime, timezone
    cur = conn.execute(
        "UPDATE bom_headers SET is_certified=1, certified_by=?, certified_at=? WHERE id=?",
        (certified_by, datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), bom_id),
    )
    conn.commit()
    updated = cur.rowcount > 0
    conn.close()
    return updated


def uncertify_bom(bom_id: int) -> bool:
    conn = _connect()
    cur = conn.execute(
        "UPDATE bom_headers SET is_certified=0, certified_by='', certified_at='' WHERE id=?",
        (bom_id,),
    )
    conn.commit()
    updated = cur.rowcount > 0
    conn.close()
    return updated


def list_boms(item_id: int) -> list[dict]:
    conn = _connect()
    rows = conn.execute(
        "SELECT * FROM bom_headers WHERE item_id = ? ORDER BY is_default DESC, id",
        (item_id,),
    ).fetchall()
    result = []
    for r in rows:
        bom = dict(r)
        line_count = conn.execute(
            "SELECT COUNT(*) FROM bom_lines WHERE bom_id = ?", (bom["id"],)
        ).fetchone()[0]
        bom["line_count"] = line_count
        result.append(bom)
    conn.close()
    return result


def get_bom_with_lines(bom_id: int) -> Optional[dict]:
    conn = _connect()
    bom_row = conn.execute("SELECT * FROM bom_headers WHERE id = ?", (bom_id,)).fetchone()
    if bom_row is None:
        conn.close()
        return None
    bom = dict(bom_row)
    lines = conn.execute(
        """SELECT bl.*, rs.name AS process_name
           FROM bom_lines bl
           LEFT JOIN routing_steps rs ON rs.id = bl.process_id
           WHERE bl.bom_id = ?
           ORDER BY bl.id""",
        (bom_id,),
    ).fetchall()
    bom["lines"] = [dict(l) for l in lines]
    conn.close()
    return bom


def create_bom(item_id: int, bom_name: str, applies_to: str = "all", is_default: int = 0) -> int:
    conn = _connect()
    cur = conn.execute(
        "INSERT INTO bom_headers (item_id, bom_name, applies_to, is_default) VALUES (?, ?, ?, ?)",
        (item_id, bom_name, applies_to, is_default),
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def update_bom(bom_id: int, **fields) -> bool:
    if _bom_is_certified(bom_id):
        raise ValueError("BOM is certified and cannot be modified. Uncertify first.")
    allowed = {"bom_name", "applies_to", "is_default", "cmt_cost", "other_cost"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return False
    set_clause = ", ".join(f"{k} = ?" for k in updates)
    conn = _connect()
    cur = conn.execute(
        f"UPDATE bom_headers SET {set_clause} WHERE id = ?",
        list(updates.values()) + [bom_id],
    )
    conn.commit()
    updated = cur.rowcount > 0
    conn.close()
    return updated


def delete_bom(bom_id: int) -> bool:
    if _bom_is_certified(bom_id):
        raise ValueError("BOM is certified and cannot be deleted. Uncertify first.")
    conn = _connect()
    cur = conn.execute("DELETE FROM bom_headers WHERE id = ?", (bom_id,))
    conn.commit()
    deleted = cur.rowcount > 0
    conn.close()
    return deleted


def add_bom_line(
    bom_id: int,
    component_name: str,
    component_type: str = "RM",
    quantity: float = 1.0,
    unit: str = "PCS",
    rate: float = 0.0,
    component_item_id: Optional[int] = None,
    process_id: Optional[int] = None,
    shrinkage_pct: float = 0.0,
    wastage_pct: float = 0.0,
    remarks: str = "",
) -> int:
    if _bom_is_certified(bom_id):
        raise ValueError("BOM is certified and cannot be modified. Uncertify first.")
    conn = _connect()
    cur = conn.execute(
        """INSERT INTO bom_lines
           (bom_id, component_item_id, component_name, component_type,
            quantity, unit, rate, process_id, shrinkage_pct, wastage_pct, remarks)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (bom_id, component_item_id, component_name, component_type,
         quantity, unit, rate, process_id, shrinkage_pct, wastage_pct, remarks),
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def update_bom_line(line_id: int, **fields) -> bool:
    # Check if the parent BOM is certified
    conn = _connect()
    row = conn.execute("SELECT bom_id FROM bom_lines WHERE id = ?", (line_id,)).fetchone()
    conn.close()
    if row and _bom_is_certified(row["bom_id"]):
        raise ValueError("BOM is certified and cannot be modified. Uncertify first.")
    allowed = {"component_name", "component_type", "quantity", "unit", "rate",
               "component_item_id", "process_id", "shrinkage_pct", "wastage_pct", "remarks"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return False
    set_clause = ", ".join(f"{k} = ?" for k in updates)
    conn = _connect()
    cur = conn.execute(
        f"UPDATE bom_lines SET {set_clause} WHERE id = ?",
        list(updates.values()) + [line_id],
    )
    conn.commit()
    updated = cur.rowcount > 0
    conn.close()
    return updated


def delete_bom_line(line_id: int) -> bool:
    conn = _connect()
    row = conn.execute("SELECT bom_id FROM bom_lines WHERE id = ?", (line_id,)).fetchone()
    conn.close()
    if row and _bom_is_certified(row["bom_id"]):
        raise ValueError("BOM is certified and cannot be modified. Uncertify first.")
    conn = _connect()
    cur = conn.execute("DELETE FROM bom_lines WHERE id = ?", (line_id,))
    conn.commit()
    deleted = cur.rowcount > 0
    conn.close()
    return deleted


def copy_bom(bom_id: int, target_item_id: int, new_name: str) -> int:
    """Copy a BOM (header + all lines) to a different item."""
    conn = _connect()
    src = conn.execute("SELECT * FROM bom_headers WHERE id = ?", (bom_id,)).fetchone()
    if src is None:
        conn.close()
        raise ValueError(f"BOM {bom_id} not found")
    cur = conn.execute(
        "INSERT INTO bom_headers (item_id, bom_name, applies_to, is_default) VALUES (?, ?, ?, 0)",
        (target_item_id, new_name, src["applies_to"]),
    )
    new_bom_id = cur.lastrowid
    lines = conn.execute("SELECT * FROM bom_lines WHERE bom_id = ?", (bom_id,)).fetchall()
    for l in lines:
        conn.execute(
            """INSERT INTO bom_lines
               (bom_id, component_item_id, component_name, component_type,
                quantity, unit, rate, process_id, shrinkage_pct, wastage_pct, remarks)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (new_bom_id, l["component_item_id"], l["component_name"], l["component_type"],
             l["quantity"], l["unit"], l["rate"], l["process_id"],
             l["shrinkage_pct"], l["wastage_pct"], l["remarks"]),
        )
    conn.commit()
    conn.close()
    return new_bom_id


def bulk_create_items(items: list[dict]) -> dict:
    """
    Bulk insert items from import. Each dict may have 'sizes' list and
    'routing_steps' (ordered process names).
    Returns {created, skipped, routing_set, errors}.
    """
    created = skipped = routing_set = 0
    errors: list[str] = []
    conn = _connect()
    type_map = {r["code"].upper(): r["id"] for r in
                conn.execute("SELECT id, code FROM item_types").fetchall()}
    conn.close()

    for row in items:
        try:
            code = (row.get("item_code") or "").strip()
            name = (row.get("item_name") or "").strip()
            if not code or not name:
                errors.append(f"Missing item_code or item_name: {row}")
                continue
            type_code = (row.get("item_type") or "FG").strip().upper()
            type_id = type_map.get(type_code) or type_map.get("FG", 1)
            conn = _connect()
            existing = conn.execute("SELECT id FROM items WHERE item_code = ?", (code,)).fetchone()
            conn.close()
            if existing:
                skipped += 1
                continue
            parent_id = create_item(
                item_code=code,
                item_name=name,
                item_type_id=type_id,
                hsn_code=str(row.get("hsn_code") or ""),
                season=str(row.get("season") or ""),
                merchant_code=str(row.get("merchant_code") or ""),
                selling_price=float(row.get("selling_price") or 0),
                purchase_price=float(row.get("purchase_price") or 0),
                launch_date=str(row.get("launch_date") or ""),
            )
            created += 1
            sizes = row.get("sizes") or []
            if isinstance(sizes, str):
                sizes = [s.strip() for s in sizes.split(",") if s.strip()]
            if sizes:
                create_size_variants(parent_id, sizes)
            routing_names = row.get("routing_steps") or []
            if isinstance(routing_names, str):
                sep = ">" if ">" in routing_names else "|" if "|" in routing_names else ","
                routing_names = [s.strip() for s in routing_names.split(sep) if s.strip()]
            if routing_names:
                step_ids = resolve_routing_step_names(routing_names)
                if step_ids:
                    set_item_routing(parent_id, step_ids)
                    routing_set += 1
        except Exception as exc:
            errors.append(f"{row.get('item_code', '?')}: {exc}")

    return {"created": created, "skipped": skipped, "routing_set": routing_set, "errors": errors}


def get_item_stats() -> dict:
    """Return summary counts for the Item Master dashboard."""
    conn = _connect()
    total = conn.execute("SELECT COUNT(*) FROM items WHERE parent_id IS NULL").fetchone()[0]
    by_type = conn.execute(
        """SELECT t.name, t.code, COUNT(i.id) AS cnt
           FROM item_types t
           LEFT JOIN items i ON i.item_type_id = t.id AND i.parent_id IS NULL
           GROUP BY t.id ORDER BY t.id"""
    ).fetchall()
    total_boms = conn.execute("SELECT COUNT(*) FROM bom_headers").fetchone()[0]
    certified_boms = conn.execute(
        "SELECT COUNT(*) FROM bom_headers WHERE is_certified = 1"
    ).fetchone()[0]
    conn.close()
    return {
        "total_items": total,
        "total_boms": total_boms,
        "certified_boms": certified_boms,
        "by_type": [dict(r) for r in by_type],
    }


def list_all_boms() -> list[dict]:
    """Return all BOM headers across all items, with item info."""
    conn = _connect()
    rows = conn.execute(
        """SELECT bh.*, i.item_code, i.item_name,
                  (SELECT COUNT(*) FROM bom_lines bl WHERE bl.bom_id = bh.id) AS line_count,
                  (SELECT SUM(bl.quantity * bl.rate * (1 + bl.shrinkage_pct/100.0) * (1 + bl.wastage_pct/100.0))
                   FROM bom_lines bl WHERE bl.bom_id = bh.id) AS lines_total
           FROM bom_headers bh
           JOIN items i ON i.id = bh.item_id
           ORDER BY bh.item_id, bh.id"""
    ).fetchall()
    conn.close()
    result = []
    for r in rows:
        d = dict(r)
        d["lines_total"] = d["lines_total"] or 0
        d["grand_total"] = d["lines_total"] + (d.get("cmt_cost") or 0) + (d.get("other_cost") or 0)
        result.append(d)
    return result

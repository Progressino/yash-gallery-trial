#!/usr/bin/env python3
"""Standalone reconcile script: sync printed_fabric_checked_stock from Item Master.

Run on the VPS via:
  docker exec -it $(docker ps --filter name=backend -q) python3 /app/scripts/run_sfg_reconcile.py

Or with specific P-Codes:
  docker exec -it ... python3 /app/scripts/run_sfg_reconcile.py P1017Blue P224Multi
"""
from __future__ import annotations
import os
import sys
import sqlite3
from datetime import datetime

GREY_DB   = os.environ.get("GREY_DB_PATH",   os.path.join(os.path.dirname(__file__), "..", "backend", "grey.db"))
ITEMS_DB  = os.environ.get("ITEM_DB_PATH",   os.path.join(os.path.dirname(__file__), "..", "backend", "items_dev.db"))

def _grey(sql, *args):
    conn = sqlite3.connect(GREY_DB, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=10000")
    try:
        return conn.execute(sql, args).fetchall(), conn
    except Exception:
        conn.close()
        raise

def _items_conn():
    conn = sqlite3.connect(ITEMS_DB, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn

def set_printed_checked(conn, fabric_code: str, target: float, user: str, reason: str):
    target = round(target, 3)
    code = fabric_code.strip()
    existing = conn.execute(
        "SELECT id, fabric_code, COALESCE(reserved_qty,0) r FROM printed_fabric_checked_stock "
        "WHERE UPPER(TRIM(fabric_code))=UPPER(TRIM(?)) ORDER BY id",
        (code,)
    ).fetchall()
    if existing:
        code = str(existing[0]["fabric_code"] or code).strip()
    reserved = round(sum(float(r["r"] or 0) for r in existing), 3)
    available = round(max(0.0, target - reserved), 3)
    if existing:
        sid = int(existing[0]["id"])
        conn.execute(
            "UPDATE printed_fabric_checked_stock SET checked_qty=?, passed_qty=?, available_qty=? WHERE id=?",
            (target, target, available, sid)
        )
        for r in existing[1:]:
            conn.execute("DELETE FROM printed_fabric_checked_stock WHERE id=?", (int(r["id"]),))
        action = "UPDATED"
    else:
        conn.execute(
            "INSERT INTO printed_fabric_checked_stock(fabric_code,fabric_name,checked_qty,passed_qty,reserved_qty,available_qty) "
            "VALUES (?,?,?,?,?,?)",
            (code, code, target, target, 0.0, available)
        )
        action = "INSERTED"
    return action, target, available, reserved

def main():
    specific = [a.strip() for a in sys.argv[1:] if a.strip()]
    items_conn = _items_conn()
    try:
        if specific:
            placeholders = ",".join("?" for _ in specific)
            upper = [c.upper() for c in specific]
            rows = items_conn.execute(
                f"SELECT i.item_code, COALESCE(i.stock,0) stock FROM items i "
                f"LEFT JOIN item_types t ON t.id=i.item_type_id "
                f"WHERE UPPER(i.item_code) IN ({placeholders}) AND UPPER(COALESCE(t.code,''))='SFG'",
                upper
            ).fetchall()
            # Also try without type filter in case type linkage differs
            if not rows:
                rows = items_conn.execute(
                    f"SELECT item_code, COALESCE(stock,0) stock FROM items "
                    f"WHERE UPPER(item_code) IN ({placeholders})",
                    upper
                ).fetchall()
        else:
            rows = items_conn.execute(
                "SELECT i.item_code, COALESCE(i.stock,0) stock FROM items i "
                "LEFT JOIN item_types t ON t.id=i.item_type_id "
                "WHERE UPPER(COALESCE(t.code,''))='SFG'"
            ).fetchall()
    finally:
        items_conn.close()

    if not rows:
        print("No SFG items found in Item Master for the given codes.")
        sys.exit(1)

    grey_conn = sqlite3.connect(GREY_DB, timeout=10)
    grey_conn.row_factory = sqlite3.Row
    grey_conn.execute("PRAGMA journal_mode=WAL")
    grey_conn.execute("PRAGMA busy_timeout=10000")

    print(f"\n{'─'*72}")
    print(f"  SFG Warehouse Reconcile — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Grey DB : {GREY_DB}")
    print(f"  Items DB: {ITEMS_DB}")
    print(f"  Codes   : {', '.join(r['item_code'] for r in rows)}")
    print(f"{'─'*72}")
    print(f"{'P-Code':<35} {'IM Stock':>10} {'WH Before':>10} {'WH After':>10} {'Reserved':>10}")
    print(f"{'─'*72}")

    updated, errors = 0, 0
    grey_conn.execute("BEGIN IMMEDIATE")
    try:
        for row in rows:
            code = str(row["item_code"]).strip()
            target = round(float(row["stock"] or 0), 3)
            # Read current WH state
            cur = grey_conn.execute(
                "SELECT COALESCE(checked_qty,0) c FROM printed_fabric_checked_stock "
                "WHERE UPPER(TRIM(fabric_code))=UPPER(TRIM(?))",
                (code,)
            ).fetchone()
            wh_before = round(float(cur["c"]) if cur else 0.0, 3)
            try:
                action, wh_after, avail, rsv = set_printed_checked(
                    grey_conn, code, target,
                    user="admin-reconcile",
                    reason="Reconcile SFG warehouse from Item Master (bulk import fix)"
                )
                print(f"{code:<35} {target:>10.2f} {wh_before:>10.2f} {wh_after:>10.2f} {rsv:>10.2f}  ✓ {action}")
                updated += 1
            except Exception as e:
                print(f"{code:<35} {'ERROR':>10}  {e}")
                errors += 1
        grey_conn.commit()
    except Exception:
        grey_conn.rollback()
        raise
    finally:
        grey_conn.close()

    print(f"{'─'*72}")
    print(f"  Done: {updated} updated, {errors} errors")
    print(f"{'─'*72}\n")
    sys.exit(1 if errors else 0)

if __name__ == "__main__":
    main()

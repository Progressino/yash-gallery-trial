"""Canonical printed/grey fabric codes — case-insensitive identity.

Item Master casing wins when present; otherwise the most-used stock-row casing.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

_log = logging.getLogger(__name__)


def _norm_key(code: str) -> str:
    return str(code or "").strip().upper()


def canonical_printed_fabric_code(code: str, *, conn=None) -> str:
    """Prefer Item Master item_code casing; else existing checked-stock casing; else trimmed input."""
    raw = str(code or "").strip()
    if not raw:
        return ""
    key = _norm_key(raw)
    try:
        from ..db.item_db import opening_stock_for_code

        im = opening_stock_for_code(raw)
        if im.get("found") and im.get("item_code"):
            return str(im["item_code"]).strip()
    except Exception:
        pass
    owns = conn is None
    if owns:
        from ..db import grey_db as gdb

        conn = gdb._connect()
    try:
        row = conn.execute(
            """SELECT fabric_code FROM printed_fabric_checked_stock
               WHERE UPPER(TRIM(fabric_code))=?
               ORDER BY id LIMIT 1""",
            (key,),
        ).fetchone()
        if row and row["fabric_code"]:
            return str(row["fabric_code"]).strip()
    except Exception:
        pass
    finally:
        if owns:
            try:
                conn.close()
            except Exception:
                pass
    return raw


def merge_printed_fabric_case_duplicates(*, dry_run: bool = False) -> dict[str, Any]:
    """Merge printed_fabric_checked_stock (and related) rows that differ only by case.

    Keeps canonical Item Master casing when available. Sums qty columns; rewrites
    reservations / conversions / unchecked stock to the survivor code; deletes extras.
    """
    from ..db import grey_db as gdb

    conn = gdb._connect()
    report: dict[str, Any] = {"ok": True, "groups": [], "merged": 0, "dry_run": dry_run}
    try:
        groups = conn.execute(
            """
            SELECT UPPER(TRIM(fabric_code)) AS ukey,
                   GROUP_CONCAT(id) AS ids,
                   GROUP_CONCAT(fabric_code, ' || ') AS codes,
                   COUNT(*) AS n
            FROM printed_fabric_checked_stock
            GROUP BY UPPER(TRIM(fabric_code))
            HAVING COUNT(*) > 1
            """
        ).fetchall()
        for g in groups:
            ukey = str(g["ukey"] or "")
            ids = [int(x) for x in str(g["ids"] or "").split(",") if x.strip()]
            if len(ids) < 2:
                continue
            canonical = canonical_printed_fabric_code(ukey, conn=conn)
            rows = conn.execute(
                f"SELECT * FROM printed_fabric_checked_stock WHERE id IN ({','.join('?' * len(ids))})",
                ids,
            ).fetchall()
            rows = [dict(r) for r in rows]
            survivor = next((r for r in rows if str(r["fabric_code"]).strip() == canonical), None)
            if not survivor:
                survivor = rows[0]
                canonical = str(survivor["fabric_code"]).strip()
            sid = int(survivor["id"])
            checked = passed = reserved = available = 0.0
            for r in rows:
                checked += float(r.get("checked_qty") or 0)
                passed += float(r.get("passed_qty") or 0)
                reserved += float(r.get("reserved_qty") or 0)
                available += float(r.get("available_qty") or 0)
            detail = {
                "canonical": canonical,
                "from_codes": [str(r["fabric_code"]) for r in rows],
                "checked_qty": round(checked, 3),
                "reserved_qty": round(reserved, 3),
                "available_qty": round(available, 3),
            }
            report["groups"].append(detail)
            if dry_run:
                continue
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """UPDATE printed_fabric_checked_stock
                       SET fabric_code=?, fabric_name=?,
                           checked_qty=?, passed_qty=?, reserved_qty=?, available_qty=?
                       WHERE id=?""",
                    (
                        canonical,
                        survivor.get("fabric_name") or canonical,
                        round(checked, 3),
                        round(passed, 3),
                        round(reserved, 3),
                        round(available, 3),
                        sid,
                    ),
                )
                for r in rows:
                    if int(r["id"]) == sid:
                        continue
                    old = str(r["fabric_code"])
                    for tbl, col in (
                        ("printed_fabric_reservations", "fabric_code"),
                        ("printed_fabric_opening_conversions", "fabric_code"),
                        ("printed_fabric_stock", "fabric_code"),
                        ("printed_fabric_audit", "fabric_code"),
                    ):
                        try:
                            conn.execute(
                                f"UPDATE {tbl} SET {col}=? WHERE TRIM({col})=?",
                                (canonical, old),
                            )
                        except Exception:
                            pass
                    conn.execute(
                        "DELETE FROM printed_fabric_checked_stock WHERE id=?",
                        (int(r["id"]),),
                    )
                # Also rewrite any remaining UPPER mismatches for this key
                conn.execute(
                    """UPDATE printed_fabric_reservations SET fabric_code=?
                       WHERE UPPER(TRIM(fabric_code))=? AND TRIM(fabric_code)!=?""",
                    (canonical, ukey, canonical),
                )
                conn.execute(
                    """UPDATE printed_fabric_opening_conversions SET fabric_code=?
                       WHERE UPPER(TRIM(fabric_code))=? AND TRIM(fabric_code)!=?""",
                    (canonical, ukey, canonical),
                )
                conn.commit()
                report["merged"] += 1
            except Exception:
                conn.rollback()
                raise
        # Rewrite reservation codes that have no checked-stock case split but wrong casing
        if not dry_run:
            try:
                from ..db.item_db import opening_stock_for_code

                for r in conn.execute(
                    "SELECT DISTINCT fabric_code FROM printed_fabric_reservations WHERE status='Active'"
                ).fetchall():
                    fc = str(r["fabric_code"] or "").strip()
                    if not fc:
                        continue
                    im = opening_stock_for_code(fc)
                    canon = str(im.get("item_code") or "").strip() if im.get("found") else ""
                    if canon and canon != fc and _norm_key(canon) == _norm_key(fc):
                        conn.execute(
                            "UPDATE printed_fabric_reservations SET fabric_code=? WHERE TRIM(fabric_code)=?",
                            (canon, fc),
                        )
                conn.commit()
            except Exception:
                _log.exception("reservation casing rewrite failed")
    except Exception as e:
        _log.exception("merge_printed_fabric_case_duplicates failed")
        report["ok"] = False
        report["error"] = str(e)
    finally:
        conn.close()
    return report


def reconcile_printed_checked_vs_reservations(*, dry_run: bool = False) -> dict[str, Any]:
    """Align checked-stock reserved/available with open SO + Advance reservation rows.

    Open = status Active or JO Created. Physical (checked/passed) is unchanged.
    available_qty = max(0, physical − reserved). Fixes Free Stock after releases that
    left JO Created holds invisible to the Release SO Active-only filter.
    """
    from ..db import grey_db as gdb

    # Case twins must be collapsed first so physical is on one row.
    if not dry_run:
        try:
            merge_printed_fabric_case_duplicates(dry_run=False)
        except Exception:
            _log.exception("merge before reconcile failed")

    conn = gdb._connect()
    report: dict[str, Any] = {"ok": True, "fixed": 0, "rows": [], "dry_run": dry_run}
    try:
        stocks = conn.execute(
            """SELECT id, fabric_code,
                      COALESCE(checked_qty,0) checked_qty,
                      COALESCE(passed_qty,0) passed_qty,
                      COALESCE(reserved_qty,0) reserved_qty,
                      COALESCE(available_qty,0) available_qty
               FROM printed_fabric_checked_stock"""
        ).fetchall()
        for s in stocks:
            uk = str(s["fabric_code"] or "").strip().upper()
            if not uk:
                continue
            held = conn.execute(
                """SELECT COALESCE(SUM(qty),0) q FROM printed_fabric_reservations
                   WHERE UPPER(TRIM(fabric_code))=? AND status IN ('Active','JO Created')""",
                (uk,),
            ).fetchone()
            want_reserved = round(float(held["q"] or 0), 3)
            physical = round(float(s["passed_qty"] or s["checked_qty"] or 0), 3)
            if physical <= 0:
                physical = round(float(s["available_qty"] or 0) + float(s["reserved_qty"] or 0), 3)
            want_available = round(max(0.0, physical - want_reserved), 3)
            cur_reserved = round(float(s["reserved_qty"] or 0), 3)
            cur_available = round(float(s["available_qty"] or 0), 3)
            if abs(cur_reserved - want_reserved) < 0.001 and abs(cur_available - want_available) < 0.001:
                continue
            detail = {
                "fabric_code": str(s["fabric_code"]),
                "physical": physical,
                "was_reserved": cur_reserved,
                "was_available": cur_available,
                "want_reserved": want_reserved,
                "want_available": want_available,
            }
            report["rows"].append(detail)
            if dry_run:
                continue
            conn.execute(
                """UPDATE printed_fabric_checked_stock
                   SET reserved_qty=?, available_qty=?
                   WHERE id=?""",
                (want_reserved, want_available, int(s["id"])),
            )
            report["fixed"] += 1
        if not dry_run and report["fixed"]:
            conn.commit()
    except Exception as e:
        _log.exception("reconcile_printed_checked_vs_reservations failed")
        report["ok"] = False
        report["error"] = str(e)
        try:
            conn.rollback()
        except Exception:
            pass
    finally:
        conn.close()
    return report


def align_bulk_sfg_checked_to_item_master(*, dry_run: bool = False) -> dict[str, Any]:
    """Set printed checked physical to Item Master stock for bulk-opening SFG codes.

    Item Master is already the physical count from the bulk upload. This only rewrites
    ``printed_fabric_checked_stock`` so Fabric Warehouse Physical/Free matches it.
    Open SO / Advance reservation rows are left in place. No new Item Master IN/OUT
    and no extra opening-conversion rows (those would double-count).
    """
    from ..db import grey_db as gdb
    from ..db.item_db import _connect as item_connect

    report: dict[str, Any] = {
        "ok": True,
        "dry_run": dry_run,
        "aligned": 0,
        "unchanged": 0,
        "reservation_exceeds_stock": [],
        "rows": [],
    }
    ic = item_connect()
    try:
        items = ic.execute(
            """
            SELECT i.item_code, COALESCE(i.stock,0) AS stock
            FROM items i
            JOIN item_types t ON t.id = i.item_type_id
            WHERE UPPER(t.code) = 'SFG'
              AND i.id IN (
                SELECT DISTINCT item_id FROM item_stock_adjustments
                WHERE reference_no LIKE 'BULK-OPEN%'
              )
            """
        ).fetchall()
    finally:
        ic.close()

    conn = gdb._connect()
    try:
        for it in items:
            code = str(it["item_code"] or "").strip()
            if not code:
                continue
            target = round(float(it["stock"] or 0), 3)
            uk = _norm_key(code)
            held_row = conn.execute(
                """SELECT COALESCE(SUM(qty),0) q FROM printed_fabric_reservations
                   WHERE UPPER(TRIM(fabric_code))=? AND status IN ('Active','JO Created')""",
                (uk,),
            ).fetchone()
            held = round(float(held_row["q"] or 0), 3)
            reserved_col = round(min(held, max(target, 0.0)), 3)
            available = round(max(0.0, target - reserved_col), 3)
            rows = conn.execute(
                """SELECT id, fabric_code,
                          COALESCE(checked_qty,0) checked_qty,
                          COALESCE(passed_qty,0) passed_qty,
                          COALESCE(reserved_qty,0) reserved_qty,
                          COALESCE(available_qty,0) available_qty
                   FROM printed_fabric_checked_stock
                   WHERE UPPER(TRIM(fabric_code))=?
                   ORDER BY id""",
                (uk,),
            ).fetchall()
            cur_phys = 0.0
            cur_res = 0.0
            cur_avail = 0.0
            for r in rows:
                phys = float(r["passed_qty"] or r["checked_qty"] or 0)
                if phys <= 0:
                    phys = float(r["available_qty"] or 0) + float(r["reserved_qty"] or 0)
                cur_phys += phys
                cur_res += float(r["reserved_qty"] or 0)
                cur_avail += float(r["available_qty"] or 0)
            cur_phys = round(cur_phys, 3)
            same = (
                rows
                and abs(cur_phys - target) < 0.001
                and abs(round(cur_res, 3) - reserved_col) < 0.001
                and abs(round(cur_avail, 3) - available) < 0.001
                and len(rows) == 1
            )
            if held - target > 0.001:
                report["reservation_exceeds_stock"].append(
                    {"fabric_code": code, "item_stock": target, "open_reserved": held}
                )
            if same:
                report["unchanged"] += 1
            else:
                report["rows"].append({
                    "fabric_code": code,
                    "item_stock": target,
                    "was_physical": cur_phys,
                    "reserved_open": held,
                    "reserved_on_stock": reserved_col,
                    "available": available,
                })
                if not dry_run:
                    if rows:
                        keep = rows[0]
                        conn.execute(
                            """UPDATE printed_fabric_checked_stock
                               SET fabric_code=?, fabric_name=?,
                                   checked_qty=?, passed_qty=?, reserved_qty=?, available_qty=?
                               WHERE id=?""",
                            (code, code, target, target, reserved_col, available, int(keep["id"])),
                        )
                        for extra in rows[1:]:
                            conn.execute(
                                "DELETE FROM printed_fabric_checked_stock WHERE id=?",
                                (int(extra["id"]),),
                            )
                    elif target > 0.001 or held > 0.001:
                        conn.execute(
                            """INSERT INTO printed_fabric_checked_stock(
                                fabric_code, fabric_name, checked_qty, passed_qty, reserved_qty, available_qty)
                               VALUES (?,?,?,?,?,?)""",
                            (code, code, target, target, reserved_col, available),
                        )
                    report["aligned"] += 1
            # Old Unchecked receipts dated before the bulk physical count are already
            # inside that count. Leave the row (qty + GRN ref) but stop adding it on
            # top of Item Master in live Physical.
            stale = conn.execute(
                """SELECT id, qty, receive_date, grn_ref FROM printed_fabric_stock
                   WHERE UPPER(TRIM(fabric_code))=? AND status='Unchecked'
                     AND COALESCE(receive_date,'') < '2026-12-01'""",
                (uk,),
            ).fetchall()
            for s in stale:
                report.setdefault("unchecked_closed", []).append({
                    "fabric_code": code,
                    "id": int(s["id"]),
                    "qty": float(s["qty"] or 0),
                    "grn_ref": s["grn_ref"],
                    "receive_date": s["receive_date"],
                })
                if not dry_run:
                    conn.execute(
                        "UPDATE printed_fabric_stock SET status='Reconciled' WHERE id=?",
                        (int(s["id"]),),
                    )
        if not dry_run:
            conn.commit()
    except Exception as e:
        _log.exception("align_bulk_sfg_checked_to_item_master failed")
        report["ok"] = False
        report["error"] = str(e)
        try:
            conn.rollback()
        except Exception:
            pass
    finally:
        conn.close()
    return report

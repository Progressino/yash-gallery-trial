"""Attendance & work monitoring dashboard (biometric + HRM office + work start).

Biometric punches live in ``hrm_biometric_punches`` (mapped by ``employees.biometric_code``
or emp_code). Until punches are synced, Attendance is never forced to Absent.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Optional

from ..db import hrm_db as H
from ..db import hrm_worktime as WT

_log = logging.getLogger(__name__)

ABSENT_CUTOFF_HHMM = "11:00"  # IST — after this, no punch/leave/holiday → Absent


def ensure_attendance_tables(conn=None) -> None:
    owns = conn is None
    if owns:
        conn = H._connect()
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(employees)").fetchall()}
        if "biometric_code" not in cols:
            conn.execute("ALTER TABLE employees ADD COLUMN biometric_code TEXT DEFAULT ''")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS hrm_biometric_punches (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                employee_id     INTEGER,
                biometric_code  TEXT NOT NULL,
                punch_at        TEXT NOT NULL,
                punch_type      TEXT DEFAULT '',
                source          TEXT DEFAULT 'import',
                raw_payload     TEXT DEFAULT '',
                created_at      TEXT DEFAULT (datetime('now'))
            );
            CREATE INDEX IF NOT EXISTS idx_bio_punch_emp_day
                ON hrm_biometric_punches(employee_id, punch_at);
            CREATE INDEX IF NOT EXISTS idx_bio_punch_code_day
                ON hrm_biometric_punches(biometric_code, punch_at);
            CREATE TABLE IF NOT EXISTS hrm_attendance_reminders (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                employee_id     INTEGER NOT NULL,
                work_date       TEXT NOT NULL,
                reminder_kind   TEXT NOT NULL,
                message         TEXT DEFAULT '',
                sent_by         TEXT DEFAULT '',
                sent_by_employee_id INTEGER,
                created_at      TEXT DEFAULT (datetime('now'))
            );
            CREATE INDEX IF NOT EXISTS idx_att_remind_emp_day
                ON hrm_attendance_reminders(employee_id, work_date, id);
            CREATE TABLE IF NOT EXISTS hrm_biometric_sync_state (
                id              INTEGER PRIMARY KEY CHECK (id = 1),
                last_sync_at    TEXT DEFAULT '',
                last_error      TEXT DEFAULT '',
                last_ok_at      TEXT DEFAULT '',
                note            TEXT DEFAULT ''
            );
            INSERT OR IGNORE INTO hrm_biometric_sync_state(id, note)
            VALUES (1, 'Waiting for the fingerprint machine');
            CREATE TABLE IF NOT EXISTS hrm_biometric_devices (
                sn                TEXT PRIMARY KEY,
                last_attlog_stamp TEXT DEFAULT '0',
                last_seen_at      TEXT DEFAULT '',
                note              TEXT DEFAULT ''
            );
            """
        )
        if owns:
            conn.commit()
    finally:
        if owns:
            conn.close()


def _sync_state(conn) -> dict:
    ensure_attendance_tables(conn)
    row = conn.execute("SELECT * FROM hrm_biometric_sync_state WHERE id=1").fetchone()
    return dict(row) if row else {"last_sync_at": "", "last_error": "", "last_ok_at": "", "note": ""}


def _in_out_times(punches: list[dict]) -> tuple[str, str, bool]:
    """First IN, last OUT, and whether the person is currently punched in.

    A fingerprint machine often marks every scan as check-in. Once the last scan
    is at least 3 hours after the first, that last scan is shown as Out.
    """
    if not punches:
        return "", "", False
    ins = [p for p in punches if str(p.get("punch_type") or "").lower() in ("in", "i")]
    outs = [p for p in punches if str(p.get("punch_type") or "").lower() in ("out", "o")]
    first = str(punches[0].get("punch_at") or "")
    last = str(punches[-1].get("punch_at") or "")
    if ins or outs:
        bio_in = str(ins[0]["punch_at"]) if ins else first
        bio_out = str(outs[-1]["punch_at"]) if outs else ""
    else:
        bio_in = first
        bio_out = last if len(punches) > 1 else ""
    if bio_out and bio_out == bio_in:
        bio_out = ""
    last_type = str(punches[-1].get("punch_type") or "").lower()
    if last_type in ("in", "i"):
        open_punch = True
    elif last_type in ("out", "o"):
        open_punch = False
    else:
        open_punch = len(punches) % 2 == 1
    if not bio_out and last and last != bio_in:
        try:
            start = datetime.strptime(bio_in[:19], "%Y-%m-%d %H:%M:%S")
            end = datetime.strptime(last[:19], "%Y-%m-%d %H:%M:%S")
            if (end - start).total_seconds() >= 3 * 3600:
                bio_out = last
                open_punch = False
        except ValueError:
            pass
    return bio_in, bio_out, open_punch


def _today_payload(emp, day: str, punches: list[dict]) -> dict:
    bio_in, bio_out, open_punch = _in_out_times(punches)
    return {
        "employee_id": int(emp["id"]),
        "employee_name": emp["name"] if "name" in emp.keys() else "",
        "emp_code": emp["emp_code"],
        "attendance_code": emp["biometric_code"] or "",
        "work_date": day,
        "punch_in": bio_in,
        "punch_out": bio_out,
        "open": open_punch,
        "can_punch_in": not open_punch,
        "can_punch_out": open_punch,
        "punches": punches,
    }


def attendance_today(employee_id: int, *, work_date: str = "") -> dict | None:
    day = (work_date or H.today_ist().isoformat())[:10]
    conn = H._connect()
    try:
        ensure_attendance_tables(conn)
        emp = conn.execute(
            "SELECT id, name, emp_code, COALESCE(biometric_code,'') AS biometric_code FROM employees WHERE id=? AND status='Active'",
            (int(employee_id),),
        ).fetchone()
        if not emp:
            return None
        punches = _punches_for_day(conn, int(employee_id), day)
        return _today_payload(emp, day, punches)
    finally:
        conn.close()


def record_hrm_punch(
    employee_id: int,
    *,
    punch_type: str,
    punch_at: str = "",
    actor: str = "",
    source: str = "hrm",
) -> dict | str:
    """Record one IN or OUT inside HRM. A supplied time is a correction and skips the in/out sequence check."""
    kind = str(punch_type or "").strip().lower()
    if kind not in ("in", "out"):
        return "bad_type"
    supplied = bool(str(punch_at or "").strip())
    when = H._parse_clock(punch_at) if supplied else H._now_iso()
    if not when:
        return "bad_time"
    day = when[:10]
    conn = H._connect()
    try:
        ensure_attendance_tables(conn)
        emp = conn.execute(
            """SELECT id, name, emp_code, COALESCE(biometric_code,'') AS biometric_code
               FROM employees WHERE id=? AND status='Active'""",
            (int(employee_id),),
        ).fetchone()
        if not emp:
            return "not_found"
        code = str(emp["biometric_code"] or "").strip() or str(emp["emp_code"] or "")
        if not supplied:
            punches = _punches_for_day(conn, int(employee_id), day)
            _, _, open_punch = _in_out_times(punches)
            if kind == "in" and open_punch:
                return "already_in"
            if kind == "out" and not open_punch:
                return "not_in"

        existing = conn.execute(
            "SELECT id, punch_type FROM hrm_biometric_punches WHERE employee_id=? AND punch_at=? LIMIT 1",
            (int(employee_id), when),
        ).fetchone()
        if existing and str(existing["punch_type"] or "").lower() == kind:
            punches = _punches_for_day(conn, int(employee_id), day)
            return {
                "ok": True,
                "duplicate": True,
                "punch_at": when,
                "punch_type": existing["punch_type"],
                "today": _today_payload(emp, day, punches),
            }
        if existing:
            base = datetime.strptime(when, "%Y-%m-%d %H:%M:%S")
            for step in range(1, 6):
                candidate = (base + timedelta(seconds=step)).strftime("%Y-%m-%d %H:%M:%S")
                taken = conn.execute(
                    "SELECT id FROM hrm_biometric_punches WHERE employee_id=? AND punch_at=? LIMIT 1",
                    (int(employee_id), candidate),
                ).fetchone()
                if not taken:
                    when = candidate
                    day = when[:10]
                    break

        conn.execute(
            """INSERT INTO hrm_biometric_punches(
                employee_id, biometric_code, punch_at, punch_type, source)
               VALUES (?,?,?,?,?)""",
            (int(employee_id), code, when, kind, source or "hrm"),
        )
        stamp = H._now_iso()
        conn.execute(
            """UPDATE hrm_biometric_sync_state
               SET last_sync_at=?, last_ok_at=?, last_error='', note=?
               WHERE id=1""",
            (stamp, stamp, f"{kind.upper()} {when} for {code} by {actor or 'system'}"),
        )
        conn.commit()
        punches = _punches_for_day(conn, int(employee_id), day)
        return {
            "ok": True,
            "duplicate": False,
            "punch_at": when,
            "punch_type": kind,
            "today": _today_payload(emp, day, punches),
        }
    finally:
        conn.close()


def _punches_for_day(conn, employee_id: int, day: str) -> list[dict]:
    rows = conn.execute(
        """
        SELECT punch_at, punch_type FROM hrm_biometric_punches
        WHERE employee_id=? AND date(punch_at)=?
        ORDER BY punch_at
        """,
        (int(employee_id), day),
    ).fetchall()
    return [dict(r) for r in rows]


def _first_work_slot(conn, employee_id: int, day: str) -> dict | None:
    row = conn.execute(
        """
        SELECT entity_type, entity_id, started_at, ended_at, notes
        FROM hrm_time_slots
        WHERE employee_id=? AND log_date=?
        ORDER BY started_at LIMIT 1
        """,
        (int(employee_id), day),
    ).fetchone()
    return dict(row) if row else None


def _running_work(conn, employee_id: int, day: str) -> dict | None:
    row = conn.execute(
        """
        SELECT entity_type, entity_id, started_at, ended_at
        FROM hrm_time_slots
        WHERE employee_id=? AND log_date=? AND TRIM(COALESCE(ended_at,''))=''
        ORDER BY id DESC LIMIT 1
        """,
        (int(employee_id), day),
    ).fetchone()
    return dict(row) if row else None


def _work_title(conn, entity_type: str, entity_id: int) -> str:
    table = "responsibilities" if entity_type == "responsibility" else "one_time_tasks"
    try:
        row = conn.execute(f"SELECT title FROM {table} WHERE id=?", (int(entity_id),)).fetchone()
        return str((row["title"] if row else "") or "")
    except Exception:
        return ""


def _last_reminder(conn, employee_id: int, day: str) -> dict | None:
    row = conn.execute(
        """
        SELECT reminder_kind, created_at, sent_by FROM hrm_attendance_reminders
        WHERE employee_id=? AND work_date=?
        ORDER BY id DESC LIMIT 1
        """,
        (int(employee_id), day),
    ).fetchone()
    return dict(row) if row else None


def _is_holiday(conn, day: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM hrm_holidays WHERE holiday_date=?", (day,)
    ).fetchone()
    return bool(row)


def _attendance_status(
    *,
    day: str,
    now: str,
    on_leave: bool,
    holiday: bool,
    punches: list[dict],
    sync_has_data: bool,
) -> str:
    if on_leave:
        return "Leave"
    if holiday:
        return "Holiday"
    # Sunday weekly off (simple default; per-employee weekly off can be added later)
    try:
        if H._ts(f"{day} 12:00:00").weekday() == 6:
            return "Weekly Off"
    except Exception:
        pass
    if punches:
        return "Present"
    if not sync_has_data:
        return "Not synced"
    # After cutoff with sync data but no punch → Absent
    cutoff = f"{day} {ABSENT_CUTOFF_HHMM}:00"
    if now >= cutoff:
        return "Absent"
    return "Pending"


def attendance_monitor_dashboard(
    *,
    work_date: str = "",
    department_id: int | None = None,
    employee_id: int | None = None,
    reporting_hod_id: int | None = None,
    attendance_status: str = "",
    hrm_started: str = "",
    work_started: str = "",
) -> dict:
    day = (work_date or H.today_ist().isoformat())[:10]
    now = H._now_iso()
    conn = H._connect()
    try:
        ensure_attendance_tables(conn)
        state = _sync_state(conn)
        emps = H.list_employees(department_id, "Active", employee_id=employee_id)
        if reporting_hod_id:
            emps = [
                e for e in emps
                if int(e.get("reports_to_employee_id") or 0) == int(reporting_hod_id)
            ]
        punch_any = conn.execute(
            "SELECT 1 FROM hrm_biometric_punches WHERE date(punch_at)=? LIMIT 1", (day,)
        ).fetchone()
        sync_has_data = bool(punch_any) or bool(str(state.get("last_ok_at") or "").strip())

        rows: list[dict] = []
        for e in emps:
            eid = int(e["id"])
            leave = H.employee_leave_on(eid, day, conn)
            holiday = _is_holiday(conn, day)
            punches = _punches_for_day(conn, eid, day)
            office = WT.get_office_session(eid, day, conn) or {}
            o_start = str(office.get("office_start") or "")
            first_slot = _first_work_slot(conn, eid, day)
            running = _running_work(conn, eid, day)
            summary = WT.day_time_summary(eid, day, conn=conn, now=now)
            rem = _last_reminder(conn, eid, day)
            att = _attendance_status(
                day=day,
                now=now,
                on_leave=bool(leave),
                holiday=holiday,
                punches=punches,
                sync_has_data=sync_has_data,
            )
            hrm_yes = bool(o_start)
            work_yes = bool(first_slot)
            current = ""
            current_state = "No Active Work"
            if running:
                current = _work_title(conn, str(running["entity_type"]), int(running["entity_id"]))
                current_state = "Running"
            elif first_slot and first_slot.get("ended_at"):
                current = _work_title(conn, str(first_slot["entity_type"]), int(first_slot["entity_id"]))
                current_state = "Paused"

            bio_in, bio_out, open_punch = _in_out_times(punches)

            row = {
                "employee_id": eid,
                "employee_name": e.get("name"),
                "emp_code": e.get("emp_code") or "",
                "attendance_code": e.get("biometric_code") or "",
                "department_id": e.get("department_id"),
                "department_name": e.get("department_name") or "",
                "attendance_status": att,
                "attendance_open": open_punch,
                "biometric_in": bio_in,
                "biometric_out": bio_out,
                "hrm_started": hrm_yes,
                "hrm_start_at": o_start,
                "work_started": work_yes,
                "work_start_at": (first_slot or {}).get("started_at") or "",
                "current_work": current or current_state,
                "current_work_state": current_state,
                "working_seconds": summary.get("working_seconds") or 0,
                "working_label": summary.get("working_label") or "0m",
                "last_reminder_at": (rem or {}).get("created_at") or "",
                "last_reminder_kind": (rem or {}).get("reminder_kind") or "",
                "can_remind_hrm": att == "Present" and not hrm_yes,
                "can_remind_work": att == "Present" and hrm_yes and not work_yes,
            }
            if attendance_status and row["attendance_status"] != attendance_status:
                continue
            if hrm_started == "yes" and not row["hrm_started"]:
                continue
            if hrm_started == "no" and row["hrm_started"]:
                continue
            if work_started == "yes" and not row["work_started"]:
                continue
            if work_started == "no" and row["work_started"]:
                continue
            rows.append(row)

        def _count(pred) -> int:
            return sum(1 for r in rows if pred(r))

        summary = {
            "total_active": len(rows),
            "present": _count(lambda r: r["attendance_status"] == "Present"),
            "absent": _count(lambda r: r["attendance_status"] == "Absent"),
            "present_hrm_not_started": _count(
                lambda r: r["attendance_status"] == "Present" and not r["hrm_started"]
            ),
            "hrm_started_work_not_started": _count(
                lambda r: r["hrm_started"] and not r["work_started"]
            ),
            "leave": _count(lambda r: r["attendance_status"] == "Leave"),
            "not_synced": _count(lambda r: r["attendance_status"] == "Not synced"),
        }
        return {
            "work_date": day,
            "rows": rows,
            "summary": summary,
            "sync": state,
            "absent_cutoff": ABSENT_CUTOFF_HHMM,
        }
    finally:
        conn.close()


def send_attendance_reminder(
    employee_id: int,
    *,
    work_date: str,
    kind: str,
    actor: str = "",
    actor_employee_id: int | None = None,
) -> dict | str:
    if kind not in ("start_hrm", "start_work"):
        return "bad_kind"
    day = (work_date or H.today_ist().isoformat())[:10]
    conn = H._connect()
    try:
        ensure_attendance_tables(conn)
        emp = conn.execute(
            "SELECT id, name FROM employees WHERE id=? AND status='Active'", (int(employee_id),)
        ).fetchone()
        if not emp:
            return "not_found"
        if kind == "start_hrm":
            title = "Reminder: Start HRM Office Time"
            message = (
                f"You are marked Present for {day}. Please start your Office Time in HRM."
            )
        else:
            title = "Reminder: Start Work"
            message = (
                f"Your HRM Office Time has started for {day}, but no Task/Responsibility is running. "
                "Please start your work."
            )
        conn.execute(
            """INSERT INTO hrm_attendance_reminders(
                employee_id, work_date, reminder_kind, message, sent_by, sent_by_employee_id)
               VALUES (?,?,?,?,?,?)""",
            (int(employee_id), day, kind, message, actor, actor_employee_id),
        )
        # Reuse assignment notifications inbox when available
        try:
            conn.execute(
                """INSERT INTO hrm_assignment_notifications(
                    to_employee_id, entity_type, entity_id, title, message, event_type, is_read)
                   VALUES (?,?,?,?,?,?,0)""",
                (int(employee_id), "attendance", 0, title, message, kind),
            )
        except Exception:
            pass
        conn.commit()
        return {"ok": True, "title": title, "message": message}
    finally:
        conn.close()


def _code_variants(code: str) -> list[str]:
    """Machine numbers arrive zero-padded. 000000125 and 125 are the same person."""
    text = str(code or "").strip()
    if not text:
        return []
    variants = [text]
    if text.isdigit():
        bare = str(int(text))
        if bare not in variants:
            variants.append(bare)
    return variants


def import_biometric_punches(rows: list[dict], *, source: str = "import", actor: str = "") -> dict:
    """Import punch rows: each needs biometric_code or employee_id + punch_at."""
    conn = H._connect()
    try:
        ensure_attendance_tables(conn)
        inserted = 0
        mapped = 0
        skipped = 0
        unknown: list[str] = []
        for r in rows:
            code = str(r.get("biometric_code") or r.get("emp_code") or "").strip()
            variants = _code_variants(code)
            stored_code = variants[-1] if variants else code
            eid = r.get("employee_id")
            try:
                punch_at = H._parse_clock(str(r.get("punch_at") or "")) or str(r.get("punch_at") or "").strip()
            except ValueError:
                continue
            if not punch_at:
                continue
            if not eid and variants:
                marks = ",".join("?" for _ in variants)
                lowered = [v.lower() for v in variants]
                er = conn.execute(
                    f"""SELECT id, COALESCE(biometric_code,'') AS biometric_code FROM employees
                       WHERE status='Active' AND (
                         LOWER(TRIM(COALESCE(biometric_code,''))) IN ({marks})
                         OR LOWER(TRIM(emp_code)) IN ({marks})
                       ) LIMIT 1""",
                    lowered + lowered,
                ).fetchone()
                if er:
                    eid = int(er["id"])
                    if str(er["biometric_code"] or "").strip():
                        stored_code = str(er["biometric_code"]).strip()
                    mapped += 1
                elif stored_code not in unknown:
                    unknown.append(stored_code)
            duplicate = None
            if eid:
                duplicate = conn.execute(
                    "SELECT id FROM hrm_biometric_punches WHERE employee_id=? AND punch_at=? LIMIT 1",
                    (int(eid), punch_at),
                ).fetchone()
            if not duplicate and variants:
                marks = ",".join("?" for _ in variants)
                duplicate = conn.execute(
                    f"SELECT id FROM hrm_biometric_punches WHERE biometric_code IN ({marks}) AND punch_at=? LIMIT 1",
                    [*variants, punch_at],
                ).fetchone()
            if duplicate:
                skipped += 1
                continue
            conn.execute(
                """INSERT INTO hrm_biometric_punches(
                    employee_id, biometric_code, punch_at, punch_type, source)
                   VALUES (?,?,?,?,?)""",
                (
                    int(eid) if eid else None,
                    stored_code or str(eid or ""),
                    punch_at,
                    str(r.get("punch_type") or ""),
                    source,
                ),
            )
            inserted += 1
        unknown_note = ""
        if unknown:
            shown = ", ".join(unknown[:8])
            extra = f" +{len(unknown) - 8}" if len(unknown) > 8 else ""
            unknown_note = f". Unknown attendance codes: {shown}{extra}"
        stamp = H._now_iso()
        conn.execute(
            """UPDATE hrm_biometric_sync_state
               SET last_sync_at=?, last_ok_at=?, last_error='', note=?
               WHERE id=1""",
            (
                stamp,
                stamp,
                f"Imported {inserted} punches ({skipped} already saved) by {actor or 'system'}{unknown_note}",
            ),
        )
        conn.commit()
        return {
            "ok": True,
            "inserted": inserted,
            "skipped": skipped,
            "mapped_employees": mapped,
            "unknown_codes": unknown,
        }
    except Exception as e:
        _log.exception("biometric import failed")
        try:
            conn.execute(
                "UPDATE hrm_biometric_sync_state SET last_sync_at=?, last_error=? WHERE id=1",
                (H._now_iso(), str(e)[:500]),
            )
            conn.commit()
        except Exception:
            pass
        return {"ok": False, "error": str(e)}
    finally:
        conn.close()

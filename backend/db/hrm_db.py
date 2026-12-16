"""HRM Module DB — Employees, Responsibilities, Task Tracking, Issues, Appraisal"""
from __future__ import annotations

import os
import re
import sqlite3
from datetime import date, datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

# Performance rules cutover (IST calendar date). Rows before this stay on legacy formula.
PERFORMANCE_CUTOVER_DATE = os.environ.get("HRM_PERFORMANCE_CUTOVER", "2026-08-11").strip()[:10]


def _default_db_path() -> str:
    if os.path.isdir("/data"):
        return "/data/hrm.db"
    return os.path.join(os.path.dirname(__file__), "..", "hrm.db")


_DB = os.environ.get("HRM_DB_PATH", _default_db_path())

TASK_LOG_STATUSES = frozenset({"Done", "Partial", "Missed", "Blocked", "Leave", "N/A"})
NEUTRAL_TASK_STATUSES = frozenset({"Leave", "N/A"})
# Statuses that claim work done — require Start/Complete (or manual) time first
TIMED_TASK_STATUSES = frozenset({"Done", "Partial"})
# Performance only after Approved / Self-complete (Done without Linked To) / Auto-Approved
PERF_CREDIT_STATUSES = frozenset({"Done", "Partial"})  # Done only if approval satisfied

# HR issue lifecycle (Resolved legacy maps to Resolve)
ISSUE_STATUSES = frozenset({"Open", "Resolve", "Hold", "Cancel", "Pending", "Disputed", "Accepted"})
# Recorded faults that count on Reports → Faults. Pending / Disputed / Cancel do not.
FAULT_COUNTED_STATUSES = frozenset({"Open", "Resolve", "Resolved", "Accepted"})
ISSUE_STATUS_ALIASES = {"Resolved": "Resolve", "Closed": "Resolve", "Cancelled": "Cancel"}

TWICE_A_WEEK = "Twice a Week"
FREQUENCIES = (
    "Daily",
    TWICE_A_WEEK,
    "Weekly",
    "Fortnightly",
    "Monthly",
    "Quarterly",
    "Yearly",
    "Whenever Required",
)
PRIORITIES = ("High", "Medium", "Low", "Critical")
TIME_PERIODS = ("Morning", "Afternoon", "Evening", "Full Day", "Shift-A", "Shift-B", "Custom")
WEEKDAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
MONTH_NAMES = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
# HOD may change a locked status until end of the calendar day after first mark.
HOD_STATUS_EDIT_GRACE_DAYS = 1
# Employee may mark / Linked person may approve within task day + next 2 IST days.
TASK_WINDOW_EXTRA_DAYS = 2
# Pause/resume are unlimited — each continuous work period is stored as a time slot.
MAX_TIMER_COMPLETE_PER_DAY = 1


def today_ist() -> date:
    return datetime.now(IST).date()


def self_check_today_only(log_date: str | None) -> str:
    """Employee Check must use today's IST date — raises ValueError if not."""
    day = today_ist().isoformat()
    got = str(log_date or day)[:10]
    if got != day:
        raise ValueError("Employee Check is limited to today's tasks only")
    return day


def now_ist() -> datetime:
    return datetime.now(IST)


def _now_iso() -> str:
    return now_ist().strftime("%Y-%m-%d %H:%M:%S")


def _parse_clock(value: str | None) -> str:
    """Normalize a datetime string to 'YYYY-MM-DD HH:MM:SS'. Empty stays empty."""
    raw = str(value or "").strip().replace("T", " ")
    if not raw:
        return ""
    raw = raw[:19]
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(raw, fmt).strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
    raise ValueError("Invalid time. Use YYYY-MM-DD HH:MM")


BACKUP_ALLOCATION_UNITS = frozenset({"hours", "days"})


def timer_status(
    started_at: str | None,
    ended_at: str | None,
    paused_at: str | None = None,
) -> str:
    st = str(started_at or "").strip()
    en = str(ended_at or "").strip()
    pa = str(paused_at or "").strip()
    if st and en:
        return "Completed"
    if st and pa:
        return "Paused"
    if st:
        return "Active"
    return "Not Started"


def _seconds_between(start: str, end: str) -> int:
    if not start or not end:
        return 0
    try:
        fmt = "%Y-%m-%d %H:%M:%S"
        a = datetime.strptime(str(start)[:19], fmt)
        b = datetime.strptime(str(end)[:19], fmt)
        return max(0, int((b - a).total_seconds()))
    except ValueError:
        return 0


def _parse_backup_fields(data: dict, assignee_id: int, *, require: bool = True) -> tuple[int | None, float, str]:
    """Return (backup_employee_id, value, unit). When require=True, backup person is mandatory.

    Backup allocation duration is optional legacy metadata (no longer required in UI).
    """
    raw = data.get("backup_employee_id")
    try:
        backup_id = int(raw) if raw not in (None, "", 0, "0") else None
    except (TypeError, ValueError):
        backup_id = None
    try:
        value = float(data.get("backup_allocation_value") or 0)
    except (TypeError, ValueError):
        value = 0.0
    unit = str(data.get("backup_allocation_unit") or "days").strip().lower()
    if unit in ("hour", "hr", "hrs"):
        unit = "hours"
    if unit in ("day", "d"):
        unit = "days"
    if unit not in BACKUP_ALLOCATION_UNITS:
        unit = "days"
    if require:
        if not backup_id:
            raise ValueError("Backup person is required for mandatory responsibilities")
        if int(backup_id) == int(assignee_id):
            raise ValueError("Backup person must be different from the assigned employee")
    elif backup_id and int(backup_id) == int(assignee_id):
        raise ValueError("Backup person must be different from the assigned employee")
    if value < 0:
        value = 0.0
    return backup_id, value, unit


def _timer_payload(log: dict | None, *, events: list | None = None) -> dict:
    log = log or {}
    started = str(log.get("started_at") or "").strip()
    ended = str(log.get("ended_at") or "").strip()
    paused = str(log.get("paused_at") or "").strip()
    try:
        active_sec = int(log.get("active_seconds") or 0)
    except (TypeError, ValueError):
        active_sec = 0
    try:
        paused_sec = int(log.get("paused_seconds") or 0)
    except (TypeError, ValueError):
        paused_sec = 0
    ev = list(events or [])
    now = _now_iso()
    if started and not ended:
        if paused:
            paused_sec = paused_sec + _seconds_between(paused, now)
        else:
            seg = _last_active_segment_start(log, ev) if ev else started
            active_sec = active_sec + _seconds_between(seg, now)
    try:
        mins = int(log.get("duration_minutes") or 0)
    except (TypeError, ValueError):
        mins = 0
    if started and not ended:
        mins = active_sec // 60
    elif not mins and active_sec:
        mins = active_sec // 60
    elif not mins and started and ended:
        mins = _duration_minutes(started, ended)
    daily = _daily_active_breakdown(ev)
    if started and not ended and not paused:
        # include live open segment in daily breakdown
        seg = _last_active_segment_start(log, ev) if ev else started
        tmp: dict[str, int] = {d["date"]: d["active_seconds"] for d in daily}
        _add_span_to_days(tmp, seg, now)
        daily = [
            {"date": d, "active_seconds": sec, "active_minutes": sec // 60}
            for d, sec in sorted(tmp.items())
        ]
    return {
        "started_at": started,
        "ended_at": ended,
        "paused_at": paused,
        "duration_minutes": mins,
        "active_seconds": active_sec,
        "paused_seconds": paused_sec,
        "active_minutes": active_sec // 60,
        "paused_minutes": paused_sec // 60,
        "timer_status": timer_status(started, ended, paused),
        "timer_events": ev,
        "daily_time": daily,
        **_timer_limits_and_sessions(ev, log_date=str(log.get("log_date") or "")),
    }


def _apply_slots_to_payload(payload: dict, slots: list[dict], now: str | None = None) -> dict:
    """Overlay slot-derived totals/sessions on a timer payload (slots are the source of truth)."""
    if not slots:
        payload["time_slots"] = []
        return payload
    now = now or _now_iso()
    views = [_slot_view(s, now) for s in slots]
    total = sum(v["net_seconds"] for v in views)
    closed = [v for v in views if not v["is_open"]]
    sessions = [
        {
            "index": i,
            "slot_id": v["id"],
            "started_at": v["started_at"],
            "ended_at": v["ended_at"],
            "duration_seconds": v["net_seconds"],
            "duration_minutes": v["net_seconds"] // 60,
            "duration_label": v["duration_label"],
            "manual_edited": v["manual_edited"],
            "notes": v.get("notes") or "",
        }
        for i, v in enumerate(closed, start=1)
    ]
    closed_total = sum(v["net_seconds"] for v in closed)
    payload.update(
        {
            "time_slots": views,
            "work_sessions": sessions,
            "total_work_seconds": closed_total,
            "total_work_label": _format_duration_hm(closed_total),
            "active_seconds": total,
            "active_minutes": total // 60,
            "duration_minutes": total // 60,
            "has_manual_slots": any(v["manual_edited"] for v in views),
        }
    )
    return payload


def _count_timer_events(events: list, *types: str) -> int:
    want = {t.lower() for t in types}
    return sum(1 for e in events if str(e.get("event_type") or "").lower() in want)


def _work_sessions_for_day(events: list, log_date: str) -> list[dict]:
    """Completed work sessions (start/resume → pause/end) for one calendar day."""
    day = str(log_date)[:10]
    sessions: list[dict] = []
    open_at: str | None = None
    idx = 0
    for ev in events:
        et = str(ev.get("event_type") or "").lower()
        at = str(ev.get("event_at") or "").strip()
        if et in ("start", "resume"):
            open_at = at
        elif et in ("pause", "end") and open_at and at:
            if str(open_at)[:10] == day or str(at)[:10] == day:
                sec = _seconds_between(open_at, at)
                if sec > 0:
                    idx += 1
                    sessions.append(
                        {
                            "index": idx,
                            "started_at": open_at,
                            "ended_at": at,
                            "duration_seconds": sec,
                            "duration_minutes": sec // 60,
                            "duration_label": _format_duration_hm(sec),
                        }
                    )
            open_at = None
    return sessions


def _format_duration_hm(seconds: int) -> str:
    s = max(0, int(seconds or 0))
    h, rem = divmod(s, 3600)
    m, _ = divmod(rem, 60)
    if h:
        return f"{h:02d}h {m:02d}m"
    return f"{m:02d}m"


def _timer_limits_and_sessions(events: list, *, log_date: str) -> dict:
    ev = list(events or [])
    pause_n = _count_timer_events(ev, "pause")
    resume_n = _count_timer_events(ev, "resume")
    complete_n = _count_timer_events(ev, "end")
    sessions = _work_sessions_for_day(ev, log_date) if log_date else []
    total_sec = sum(int(s.get("duration_seconds") or 0) for s in sessions)
    return {
        "work_sessions": sessions,
        "total_work_seconds": total_sec,
        "total_work_label": _format_duration_hm(total_sec),
        "pause_count": pause_n,
        "resume_count": resume_n,
        "complete_count": complete_n,
        "pause_limit": None,
        "resume_limit": None,
        "complete_limit": MAX_TIMER_COMPLETE_PER_DAY,
        "can_pause": True,
        "can_resume": True,
        "can_complete": complete_n < MAX_TIMER_COMPLETE_PER_DAY,
    }


def _daily_active_breakdown(events: list, live_extra_from_now: int | None = None) -> list[dict]:
    """Build per-day active seconds from start/resume→pause/end segments."""
    by_day: dict[str, int] = {}
    open_at: str | None = None
    for ev in events:
        et = str(ev.get("event_type") or "")
        at = str(ev.get("event_at") or "").strip()
        if et in ("start", "resume"):
            open_at = at
        elif et in ("pause", "end") and open_at and at:
            _add_span_to_days(by_day, open_at, at)
            open_at = None
    if open_at and live_extra_from_now is None:
        _add_span_to_days(by_day, open_at, _now_iso())
    rows = [
        {"date": d, "active_seconds": sec, "active_minutes": sec // 60}
        for d, sec in sorted(by_day.items())
    ]
    return rows


def _add_span_to_days(by_day: dict[str, int], start: str, end: str) -> None:
    try:
        fmt = "%Y-%m-%d %H:%M:%S"
        a = datetime.strptime(str(start)[:19], fmt)
        b = datetime.strptime(str(end)[:19], fmt)
    except ValueError:
        return
    if b <= a:
        return
    cur = a
    while cur.date() < b.date():
        day_end = datetime.combine(cur.date(), datetime.max.time()).replace(microsecond=0)
        # use next midnight
        next_mid = datetime.combine(cur.date() + timedelta(days=1), datetime.min.time())
        sec = int((next_mid - cur).total_seconds())
        key = cur.date().isoformat()
        by_day[key] = by_day.get(key, 0) + max(0, sec)
        cur = next_mid
    sec = int((b - cur).total_seconds())
    key = cur.date().isoformat()
    by_day[key] = by_day.get(key, 0) + max(0, sec)


def in_task_action_window(task_date: str, *, as_of: date | None = None) -> bool:
    """True if as_of is within task_date .. task_date+2 (IST calendar days inclusive)."""
    as_of = as_of or today_ist()
    try:
        d0 = date.fromisoformat(str(task_date)[:10])
    except ValueError:
        return True
    return d0 <= as_of <= d0 + timedelta(days=TASK_WINDOW_EXTRA_DAYS)


def weekday_occurrence_in_month(d: date) -> int:
    """1-based count of this weekday in the month (1st Monday, 2nd Monday, …)."""
    n = 0
    for day in range(1, d.day + 1):
        if date(d.year, d.month, day).weekday() == d.weekday():
            n += 1
    return n


def quarterly_months(anchor_month: int) -> set[int]:
    """Months in the quarterly cycle starting at anchor (1-12). e.g. Jan → 1,4,7,10."""
    a = max(1, min(12, int(anchor_month or 1)))
    return {((a - 1 + i * 3) % 12) + 1 for i in range(4)}


def _connect():
    conn = sqlite3.connect(_DB)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        conn.execute("PRAGMA journal_mode=WAL")
    except Exception:
        pass
    return conn


def init_db():
    conn = _connect()
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS departments (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        name        TEXT UNIQUE NOT NULL,
        description TEXT DEFAULT '',
        hod_name    TEXT DEFAULT '',
        created_at  TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS employees (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        emp_code        TEXT UNIQUE NOT NULL,
        name            TEXT NOT NULL,
        department_id   INTEGER REFERENCES departments(id),
        designation     TEXT DEFAULT '',
        phone           TEXT DEFAULT '',
        email           TEXT DEFAULT '',
        join_date       TEXT DEFAULT '',
        status          TEXT DEFAULT 'Active',
        created_at      TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS responsibilities (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        employee_id     INTEGER NOT NULL REFERENCES employees(id),
        department_id   INTEGER REFERENCES departments(id),
        title           TEXT NOT NULL,
        description     TEXT DEFAULT '',
        frequency       TEXT DEFAULT 'Daily',
        category        TEXT DEFAULT 'General',
        added_by        TEXT DEFAULT '',
        active          INTEGER DEFAULT 1,
        created_at      TEXT DEFAULT (datetime('now')),
        updated_at      TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS task_logs (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        responsibility_id   INTEGER NOT NULL REFERENCES responsibilities(id),
        employee_id         INTEGER NOT NULL REFERENCES employees(id),
        log_date            TEXT NOT NULL,
        status              TEXT DEFAULT 'Pending',
        remarks             TEXT DEFAULT '',
        marked_by           TEXT DEFAULT '',
        marked_at           TEXT DEFAULT '',
        blocker_employee_id INTEGER REFERENCES employees(id),
        blocker_reason      TEXT DEFAULT '',
        created_at          TEXT DEFAULT (datetime('now')),
        UNIQUE(responsibility_id, log_date)
    );

    CREATE TABLE IF NOT EXISTS issue_logs (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        employee_id         INTEGER NOT NULL REFERENCES employees(id),
        department_id       INTEGER REFERENCES departments(id),
        issue_date          TEXT NOT NULL,
        issue_type          TEXT DEFAULT 'General',
        severity            TEXT DEFAULT 'Minor',
        title               TEXT NOT NULL,
        description         TEXT DEFAULT '',
        recorded_by         TEXT DEFAULT '',
        caused_by_employee_id   INTEGER REFERENCES employees(id),
        caused_by_dept_id       INTEGER REFERENCES departments(id),
        task_log_id             INTEGER REFERENCES task_logs(id),
        resolution          TEXT DEFAULT '',
        status              TEXT DEFAULT 'Open',
        created_at          TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS issue_history (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        issue_id        INTEGER NOT NULL REFERENCES issue_logs(id),
        action          TEXT NOT NULL,
        field_name      TEXT DEFAULT '',
        previous_value  TEXT DEFAULT '',
        new_value       TEXT DEFAULT '',
        user_id         INTEGER,
        user_name       TEXT DEFAULT '',
        created_at      TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS issue_comments (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        issue_id        INTEGER NOT NULL REFERENCES issue_logs(id),
        comment_text    TEXT NOT NULL,
        user_id         INTEGER,
        user_name       TEXT DEFAULT '',
        created_at      TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS issue_attachments (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        issue_id        INTEGER NOT NULL REFERENCES issue_logs(id),
        file_name       TEXT NOT NULL,
        file_url        TEXT DEFAULT '',
        content_type    TEXT DEFAULT '',
        file_size       INTEGER DEFAULT 0,
        uploaded_by     TEXT DEFAULT '',
        uploaded_by_user_id INTEGER,
        created_at      TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS issue_voice_transcriptions (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        issue_id        INTEGER,
        target_field    TEXT DEFAULT 'description',
        transcript      TEXT NOT NULL,
        status          TEXT DEFAULT 'success',
        error_message   TEXT DEFAULT '',
        user_id         INTEGER,
        user_name       TEXT DEFAULT '',
        created_at      TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS issue_notifications (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        issue_id        INTEGER,
        event_type      TEXT NOT NULL,
        recipient_user_id INTEGER,
        message         TEXT DEFAULT '',
        channel         TEXT DEFAULT 'in_app',
        is_read         INTEGER DEFAULT 0,
        created_at      TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS one_time_tasks (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        employee_id         INTEGER NOT NULL REFERENCES employees(id),
        department_id       INTEGER REFERENCES departments(id),
        title               TEXT NOT NULL,
        description         TEXT DEFAULT '',
        due_date            TEXT DEFAULT '',
        assigned_by         TEXT DEFAULT '',
        status              TEXT DEFAULT 'Pending',
        started_at          TEXT DEFAULT '',
        completed_at        TEXT DEFAULT '',
        approved_at         TEXT DEFAULT '',
        approved_by         TEXT DEFAULT '',
        duration_minutes    INTEGER DEFAULT 0,
        completion_notes    TEXT DEFAULT '',
        approval_notes      TEXT DEFAULT '',
        active              INTEGER DEFAULT 1,
        created_at          TEXT DEFAULT (datetime('now')),
        updated_at          TEXT DEFAULT (datetime('now'))
    );
    """)

    for sql in (
        "ALTER TABLE task_logs ADD COLUMN blocker_employee_id INTEGER REFERENCES employees(id)",
        "ALTER TABLE task_logs ADD COLUMN blocker_reason TEXT DEFAULT ''",
        "ALTER TABLE issue_logs ADD COLUMN recorded_by_user_id INTEGER",
        "ALTER TABLE issue_logs ADD COLUMN subject_user_id INTEGER",
        "ALTER TABLE issue_logs ADD COLUMN caused_by_user_id INTEGER",
        "ALTER TABLE issue_logs ADD COLUMN subject_user_name TEXT DEFAULT ''",
        "ALTER TABLE issue_logs ADD COLUMN caused_by_user_name TEXT DEFAULT ''",
        "ALTER TABLE issue_logs ADD COLUMN updated_at TEXT DEFAULT ''",
        "ALTER TABLE issue_logs ADD COLUMN designation TEXT DEFAULT ''",
        # Responsibilities enhancements
        "ALTER TABLE responsibilities ADD COLUMN priority TEXT DEFAULT 'Medium'",
        "ALTER TABLE responsibilities ADD COLUMN mandatory INTEGER DEFAULT 0",
        "ALTER TABLE responsibilities ADD COLUMN schedule_weekday TEXT DEFAULT ''",
        "ALTER TABLE responsibilities ADD COLUMN schedule_month_day INTEGER DEFAULT 0",
        "ALTER TABLE responsibilities ADD COLUMN time_period TEXT DEFAULT ''",
        # One-time tasks enhancements
        "ALTER TABLE one_time_tasks ADD COLUMN priority TEXT DEFAULT 'Medium'",
        "ALTER TABLE one_time_tasks ADD COLUMN manual_duration_minutes INTEGER DEFAULT 0",
        # Org hierarchy
        "ALTER TABLE employees ADD COLUMN reports_to_employee_id INTEGER REFERENCES employees(id)",
        "ALTER TABLE departments ADD COLUMN parent_department_id INTEGER REFERENCES departments(id)",
        # Issue audio attachments (data URL / base64 payload stored in file_url when small)
        "ALTER TABLE issue_attachments ADD COLUMN attachment_kind TEXT DEFAULT 'file'",
        # Final confirmation: schedules, linked approval, reassignment
        "ALTER TABLE responsibilities ADD COLUMN schedule_month INTEGER DEFAULT 0",
        "ALTER TABLE responsibilities ADD COLUMN linked_to_employee_id INTEGER",
        "ALTER TABLE one_time_tasks ADD COLUMN linked_to_employee_id INTEGER",
        "ALTER TABLE task_logs ADD COLUMN approval_status TEXT DEFAULT ''",
        "ALTER TABLE task_logs ADD COLUMN approved_by TEXT DEFAULT ''",
        "ALTER TABLE task_logs ADD COLUMN approved_at TEXT DEFAULT ''",
        "ALTER TABLE task_logs ADD COLUMN is_reassignment INTEGER DEFAULT 0",
        "ALTER TABLE task_logs ADD COLUMN reassigned_from_employee_id INTEGER DEFAULT 0",
        "ALTER TABLE task_logs ADD COLUMN reassignment_clone_id INTEGER DEFAULT 0",
        # Daily work report (DWR) time tracking per responsibility/day
        "ALTER TABLE task_logs ADD COLUMN started_at TEXT DEFAULT ''",
        "ALTER TABLE task_logs ADD COLUMN ended_at TEXT DEFAULT ''",
        "ALTER TABLE task_logs ADD COLUMN duration_minutes INTEGER DEFAULT 0",
        # Pause/resume + accumulated active/paused seconds
        "ALTER TABLE task_logs ADD COLUMN paused_at TEXT DEFAULT ''",
        "ALTER TABLE task_logs ADD COLUMN active_seconds INTEGER DEFAULT 0",
        "ALTER TABLE task_logs ADD COLUMN paused_seconds INTEGER DEFAULT 0",
        # Mandatory backup person + allocation duration on responsibilities / one-time tasks
        "ALTER TABLE responsibilities ADD COLUMN backup_employee_id INTEGER",
        "ALTER TABLE responsibilities ADD COLUMN backup_allocation_value REAL DEFAULT 0",
        "ALTER TABLE responsibilities ADD COLUMN backup_allocation_unit TEXT DEFAULT 'days'",
        "ALTER TABLE one_time_tasks ADD COLUMN backup_employee_id INTEGER",
        "ALTER TABLE one_time_tasks ADD COLUMN backup_allocation_value REAL DEFAULT 0",
        "ALTER TABLE one_time_tasks ADD COLUMN backup_allocation_unit TEXT DEFAULT 'days'",
        # One-time task pause / session tracking (3-hour auto-pause)
        "ALTER TABLE one_time_tasks ADD COLUMN paused_at TEXT DEFAULT ''",
        "ALTER TABLE one_time_tasks ADD COLUMN active_seconds INTEGER DEFAULT 0",
        "ALTER TABLE one_time_tasks ADD COLUMN paused_seconds INTEGER DEFAULT 0",
        "ALTER TABLE one_time_tasks ADD COLUMN session_started_at TEXT DEFAULT ''",
        "ALTER TABLE one_time_tasks ADD COLUMN auto_paused INTEGER DEFAULT 0",
        # Expected time + KPI weightage on responsibilities (Time Period retained for legacy data)
        "ALTER TABLE responsibilities ADD COLUMN expected_time TEXT DEFAULT ''",
        "ALTER TABLE responsibilities ADD COLUMN expected_minutes INTEGER DEFAULT 0",
        "ALTER TABLE responsibilities ADD COLUMN kpi_weightage REAL DEFAULT 0",
        # Dynamic schedule rule (e.g. "2nd Saturday", "Last Working Day")
        "ALTER TABLE responsibilities ADD COLUMN schedule_rule TEXT DEFAULT ''",
        # Linked approval sent timestamp (2-day auto-approval clock)
        "ALTER TABLE task_logs ADD COLUMN approval_sent_at TEXT DEFAULT ''",
        # One-time task Hold + auto-approval flag
        "ALTER TABLE one_time_tasks ADD COLUMN hold_until TEXT DEFAULT ''",
        "ALTER TABLE one_time_tasks ADD COLUMN hold_prev_status TEXT DEFAULT ''",
        "ALTER TABLE one_time_tasks ADD COLUMN hold_reason TEXT DEFAULT ''",
        "ALTER TABLE one_time_tasks ADD COLUMN held_at TEXT DEFAULT ''",
        "ALTER TABLE one_time_tasks ADD COLUMN held_by TEXT DEFAULT ''",
        "ALTER TABLE one_time_tasks ADD COLUMN auto_approved INTEGER DEFAULT 0",
        # Linked-person review: how much of the work was achieved (0–100)
        "ALTER TABLE task_logs ADD COLUMN achievement_pct INTEGER",
        "ALTER TABLE task_logs ADD COLUMN approval_employee_id INTEGER",
        "ALTER TABLE one_time_tasks ADD COLUMN achievement_pct INTEGER",
        "ALTER TABLE one_time_tasks ADD COLUMN completion_status TEXT DEFAULT ''",
    ):
        try:
            conn.execute(sql)
        except sqlite3.OperationalError:
            pass

    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS hrm_task_audit (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_type     TEXT NOT NULL,
            entity_id       INTEGER,
            action          TEXT NOT NULL,
            old_value       TEXT DEFAULT '',
            new_value       TEXT DEFAULT '',
            actor           TEXT DEFAULT '',
            notes           TEXT DEFAULT '',
            created_at      TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS day_reassignment_clones (
            id                          INTEGER PRIMARY KEY AUTOINCREMENT,
            original_responsibility_id  INTEGER NOT NULL REFERENCES responsibilities(id),
            original_employee_id        INTEGER NOT NULL REFERENCES employees(id),
            assignee_employee_id        INTEGER NOT NULL REFERENCES employees(id),
            reassignment_date           TEXT NOT NULL,
            title                       TEXT DEFAULT '',
            status                      TEXT DEFAULT 'Pending',
            remarks                     TEXT DEFAULT '',
            marked_by                   TEXT DEFAULT '',
            marked_at                   TEXT DEFAULT '',
            assigned_by                 TEXT DEFAULT '',
            created_at                  TEXT DEFAULT (datetime('now')),
            UNIQUE(original_responsibility_id, reassignment_date)
        );
        CREATE TABLE IF NOT EXISTS hrm_resp_carry_forward (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            responsibility_id   INTEGER NOT NULL REFERENCES responsibilities(id),
            employee_id         INTEGER NOT NULL,
            source_log_id       INTEGER,
            pending_since       TEXT NOT NULL,
            carry_date          TEXT NOT NULL,
            status              TEXT DEFAULT 'Open',
            closed_log_id       INTEGER,
            closed_on           TEXT DEFAULT '',
            created_by          TEXT DEFAULT '',
            created_at          TEXT DEFAULT (datetime('now'))
        );
        CREATE INDEX IF NOT EXISTS idx_carry_emp ON hrm_resp_carry_forward(employee_id, status, carry_date);
        CREATE TABLE IF NOT EXISTS task_timer_events (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            task_log_id         INTEGER NOT NULL REFERENCES task_logs(id),
            responsibility_id   INTEGER NOT NULL,
            employee_id         INTEGER NOT NULL,
            log_date            TEXT NOT NULL,
            event_type          TEXT NOT NULL,
            event_at            TEXT NOT NULL,
            actor               TEXT DEFAULT '',
            notes               TEXT DEFAULT '',
            created_at          TEXT DEFAULT (datetime('now'))
        );
        CREATE INDEX IF NOT EXISTS idx_timer_events_log ON task_timer_events(task_log_id, id);
        CREATE INDEX IF NOT EXISTS idx_timer_events_emp_date ON task_timer_events(employee_id, log_date);
        CREATE TABLE IF NOT EXISTS task_approval_notifications (
            id                      INTEGER PRIMARY KEY AUTOINCREMENT,
            task_log_id             INTEGER NOT NULL,
            responsibility_id       INTEGER NOT NULL,
            linked_to_employee_id   INTEGER NOT NULL,
            assignee_employee_id    INTEGER NOT NULL,
            log_date                TEXT NOT NULL,
            title                   TEXT DEFAULT '',
            assignee_name           TEXT DEFAULT '',
            message                 TEXT DEFAULT '',
            is_read                 INTEGER DEFAULT 0,
            created_at              TEXT DEFAULT (datetime('now'))
        );
        CREATE INDEX IF NOT EXISTS idx_approval_notif_linked
            ON task_approval_notifications(linked_to_employee_id, is_read, id);
        CREATE TABLE IF NOT EXISTS hrm_time_slots (
            id                    INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_type           TEXT NOT NULL,
            entity_id             INTEGER NOT NULL,
            responsibility_id     INTEGER,
            employee_id           INTEGER NOT NULL,
            log_date              TEXT NOT NULL,
            started_at            TEXT NOT NULL,
            ended_at              TEXT DEFAULT '',
            duration_seconds      INTEGER DEFAULT 0,
            break_mode            TEXT DEFAULT '',
            break_deduct_seconds  INTEGER DEFAULT 0,
            notes                 TEXT DEFAULT '',
            manual_edited         INTEGER DEFAULT 0,
            original_started_at   TEXT DEFAULT '',
            original_ended_at     TEXT DEFAULT '',
            edited_by             TEXT DEFAULT '',
            edited_at             TEXT DEFAULT '',
            source                TEXT DEFAULT 'timer',
            end_reason            TEXT DEFAULT '',
            created_at            TEXT DEFAULT (datetime('now'))
        );
        CREATE INDEX IF NOT EXISTS idx_slots_entity ON hrm_time_slots(entity_type, entity_id, id);
        CREATE INDEX IF NOT EXISTS idx_slots_emp_start ON hrm_time_slots(employee_id, started_at);
        CREATE INDEX IF NOT EXISTS idx_slots_emp_date ON hrm_time_slots(employee_id, log_date);
        CREATE TABLE IF NOT EXISTS hrm_office_sessions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            employee_id     INTEGER NOT NULL,
            work_date       TEXT NOT NULL,
            office_start    TEXT DEFAULT '',
            office_close    TEXT DEFAULT '',
            started_by      TEXT DEFAULT '',
            closed_by       TEXT DEFAULT '',
            notes           TEXT DEFAULT '',
            created_at      TEXT DEFAULT (datetime('now')),
            updated_at      TEXT DEFAULT '',
            UNIQUE(employee_id, work_date)
        );
        CREATE TABLE IF NOT EXISTS hrm_leaves (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            employee_id     INTEGER NOT NULL,
            from_date       TEXT NOT NULL,
            to_date         TEXT NOT NULL,
            days            INTEGER DEFAULT 0,
            reason          TEXT DEFAULT '',
            status          TEXT DEFAULT 'Approved',
            backup_clones   INTEGER DEFAULT 0,
            restored_at     TEXT DEFAULT '',
            created_by      TEXT DEFAULT '',
            created_at      TEXT DEFAULT (datetime('now')),
            cancelled_by    TEXT DEFAULT '',
            cancelled_at    TEXT DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_leaves_emp ON hrm_leaves(employee_id, from_date, to_date);
        CREATE TABLE IF NOT EXISTS hrm_holidays (
            holiday_date    TEXT PRIMARY KEY,
            name            TEXT DEFAULT '',
            created_by      TEXT DEFAULT '',
            created_at      TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS hrm_meta (
            key     TEXT PRIMARY KEY,
            value   TEXT DEFAULT ''
        );
        """
    )
    _backfill_time_slots(conn)
    for sql in (
        # HOD/Admin status correction marker (blue rows in reports) + editor role in audit
        "ALTER TABLE task_logs ADD COLUMN hod_edited INTEGER DEFAULT 0",
        "ALTER TABLE task_logs ADD COLUMN hod_edit_count INTEGER DEFAULT 0",
        "ALTER TABLE task_logs ADD COLUMN hod_original_status TEXT DEFAULT ''",
        "ALTER TABLE task_logs ADD COLUMN hod_edited_by TEXT DEFAULT ''",
        "ALTER TABLE task_logs ADD COLUMN hod_edited_role TEXT DEFAULT ''",
        "ALTER TABLE task_logs ADD COLUMN hod_edited_at TEXT DEFAULT ''",
        "ALTER TABLE hrm_task_audit ADD COLUMN actor_role TEXT DEFAULT ''",
    ):
        try:
            conn.execute(sql)
        except sqlite3.OperationalError:
            pass

    # Lifecycle rename: Resolved → Resolve (keep legacy display mapping)
    try:
        conn.execute("UPDATE issue_logs SET status='Resolve' WHERE status='Resolved'")
    except sqlite3.OperationalError:
        pass

    conn.execute(
        "UPDATE one_time_tasks SET status='Done' WHERE status='Completed'"
    )
    for idx_sql in (
        "CREATE INDEX IF NOT EXISTS idx_issue_logs_status ON issue_logs(status)",
        "CREATE INDEX IF NOT EXISTS idx_issue_logs_emp ON issue_logs(employee_id)",
        "CREATE INDEX IF NOT EXISTS idx_issue_logs_date ON issue_logs(issue_date)",
        "CREATE INDEX IF NOT EXISTS idx_issue_history_issue ON issue_history(issue_id, id)",
        "CREATE INDEX IF NOT EXISTS idx_issue_comments_issue ON issue_comments(issue_id)",
        "CREATE INDEX IF NOT EXISTS idx_resp_freq ON responsibilities(frequency)",
        "CREATE INDEX IF NOT EXISTS idx_resp_priority ON responsibilities(priority)",
        "CREATE INDEX IF NOT EXISTS idx_ott_priority ON one_time_tasks(priority)",
        "CREATE INDEX IF NOT EXISTS idx_emp_reports ON employees(reports_to_employee_id)",
        "CREATE INDEX IF NOT EXISTS idx_task_logs_approval ON task_logs(approval_status)",
        "CREATE INDEX IF NOT EXISTS idx_reassign_day ON day_reassignment_clones(assignee_employee_id, reassignment_date)",
    ):
        try:
            conn.execute(idx_sql)
        except sqlite3.OperationalError:
            pass
    # Cross-department assignment workflow (columns on responsibilities/one_time_tasks + tables)
    from ..services import hrm_assignment_workflow as _assignment_wf

    _assignment_wf.ensure_schema(conn)
    conn.commit()
    conn.close()


def write_task_audit(
    entity_type: str,
    entity_id: int | None,
    action: str,
    *,
    old_value: str = "",
    new_value: str = "",
    actor: str = "",
    notes: str = "",
    actor_role: str = "",
    conn=None,
) -> None:
    owns = conn is None
    if owns:
        conn = _connect()
    conn.execute(
        """INSERT INTO hrm_task_audit(entity_type, entity_id, action, old_value, new_value, actor, notes,
                                      created_at, actor_role)
           VALUES(?,?,?,?,?,?,?,?,?)""",
        (
            entity_type,
            entity_id,
            action,
            old_value or "",
            new_value or "",
            actor or "",
            notes or "",
            _now_iso(),
            actor_role or "",
        ),
    )
    if owns:
        conn.commit()
        conn.close()


# ── Time slots: single source of truth for working time ──────────────────────

SLOT_RESP = "responsibility"
SLOT_ONE_TIME = "one_time"
SLOT_ENTITY_TYPES = frozenset({SLOT_RESP, SLOT_ONE_TIME})
BREAK_WINDOWS = (
    ("Lunch Break", "13:00:00", "13:30:00"),
    ("Tea Break", "16:00:00", "16:15:00"),
)
_TS_FMT = "%Y-%m-%d %H:%M:%S"


def _ts(value: str) -> datetime:
    return datetime.strptime(str(value)[:19], _TS_FMT)


def _overlap_seconds(a0: datetime, a1: datetime, b0: datetime, b1: datetime) -> int:
    lo = max(a0, b0)
    hi = min(a1, b1)
    return max(0, int((hi - lo).total_seconds()))


def _fmt_clock_12h(t: str) -> str:
    return datetime.strptime(t, "%H:%M:%S").strftime("%I:%M %p").lstrip("0")


def break_overlaps(started_at: str, ended_at: str) -> list[dict]:
    """Overlap of one interval with each configured break, per calendar day (midnight-safe)."""
    if not started_at or not ended_at:
        return []
    try:
        a, b = _ts(started_at), _ts(ended_at)
    except ValueError:
        return []
    if b <= a:
        return []
    out: list[dict] = []
    d = a.date()
    while d <= b.date():
        for name, s, e in BREAK_WINDOWS:
            w0 = datetime.combine(d, datetime.strptime(s, "%H:%M:%S").time())
            w1 = datetime.combine(d, datetime.strptime(e, "%H:%M:%S").time())
            sec = _overlap_seconds(a, b, w0, w1)
            if sec > 0:
                out.append(
                    {
                        "name": name,
                        "date": d.isoformat(),
                        "window": f"{_fmt_clock_12h(s)} – {_fmt_clock_12h(e)}",
                        "break_seconds": int((w1 - w0).total_seconds()),
                        "overlap_seconds": sec,
                    }
                )
        d += timedelta(days=1)
    return out


def _slot_view(slot: dict, now: str | None = None) -> dict:
    d = dict(slot)
    now = now or _now_iso()
    is_open = not str(d.get("ended_at") or "").strip()
    if is_open:
        gross = _seconds_between(d.get("started_at") or "", now)
        ded = 0
    else:
        gross = int(d.get("duration_seconds") or 0)
        ded = int(d.get("break_deduct_seconds") or 0)
    net = max(0, gross - ded)
    d["is_open"] = is_open
    d["gross_seconds"] = gross
    d["net_seconds"] = net
    d["duration_minutes"] = net // 60
    d["duration_label"] = _format_duration_hm(net)
    d["manual_edited"] = int(d.get("manual_edited") or 0)
    d["break_deduct_seconds"] = ded
    return d


def _list_slots(conn, entity_type: str, entity_id: int) -> list[dict]:
    rows = conn.execute(
        """SELECT * FROM hrm_time_slots WHERE entity_type=? AND entity_id=?
           ORDER BY started_at, id""",
        (entity_type, int(entity_id)),
    ).fetchall()
    return [dict(r) for r in rows]


def _slots_by_entity(conn, entity_type: str, entity_ids: list[int]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    ids = [int(i) for i in entity_ids if i]
    for i in range(0, len(ids), 500):
        chunk = ids[i : i + 500]
        marks = ",".join("?" * len(chunk))
        rows = conn.execute(
            f"""SELECT * FROM hrm_time_slots WHERE entity_type=? AND entity_id IN ({marks})
                ORDER BY started_at, id""",
            (entity_type, *chunk),
        ).fetchall()
        for r in rows:
            out.setdefault(int(r["entity_id"]), []).append(dict(r))
    return out


def _close_open_slots(conn, entity_type: str, entity_id: int, ended_at: str, *, reason: str = "") -> int:
    rows = conn.execute(
        """SELECT id, started_at FROM hrm_time_slots
           WHERE entity_type=? AND entity_id=? AND IFNULL(ended_at,'')=''""",
        (entity_type, int(entity_id)),
    ).fetchall()
    for r in rows:
        start = str(r["started_at"])
        end = ended_at if ended_at and ended_at >= start else start
        conn.execute(
            """UPDATE hrm_time_slots SET ended_at=?, duration_seconds=?, end_reason=?
               WHERE id=?""",
            (end, _seconds_between(start, end), reason or "", int(r["id"])),
        )
    return len(rows)


def _open_slot(
    conn,
    *,
    entity_type: str,
    entity_id: int,
    employee_id: int,
    log_date: str,
    started_at: str,
    responsibility_id: int | None = None,
    source: str = "timer",
) -> int:
    _close_open_slots(conn, entity_type, entity_id, started_at, reason="superseded")
    cur = conn.execute(
        """INSERT INTO hrm_time_slots(
            entity_type, entity_id, responsibility_id, employee_id, log_date, started_at, source
        ) VALUES(?,?,?,?,?,?,?)""",
        (
            entity_type,
            int(entity_id),
            responsibility_id,
            int(employee_id),
            str(log_date)[:10],
            started_at,
            source,
        ),
    )
    return int(cur.lastrowid)


def _insert_closed_slot(
    conn,
    *,
    entity_type: str,
    entity_id: int,
    employee_id: int,
    log_date: str,
    started_at: str,
    ended_at: str,
    responsibility_id: int | None = None,
    source: str = "timer",
    duration_seconds: int | None = None,
    manual: bool = False,
    notes: str = "",
    actor: str = "",
) -> int:
    dur = _seconds_between(started_at, ended_at) if duration_seconds is None else int(duration_seconds)
    edited_at = _now_iso() if manual else ""
    cur = conn.execute(
        """INSERT INTO hrm_time_slots(
            entity_type, entity_id, responsibility_id, employee_id, log_date, started_at,
            ended_at, duration_seconds, notes, manual_edited, edited_by, edited_at, source,
            end_reason
        ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            entity_type,
            int(entity_id),
            responsibility_id,
            int(employee_id),
            str(log_date)[:10],
            started_at,
            ended_at,
            max(0, dur),
            notes or "",
            1 if manual else 0,
            actor if manual else "",
            edited_at,
            source,
            "manual" if manual else "",
        ),
    )
    return int(cur.lastrowid)


def _recompute_entity_totals(conn, entity_type: str, entity_id: int) -> int | None:
    """Store closed-slot net seconds on the parent row. No-op when the entity has no slots."""
    has = conn.execute(
        "SELECT 1 FROM hrm_time_slots WHERE entity_type=? AND entity_id=? LIMIT 1",
        (entity_type, int(entity_id)),
    ).fetchone()
    if not has:
        return None
    row = conn.execute(
        """SELECT COALESCE(SUM(MAX(0, duration_seconds - break_deduct_seconds)), 0) AS s
           FROM hrm_time_slots
           WHERE entity_type=? AND entity_id=? AND IFNULL(ended_at,'')!=''""",
        (entity_type, int(entity_id)),
    ).fetchone()
    total = int(row["s"] or 0)
    if entity_type == SLOT_RESP:
        conn.execute(
            "UPDATE task_logs SET active_seconds=?, duration_minutes=? WHERE id=?",
            (total, total // 60, int(entity_id)),
        )
    else:
        t = conn.execute(
            "SELECT COALESCE(manual_duration_minutes,0) AS m FROM one_time_tasks WHERE id=?",
            (int(entity_id),),
        ).fetchone()
        if t and int(t["m"] or 0) > 0:
            conn.execute(
                "UPDATE one_time_tasks SET active_seconds=? WHERE id=?",
                (total, int(entity_id)),
            )
        else:
            conn.execute(
                "UPDATE one_time_tasks SET active_seconds=?, duration_minutes=? WHERE id=?",
                (total, total // 60, int(entity_id)),
            )
    return total


def entity_break_overlaps(conn, entity_type: str, entity_id: int, *, now: str | None = None) -> list[dict]:
    """Aggregate break overlaps across the entity's slots (open slot counted up to now)."""
    now = now or _now_iso()
    agg: dict[tuple, dict] = {}
    for s in _list_slots(conn, entity_type, entity_id):
        end = str(s.get("ended_at") or "").strip() or now
        for o in break_overlaps(str(s["started_at"]), end):
            key = (o["name"], o["date"])
            cur = agg.setdefault(key, {**o, "overlap_seconds": 0})
            cur["overlap_seconds"] = min(o["break_seconds"], cur["overlap_seconds"] + o["overlap_seconds"])
    out = sorted(agg.values(), key=lambda x: (x["date"], x["window"]))
    for o in out:
        o["break_minutes"] = o["break_seconds"] // 60
        o["overlap_minutes"] = round(o["overlap_seconds"] / 60, 1)
    return out


def _apply_break_decision(conn, entity_type: str, entity_id: int, decision: str, *, actor: str = "") -> int:
    """decision: 'count' keeps break as work; 'deduct' removes only the actual overlap."""
    total = 0
    for s in _list_slots(conn, entity_type, entity_id):
        end = str(s.get("ended_at") or "").strip()
        if not end:
            continue
        ov = sum(o["overlap_seconds"] for o in break_overlaps(str(s["started_at"]), end))
        if ov <= 0:
            continue
        ded = min(ov, int(s.get("duration_seconds") or 0)) if decision == "deduct" else 0
        total += ded
        conn.execute(
            "UPDATE hrm_time_slots SET break_mode=?, break_deduct_seconds=? WHERE id=?",
            (decision, ded, int(s["id"])),
        )
    write_task_audit(
        entity_type,
        entity_id,
        "break_deducted" if decision == "deduct" else "break_counted",
        new_value=str(total),
        actor=actor,
        notes="Break overlap deducted from working time"
        if decision == "deduct"
        else "Break overlap counted as working time",
        conn=conn,
    )
    return total


def _backfill_time_slots(conn) -> None:
    """One-time: derive slots from existing timer events / one-time session fields."""
    if conn.execute("SELECT 1 FROM hrm_meta WHERE key='slots_backfill_v1'").fetchone():
        return
    logs = conn.execute(
        """SELECT id, responsibility_id, employee_id, log_date,
                  COALESCE(started_at,'') AS started_at, COALESCE(ended_at,'') AS ended_at,
                  COALESCE(paused_at,'') AS paused_at
           FROM task_logs WHERE IFNULL(started_at,'') != ''"""
    ).fetchall()
    for lg in logs:
        lid = int(lg["id"])
        if conn.execute(
            "SELECT 1 FROM hrm_time_slots WHERE entity_type=? AND entity_id=? LIMIT 1",
            (SLOT_RESP, lid),
        ).fetchone():
            continue
        events = conn.execute(
            "SELECT event_type, event_at FROM task_timer_events WHERE task_log_id=? ORDER BY id",
            (lid,),
        ).fetchall()
        segs: list[tuple[str, str]] = []
        open_at: str | None = None
        for ev in events:
            et = str(ev["event_type"] or "").lower()
            at = str(ev["event_at"] or "").strip()
            if et in ("start", "resume"):
                open_at = at
            elif et in ("pause", "end") and open_at and at:
                segs.append((open_at, at))
                open_at = None
        started, ended, paused = lg["started_at"], lg["ended_at"], lg["paused_at"]
        if not events:
            if ended:
                segs.append((started, ended))
            elif paused:
                segs.append((started, paused))
            else:
                open_at = started
        common = dict(
            entity_type=SLOT_RESP,
            entity_id=lid,
            employee_id=int(lg["employee_id"]),
            log_date=str(lg["log_date"]),
            responsibility_id=int(lg["responsibility_id"]),
        )
        for a, b in segs:
            _insert_closed_slot(conn, started_at=a, ended_at=b, source="backfill", **common)
        if open_at and not ended and not paused:
            _open_slot(conn, started_at=open_at, source="backfill", **common)
    tasks = conn.execute(
        """SELECT * FROM one_time_tasks WHERE IFNULL(started_at,'') != ''"""
    ).fetchall()
    for t in tasks:
        td = dict(t)
        tid = int(td["id"])
        if conn.execute(
            "SELECT 1 FROM hrm_time_slots WHERE entity_type=? AND entity_id=? LIMIT 1",
            (SLOT_ONE_TIME, tid),
        ).fetchone():
            continue
        started = str(td.get("started_at") or "").strip()
        active = int(td.get("active_seconds") or 0)
        status = str(td.get("status") or "")
        common = dict(
            entity_type=SLOT_ONE_TIME,
            entity_id=tid,
            employee_id=int(td["employee_id"]),
            log_date=started[:10],
        )
        if status == "In Progress":
            paused = str(td.get("paused_at") or "").strip()
            if paused:
                _insert_closed_slot(
                    conn, started_at=started, ended_at=paused, source="legacy",
                    duration_seconds=active or None, **common,
                )
            else:
                session = str(td.get("session_started_at") or "").strip() or started
                if active > 0 and session > started:
                    _insert_closed_slot(
                        conn, started_at=started, ended_at=session, source="legacy",
                        duration_seconds=active, **common,
                    )
                _open_slot(conn, started_at=session, source="legacy", **common)
        else:
            end = str(td.get("completed_at") or "").strip() or str(td.get("paused_at") or "").strip()
            if end:
                _insert_closed_slot(
                    conn, started_at=started, ended_at=end, source="legacy",
                    duration_seconds=active or None, **common,
                )
    conn.execute(
        "INSERT OR REPLACE INTO hrm_meta(key, value) VALUES('slots_backfill_v1', ?)",
        (_now_iso(),),
    )


def parse_duration_to_minutes(value) -> int:
    """Parse minutes (int) or HH:MM / H:MM time strings into minutes. Raises ValueError."""
    if value is None or value == "":
        raise ValueError("Duration is required")
    if isinstance(value, (int, float)):
        mins = int(value)
        if mins < 0:
            raise ValueError("Duration cannot be negative")
        return mins
    s = str(value).strip()
    if not s:
        raise ValueError("Duration is required")
    if s.isdigit():
        return max(0, int(s))
    # HH:MM or H:MM
    if ":" in s:
        parts = s.split(":")
        if len(parts) != 2:
            raise ValueError("Time must be HH:MM")
        h_s, m_s = parts[0].strip(), parts[1].strip()
        if not h_s.isdigit() or not m_s.isdigit():
            raise ValueError("Time must be HH:MM")
        h, m = int(h_s), int(m_s)
        if h < 0 or m < 0 or m > 59:
            raise ValueError("Invalid time (minutes 0-59)")
        return h * 60 + m
    # "30m", "30 min", "1h", "1h 30m"
    lower = s.lower().replace(",", " ")
    m = re.fullmatch(
        r"(?:(\d+)\s*h(?:ours?)?)?\s*(?:(\d+)\s*m(?:in(?:utes?)?)?)?",
        lower,
    )
    if m and (m.group(1) or m.group(2)):
        hours = int(m.group(1) or 0)
        mins = int(m.group(2) or 0)
        return hours * 60 + mins
    raise ValueError("Invalid duration format (use minutes or HH:MM)")


def parse_optional_expected_time(value) -> tuple[str, int]:
    """Return (display_string, minutes). Empty input → ('', 0). Invalid non-empty raises ValueError."""
    if value is None:
        return "", 0
    s = str(value).strip()
    if not s:
        return "", 0
    mins = parse_duration_to_minutes(s)
    return s, mins


def parse_optional_kpi_weightage(value) -> float:
    """Optional KPI weightage 0–100. Empty → 0. Raises ValueError if out of range."""
    if value is None or value == "":
        return 0.0
    try:
        w = float(str(value).strip().replace("%", ""))
    except (TypeError, ValueError) as e:
        raise ValueError("KPI weightage must be a number between 0 and 100") from e
    if w < 0 or w > 100:
        raise ValueError("KPI weightage must be between 0 and 100")
    return round(w, 2)


def is_sunday_ist(check_date: str | date | None) -> bool:
    """True when the calendar date is Sunday in the business timezone (IST)."""
    if check_date is None:
        d = today_ist()
    elif isinstance(check_date, date):
        d = check_date
    else:
        d = date.fromisoformat(str(check_date)[:10])
    return d.weekday() == 6


def count_working_days_ist(from_date: str, to_date: str) -> int:
    """Count IST calendar days in [from_date, to_date] excluding Sundays."""
    d0 = date.fromisoformat(str(from_date)[:10])
    d1 = date.fromisoformat(str(to_date)[:10])
    if d1 < d0:
        return 0
    n = 0
    cur = d0
    while cur <= d1:
        if cur.weekday() != 6:
            n += 1
        cur += timedelta(days=1)
    return n


# Simplified template. Legacy columns (schedule_weekday, schedule_month_day, schedule_month,
# schedule_rule, linked_person_code, linked_person_name) are still accepted on import.
RESPONSIBILITY_IMPORT_COLUMNS = (
    "employee_code",
    "employee_name",
    "title",
    "description",
    "Frequency",
    "Schedule Value",
    "Occurrence Day",
    "Linked Person",
    "category",
    "priority",
    "mandatory",
    "expected_time",
    "kpi_weightage",
    "backup_employee_code",
    "added_by",
)

TASK_IMPORT_COLUMNS = (
    "employee_code",
    "employee_name",
    "title",
    "description",
    "due_date",
    "priority",
    "assigned_by",
)


def responsibility_import_template_csv() -> str:
    header = ",".join(RESPONSIBILITY_IMPORT_COLUMNS)
    examples = [
        "EMP001,Sample Employee,Morning stock check,Count warehouse,Daily,Daily,N/A,,General,Medium,yes,30,10,EMP002,Admin",
        "EMP001,,Supplier calls,,Twice in a week,Monday/Thursday,N/A,EMP003,General,Medium,no,0:30,5,,Admin",
        "EMP001,,Weekly review,,Weekly,All,Monday,,General,High,no,1:00,5,,Admin",
        "EMP001,,Vendor follow-up,,Fortnightly,2nd,Monday,EMP003,General,Medium,no,1:00,5,,Admin",
        "EMP001,,Stock reconciliation,,Monthly,3rd,Thursday,,General,High,no,2:00,5,,Admin",
        "EMP001,,Salary sheet,,Monthly,Fixed Date,25,Boss Name,General,High,no,2:00,5,,Admin",
        "EMP001,,Quarterly GST review,,Quarterly,March,N/A,,General,High,no,3:00,5,,Admin",
        "EMP001,,Annual audit prep,,Yearly,April,N/A,,General,High,no,4:00,5,,Admin",
    ]
    return "\n".join([header, *examples]) + "\n"


def task_import_template_csv() -> str:
    header = ",".join(TASK_IMPORT_COLUMNS)
    examples = [
        "EMP001,Sample Employee,Urgent floor walk,Boss asked verbally,2026-09-22,High,Self",
    ]
    return "\n".join([header, *examples]) + "\n"


def is_schedule_due(
    frequency: str,
    check_date: str,
    weekday: str = "",
    month_day: int = 0,
    schedule_month: int = 0,
) -> bool:
    """True if a responsibility should appear on check_date for its frequency/schedule.

    Fortnightly: 2nd and 4th occurrence of the selected weekday each month.
    Quarterly: anchor month (1–12) then every 3 months; no day selection (due all days in cycle months).
    Whenever Required: always available (UI lists at bottom of Employee Check).
    """
    freq = (frequency or "Daily").strip()
    if not freq or freq == "Whenever Required":
        return True
    try:
        d = date.fromisoformat(check_date[:10])
    except ValueError:
        return True
    wd_name = WEEKDAYS[d.weekday()] if d.weekday() < len(WEEKDAYS) else ""
    if freq == "Daily":
        return True
    if freq == TWICE_A_WEEK:
        return wd_name in parse_weekday_list(weekday)
    if freq == "Weekly":
        wanted = (weekday or "").strip()
        if not wanted:
            return True  # unscheduled weekly still shows (backward compatible)
        return wanted.lower() == wd_name.lower()
    if freq == "Fortnightly":
        wanted = (weekday or "").strip()
        if not wanted:
            return False
        if wanted.lower() != wd_name.lower():
            return False
        return weekday_occurrence_in_month(d) in (2, 4)
    if freq == "Monthly":
        md = int(month_day or 0)
        if md <= 0:
            return True
        return d.day == min(md, 28) or d.day == md
    if freq == "Quarterly":
        anchor = int(schedule_month or 0) or int(month_day or 0) or 1
        # Month-based cycle only — show every day of the anchor quarter months
        return d.month in quarterly_months(anchor)
    if freq == "Yearly":
        md = int(month_day or 1)
        sm = int(schedule_month or 1)
        return d.month == sm and d.day == min(max(md, 1), 28)
    return True


def task_log_counts_for_performance(
    status: str,
    *,
    approval_status: str = "",
    log_date: str = "",
    linked_to_employee_id: int | None = None,
) -> str | None:
    """Return performance bucket or None if neutral / not counted.

    Pre-cutover: Done/Partial credit without linked approval (legacy freeze).
    Post-cutover: N/A has no impact; Done only after Self/Approved/Auto-Approved.
    """
    st = (status or "").strip()
    appr_early = (approval_status or "").strip()
    if st == "N/A":
        # Approved N/A is excluded. Rejected N/A counts as a miss.
        if appr_early in ("Rejected", "Cancelled"):
            return "missed"
        return None
    if st in NEUTRAL_TASK_STATUSES:
        return None
    ld = (log_date or "")[:10]
    # Sundays never affect performance (even if a Missed/Done log exists)
    if ld and is_sunday_ist(ld):
        return None
    legacy = bool(ld and ld < PERFORMANCE_CUTOVER_DATE)
    appr = (approval_status or "").strip()
    linked = bool(linked_to_employee_id)

    if st == "Done":
        if legacy:
            return "done"
        if not linked or appr in ("Approved", "Auto-Approved", "Self"):
            return "done"
        return None  # awaiting linked approval
    if st == "Partial":
        if legacy:
            return "partial"
        if not linked or appr in ("Approved", "Auto-Approved", "Self"):
            return "partial"
        return None
    if st == "Missed":
        # Waiting on the verifier: not scored yet. Their Achieved % is the score.
        if linked and appr in ("", "Pending", "Clarification"):
            return None
        if appr in ("Approved", "Auto-Approved"):
            return "rated"
        return "missed"
    if st == "Blocked":
        return "blocked"
    return None


def hod_status_editable(marked_at: str | None, *, now: datetime | None = None) -> bool:
    """Status remains editable until end of next calendar day after first mark."""
    if not marked_at:
        return True
    now = now or datetime.now()
    try:
        raw = str(marked_at).replace("T", " ").strip()
        marked_dt = datetime.fromisoformat(raw[:19] if len(raw) >= 19 else raw[:10])
    except ValueError:
        try:
            marked_dt = datetime.strptime(str(marked_at)[:10], "%Y-%m-%d")
        except ValueError:
            return True
    deadline = (marked_dt.date() + timedelta(days=HOD_STATUS_EDIT_GRACE_DAYS + 1))
    # end of next day after assignment/mark day ⇒ deadline is exclusive date after next day
    # marked Mon → editable through end of Tue → now.date() <= Tue
    last_editable = marked_dt.date() + timedelta(days=HOD_STATUS_EDIT_GRACE_DAYS)
    return now.date() <= last_editable


def find_employees_by_name_prefix(query: str, *, limit: int = 15) -> list[dict]:
    """Autocomplete: matching active employees by name."""
    q = (query or "").strip()
    if len(q) < 1:
        return []
    conn = _connect()
    rows = conn.execute(
        """
        SELECT e.id, e.emp_code, e.name, e.department_id, e.designation, d.name as department_name
        FROM employees e
        LEFT JOIN departments d ON d.id=e.department_id
        WHERE e.status='Active' AND LOWER(e.name) LIKE LOWER(?)
        ORDER BY e.name
        LIMIT ?
        """,
        (f"%{q}%", int(limit)),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def employee_name_exists(name: str, *, exclude_id: int | None = None) -> bool:
    conn = _connect()
    if exclude_id:
        row = conn.execute(
            "SELECT id FROM employees WHERE LOWER(TRIM(name))=LOWER(TRIM(?)) AND status='Active' AND id!=? LIMIT 1",
            (name, exclude_id),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT id FROM employees WHERE LOWER(TRIM(name))=LOWER(TRIM(?)) AND status='Active' LIMIT 1",
            (name,),
        ).fetchone()
    conn.close()
    return row is not None


def emp_code_exists(emp_code: str, *, exclude_id: int | None = None) -> bool:
    conn = _connect()
    if exclude_id:
        row = conn.execute(
            "SELECT id FROM employees WHERE UPPER(TRIM(emp_code))=UPPER(TRIM(?)) AND id!=? LIMIT 1",
            (emp_code, exclude_id),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT id FROM employees WHERE UPPER(TRIM(emp_code))=UPPER(TRIM(?)) LIMIT 1",
            (emp_code,),
        ).fetchone()
    conn.close()
    return row is not None


def get_dashboard_stats(department_id: int | None = None, employee_id: int | None = None) -> dict:
    conn = _connect()
    emp_conds = ["e.status='Active'"]
    emp_params: list = []
    if department_id:
        emp_conds.append("e.department_id=?")
        emp_params.append(department_id)
    if employee_id:
        emp_conds.append("e.id=?")
        emp_params.append(employee_id)
    emp_where = " AND ".join(emp_conds)
    total_employees = conn.execute(
        f"SELECT COUNT(*) FROM employees e WHERE {emp_where}", emp_params
    ).fetchone()[0]
    if department_id:
        dept_count = 1
        hod_rows = conn.execute(
            "SELECT id, name, hod_name FROM departments WHERE id=?",
            (department_id,),
        ).fetchall()
    else:
        dept_count = conn.execute("SELECT COUNT(*) FROM departments").fetchone()[0]
        hod_rows = conn.execute(
            "SELECT id, name, hod_name FROM departments ORDER BY name"
        ).fetchall()
    open_issues = conn.execute(
        "SELECT COUNT(*) FROM issue_logs WHERE status='Open'"
    ).fetchone()[0]
    pending_tasks = conn.execute(
        "SELECT COUNT(*) FROM one_time_tasks WHERE active=1 AND status IN ('Pending','In Progress','Done')"
    ).fetchone()[0]
    conn.close()
    return {
        "department_count": int(dept_count or 0),
        "total_employees": int(total_employees or 0),
        "open_issues": int(open_issues or 0),
        "pending_tasks": int(pending_tasks or 0),
        "hods": [
            {"department_id": r["id"], "department": r["name"], "hod_name": r["hod_name"] or ""}
            for r in hod_rows
        ],
    }


_ORG_CHART_META_KEY = "org_chart_json"


def _default_org_chart() -> dict:
    import json
    from pathlib import Path

    path = Path(__file__).with_name("hrm_org_chart_default.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_org_chart(node) -> dict:
    if not isinstance(node, dict):
        raise ValueError("Org chart root must be an object with a name")
    name = str(node.get("name") or "").strip()
    if not name:
        raise ValueError("Every org chart box needs a name")
    kids_in = node.get("children") or []
    if kids_in is None:
        kids_in = []
    if not isinstance(kids_in, list):
        raise ValueError("children must be a list")
    children = [_normalize_org_chart(c) for c in kids_in]
    out = {"name": name}
    if children:
        out["children"] = children
    return out


def get_org_chart() -> dict:
    """Pictorial Hierarchy chart (Admin-editable). Seeds from the default company chart once."""
    import json

    conn = _connect()
    row = conn.execute(
        "SELECT value FROM hrm_meta WHERE key=?", (_ORG_CHART_META_KEY,)
    ).fetchone()
    if row and str(row["value"] or "").strip():
        try:
            chart = _normalize_org_chart(json.loads(row["value"]))
            conn.close()
            return chart
        except Exception:
            pass
    chart = _normalize_org_chart(_default_org_chart())
    conn.execute(
        "INSERT OR REPLACE INTO hrm_meta(key, value) VALUES(?, ?)",
        (_ORG_CHART_META_KEY, json.dumps(chart, ensure_ascii=False)),
    )
    conn.commit()
    conn.close()
    return chart


def save_org_chart(tree: dict) -> dict:
    """Replace the pictorial Hierarchy chart. Admin only (caller enforces)."""
    import json

    chart = _normalize_org_chart(tree)
    conn = _connect()
    conn.execute(
        "INSERT OR REPLACE INTO hrm_meta(key, value) VALUES(?, ?)",
        (_ORG_CHART_META_KEY, json.dumps(chart, ensure_ascii=False)),
    )
    conn.commit()
    conn.close()
    return chart


def get_org_hierarchy() -> dict:
    """Departments tree + employee reporting tree + pictorial org chart."""
    conn = _connect()
    depts = [dict(r) for r in conn.execute("SELECT * FROM departments ORDER BY name").fetchall()]
    emps = [
        dict(r)
        for r in conn.execute(
            """
            SELECT e.id, e.emp_code, e.name, e.department_id, e.designation,
                   e.reports_to_employee_id, d.name as department_name, d.hod_name
            FROM employees e
            LEFT JOIN departments d ON d.id=e.department_id
            WHERE e.status='Active'
            ORDER BY e.name
            """
        ).fetchall()
    ]
    conn.close()

    dept_by_id = {d["id"]: {**d, "children": []} for d in depts}
    dept_roots = []
    for d in depts:
        node = dept_by_id[d["id"]]
        pid = d.get("parent_department_id")
        if pid and pid in dept_by_id:
            dept_by_id[pid]["children"].append(node)
        else:
            dept_roots.append(node)

    emp_by_id = {e["id"]: {**e, "reports": []} for e in emps}
    emp_roots = []
    for e in emps:
        node = emp_by_id[e["id"]]
        mid = e.get("reports_to_employee_id")
        if mid and mid in emp_by_id:
            emp_by_id[mid]["reports"].append(node)
        else:
            emp_roots.append(node)

    return {
        "departments": dept_roots,
        "reporting": emp_roots,
        "employees_flat": emps,
        "departments_flat": depts,
        "org_chart": get_org_chart(),
    }


def get_task_based_report(
    *,
    department_id: int | None = None,
    employee_id: int | None = None,
    from_date: str | None = None,
    to_date: str | None = None,
    priority: str | None = None,
    status: str | None = None,
) -> list[dict]:
    """Task-oriented report combining responsibilities (period activity) + one-time tasks."""
    today = date.today().isoformat()
    fd = from_date or today
    td = to_date or today
    conn = _connect()
    rows: list[dict] = []

    # One-time tasks as primary rows
    ot_conds = ["t.active=1"]
    ot_params: list = []
    if department_id:
        ot_conds.append("t.department_id=?")
        ot_params.append(department_id)
    if employee_id:
        ot_conds.append("t.employee_id=?")
        ot_params.append(employee_id)
    if priority:
        ot_conds.append("COALESCE(t.priority,'Medium')=?")
        ot_params.append(priority)
    if status:
        ot_conds.append("t.status=?")
        ot_params.append(status)
    ot_where = " AND ".join(ot_conds)
    for r in conn.execute(
        f"""
        SELECT t.*, e.name as employee_name, d.name as department_name
        FROM one_time_tasks t
        LEFT JOIN employees e ON e.id=t.employee_id
        LEFT JOIN departments d ON d.id=t.department_id
        WHERE {ot_where}
        ORDER BY t.due_date, t.title
        """,
        ot_params,
    ).fetchall():
        d = dict(r)
        st = d.get("status") or "Pending"
        pct_map = {
            "Pending": 0,
            "In Progress": 40,
            "Done": 80,
            "Completed": 80,
            "Approved": 100,
            "Rejected": 20,
        }
        rows.append(
            {
                "kind": "task",
                "task": d.get("title"),
                "assigned_to": d.get("employee_name") or "",
                "assigned_by": d.get("assigned_by") or "",
                "department": d.get("department_name") or "",
                "due_date": d.get("due_date") or "",
                "status": st,
                "completion_pct": pct_map.get(st, 0),
                "priority": d.get("priority") or "Medium",
                "frequency": "One-time",
                "mandatory": False,
                "task_id": d.get("id"),
                "employee_id": d.get("employee_id"),
            }
        )

    # Responsibility summary in period
    resp_conds = ["r.active=1"]
    resp_params: list = []
    if department_id:
        resp_conds.append("r.department_id=?")
        resp_params.append(department_id)
    if employee_id:
        resp_conds.append("r.employee_id=?")
        resp_params.append(employee_id)
    if priority:
        resp_conds.append("COALESCE(r.priority,'Medium')=?")
        resp_params.append(priority)
    resp_where = " AND ".join(resp_conds)
    for r in conn.execute(
        f"""
        SELECT r.*, e.name as employee_name, d.name as department_name,
          (SELECT COUNT(*) FROM task_logs tl
             WHERE tl.responsibility_id=r.id AND tl.log_date BETWEEN ? AND ?
               AND tl.status NOT IN ('Leave','N/A')) AS log_total,
          (SELECT COUNT(*) FROM task_logs tl
             WHERE tl.responsibility_id=r.id AND tl.log_date BETWEEN ? AND ?
               AND tl.status='Done') AS log_done,
          (SELECT COUNT(*) FROM task_logs tl
             WHERE tl.responsibility_id=r.id AND tl.log_date BETWEEN ? AND ?
               AND tl.status='Partial') AS log_partial
        FROM responsibilities r
        LEFT JOIN employees e ON e.id=r.employee_id
        LEFT JOIN departments d ON d.id=r.department_id
        WHERE {resp_where}
        ORDER BY r.title
        """,
        [fd, td, fd, td, fd, td, *resp_params],
    ).fetchall():
        d = dict(r)
        total = int(d.get("log_total") or 0)
        done = int(d.get("log_done") or 0)
        partial = int(d.get("log_partial") or 0)
        pct = round((done + partial * 0.5) / total * 100, 1) if total else 0
        st = "Done" if pct >= 100 else ("In Progress" if total else "Pending")
        if status and st != status and (status not in (st, "Pending") or total):
            if status == "Pending" and total:
                continue
            if status not in (st,):
                continue
        rows.append(
            {
                "kind": "responsibility",
                "task": d.get("title"),
                "assigned_to": d.get("employee_name") or "",
                "assigned_by": d.get("added_by") or "",
                "department": d.get("department_name") or "",
                "due_date": "",
                "status": st,
                "completion_pct": pct,
                "priority": d.get("priority") or "Medium",
                "frequency": d.get("frequency") or "Daily",
                "mandatory": bool(int(d.get("mandatory") or 0)),
                "responsibility_id": d.get("id"),
                "employee_id": d.get("employee_id"),
            }
        )
    conn.close()
    return rows


def _next_emp_code(conn):
    row = conn.execute("SELECT emp_code FROM employees ORDER BY id DESC LIMIT 1").fetchone()
    n = 1
    if row:
        try:
            n = int(row[0].replace("EMP-", "")) + 1
        except ValueError:
            pass
    return f"EMP-{n:03d}"


def employee_department_id(employee_id: int) -> int | None:
    conn = _connect()
    row = conn.execute("SELECT department_id FROM employees WHERE id=?", (employee_id,)).fetchone()
    conn.close()
    if not row:
        return None
    return row["department_id"]


def get_responsibility_owner(responsibility_id: int) -> int | None:
    conn = _connect()
    row = conn.execute(
        "SELECT employee_id FROM responsibilities WHERE id=? AND active=1",
        (responsibility_id,),
    ).fetchone()
    conn.close()
    return int(row["employee_id"]) if row else None


def employee_reports_to_chain(employee_id: int) -> list[int]:
    """Return ancestor employee IDs via reports_to_employee_id (closest first)."""
    conn = _connect()
    chain: list[int] = []
    seen: set[int] = set()
    cur = int(employee_id)
    for _ in range(50):
        row = conn.execute(
            "SELECT reports_to_employee_id FROM employees WHERE id=?",
            (cur,),
        ).fetchone()
        if not row or not row["reports_to_employee_id"]:
            break
        mid = int(row["reports_to_employee_id"])
        if mid in seen:
            break
        seen.add(mid)
        chain.append(mid)
        cur = mid
    conn.close()
    return chain


def employee_in_hod_hierarchy(hod_employee_id: int | None, target_employee_id: int) -> bool:
    """True if target is the HOD themselves or reports (transitively) to the HOD."""
    if hod_employee_id is None:
        return False
    if int(hod_employee_id) == int(target_employee_id):
        return True
    return int(hod_employee_id) in employee_reports_to_chain(int(target_employee_id))


def list_departments(department_id: int | None = None):
    conn = _connect()
    if department_id is not None and int(department_id) < 0:
        conn.close()
        return []
    if department_id is not None:
        rows = conn.execute(
            "SELECT * FROM departments WHERE id=? ORDER BY name",
            (int(department_id),),
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM departments ORDER BY name").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def create_department(data: dict):
    conn = _connect()
    conn.execute(
        "INSERT INTO departments(name,description,hod_name) VALUES(?,?,?)",
        (data["name"], data.get("description", ""), data.get("hod_name", "")),
    )
    conn.commit()
    conn.close()


def update_department(did: int, data: dict):
    conn = _connect()
    allowed = ["name", "description", "hod_name", "parent_department_id"]
    sets = ", ".join(f"{k}=?" for k in data if k in allowed)
    vals = [data[k] for k in data if k in allowed] + [did]
    if sets:
        conn.execute(f"UPDATE departments SET {sets} WHERE id=?", vals)
        conn.commit()
    conn.close()


def list_employees(department_id=None, status="Active", employee_id: int | None = None):
    conn = _connect()
    if employee_id is not None and int(employee_id) < 0:
        conn.close()
        return []
    if employee_id is not None:
        rows = conn.execute(
            """
            SELECT e.*, d.name as department_name
            FROM employees e LEFT JOIN departments d ON d.id=e.department_id
            WHERE e.id=? AND e.status=? ORDER BY e.name
        """,
            (int(employee_id), status),
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    if department_id is not None and int(department_id) < 0:
        conn.close()
        return []
    if department_id:
        rows = conn.execute(
            """
            SELECT e.*, d.name as department_name
            FROM employees e LEFT JOIN departments d ON d.id=e.department_id
            WHERE e.department_id=? AND e.status=? ORDER BY e.name
        """,
            (department_id, status),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT e.*, d.name as department_name
            FROM employees e LEFT JOIN departments d ON d.id=e.department_id
            WHERE e.status=? ORDER BY d.name, e.name
        """,
            (status,),
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def _ensure_attendance_code_column(conn) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(employees)").fetchall()}
    if "biometric_code" not in cols:
        conn.execute("ALTER TABLE employees ADD COLUMN biometric_code TEXT DEFAULT ''")


def _assert_attendance_code_free(conn, code: str, *, exclude_id: int | None = None) -> None:
    """One attendance code per active employee. Blank is always allowed."""
    text = str(code or "").strip()
    if not text:
        return
    row = conn.execute(
        """SELECT id, name FROM employees
           WHERE status='Active' AND LOWER(TRIM(COALESCE(biometric_code,'')))=LOWER(TRIM(?))
             AND id!=?
           LIMIT 1""",
        (text, int(exclude_id or 0)),
    ).fetchone()
    if row:
        raise ValueError(f"Attendance code {text} is already used by {row['name']}")


def create_employee(data: dict):
    conn = _connect()
    name = (data.get("name") or "").strip()
    if not name:
        conn.close()
        raise ValueError("Employee name is required")
    # Prevent duplicate active employee by name
    existing = conn.execute(
        "SELECT id, emp_code FROM employees WHERE LOWER(TRIM(name))=LOWER(?) AND status='Active' LIMIT 1",
        (name,),
    ).fetchone()
    if existing:
        conn.close()
        raise ValueError(f"Employee already exists: {name} ({existing['emp_code']})")
    code = (data.get("emp_code") or "").strip() or _next_emp_code(conn)
    if conn.execute(
        "SELECT id FROM employees WHERE UPPER(TRIM(emp_code))=UPPER(?) LIMIT 1",
        (code,),
    ).fetchone():
        conn.close()
        raise ValueError(f"Employee ID already exists: {code}")
    conn.execute(
        """INSERT INTO employees(emp_code,name,department_id,designation,phone,email,join_date,status,reports_to_employee_id)
        VALUES(?,?,?,?,?,?,?,?,?)""",
        (
            code,
            name,
            data.get("department_id"),
            data.get("designation", ""),
            data.get("phone", ""),
            data.get("email", ""),
            data.get("join_date", ""),
            "Active",
            data.get("reports_to_employee_id"),
        ),
    )
    eid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    bio = str(data.get("biometric_code") or "").strip()
    if bio:
        _ensure_attendance_code_column(conn)
        try:
            _assert_attendance_code_free(conn, bio, exclude_id=eid)
        except ValueError:
            conn.close()
            raise
        conn.execute("UPDATE employees SET biometric_code=? WHERE id=?", (bio, eid))
    conn.commit()
    conn.close()
    return code


def update_employee(eid: int, data: dict):
    conn = _connect()
    allowed = [
        "name",
        "department_id",
        "designation",
        "phone",
        "email",
        "join_date",
        "status",
        "emp_code",
        "reports_to_employee_id",
        "biometric_code",
    ]
    if "biometric_code" in data:
        _ensure_attendance_code_column(conn)
    payload = {k: data[k] for k in data if k in allowed}
    if "name" in payload and payload["name"]:
        dup = conn.execute(
            "SELECT id FROM employees WHERE LOWER(TRIM(name))=LOWER(TRIM(?)) AND status='Active' AND id!=? LIMIT 1",
            (payload["name"], eid),
        ).fetchone()
        if dup:
            conn.close()
            raise ValueError(f"Employee name already exists: {payload['name']}")
    if "emp_code" in payload and payload["emp_code"]:
        code = str(payload["emp_code"]).strip()
        if not code:
            conn.close()
            raise ValueError("Employee ID cannot be empty")
        dup = conn.execute(
            "SELECT id FROM employees WHERE UPPER(TRIM(emp_code))=UPPER(?) AND id!=? LIMIT 1",
            (code, eid),
        ).fetchone()
        if dup:
            conn.close()
            raise ValueError(f"Employee ID already exists: {code}")
        payload["emp_code"] = code
    if "biometric_code" in payload:
        payload["biometric_code"] = str(payload["biometric_code"] or "").strip()
        try:
            _assert_attendance_code_free(conn, payload["biometric_code"], exclude_id=eid)
        except ValueError:
            conn.close()
            raise
    sets = ", ".join(f"{k}=?" for k in payload)
    vals = list(payload.values()) + [eid]
    if sets:
        conn.execute(f"UPDATE employees SET {sets} WHERE id=?", vals)
        conn.commit()
    conn.close()


def delete_employee(eid: int) -> bool:
    conn = _connect()
    row = conn.execute("SELECT id FROM employees WHERE id=?", (eid,)).fetchone()
    if not row:
        conn.close()
        return False
    conn.execute("UPDATE employees SET status='Inactive' WHERE id=?", (eid,))
    conn.execute("UPDATE responsibilities SET active=0 WHERE employee_id=?", (eid,))
    conn.commit()
    conn.close()
    return True


def _normalize_import_row(row: dict) -> dict:
    out: dict = {}
    for k, v in row.items():
        key = str(k).strip().lower().replace(" ", "_")
        if isinstance(v, float) and v.is_integer():
            v = int(v)  # pandas reads 25 as 25.0 when the column has blanks
        out[key] = "" if v is None else str(v).strip()
    return out


def _resolve_employee_id(conn, row: dict) -> int | None:
    code = (
        row.get("employee_code")
        or row.get("emp_code")
        or row.get("employee_id")
        or ""
    )
    name = row.get("employee_name") or row.get("employee") or row.get("name") or ""
    if code:
        found = conn.execute(
            "SELECT id FROM employees WHERE UPPER(TRIM(emp_code))=UPPER(TRIM(?)) AND status='Active'",
            (code,),
        ).fetchone()
        if found:
            return int(found["id"])
        # Numeric employee primary key fallback (not emp_code)
        if str(code).isdigit():
            found = conn.execute(
                "SELECT id FROM employees WHERE id=? AND status='Active'",
                (int(code),),
            ).fetchone()
            if found:
                return int(found["id"])
    if name:
        found = conn.execute(
            "SELECT id FROM employees WHERE LOWER(TRIM(name))=LOWER(TRIM(?)) AND status='Active'",
            (name,),
        ).fetchone()
        if found:
            return int(found["id"])
    return None


def _truthy_import_flag(raw: str) -> bool:
    return str(raw or "").strip().lower() in {"1", "true", "yes", "y", "mandatory"}


def _find_duplicate_responsibility(conn, employee_id: int, title: str, frequency: str) -> int | None:
    row = conn.execute(
        """
        SELECT id FROM responsibilities
        WHERE employee_id=? AND active=1
          AND LOWER(TRIM(title))=LOWER(TRIM(?))
          AND LOWER(TRIM(COALESCE(frequency,'')))=LOWER(TRIM(?))
        LIMIT 1
        """,
        (employee_id, title, frequency or "Daily"),
    ).fetchone()
    return int(row["id"]) if row else None


def import_responsibilities(rows: list[dict]) -> dict:
    created = 0
    skipped = 0
    errors: list[str] = []
    conn = _connect()
    try:
        for idx, raw in enumerate(rows, start=1):
            row = _normalize_import_row(raw)
            title = row.get("title") or row.get("task") or row.get("responsibility") or ""
            if not title:
                errors.append(f"Row {idx}: missing title")
                continue
            emp_id = _resolve_employee_id(conn, row)
            if not emp_id:
                errors.append(
                    f"Row {idx}: employee not found "
                    f"({row.get('employee_name') or row.get('employee_code') or row.get('emp_code') or '?'})"
                )
                continue
            schedule: dict | None = None
            if row.get("schedule_value") or row.get("occurrence_day"):
                try:
                    schedule = resolve_template_schedule(
                        row.get("frequency"), row.get("schedule_value"), row.get("occurrence_day")
                    )
                except ValueError as e:
                    errors.append(f"Row {idx}: {e}")
                    continue
            freq = schedule["frequency"] if schedule else (
                _FREQUENCY_ALIASES.get((row.get("frequency") or "").strip().lower()) or row.get("frequency") or "Daily"
            )
            dup_id = _find_duplicate_responsibility(conn, emp_id, title, freq)
            if dup_id:
                skipped += 1
                errors.append(
                    f"Row {idx}: skipped duplicate active responsibility "
                    f"'{title}' for employee (id={dup_id})"
                )
                continue
            try:
                expected_time, expected_minutes = parse_optional_expected_time(
                    row.get("expected_time") or row.get("expected") or ""
                )
                kpi_weightage = parse_optional_kpi_weightage(
                    row.get("kpi_weightage") or row.get("kpi") or row.get("weightage") or ""
                )
            except ValueError as e:
                errors.append(f"Row {idx}: {e}")
                continue
            backup_id = None
            backup_code = row.get("backup_employee_code") or row.get("backup_emp_code") or ""
            backup_name = row.get("backup_employee_name") or row.get("backup") or ""
            if backup_code or backup_name:
                backup_id = _resolve_employee_id(
                    conn,
                    {
                        "employee_code": backup_code,
                        "employee_name": backup_name,
                    },
                )
                if not backup_id:
                    errors.append(f"Row {idx}: backup employee not found")
                    continue
            linked_id = None
            linked_any = row.get("linked_person") or ""  # code or name
            linked_code = (
                row.get("linked_person_code") or row.get("linked_to_code")
                or row.get("linked_employee_code") or linked_any
            )
            linked_name = (
                row.get("linked_person_name") or linked_any
                or row.get("linked_to") or row.get("supervisor") or row.get("approver") or ""
            )
            if linked_code or linked_name:
                linked_id = _resolve_employee_id(
                    conn, {"employee_code": linked_code, "employee_name": linked_name}
                )
                if not linked_id:
                    errors.append(
                        f"Row {idx}: linked person not found ({linked_code or linked_name})"
                    )
                    continue
                if int(linked_id) == int(emp_id):
                    errors.append(f"Row {idx}: linked person must differ from the employee")
                    continue
            payload = {
                "employee_id": emp_id,
                "title": title,
                "description": row.get("description", ""),
                "frequency": freq,
                "category": row.get("category") or "General",
                "added_by": row.get("added_by") or row.get("assigned_by") or "",
                "priority": row.get("priority") or "Medium",
                "mandatory": _truthy_import_flag(row.get("mandatory") or ""),
                "schedule_weekday": row.get("schedule_weekday") or row.get("weekday") or "",
                "schedule_month_day": int(float(row["schedule_month_day"]))
                if str(row.get("schedule_month_day") or "").strip()
                else 0,
                "schedule_month": int(float(row["schedule_month"]))
                if str(row.get("schedule_month") or "").strip()
                else 0,
                "expected_time": expected_time,
                "expected_minutes": expected_minutes,
                "kpi_weightage": kpi_weightage,
                "backup_employee_id": backup_id,
                "linked_to_employee_id": linked_id,
                "schedule_rule": row.get("schedule_rule") or row.get("dynamic_schedule_rule") or "",
            }
            if schedule:
                payload.update(schedule)
            try:
                create_responsibility(payload)
                created += 1
            except ValueError as e:
                errors.append(f"Row {idx}: {e}")
            except Exception as e:
                errors.append(f"Row {idx}: unexpected error — {e}")
    finally:
        conn.close()
    return {"created": created, "skipped": skipped, "errors": errors}


def import_one_time_tasks(rows: list[dict]) -> dict:
    created = 0
    skipped = 0
    errors: list[str] = []
    conn = _connect()
    try:
        for idx, raw in enumerate(rows, start=1):
            row = _normalize_import_row(raw)
            title = row.get("title") or row.get("task") or ""
            if not title:
                errors.append(f"Row {idx}: missing title")
                continue
            emp_id = _resolve_employee_id(conn, row)
            if not emp_id:
                errors.append(
                    f"Row {idx}: employee not found "
                    f"({row.get('employee_name') or row.get('employee_code') or row.get('emp_code') or '?'})"
                )
                continue
            due = row.get("due_date") or row.get("due") or ""
            existing = conn.execute(
                """
                SELECT id FROM one_time_tasks
                WHERE employee_id=? AND active=1
                  AND LOWER(TRIM(title))=LOWER(TRIM(?))
                  AND COALESCE(due_date,'')=?
                  AND status IN ('Pending','In Progress','Done','Rejected')
                LIMIT 1
                """,
                (emp_id, title, due),
            ).fetchone()
            if existing:
                skipped += 1
                errors.append(f"Row {idx}: skipped duplicate task '{title}'")
                continue
            try:
                create_one_time_task(
                    {
                        "employee_id": emp_id,
                        "title": title,
                        "description": row.get("description", ""),
                        "due_date": due,
                        "priority": row.get("priority") or "Medium",
                        "assigned_by": row.get("assigned_by") or row.get("added_by") or "",
                        "require_backup": False,
                    }
                )
                created += 1
            except ValueError as e:
                errors.append(f"Row {idx}: {e}")
            except Exception as e:
                errors.append(f"Row {idx}: unexpected error — {e}")
    finally:
        conn.close()
    return {"created": created, "skipped": skipped, "errors": errors}


def list_responsibilities(employee_id=None, department_id=None, active_only=True):
    conn = _connect()
    conditions = []
    params = []
    if active_only:
        conditions.append("r.active=1")
    if employee_id:
        conditions.append("r.employee_id=?")
        params.append(employee_id)
    if department_id:
        conditions.append("r.department_id=?")
        params.append(department_id)
    where = "WHERE " + " AND ".join(conditions) if conditions else ""
    rows = conn.execute(
        f"""
        SELECT r.*, e.name as employee_name, d.name as department_name,
               le.name as linked_to_employee_name,
               be.name as backup_employee_name
        FROM responsibilities r
        LEFT JOIN employees e ON e.id=r.employee_id
        LEFT JOIN departments d ON d.id=r.department_id
        LEFT JOIN employees le ON le.id=r.linked_to_employee_id
        LEFT JOIN employees be ON be.id=r.backup_employee_id
        {where}
        ORDER BY d.name, e.name, r.frequency, r.title
    """,
        params,
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def _validate_responsibility_schedule(
    freq: str, weekday: str, month_day: int, schedule_month: int, schedule_rule: str = ""
):
    rule = (schedule_rule or "").strip()
    if rule:
        if freq not in SCHEDULE_RULE_FREQUENCIES:
            raise ValueError(
                "Dynamic Schedule Rule is available for Monthly, Fortnightly and Yearly (fixed date) responsibilities"
            )
        parse_schedule_rule(rule)
    if freq == TWICE_A_WEEK and len(parse_weekday_list(weekday, strict=True)) != 2:
        raise ValueError("Twice a Week responsibilities require two different weekdays (e.g. Monday/Thursday)")
    if freq == "Weekly" and not (weekday or "").strip():
        raise ValueError("Weekly responsibilities require a weekday")
    if freq == "Fortnightly" and not (weekday or "").strip() and not rule:
        raise ValueError("Fortnightly responsibilities require a weekday (Mon–Sun) or a schedule rule")
    if freq == "Monthly" and month_day <= 0 and not rule:
        raise ValueError("Monthly responsibilities require a calendar day (1-31) or a schedule rule")
    if freq == "Quarterly" and not (1 <= int(schedule_month or 0) <= 12):
        raise ValueError("Quarterly responsibilities require an anchor month (1–12)")


def create_responsibility(data: dict):
    conn = _connect()
    dept_id = data.get("department_id")
    if not dept_id and data.get("employee_id"):
        row = conn.execute(
            "SELECT department_id FROM employees WHERE id=?", (data["employee_id"],)
        ).fetchone()
        if row:
            dept_id = row["department_id"]
    freq = data.get("frequency", "Daily") or "Daily"
    if freq not in FREQUENCIES:
        # accept legacy free-text frequencies
        pass
    weekday = (data.get("schedule_weekday") or "").strip()
    month_day = int(data.get("schedule_month_day") or 0)
    schedule_month = int(data.get("schedule_month") or 0)
    if freq == "Quarterly" and schedule_month <= 0 and month_day > 0 and month_day <= 12:
        schedule_month = month_day  # tolerate older clients
    try:
        schedule_rule = normalize_schedule_rule(data.get("schedule_rule"))
        _validate_responsibility_schedule(freq, weekday, month_day, schedule_month, schedule_rule)
    except ValueError:
        conn.close()
        raise
    if freq == TWICE_A_WEEK:
        weekday = ",".join(parse_weekday_list(weekday))
    priority = data.get("priority") or "Medium"
    if priority not in PRIORITIES:
        priority = "Medium"
    linked = data.get("linked_to_employee_id")
    try:
        linked_id = int(linked) if linked not in (None, "", 0, "0") else None
    except (TypeError, ValueError):
        linked_id = None
    if linked_id and int(data.get("employee_id") or 0) and int(linked_id) == int(data["employee_id"]):
        conn.close()
        raise ValueError("Linked person must be different from the assigned employee")
    is_mandatory = bool(data.get("mandatory"))
    # Backup person required only for mandatory responsibilities (allocation duration optional).
    require_backup = is_mandatory or bool(data.get("require_backup", False))
    try:
        backup_id, backup_val, backup_unit = _parse_backup_fields(
            data, int(data["employee_id"]), require=require_backup
        )
    except ValueError:
        conn.close()
        raise
    try:
        expected_time, expected_minutes = parse_optional_expected_time(
            data.get("expected_time", data.get("expected_minutes", ""))
        )
        if data.get("expected_minutes") not in (None, "", 0, "0") and not expected_time:
            expected_minutes = int(parse_duration_to_minutes(data.get("expected_minutes")))
            expected_time = str(data.get("expected_minutes"))
        kpi_weightage = parse_optional_kpi_weightage(data.get("kpi_weightage", 0))
    except ValueError:
        conn.close()
        raise
    if data.get("expected_minutes") not in (None, "") and expected_minutes == 0 and expected_time:
        pass  # already parsed from expected_time
    conn.execute(
        """INSERT INTO responsibilities(
            employee_id,department_id,title,description,frequency,category,added_by,active,
            priority,mandatory,schedule_weekday,schedule_month_day,time_period,
            schedule_month,linked_to_employee_id,
            backup_employee_id,backup_allocation_value,backup_allocation_unit,
            expected_time,expected_minutes,kpi_weightage,schedule_rule
        )
        VALUES(?,?,?,?,?,?,?,1,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            data["employee_id"],
            dept_id,
            data["title"],
            data.get("description", ""),
            freq,
            data.get("category", "General"),
            data.get("added_by", ""),
            priority,
            1 if is_mandatory else 0,
            weekday,
            month_day,
            data.get("time_period", "") or "",
            schedule_month or 0,
            linked_id,
            backup_id,
            backup_val,
            backup_unit,
            expected_time,
            expected_minutes,
            kpi_weightage,
            schedule_rule,
        ),
    )
    conn.commit()
    rid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.close()
    if is_mandatory and backup_id:
        sync_leave_backups_for_responsibility(int(rid), actor=data.get("added_by", "") or "")
    return rid


def update_responsibility(rid: int, data: dict):
    conn = _connect()
    allowed = [
        "title",
        "description",
        "frequency",
        "category",
        "employee_id",
        "active",
        "added_by",
        "priority",
        "mandatory",
        "schedule_weekday",
        "schedule_month_day",
        "time_period",
        "department_id",
        "schedule_month",
        "linked_to_employee_id",
        "backup_employee_id",
        "backup_allocation_value",
        "backup_allocation_unit",
        "expected_time",
        "expected_minutes",
        "kpi_weightage",
        "schedule_rule",
    ]
    payload = {k: data[k] for k in data if k in allowed}
    if "mandatory" in payload:
        payload["mandatory"] = 1 if payload["mandatory"] else 0
    if "schedule_rule" in payload:
        try:
            payload["schedule_rule"] = normalize_schedule_rule(payload["schedule_rule"])
        except ValueError:
            conn.close()
            raise
    if "expected_time" in payload or "expected_minutes" in payload:
        try:
            et, em = parse_optional_expected_time(payload.get("expected_time", ""))
            if payload.get("expected_minutes") not in (None, "") and not et:
                em = int(parse_duration_to_minutes(payload.get("expected_minutes")))
                et = str(payload.get("expected_minutes"))
            payload["expected_time"] = et
            payload["expected_minutes"] = em
        except ValueError:
            conn.close()
            raise
    if "kpi_weightage" in payload:
        try:
            payload["kpi_weightage"] = parse_optional_kpi_weightage(payload.get("kpi_weightage"))
        except ValueError:
            conn.close()
            raise
    if "linked_to_employee_id" in payload:
        v = payload["linked_to_employee_id"]
        try:
            payload["linked_to_employee_id"] = int(v) if v not in (None, "", 0, "0") else None
        except (TypeError, ValueError):
            payload["linked_to_employee_id"] = None
    # Backup is mandatory on create and when assignee/backup fields change.
    # Sending an unchanged employee_id (common on full-form edits) must not
    # force backup validation on legacy rows that predate the backup requirement.
    backup_touched = any(
        k in payload
        for k in (
            "backup_employee_id",
            "backup_allocation_value",
            "backup_allocation_unit",
        )
    )
    emp_changed = False
    row0 = None
    if "employee_id" in payload or backup_touched:
        row0 = conn.execute("SELECT * FROM responsibilities WHERE id=?", (rid,)).fetchone()
        if row0 and "employee_id" in payload:
            try:
                emp_changed = int(payload["employee_id"]) != int(row0["employee_id"])
            except (TypeError, ValueError):
                emp_changed = True
    if backup_touched or emp_changed:
        if row0 is None:
            row0 = conn.execute("SELECT * FROM responsibilities WHERE id=?", (rid,)).fetchone()
        if row0:
            merged = dict(row0)
            merged.update(payload)
            try:
                bid, bval, bunit = _parse_backup_fields(
                    merged, int(merged["employee_id"]), require=True
                )
            except ValueError:
                conn.close()
                raise
            payload["backup_employee_id"] = bid
            payload["backup_allocation_value"] = bval
            payload["backup_allocation_unit"] = bunit
    if "backup_employee_id" in payload:
        v = payload["backup_employee_id"]
        try:
            payload["backup_employee_id"] = int(v) if v not in (None, "", 0, "0") else None
        except (TypeError, ValueError):
            payload["backup_employee_id"] = None
    if "linked_to_employee_id" in payload or "employee_id" in payload:
        row_link = conn.execute(
            "SELECT employee_id, linked_to_employee_id FROM responsibilities WHERE id=?",
            (rid,),
        ).fetchone()
        if row_link:
            try:
                emp_id = int(payload.get("employee_id", row_link["employee_id"]))
            except (TypeError, ValueError):
                emp_id = int(row_link["employee_id"])
            linked_raw = payload.get("linked_to_employee_id", row_link["linked_to_employee_id"])
            try:
                linked_id = (
                    int(linked_raw) if linked_raw not in (None, "", 0, "0") else None
                )
            except (TypeError, ValueError):
                linked_id = None
            if linked_id and linked_id == emp_id:
                conn.close()
                raise ValueError(
                    "Linked person must be different from the assigned employee"
                )
    if any(
        k in payload
        for k in (
            "frequency",
            "schedule_weekday",
            "schedule_month_day",
            "schedule_month",
            "schedule_rule",
        )
    ):
        row = conn.execute("SELECT * FROM responsibilities WHERE id=?", (rid,)).fetchone()
        if row:
            freq = payload.get("frequency", row["frequency"])
            weekday = payload.get(
                "schedule_weekday",
                row["schedule_weekday"] if "schedule_weekday" in row.keys() else "",
            )
            month_day = int(
                payload.get(
                    "schedule_month_day",
                    row["schedule_month_day"] if "schedule_month_day" in row.keys() else 0,
                )
                or 0
            )
            schedule_month = int(
                payload.get(
                    "schedule_month",
                    row["schedule_month"] if "schedule_month" in row.keys() else 0,
                )
                or 0
            )
            rule = payload.get(
                "schedule_rule",
                row["schedule_rule"] if "schedule_rule" in row.keys() else "",
            ) or ""
            if freq not in SCHEDULE_RULE_FREQUENCIES and rule and "schedule_rule" not in payload:
                payload["schedule_rule"] = rule = ""
            try:
                _validate_responsibility_schedule(freq, weekday, month_day, schedule_month, rule)
            except ValueError:
                conn.close()
                raise
            if freq == TWICE_A_WEEK:
                payload["schedule_weekday"] = ",".join(parse_weekday_list(weekday))
    sets = ", ".join(f"{k}=?" for k in payload)
    vals = list(payload.values())
    if sets:
        vals.append(now_ist().strftime("%Y-%m-%d %H:%M:%S"))
        vals.append(rid)
        conn.execute(f"UPDATE responsibilities SET {sets}, updated_at=? WHERE id=?", vals)
        conn.commit()
    conn.close()
    if any(k in payload for k in ("mandatory", "backup_employee_id", "employee_id", "active", "frequency")):
        sync_leave_backups_for_responsibility(rid, actor=str(data.get("added_by") or ""))


def delete_responsibility(rid: int):
    conn = _connect()
    conn.execute("UPDATE responsibilities SET active=0 WHERE id=?", (rid,))
    conn.commit()
    conn.close()
    sync_leave_backups_for_responsibility(rid)


def _record_hod_status_edit(
    conn,
    task_log_id: int,
    *,
    employee_id: int,
    original: str,
    updated: str,
    editor_name: str,
    editor_role: str,
    at: str,
) -> None:
    """Flag a supervisor status correction (kept across repeat edits) and write the audit row."""
    conn.execute(
        """UPDATE task_logs
           SET hod_edited=1,
               hod_edit_count=COALESCE(hod_edit_count,0)+1,
               hod_original_status=CASE WHEN IFNULL(hod_original_status,'')='' THEN ? ELSE hod_original_status END,
               hod_edited_by=?, hod_edited_role=?, hod_edited_at=?
           WHERE id=?""",
        (original, editor_name, editor_role, at, int(task_log_id)),
    )
    write_task_audit(
        "task_log",
        int(task_log_id),
        "hod_status_edit",
        old_value=original,
        new_value=updated,
        actor=editor_name,
        actor_role=editor_role,
        notes=f"employee_id={int(employee_id)}",
        conn=conn,
    )


def get_task_log_employee(task_log_id: int) -> int | None:
    conn = _connect()
    row = conn.execute("SELECT employee_id FROM task_logs WHERE id=?", (int(task_log_id),)).fetchone()
    conn.close()
    return int(row["employee_id"]) if row else None


def task_log_status_audit(task_log_id: int) -> list[dict]:
    conn = _connect()
    rows = conn.execute(
        """SELECT id, entity_id AS task_log_id, action, old_value, new_value, actor,
                  IFNULL(actor_role,'') AS actor_role, notes, created_at
           FROM hrm_task_audit WHERE entity_type='task_log' AND entity_id=? ORDER BY id""",
        (int(task_log_id),),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def mark_task(
    responsibility_id: int,
    log_date: str,
    status: str,
    marked_by: str = "",
    remarks: str = "",
    blocker_employee_id: int = None,
    blocker_reason: str = "",
    *,
    allow_override: bool = False,
    editor: dict | None = None,
):
    """editor={"name","role"} marks a supervisor (HOD/Admin) correcting someone else's status."""
    if status not in TASK_LOG_STATUSES:
        return "invalid_status"

    # Employees may only mark within task date + next 2 IST calendar days
    if not allow_override and not in_task_action_window(log_date):
        return "window_closed"

    # Sundays are always N/A for performance — force neutral status
    if is_sunday_ist(log_date) and status not in NEUTRAL_TASK_STATUSES:
        status = "N/A"
        remarks = (remarks or "").strip() or "Auto: Sunday not applicable"

    conn = _connect()
    resp = conn.execute(
        """SELECT employee_id, department_id, linked_to_employee_id, assigned_by_employee_id
           FROM responsibilities WHERE id=?""",
        (responsibility_id,),
    ).fetchone()
    if not resp:
        conn.close()
        return False

    linked_id = None
    if "linked_to_employee_id" in resp.keys() and resp["linked_to_employee_id"]:
        try:
            linked_id = int(resp["linked_to_employee_id"])
        except (TypeError, ValueError):
            linked_id = None

    owner_id = int(resp["employee_id"])
    manager_id = None
    mgr = conn.execute(
        "SELECT reports_to_employee_id FROM employees WHERE id=?",
        (owner_id,),
    ).fetchone()
    if mgr and mgr["reports_to_employee_id"]:
        manager_id = int(mgr["reports_to_employee_id"])
    # No accountable person: completion approval goes to whoever assigned the work.
    assigner_id = None
    if resp["assigned_by_employee_id"]:
        try:
            assigner_id = int(resp["assigned_by_employee_id"])
        except (TypeError, ValueError):
            assigner_id = None
        if assigner_id == owner_id:
            assigner_id = None
    approver_id = linked_id or assigner_id or (manager_id if manager_id and manager_id != owner_id else None)

    # Done / Partial / N/A / Missed go to the Linked Person, or Assigned By when blank.
    # Blocked is recorded directly and opens a linked fault for the blocker.
    if status in ("Done", "Partial", "N/A", "Missed") and approver_id:
        approval_status = "Pending"
        approved_by = ""
        approved_at = ""
    elif status in ("Done", "Partial"):
        approval_status = "Self"
        approved_by = marked_by or "self"
        approved_at = _now_iso()
    elif status == "N/A":
        approval_status = "N/A"
        approved_by = ""
        approved_at = ""
    elif status in NEUTRAL_TASK_STATUSES:
        approval_status = ""
        approved_by = ""
        approved_at = ""
    else:
        approval_status = ""
        approved_by = ""
        approved_at = ""

    log_emp = _timer_employee_id(conn, responsibility_id, log_date)
    cover = _day_cover_clone(conn, responsibility_id, log_date)

    existing = conn.execute(
        """SELECT id, marked_at, approval_status, status, started_at, ended_at,
                  COALESCE(active_seconds,0) as active_seconds
           FROM task_logs WHERE responsibility_id=? AND log_date=?""",
        (responsibility_id, log_date),
    ).fetchone()

    if status == "Missed" and not (remarks or "").strip() and not allow_override:
        conn.close()
        return "reason_required"

    if (
        existing
        and not allow_override
        and (str(existing["status"] or "Pending").strip() or "Pending") != "Pending"
    ):
        conn.close()
        return "locked"

    # Done / Partial need recorded working time. Missed, Blocked, Leave and N/A do not.
    if status in TIMED_TASK_STATUSES and not allow_override:
        active_secs = int(existing["active_seconds"] or 0) if existing else 0
        slot_secs = conn.execute(
            """SELECT COALESCE(SUM(duration_seconds),0) s FROM hrm_time_slots
               WHERE entity_type='responsibility' AND responsibility_id=? AND log_date=?
                 AND IFNULL(ended_at,'')!=''""",
            (responsibility_id, log_date),
        ).fetchone()
        running = conn.execute(
            """SELECT 1 FROM hrm_time_slots
               WHERE entity_type='responsibility' AND responsibility_id=? AND log_date=?
                 AND IFNULL(started_at,'')!='' AND IFNULL(ended_at,'')=''
               LIMIT 1""",
            (responsibility_id, log_date),
        ).fetchone()
        if active_secs <= 0 and int(slot_secs["s"] or 0) <= 0 and not running:
            conn.close()
            return "timer_required"

    if existing:
        existing_status = str(existing["status"] or "Pending").strip() or "Pending"
        # A timer-only Pending DWR row is not a committed quality mark — employee can still mark Done.
        timer_only = existing_status in ("Pending",)
        if not allow_override and not timer_only:
            conn.close()
            return "locked"
        # HOD status editing only until end of next day after first assignment/mark
        if allow_override and not timer_only and not hod_status_editable(
            existing["marked_at"] if "marked_at" in existing.keys() else None
        ):
            conn.close()
            return "window_closed"
        mark_now = _now_iso()
        conn.execute(
            """UPDATE task_logs
               SET status=?, remarks=?, marked_by=?, marked_at=?,
                   blocker_employee_id=?, blocker_reason=?,
                   approval_status=?, approved_by=?, approved_at=?, approval_sent_at=?,
                   approval_employee_id=?
               WHERE responsibility_id=? AND log_date=?""",
            (
                status,
                remarks,
                marked_by,
                mark_now,
                blocker_employee_id,
                blocker_reason,
                approval_status,
                approved_by,
                approved_at,
                mark_now if approval_status == "Pending" else "",
                approver_id if approval_status == "Pending" else None,
                responsibility_id,
                log_date,
            ),
        )
        task_log_id = existing
    else:
        mark_now = _now_iso()
        conn.execute(
            """INSERT INTO task_logs(
                responsibility_id,employee_id,log_date,status,remarks,marked_by,marked_at,
                blocker_employee_id,blocker_reason,approval_status,approved_by,approved_at,
                approval_sent_at, is_reassignment, reassignment_clone_id, reassigned_from_employee_id,
                approval_employee_id)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(responsibility_id,log_date) DO NOTHING
        """,
            (
                responsibility_id,
                log_emp,
                log_date,
                status,
                remarks,
                marked_by,
                mark_now,
                blocker_employee_id,
                blocker_reason,
                approval_status,
                approved_by,
                approved_at,
                mark_now if approval_status == "Pending" else "",
                1 if cover else 0,
                int(cover["id"]) if cover else 0,
                int(cover["original_employee_id"]) if cover else None,
                approver_id if approval_status == "Pending" else None,
            ),
        )

        task_log_id = conn.execute(
            "SELECT id FROM task_logs WHERE responsibility_id=? AND log_date=?",
            (responsibility_id, log_date),
        ).fetchone()

    if cover:
        _sync_cover_clone_status(conn, responsibility_id, log_date, status, marked_by)

    if status in ("Done", "Partial") and task_log_id:
        _close_carry_forward(conn, responsibility_id, log_date, int(task_log_id["id"]))

    prev_status = (str(existing["status"] or "Pending").strip() or "Pending") if existing else "Pending"
    if editor and task_log_id and prev_status != status:
        _record_hod_status_edit(
            conn,
            int(task_log_id["id"]),
            employee_id=int(resp["employee_id"]),
            original=prev_status,
            updated=status,
            editor_name=str(editor.get("name") or marked_by or ""),
            editor_role=str(editor.get("role") or ""),
            at=mark_now,
        )

    if status == "Blocked" and blocker_employee_id:
        blocker = conn.execute(
            "SELECT name, department_id FROM employees WHERE id=?",
            (blocker_employee_id,),
        ).fetchone()
        resp_row = conn.execute(
            """
            SELECT r.title, e.name as emp_name
            FROM responsibilities r JOIN employees e ON e.id=r.employee_id
            WHERE r.id=?""",
            (responsibility_id,),
        ).fetchone()

        if blocker and resp_row and task_log_id:
            dup = conn.execute(
                "SELECT id FROM issue_logs WHERE task_log_id=? LIMIT 1",
                (task_log_id["id"],),
            ).fetchone()
            if not dup:
                conn.execute(
                """INSERT INTO issue_logs(
                employee_id, department_id, issue_date, issue_type, severity,
                title, description, recorded_by,
                caused_by_employee_id, caused_by_dept_id, task_log_id, status)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    blocker_employee_id,
                    blocker["department_id"],
                    log_date,
                    "Dependency Missed",
                    "Moderate",
                    f"Dependency not met — {resp_row['emp_name']}'s work was blocked",
                    f"Task '{resp_row['title']}' was blocked. Reason: {blocker_reason}",
                    marked_by,
                    resp["employee_id"],
                    resp["department_id"],
                    task_log_id["id"] if task_log_id else None,
                    "Pending",
                ),
            )

    # Notify Linked To person that approval is required (in-app inbox)
    if approval_status == "Pending" and approver_id and task_log_id:
        log_id = int(task_log_id["id"] if hasattr(task_log_id, "keys") else task_log_id["id"])
        title_row = conn.execute(
            """SELECT r.title, e.name as assignee_name
               FROM responsibilities r JOIN employees e ON e.id=r.employee_id
               WHERE r.id=?""",
            (responsibility_id,),
        ).fetchone()
        title = (title_row["title"] if title_row else "") or ""
        assignee_name = (title_row["assignee_name"] if title_row else "") or ""
        msg = (
            f"{assignee_name} marked '{title}' as {status} on {log_date}. "
            f"Your approval is required (Linked To)."
        )
        conn.execute(
            """DELETE FROM task_approval_notifications
               WHERE task_log_id=? AND linked_to_employee_id=? AND is_read=0""",
            (log_id, approver_id),
        )
        conn.execute(
            """INSERT INTO task_approval_notifications(
                task_log_id, responsibility_id, linked_to_employee_id, assignee_employee_id,
                log_date, title, assignee_name, message, is_read, created_at
            ) VALUES (?,?,?,?,?,?,?,?,0,?)""",
            (
                log_id,
                responsibility_id,
                approver_id,
                int(resp["employee_id"]),
                log_date,
                title,
                assignee_name,
                msg,
                _now_iso(),
            ),
        )

    conn.commit()
    conn.close()
    return True



def list_pending_linked_approvals(linked_employee_id: int) -> list[dict]:
    """Tasks awaiting Approve/Cancel for this Linked To employee."""
    conn = _connect()
    rows = conn.execute(
        """
        SELECT tl.id as task_log_id, tl.responsibility_id, tl.employee_id as assignee_employee_id,
               tl.log_date, tl.status, tl.approval_status, tl.remarks, tl.marked_by, tl.marked_at,
               tl.approval_sent_at, tl.started_at, tl.ended_at,
               r.title, r.description, r.priority, r.frequency, r.backup_employee_id,
               r.backup_allocation_value, r.backup_allocation_unit,
               r.expected_time, r.time_period, r.kpi_weightage,
               e.name as assignee_name, d.name as department_name,
               be.name as backup_employee_name,
               le.name as linked_to_employee_name,
               r.linked_to_employee_id,
               tl.approval_employee_id,
               (SELECT COALESCE(SUM(duration_seconds),0) FROM hrm_time_slots s
                 WHERE s.responsibility_id=tl.responsibility_id AND s.log_date=tl.log_date) AS work_seconds
        FROM task_logs tl
        JOIN responsibilities r ON r.id=tl.responsibility_id
        JOIN employees e ON e.id=tl.employee_id
        LEFT JOIN departments d ON d.id=e.department_id
        LEFT JOIN employees be ON be.id=r.backup_employee_id
        LEFT JOIN employees le ON le.id=r.linked_to_employee_id
        WHERE tl.approval_status='Pending'
          AND tl.status IN ('Done','Partial','N/A','Missed')
          AND r.active=1
          AND (
            (r.linked_to_employee_id=? AND r.linked_to_employee_id != tl.employee_id)
            OR tl.approval_employee_id=?
            OR (r.linked_to_employee_id IS NULL AND r.assigned_by_employee_id=?
                AND r.assigned_by_employee_id != tl.employee_id)
          )
        ORDER BY tl.log_date DESC, tl.id DESC
        """,
        (int(linked_employee_id), int(linked_employee_id), int(linked_employee_id)),
    ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        rid = int(d["responsibility_id"])
        log_date = str(d.get("log_date") or "")
        slots = conn.execute(
            """SELECT started_at AS start_at, ended_at AS end_at, duration_seconds, notes, source
               FROM hrm_time_slots
               WHERE (responsibility_id=? OR (entity_type='responsibility' AND entity_id=?))
                 AND log_date=?
               ORDER BY started_at, id""",
            (rid, rid, log_date),
        ).fetchall()
        d["time_slots"] = [dict(s) for s in slots]
        # Previous rejection history for this responsibility (any date)
        prev = conn.execute(
            """SELECT log_date, status, approval_status, remarks, approved_by, approved_at, achievement_pct
               FROM task_logs
               WHERE responsibility_id=? AND approval_status IN ('Cancelled','Rejected')
               ORDER BY log_date DESC, id DESC LIMIT 10""",
            (rid,),
        ).fetchall()
        d["rejection_history"] = [dict(p) for p in prev]
        d["expected_time"] = d.get("expected_time") or d.get("time_period") or ""
        d["actual_working_time"] = int(d.get("work_seconds") or 0)
        out.append(d)
    conn.close()
    return out


def list_linked_approval_bucket(linked_employee_id: int) -> list[dict]:
    """Approval bucket: responsibility marks, finished one-time tasks, and missed deadlines."""
    items = list_pending_linked_approvals(linked_employee_id)
    for it in items:
        it["kind"] = "responsibility"
    conn = _connect()
    today = today_ist().isoformat()
    linked = int(linked_employee_id)
    done_rows = conn.execute(
        """SELECT t.id as task_id, t.title, t.description, t.status, t.due_date,
                  t.employee_id as assignee_employee_id, e.name as assignee_name,
                  t.priority, t.approval_notes as remarks, t.completed_at, t.started_at,
                  COALESCE(t.completion_status, '') as completion_status,
                  COALESCE(t.completion_notes, '') as completion_notes,
                  COALESCE(t.active_seconds, 0) as work_seconds
           FROM one_time_tasks t
           JOIN employees e ON e.id=t.employee_id
           WHERE t.active=1 AND t.status='Done'
             AND ((t.linked_to_employee_id=? AND t.linked_to_employee_id != t.employee_id)
                  OR (t.linked_to_employee_id IS NULL AND t.assigned_by_employee_id=?
                      AND t.assigned_by_employee_id != t.employee_id))
           ORDER BY t.due_date, t.id""",
        (linked, linked),
    ).fetchall()
    for r in done_rows:
        d = dict(r)
        d["kind"] = "one_time"
        tid = int(d["task_id"])
        try:
            slots = conn.execute(
                """SELECT started_at AS start_at, ended_at AS end_at, duration_seconds, notes, source
                   FROM hrm_time_slots
                   WHERE entity_type='one_time' AND entity_id=?
                   ORDER BY started_at, id""",
                (tid,),
            ).fetchall()
            d["time_slots"] = [dict(s) for s in slots]
        except Exception:
            d["time_slots"] = []
        try:
            prev = conn.execute(
                """SELECT created_at as log_date, old_value as status, new_value as approval_status,
                          notes as remarks, actor as approved_by, created_at as approved_at
                   FROM hrm_task_audit
                   WHERE entity_type='one_time_task' AND entity_id=? AND action LIKE '%reject%'
                   ORDER BY id DESC LIMIT 10""",
                (tid,),
            ).fetchall()
            d["rejection_history"] = [dict(p) for p in prev]
        except Exception:
            d["rejection_history"] = []
        d["actual_working_time"] = int(d.get("work_seconds") or 0)
        d["log_date"] = str(d.get("due_date") or d.get("completed_at") or "")[:10]
        items.append(d)
    overdue = conn.execute(
        """SELECT t.id as task_id, t.title, t.status, t.due_date,
                  t.employee_id as assignee_employee_id, e.name as assignee_name
           FROM one_time_tasks t
           JOIN employees e ON e.id=t.employee_id
           WHERE t.active=1
             AND ((t.linked_to_employee_id=? AND t.linked_to_employee_id != t.employee_id)
                  OR (t.linked_to_employee_id IS NULL AND t.assigned_by_employee_id=?
                      AND t.assigned_by_employee_id != t.employee_id))
             AND t.status IN ('Pending','In Progress','Rejected')
             AND IFNULL(t.due_date,'') != '' AND t.due_date < ?
           ORDER BY t.due_date, t.id""",
        (linked, linked, today),
    ).fetchall()
    now = _now_iso()
    for r in overdue:
        d = dict(r)
        d["kind"] = "deadline"
        title = str(d.get("title") or "Task")
        due = str(d.get("due_date") or "")[:10]
        status = str(d.get("status") or "Pending")
        msg = (
            f"Deadline {due} reached for '{title}' and the status is still {status}. "
            "Extend the deadline or update the task."
        )
        d["message"] = msg
        exists = conn.execute(
            """SELECT id FROM task_approval_notifications
               WHERE linked_to_employee_id=? AND task_log_id=0 AND title=? AND log_date=?""",
            (linked, title, due),
        ).fetchone()
        if not exists:
            conn.execute(
                """INSERT INTO task_approval_notifications(
                    task_log_id, responsibility_id, linked_to_employee_id, assignee_employee_id,
                    log_date, title, assignee_name, message, is_read, created_at
                ) VALUES (0,0,?,?,?,?,?,?,0,?)""",
                (
                    linked,
                    int(d["assignee_employee_id"]),
                    due,
                    title,
                    d.get("assignee_name") or "",
                    msg,
                    now,
                ),
            )
        items.append(d)
    conn.commit()
    conn.close()
    return items


def extend_one_time_deadline(task_id: int, new_due: str, actor_employee_id: int) -> bool | str:
    """Linked person moves a missed one-time deadline later. A later miss shows again."""
    try:
        nd = date.fromisoformat(str(new_due)[:10])
    except ValueError:
        return "bad_date"
    conn = _connect()
    row = conn.execute(
        "SELECT * FROM one_time_tasks WHERE id=? AND active=1",
        (int(task_id),),
    ).fetchone()
    if not row:
        conn.close()
        return False
    row = dict(row)
    linked = row.get("linked_to_employee_id")
    try:
        if linked is not None:
            linked_ok = int(linked) == int(actor_employee_id)
        else:  # no accountable person: the assigner owns the deadline
            by = row.get("assigned_by_employee_id")
            linked_ok = by is not None and int(by) == int(actor_employee_id)
    except (TypeError, ValueError):
        linked_ok = False
    if not linked_ok:
        conn.close()
        return "forbidden"
    status = _normalize_one_time_status(row.get("status"))
    if status not in ("Pending", "In Progress", "Rejected"):
        conn.close()
        return "not_open"
    old = str(row.get("due_date") or "")[:10]
    if old and nd.isoformat() <= old:
        conn.close()
        return "not_later"
    conn.execute(
        "UPDATE one_time_tasks SET due_date=?, updated_at=? WHERE id=?",
        (nd.isoformat(), _now_iso(), int(task_id)),
    )
    conn.commit()
    conn.close()
    return True


def list_approval_notifications(
    linked_employee_id: int, *, unread_only: bool = False, limit: int = 50
) -> list[dict]:
    conn = _connect()
    q = """SELECT * FROM task_approval_notifications
           WHERE linked_to_employee_id=?"""
    params: list = [int(linked_employee_id)]
    if unread_only:
        q += " AND is_read=0"
    q += " ORDER BY id DESC LIMIT ?"
    params.append(int(limit))
    rows = conn.execute(q, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def mark_approval_notifications_read(
    linked_employee_id: int, *, task_log_id: int | None = None
) -> int:
    conn = _connect()
    if task_log_id is not None:
        cur = conn.execute(
            """UPDATE task_approval_notifications SET is_read=1
               WHERE linked_to_employee_id=? AND task_log_id=? AND is_read=0""",
            (int(linked_employee_id), int(task_log_id)),
        )
    else:
        cur = conn.execute(
            """UPDATE task_approval_notifications SET is_read=1
               WHERE linked_to_employee_id=? AND is_read=0""",
            (int(linked_employee_id),),
        )
    n = cur.rowcount
    conn.commit()
    conn.close()
    return int(n or 0)


def _responsibility_owner(conn, responsibility_id: int):
    return conn.execute(
        "SELECT employee_id FROM responsibilities WHERE id=? AND active=1",
        (responsibility_id,),
    ).fetchone()


def _day_cover_clone(conn, responsibility_id: int, log_date: str) -> dict | None:
    """Leave/HOD one-day cover row for this responsibility on log_date, if any."""
    row = conn.execute(
        """SELECT * FROM day_reassignment_clones
           WHERE original_responsibility_id=? AND reassignment_date=?""",
        (int(responsibility_id), str(log_date)[:10]),
    ).fetchone()
    return dict(row) if row else None


def cover_assignee_for_day(responsibility_id: int, log_date: str) -> int | None:
    conn = _connect()
    try:
        c = _day_cover_clone(conn, responsibility_id, log_date)
        return int(c["assignee_employee_id"]) if c else None
    finally:
        conn.close()


def _timer_employee_id(conn, responsibility_id: int, log_date: str) -> int:
    """Who earns working time / DWR for this responsibility on log_date (cover backup when assigned)."""
    cover = _day_cover_clone(conn, responsibility_id, log_date)
    if cover:
        return int(cover["assignee_employee_id"])
    owner = _responsibility_owner(conn, responsibility_id)
    if not owner:
        raise ValueError("Responsibility not found")
    return int(owner["employee_id"])


def _ensure_task_log_row(conn, responsibility_id: int, employee_id: int, log_date: str) -> dict:
    row = conn.execute(
        "SELECT * FROM task_logs WHERE responsibility_id=? AND log_date=?",
        (responsibility_id, log_date),
    ).fetchone()
    if row:
        rd = dict(row)
        # Leave cover: keep the single daily log on the backup (assignee), not the owner.
        if int(rd.get("employee_id") or 0) != int(employee_id) and not str(rd.get("started_at") or "").strip():
            cover = _day_cover_clone(conn, responsibility_id, log_date)
            if cover and int(employee_id) == int(cover["assignee_employee_id"]):
                conn.execute(
                    """UPDATE task_logs
                       SET employee_id=?, is_reassignment=1, reassignment_clone_id=?,
                           reassigned_from_employee_id=?
                       WHERE id=?""",
                    (
                        int(employee_id),
                        int(cover["id"]),
                        int(cover["original_employee_id"]),
                        int(rd["id"]),
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM task_logs WHERE id=?", (int(rd["id"]),)
                ).fetchone()
                return dict(row)
        return rd
    cover = _day_cover_clone(conn, responsibility_id, log_date)
    is_re = 1 if cover and int(employee_id) == int(cover["assignee_employee_id"]) else 0
    conn.execute(
        """INSERT INTO task_logs(
               responsibility_id, employee_id, log_date, status,
               is_reassignment, reassignment_clone_id, reassigned_from_employee_id)
           VALUES(?,?,?,'Pending',?,?,?)""",
        (
            responsibility_id,
            employee_id,
            log_date,
            is_re,
            int(cover["id"]) if is_re else 0,
            int(cover["original_employee_id"]) if is_re else None,
        ),
    )
    row = conn.execute(
        "SELECT * FROM task_logs WHERE responsibility_id=? AND log_date=?",
        (responsibility_id, log_date),
    ).fetchone()
    return dict(row)


def _sync_cover_clone_status(conn, responsibility_id: int, log_date: str, status: str, marked_by: str = "") -> None:
    cover = _day_cover_clone(conn, responsibility_id, log_date)
    if not cover:
        return
    conn.execute(
        """UPDATE day_reassignment_clones
           SET status=?, marked_by=?, marked_at=?
           WHERE id=?""",
        (status, marked_by, _now_iso(), int(cover["id"])),
    )


def _list_timer_events(conn, task_log_id: int) -> list[dict]:
    rows = conn.execute(
        """SELECT id, task_log_id, responsibility_id, employee_id, log_date,
                  event_type, event_at, actor, notes
           FROM task_timer_events WHERE task_log_id=? ORDER BY id""",
        (task_log_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def _append_timer_event(
    conn,
    *,
    task_log_id: int,
    responsibility_id: int,
    employee_id: int,
    log_date: str,
    event_type: str,
    event_at: str,
    actor: str = "",
    notes: str = "",
) -> None:
    conn.execute(
        """INSERT INTO task_timer_events(
            task_log_id, responsibility_id, employee_id, log_date, event_type, event_at, actor, notes
        ) VALUES(?,?,?,?,?,?,?,?)""",
        (
            task_log_id,
            responsibility_id,
            employee_id,
            log_date,
            event_type,
            event_at,
            actor or "",
            notes or "",
        ),
    )


def _employee_has_active_timer(conn, employee_id: int, *, exclude_log_id: int | None = None) -> bool:
    """True if this employee already has an Active (started, not ended, not paused) timer."""
    q = """
        SELECT id FROM task_logs
        WHERE employee_id=?
          AND IFNULL(started_at,'') != ''
          AND IFNULL(ended_at,'') = ''
          AND IFNULL(paused_at,'') = ''
    """
    params: list = [employee_id]
    if exclude_log_id:
        q += " AND id!=?"
        params.append(exclude_log_id)
    return conn.execute(q, params).fetchone() is not None


def _employee_has_active_one_time(conn, employee_id: int, *, exclude_task_id: int | None = None) -> bool:
    q = """
        SELECT id FROM one_time_tasks
        WHERE employee_id=? AND active=1 AND status='In Progress'
          AND IFNULL(paused_at,'') = ''
    """
    params: list = [employee_id]
    if exclude_task_id:
        q += " AND id!=?"
        params.append(exclude_task_id)
    return conn.execute(q, params).fetchone() is not None


def _pause_task_log_row(
    conn,
    row: dict,
    *,
    actor: str = "",
    notes: str = "",
    reason: str = "auto_pause",
    at: str | None = None,
) -> None:
    """Pause an active responsibility timer row (must already be loaded as dict)."""
    started = str(row.get("started_at") or "").strip()
    ended = str(row.get("ended_at") or "").strip()
    paused = str(row.get("paused_at") or "").strip()
    if not started or ended or paused:
        return
    events = _list_timer_events(conn, int(row["id"]))
    now = at or _now_iso()
    seg = _last_active_segment_start(row, events)
    add = _seconds_between(seg, now)
    active = int(row.get("active_seconds") or 0) + add
    conn.execute(
        """UPDATE task_logs SET paused_at=?, active_seconds=?, duration_minutes=?
           WHERE id=?""",
        (now, active, active // 60, int(row["id"])),
    )
    _append_timer_event(
        conn,
        task_log_id=int(row["id"]),
        responsibility_id=int(row["responsibility_id"]),
        employee_id=int(row["employee_id"]),
        log_date=str(row["log_date"]),
        event_type="pause",
        event_at=now,
        actor=actor,
        notes=notes,
    )
    _close_open_slots(conn, SLOT_RESP, int(row["id"]), now, reason=reason)
    _recompute_entity_totals(conn, SLOT_RESP, int(row["id"]))
    if reason != "pause":
        write_task_audit(
            SLOT_RESP,
            int(row["id"]),
            reason,
            old_value="Active",
            new_value="Paused",
            actor=actor,
            notes=notes,
            conn=conn,
        )


def _pause_one_time_row(
    conn,
    row: dict,
    *,
    actor: str = "",
    auto: bool = False,
    reason: str = "",
    notes: str = "",
    at: str | None = None,
) -> None:
    """Pause an active one-time task row."""
    if str(row.get("status") or "") != "In Progress":
        return
    if str(row.get("paused_at") or "").strip():
        return
    now = at or _now_iso()
    session_start = str(row.get("session_started_at") or row.get("started_at") or now).strip()
    add = _seconds_between(session_start, now)
    active = int(row.get("active_seconds") or 0) + add
    conn.execute(
        """UPDATE one_time_tasks
           SET paused_at=?, active_seconds=?, duration_minutes=?, auto_paused=?,
               session_started_at='', updated_at=?
           WHERE id=?""",
        (now, active, active // 60, 1 if auto else 0, now, int(row["id"])),
    )
    action = reason or ("auto_pause" if auto else "pause")
    _close_open_slots(conn, SLOT_ONE_TIME, int(row["id"]), now, reason=action)
    _recompute_entity_totals(conn, SLOT_ONE_TIME, int(row["id"]))
    write_task_audit(
        "one_time_task",
        int(row["id"]),
        action,
        old_value="In Progress",
        new_value="Paused",
        actor=actor or ("system-3h" if auto else ""),
        notes=notes or ("Auto-paused after 3 hours" if auto else ""),
        conn=conn,
    )


def auto_pause_other_active_work(
    conn,
    employee_id: int,
    *,
    exclude_log_id: int | None = None,
    exclude_one_time_id: int | None = None,
    actor: str = "",
) -> int:
    """Pause all other active responsibility timers and one-time tasks for this employee."""
    n = 0
    rows = conn.execute(
        """
        SELECT * FROM task_logs
        WHERE employee_id=?
          AND IFNULL(started_at,'') != ''
          AND IFNULL(ended_at,'') = ''
          AND IFNULL(paused_at,'') = ''
        """,
        (employee_id,),
    ).fetchall()
    for r in rows:
        rd = dict(r)
        if exclude_log_id and int(rd["id"]) == int(exclude_log_id):
            continue
        _pause_task_log_row(conn, rd, actor=actor, notes="Auto-paused: another activity started")
        n += 1
    ot_rows = conn.execute(
        """
        SELECT * FROM one_time_tasks
        WHERE employee_id=? AND active=1 AND status='In Progress'
          AND IFNULL(paused_at,'') = ''
        """,
        (employee_id,),
    ).fetchall()
    for r in ot_rows:
        rd = dict(r)
        if exclude_one_time_id and int(rd["id"]) == int(exclude_one_time_id):
            continue
        _pause_one_time_row(conn, rd, actor=actor, auto=False)
        n += 1
    return n


def _last_active_segment_start(log: dict, events: list[dict]) -> str:
    for ev in reversed(events):
        if ev.get("event_type") in ("start", "resume"):
            return str(ev.get("event_at") or "")
    return str(log.get("started_at") or "")


def start_responsibility_timer(
    responsibility_id: int,
    log_date: str,
    *,
    allow_override: bool = False,
    actor: str = "",
):
    """Record start time on the day's DWR row. Does not overwrite other responsibilities."""
    if not allow_override and not in_task_action_window(log_date):
        return "window_closed"
    conn = _connect()
    resp = _responsibility_owner(conn, responsibility_id)
    if not resp:
        conn.close()
        return "not_found"
    emp_id = _timer_employee_id(conn, responsibility_id, log_date)
    row = _ensure_task_log_row(conn, responsibility_id, emp_id, log_date)
    started = str(row.get("started_at") or "").strip()
    ended = str(row.get("ended_at") or "").strip()
    paused = str(row.get("paused_at") or "").strip()
    if ended:
        conn.close()
        return "already_ended"
    if started and not paused:
        conn.commit()
        conn.close()
        return True  # already Active — idempotent
    if started and paused:
        conn.close()
        return "paused"  # must resume, not start again
    # Only one active activity — auto-pause any other responsibility/task timers
    auto_pause_other_active_work(
        conn, emp_id, exclude_log_id=int(row["id"]), actor=actor or "auto"
    )
    now = _now_iso()
    conn.execute(
        """UPDATE task_logs SET started_at=?, paused_at='', active_seconds=0, paused_seconds=0,
               duration_minutes=0
           WHERE responsibility_id=? AND log_date=?""",
        (now, responsibility_id, log_date),
    )
    _append_timer_event(
        conn,
        task_log_id=int(row["id"]),
        responsibility_id=responsibility_id,
        employee_id=emp_id,
        log_date=log_date,
        event_type="start",
        event_at=now,
        actor=actor,
    )
    _open_slot(
        conn,
        entity_type=SLOT_RESP,
        entity_id=int(row["id"]),
        employee_id=emp_id,
        log_date=log_date,
        started_at=now,
        responsibility_id=responsibility_id,
    )
    conn.commit()
    conn.close()
    return True


def pause_responsibility_timer(
    responsibility_id: int,
    log_date: str,
    *,
    allow_override: bool = False,
    actor: str = "",
):
    if not allow_override and not in_task_action_window(log_date):
        return "window_closed"
    conn = _connect()
    resp = _responsibility_owner(conn, responsibility_id)
    if not resp:
        conn.close()
        return "not_found"
    row = conn.execute(
        "SELECT * FROM task_logs WHERE responsibility_id=? AND log_date=?",
        (responsibility_id, log_date),
    ).fetchone()
    if not row:
        conn.close()
        return "not_started"
    row = dict(row)
    started = str(row.get("started_at") or "").strip()
    ended = str(row.get("ended_at") or "").strip()
    paused = str(row.get("paused_at") or "").strip()
    if not started:
        conn.close()
        return "not_started"
    if ended:
        conn.close()
        return "already_ended"
    if paused:
        conn.close()
        return "already_paused"
    _pause_task_log_row(conn, row, actor=actor, reason="pause")
    conn.commit()
    conn.close()
    return True


def resume_responsibility_timer(
    responsibility_id: int,
    log_date: str,
    *,
    allow_override: bool = False,
    actor: str = "",
):
    if not allow_override and not in_task_action_window(log_date):
        return "window_closed"
    conn = _connect()
    resp = _responsibility_owner(conn, responsibility_id)
    if not resp:
        conn.close()
        return "not_found"
    emp_id = _timer_employee_id(conn, responsibility_id, log_date)
    row = conn.execute(
        "SELECT * FROM task_logs WHERE responsibility_id=? AND log_date=?",
        (responsibility_id, log_date),
    ).fetchone()
    if not row:
        conn.close()
        return "not_started"
    row = dict(row)
    started = str(row.get("started_at") or "").strip()
    ended = str(row.get("ended_at") or "").strip()
    paused = str(row.get("paused_at") or "").strip()
    if not started:
        conn.close()
        return "not_started"
    if ended:
        conn.close()
        return "already_ended"
    if not paused:
        conn.close()
        return "already_active"
    auto_pause_other_active_work(
        conn, emp_id, exclude_log_id=int(row["id"]), actor=actor or "auto"
    )
    now = _now_iso()
    add_pause = _seconds_between(paused, now)
    paused_sec = int(row.get("paused_seconds") or 0) + add_pause
    conn.execute(
        """UPDATE task_logs SET paused_at='', paused_seconds=? WHERE id=?""",
        (paused_sec, int(row["id"])),
    )
    _append_timer_event(
        conn,
        task_log_id=int(row["id"]),
        responsibility_id=responsibility_id,
        employee_id=emp_id,
        log_date=log_date,
        event_type="resume",
        event_at=now,
        actor=actor,
    )
    _open_slot(
        conn,
        entity_type=SLOT_RESP,
        entity_id=int(row["id"]),
        employee_id=emp_id,
        log_date=log_date,
        started_at=now,
        responsibility_id=responsibility_id,
    )
    conn.commit()
    conn.close()
    return True


def end_responsibility_timer(
    responsibility_id: int,
    log_date: str,
    *,
    allow_override: bool = False,
    actor: str = "",
    break_decision: str | None = None,
):
    """Complete the day's timer. When slots overlap Lunch/Tea and no break_decision is
    given, returns {"status": "break_confirm", "breaks": [...]} without completing."""
    if not allow_override and not in_task_action_window(log_date):
        return "window_closed"
    conn = _connect()
    resp = _responsibility_owner(conn, responsibility_id)
    if not resp:
        conn.close()
        return "not_found"
    row = conn.execute(
        "SELECT * FROM task_logs WHERE responsibility_id=? AND log_date=?",
        (responsibility_id, log_date),
    ).fetchone()
    if not row:
        conn.close()
        return "not_started"
    row = dict(row)
    started = str(row.get("started_at") or "").strip()
    ended = str(row.get("ended_at") or "").strip()
    paused = str(row.get("paused_at") or "").strip()
    if not started:
        conn.close()
        return "not_started"
    if ended:
        conn.commit()
        conn.close()
        return "already_ended"
    events = _list_timer_events(conn, int(row["id"]))
    if _count_timer_events(events, "end") >= MAX_TIMER_COMPLETE_PER_DAY:
        conn.close()
        return "complete_limit"
    now = _now_iso()
    if break_decision not in ("count", "deduct"):
        breaks = entity_break_overlaps(conn, SLOT_RESP, int(row["id"]), now=now)
        if breaks:
            conn.close()
            return {"status": "break_confirm", "breaks": breaks}
    active = int(row.get("active_seconds") or 0)
    paused_sec = int(row.get("paused_seconds") or 0)
    if paused:
        paused_sec += _seconds_between(paused, now)
    else:
        seg = _last_active_segment_start(row, events)
        active += _seconds_between(seg, now)
    mins = active // 60
    conn.execute(
        """UPDATE task_logs SET ended_at=?, paused_at='', active_seconds=?, paused_seconds=?,
               duration_minutes=?
           WHERE id=?""",
        (now, active, paused_sec, mins, int(row["id"])),
    )
    _append_timer_event(
        conn,
        task_log_id=int(row["id"]),
        responsibility_id=responsibility_id,
        employee_id=int(row.get("employee_id") or resp["employee_id"]),
        log_date=log_date,
        event_type="end",
        event_at=now,
        actor=actor,
    )
    _close_open_slots(conn, SLOT_RESP, int(row["id"]), now, reason="end")
    if break_decision in ("count", "deduct"):
        _apply_break_decision(conn, SLOT_RESP, int(row["id"]), break_decision, actor=actor)
    _recompute_entity_totals(conn, SLOT_RESP, int(row["id"]))
    conn.commit()
    conn.close()
    return True


def set_responsibility_manual_time(
    responsibility_id: int,
    log_date: str,
    started_at: str | None,
    ended_at: str | None,
    *,
    allow_override: bool = False,
    actor: str = "",
    resolve_overlap: bool = False,
):
    """Set or edit DWR start/end times. End cannot be earlier than start. Clears pause state."""
    if not allow_override and not in_task_action_window(log_date):
        return "window_closed"
    try:
        start = _parse_clock(started_at)
        end = _parse_clock(ended_at)
    except ValueError:
        return "invalid_time"
    if end and not start:
        return "missing_start"
    if start and end:
        fmt = "%Y-%m-%d %H:%M:%S"
        if datetime.strptime(end, fmt) < datetime.strptime(start, fmt):
            return "invalid_range"
    conn = _connect()
    resp = _responsibility_owner(conn, responsibility_id)
    if not resp:
        conn.close()
        return "not_found"
    emp_id = _timer_employee_id(conn, responsibility_id, log_date)
    row = _ensure_task_log_row(conn, responsibility_id, emp_id, log_date)
    # Lock time edits once a quality status has been submitted (Pending timer-only still editable)
    st = str(row.get("status") or "Pending").strip() or "Pending"
    if st not in ("Pending",) and not allow_override:
        conn.close()
        return "status_locked"
    mins = _duration_minutes(start, end) if start and end else 0
    active = mins * 60
    lid = int(row["id"])
    from .hrm_worktime import resolve_slot_overlaps, _sync_touched

    try:
        touched = resolve_slot_overlaps(
            conn, emp_id, start, end, exclude_entity=(SLOT_RESP, lid), resolve=resolve_overlap, actor=actor,
        )
    except Exception:
        conn.close()
        raise
    if isinstance(touched, str):
        conn.close()
        return touched
    old_value = f"{row.get('started_at') or ''} → {row.get('ended_at') or ''}"
    conn.execute(
        """UPDATE task_logs SET started_at=?, ended_at=?, paused_at='',
               active_seconds=?, paused_seconds=0, duration_minutes=?
           WHERE responsibility_id=? AND log_date=?""",
        (start, end, active, mins, responsibility_id, log_date),
    )
    # Non-destructive: timer events are kept; the day's time is carried by one manual slot.
    slots = _list_slots(conn, SLOT_RESP, lid)
    now = _now_iso()
    if start:
        if slots:
            first = slots[0]
            conn.execute(
                """UPDATE hrm_time_slots
                   SET started_at=?, ended_at=?, duration_seconds=?, manual_edited=1,
                       original_started_at=CASE WHEN IFNULL(original_started_at,'')='' THEN started_at ELSE original_started_at END,
                       original_ended_at=CASE WHEN manual_edited=0 THEN IFNULL(ended_at,'') ELSE original_ended_at END,
                       edited_by=?, edited_at=?
                   WHERE id=?""",
                (start, end, _seconds_between(start, end) if end else 0, actor or "manual", now, int(first["id"])),
            )
            for extra in slots[1:]:
                conn.execute(
                    """UPDATE hrm_time_slots SET duration_seconds=0, break_deduct_seconds=0,
                           manual_edited=1, edited_by=?, edited_at=?,
                           original_started_at=CASE WHEN IFNULL(original_started_at,'')='' THEN started_at ELSE original_started_at END,
                           original_ended_at=CASE WHEN IFNULL(original_ended_at,'')='' THEN IFNULL(ended_at,'') ELSE original_ended_at END,
                           ended_at=CASE WHEN IFNULL(ended_at,'')='' THEN started_at ELSE ended_at END,
                           notes=TRIM(IFNULL(notes,'') || ' [merged into manual time]')
                       WHERE id=?""",
                    (actor or "manual", now, int(extra["id"])),
                )
        elif end:
            _insert_closed_slot(
                conn, entity_type=SLOT_RESP, entity_id=lid, employee_id=emp_id,
                log_date=log_date, started_at=start, ended_at=end,
                responsibility_id=responsibility_id, source="manual", manual=True,
                actor=actor or "manual",
            )
        else:
            sid = _open_slot(
                conn, entity_type=SLOT_RESP, entity_id=lid, employee_id=emp_id,
                log_date=log_date, started_at=start, responsibility_id=responsibility_id,
                source="manual",
            )
            conn.execute(
                "UPDATE hrm_time_slots SET manual_edited=1, edited_by=?, edited_at=? WHERE id=?",
                (actor or "manual", now, sid),
            )
        _recompute_entity_totals(conn, SLOT_RESP, lid)
    _sync_touched(conn, touched)
    write_task_audit(
        SLOT_RESP,
        lid,
        "manual_time",
        old_value=old_value,
        new_value=f"{start} → {end}",
        actor=actor or "manual",
        conn=conn,
    )
    conn.commit()
    conn.close()
    return True


def get_responsibility_timer_detail(responsibility_id: int, log_date: str) -> dict | None:
    conn = _connect()
    row = conn.execute(
        "SELECT * FROM task_logs WHERE responsibility_id=? AND log_date=?",
        (responsibility_id, log_date),
    ).fetchone()
    if not row:
        conn.close()
        return None
    row = dict(row)
    events = _list_timer_events(conn, int(row["id"]))
    slots = _list_slots(conn, SLOT_RESP, int(row["id"]))
    conn.close()
    return {
        "task_log_id": row["id"],
        **_apply_slots_to_payload(_timer_payload(row, events=events), slots),
    }


def list_timer_events_for_log(task_log_id: int) -> list[dict]:
    conn = _connect()
    ev = _list_timer_events(conn, task_log_id)
    conn.close()
    return ev


# Rejected non-daily responsibilities come back on the next working day until done.
CARRY_FORWARD_EXEMPT = frozenset({"Daily", "Whenever Required"})


def _next_working_day(conn, d: date) -> date:
    holidays = holiday_set(conn)
    n = d + timedelta(days=1)
    for _ in range(30):
        if _is_company_working_day(n, holidays):
            break
        n += timedelta(days=1)
    return n


def _carry_forward_rejected(conn, row, actor: str) -> dict | None:
    """Linked person rejected a Weekly/Fortnightly/Monthly/... mark → reassign next working day."""
    freq = str(row["frequency"] or "Daily").strip()
    if freq.lower() in {f.lower() for f in CARRY_FORWARD_EXEMPT}:
        return None
    rid, log_id, log_date = int(row["responsibility_id"]), int(row["id"]), str(row["log_date"])[:10]
    prior = conn.execute(
        """SELECT pending_since FROM hrm_resp_carry_forward
           WHERE responsibility_id=? AND (status='Open' OR closed_log_id=?)
           ORDER BY pending_since LIMIT 1""",
        (rid, log_id),
    ).fetchone()
    pending_since = str(prior["pending_since"]) if prior else log_date
    today = today_ist()
    nxt = _next_working_day(conn, date.fromisoformat(log_date))
    if nxt < today:
        nxt = today if _is_company_working_day(today, holiday_set(conn)) else _next_working_day(conn, today)
    carry_date = nxt.isoformat()
    conn.execute(
        """UPDATE hrm_resp_carry_forward SET status='Closed', closed_on=?
           WHERE responsibility_id=? AND status='Open'""",
        (today.isoformat(), rid),
    )
    cur = conn.execute(
        """INSERT INTO hrm_resp_carry_forward(
            responsibility_id, employee_id, source_log_id, pending_since, carry_date, created_by
        ) VALUES(?,?,?,?,?,?)""",
        (rid, int(row["employee_id"]), log_id, pending_since, carry_date, actor or ""),
    )
    write_task_audit(
        "task_log", log_id, "carried_forward", old_value=log_date, new_value=carry_date, actor=actor,
        notes=f"Rejected {freq} responsibility reassigned; pending since {pending_since}", conn=conn,
    )
    return {"id": int(cur.lastrowid), "carry_date": carry_date, "pending_since": pending_since}


def _close_carry_forward(conn, responsibility_id: int, log_date: str, log_id: int) -> None:
    conn.execute(
        """UPDATE hrm_resp_carry_forward SET status='Closed', closed_log_id=?, closed_on=?
           WHERE responsibility_id=? AND status='Open' AND carry_date<=?""",
        (int(log_id), str(log_date)[:10], int(responsibility_id), str(log_date)[:10]),
    )


_ROLL_FINISHED = frozenset({"Done", "Partial", "N/A", "Leave", "Approved"})


def rollover_unfinished_nondaily(conn, employee_id: int, as_of: str, due_ctx: "DueContext") -> int:
    """Unfinished Weekly/Fortnightly/Monthly/... work reappears the next working day.

    Daily and Whenever Required stay on their own rules. The latest scheduled day
    before ``as_of`` is the one that counts: Done, Partial, N/A and Leave stay put.
    """
    day = str(as_of)[:10]
    try:
        as_of_d = date.fromisoformat(day)
    except ValueError:
        return 0
    exempt = {f.lower() for f in CARRY_FORWARD_EXEMPT}
    rows = conn.execute(
        """SELECT id, employee_id, frequency, schedule_weekday, schedule_month_day,
                  COALESCE(schedule_month, 0) as schedule_month,
                  COALESCE(schedule_rule, '') as schedule_rule,
                  COALESCE(mandatory, 0) as mandatory, backup_employee_id,
                  COALESCE(created_at, '') as created_at
           FROM responsibilities
           WHERE employee_id=? AND active=1""",
        (int(employee_id),),
    ).fetchall()
    inserted = 0
    for r in rows:
        rd = dict(r)
        freq = str(rd.get("frequency") or "Daily").strip()
        if freq.lower() in exempt:
            continue
        last = None
        probe = as_of_d - timedelta(days=1)
        for _ in range(120):
            if responsibility_due_on(rd, probe.isoformat(), due_ctx, employee_id=employee_id):
                last = probe
                break
            probe -= timedelta(days=1)
        if last is None:
            continue
        created = str(rd.get("created_at") or "")[:10]
        if created and last.isoformat() < created:
            continue
        log = conn.execute(
            "SELECT id, status FROM task_logs WHERE responsibility_id=? AND log_date=?",
            (int(rd["id"]), last.isoformat()),
        ).fetchone()
        # A new scheduled day starts a fresh occurrence. The previous one, if still
        # open, becomes Missed and is not carried again.
        if responsibility_due_on(rd, day, due_ctx, employee_id=employee_id) and last.isoformat() != day:
            prev_status = str(log["status"] or "").strip() if log else ""
            if prev_status not in _ROLL_FINISHED and prev_status not in ("Missed", "Blocked"):
                note = "Unresolved when the next scheduled day started"
                if log:
                    conn.execute(
                        """UPDATE task_logs
                           SET status='Missed',
                               remarks=CASE WHEN TRIM(COALESCE(remarks,''))='' THEN ? ELSE remarks END,
                               marked_by=CASE WHEN TRIM(COALESCE(marked_by,''))='' THEN 'system' ELSE marked_by END
                           WHERE id=?""",
                        (note, int(log["id"])),
                    )
                else:
                    conn.execute(
                        """INSERT INTO task_logs(
                            responsibility_id, employee_id, log_date, status, remarks, marked_by, marked_at
                        ) VALUES(?,?,?,?,?,?,?)""",
                        (int(rd["id"]), int(employee_id), last.isoformat(), "Missed", note, "system", _now_iso()),
                    )
                inserted += 1
            continue
        if log and str(log["status"] or "").strip() in _ROLL_FINISHED:
            continue
        if conn.execute(
            "SELECT id FROM hrm_resp_carry_forward WHERE responsibility_id=? AND status='Open'",
            (int(rd["id"]),),
        ).fetchone():
            continue
        nxt = _next_working_day(conn, last)
        if nxt > as_of_d:
            continue
        conn.execute(
            """INSERT INTO hrm_resp_carry_forward(
                responsibility_id, employee_id, source_log_id, pending_since, carry_date, created_by
            ) VALUES(?,?,?,?,?,?)""",
            (
                int(rd["id"]),
                int(employee_id),
                int(log["id"]) if log else None,
                last.isoformat(),
                nxt.isoformat(),
                "system",
            ),
        )
        inserted += 1
    if inserted:
        conn.commit()
    return inserted


def carried_forward_for_day(conn, employee_id: int, day: str) -> dict[int, dict]:
    """Responsibilities carried onto ``day`` (open, or closed on/after it) → pending-since info."""
    try:
        rows = conn.execute(
            """SELECT responsibility_id, pending_since, carry_date, status FROM hrm_resp_carry_forward
               WHERE employee_id=? AND carry_date<=? AND (status='Open' OR closed_on>=?)
               ORDER BY id""",
            (int(employee_id), str(day)[:10], str(day)[:10]),
        ).fetchall()
    except sqlite3.OperationalError:
        return {}
    out: dict[int, dict] = {}
    for r in rows:
        if str(r["pending_since"]) < str(day)[:10]:
            out.setdefault(int(r["responsibility_id"]), dict(r))
    return out


def parse_achievement_pct(value) -> int | None | str:
    """None when omitted. Integer 0–100 when set. 'bad_pct' when the value is unusable."""
    if value is None or value == "":
        return None
    try:
        n = int(value)
    except (TypeError, ValueError):
        return "bad_pct"
    if isinstance(value, bool) or n < 0 or n > 100:
        return "bad_pct"
    return n


def approve_task_log(
    task_log_id: int,
    *,
    actor: str = "",
    linked_employee_id: int | None = None,
    action: str = "Approved",
    notes: str = "",
    allow_override: bool = False,
    achievement_pct: int | None = None,
) -> str | bool:
    """Linked-person Approve / Reject / Clarification. action: Approved | Cancelled | Clarification."""
    if action not in ("Approved", "Cancelled", "Clarification"):
        return "invalid_action"
    # Approve requires Achieved % (N/A may default to 100 below).
    # Reject reason is enforced at the HTTP layer; DB callers may omit notes.
    pct = parse_achievement_pct(achievement_pct)
    if pct == "bad_pct":
        return "bad_pct"
    if action == "Approved" and pct is None:
        # N/A can still default later; other statuses must send a %.
        pass
    conn = _connect()
    row = conn.execute(
        """
        SELECT tl.*, r.linked_to_employee_id, r.title, r.frequency, r.assigned_by_employee_id
        FROM task_logs tl
        JOIN responsibilities r ON r.id=tl.responsibility_id
        WHERE tl.id=?
        """,
        (task_log_id,),
    ).fetchone()
    if not row:
        conn.close()
        return False
    linked = row["linked_to_employee_id"] if "linked_to_employee_id" in row.keys() else None
    if not linked and row["assigned_by_employee_id"] and row["approval_employee_id"] is None:
        # No accountable person: only the assigner approves.
        linked = row["assigned_by_employee_id"]
    assignee_id = int(row["employee_id"])
    # Assigned employee cannot approve/cancel their own responsibility mark
    if (
        linked_employee_id is not None
        and int(linked_employee_id) == assignee_id
        and not allow_override
    ):
        conn.close()
        return "self_forbidden"
    if linked and linked_employee_id is not None and int(linked) != int(linked_employee_id) and not allow_override:
        conn.close()
        return "forbidden"
    if (row["status"] or "") not in ("Done", "Partial", "N/A", "Missed"):
        conn.close()
        return "not_pending"
    appr = (row["approval_status"] if "approval_status" in row.keys() else "") or ""
    if appr not in ("Pending",):
        conn.close()
        return "not_pending"
    approver_col = row["approval_employee_id"] if "approval_employee_id" in row.keys() else None
    if (
        linked_employee_id is not None
        and not allow_override
        and approver_col
        and int(approver_col) == int(linked_employee_id)
    ):
        linked = approver_col
    # Verification requests stay pending until an explicit Approve/Reject.
    # No calendar or 48-hour window closes Approve (or Reject).

    new_status = row["status"]
    kept_notes = str(row["remarks"] or "")
    if action == "Clarification":
        question = (notes or "").strip()
        if not question:
            conn.close()
            return "reason_required"
        approval = "Clarification"
        if question not in kept_notes:
            kept_notes = (kept_notes + "\n" if kept_notes else "") + f"Clarification: {question}"
        pct = None
    elif action == "Cancelled":
        # N/A stays N/A and counts against performance. Done/Partial become Missed.
        # Notes already on the row are kept.
        if (row["status"] or "") == "N/A":
            approval = "Rejected"
        else:
            new_status = "Missed"
            approval = "Cancelled"
        reason = (notes or "").strip()
        if reason and reason not in kept_notes:
            kept_notes = (kept_notes + "\n" if kept_notes else "") + f"Rejected: {reason}"
        pct = None
    else:
        approval = "Approved"
        if (row["status"] or "") == "N/A":
            pct = None
        elif pct is None:
            conn.close()
            return "pct_required"
        extra = (notes or "").strip()
        if extra and extra not in kept_notes:
            kept_notes = (kept_notes + "\n" if kept_notes else "") + extra

    conn.execute(
        """UPDATE task_logs SET status=?, approval_status=?, approved_by=?, approved_at=?, remarks=?,
           achievement_pct=COALESCE(?, achievement_pct)
           WHERE id=?""",
        (
            new_status,
            approval,
            actor,
            _now_iso(),
            kept_notes,
            pct,
            task_log_id,
        ),
    )
    write_task_audit(
        "task_log",
        task_log_id,
        f"linked_{action.lower()}",
        old_value=appr,
        new_value=approval if pct is None else f"{approval} {pct}%",
        actor=actor,
        notes=notes,
        conn=conn,
    )
    # Clear inbox notifications for this approval
    try:
        clear_src = row["linked_to_employee_id"] or row["approval_employee_id"]
        linked_clear = int(clear_src) if clear_src else None
    except (TypeError, ValueError, KeyError):
        linked_clear = None
    if linked_clear:
        conn.execute(
            """UPDATE task_approval_notifications SET is_read=1
               WHERE task_log_id=? AND linked_to_employee_id=?""",
            (task_log_id, linked_clear),
        )
    if action == "Clarification":
        assignee_id = int(row["employee_id"])
        title = str(row["title"] if "title" in row.keys() and row["title"] else "Task")
        question = str(notes or "").strip()
        conn.execute(
            """INSERT INTO task_approval_notifications(
                task_log_id, responsibility_id, linked_to_employee_id, assignee_employee_id,
                log_date, title, assignee_name, message, is_read, created_at
            ) VALUES (?,?,?,?,?,?,?,?,0,?)""",
            (
                task_log_id,
                int(row["responsibility_id"]),
                assignee_id,
                assignee_id,
                str(row["log_date"]),
                title,
                "",
                f"Clarification needed on '{title}' ({row['log_date']}): {question}",
                _now_iso(),
            ),
        )
    if action == "Cancelled":
        assignee_id = int(row["employee_id"])
        title = str(row["title"] if "title" in row.keys() and row["title"] else "Task")
        carry = None if (row["status"] or "") == "N/A" else _carry_forward_rejected(conn, row, actor)
        reason = str(notes or "").strip()
        msg = (
            f"Your mark on '{title}' ({row['log_date']}) was rejected by {actor or 'linked approver'}. "
            + (f"Reason: {reason}. " if reason else "")
            + (
                f"It is reassigned to you on {carry['carry_date']} (pending since {carry['pending_since']})."
                if carry
                else "Please rework and update the task."
            )
        )
        conn.execute(
            """INSERT INTO task_approval_notifications(
                task_log_id, responsibility_id, linked_to_employee_id, assignee_employee_id,
                log_date, title, assignee_name, message, is_read, created_at
            ) VALUES (?,?,?,?,?,?,?,?,0,?)""",
            (
                task_log_id,
                int(row["responsibility_id"]),
                assignee_id,
                assignee_id,
                str(row["log_date"]),
                title,
                "",
                msg,
                _now_iso(),
            ),
        )
    conn.commit()
    conn.close()
    return True


def reply_task_clarification(task_log_id: int, reply: str, *, employee_id: int, actor: str = "") -> str | bool:
    """Employee answers a clarification. The same request returns to the verifier."""
    text = (reply or "").strip()
    if not text:
        return "reason_required"
    conn = _connect()
    row = conn.execute(
        """SELECT tl.*, r.linked_to_employee_id, r.assigned_by_employee_id, r.title
           FROM task_logs tl JOIN responsibilities r ON r.id=tl.responsibility_id
           WHERE tl.id=?""",
        (int(task_log_id),),
    ).fetchone()
    if not row:
        conn.close()
        return False
    if int(row["employee_id"]) != int(employee_id):
        conn.close()
        return "forbidden"
    if (row["approval_status"] or "") != "Clarification":
        conn.close()
        return "not_pending"
    kept = str(row["remarks"] or "")
    if text not in kept:
        kept = (kept + "\n" if kept else "") + f"Reply: {text}"
    conn.execute(
        "UPDATE task_logs SET approval_status='Pending', remarks=? WHERE id=?",
        (kept, int(task_log_id)),
    )
    approver = row["approval_employee_id"] if "approval_employee_id" in row.keys() else None
    if not approver:
        approver = row["linked_to_employee_id"] or row["assigned_by_employee_id"]
    if approver:
        conn.execute(
            """INSERT INTO task_approval_notifications(
                task_log_id, responsibility_id, linked_to_employee_id, assignee_employee_id,
                log_date, title, assignee_name, message, is_read, created_at
            ) VALUES (?,?,?,?,?,?,?,?,0,?)""",
            (
                int(task_log_id),
                int(row["responsibility_id"]),
                int(approver),
                int(row["employee_id"]),
                str(row["log_date"]),
                str(row["title"] or ""),
                actor or "",
                f"{actor or 'Employee'} replied on '{row['title']}': {text}",
                _now_iso(),
            ),
        )
    conn.commit()
    conn.close()
    return True


def reassign_mandatory_for_day(
    *,
    original_responsibility_id: int,
    to_employee_id: int | None = None,
    reassignment_date: str,
    assigned_by: str = "",
) -> int:
    """One-day clone only — original responsibility is NOT permanently transferred.

    When to_employee_id is omitted, the configured Backup Person is used.
    """
    conn = _connect()
    orig = conn.execute(
        """SELECT id, employee_id, title, mandatory, backup_employee_id
           FROM responsibilities WHERE id=? AND active=1""",
        (original_responsibility_id,),
    ).fetchone()
    if not orig:
        conn.close()
        raise ValueError("Responsibility not found")
    if not int(orig["mandatory"] or 0):
        conn.close()
        raise ValueError("Only mandatory responsibilities can be reassigned")
    backup_id = None
    try:
        backup_id = int(orig["backup_employee_id"]) if orig["backup_employee_id"] else None
    except (TypeError, ValueError, KeyError):
        backup_id = None
    assignee = to_employee_id
    if assignee is None or int(assignee or 0) <= 0:
        if not backup_id:
            conn.close()
            raise ValueError("No Backup Person configured — cannot reassign")
        assignee = backup_id
    assignee = int(assignee)
    if int(orig["employee_id"]) == assignee:
        conn.close()
        raise ValueError("Cannot reassign to the same employee")
    day = reassignment_date[:10]
    title = f"{orig['title']} (reassigned to backup)"
    existing = conn.execute(
        """SELECT id FROM day_reassignment_clones
           WHERE original_responsibility_id=? AND reassignment_date=?""",
        (original_responsibility_id, day),
    ).fetchone()
    if existing:
        conn.execute(
            """UPDATE day_reassignment_clones
               SET assignee_employee_id=?, assigned_by=?, title=?, status='Pending'
               WHERE id=?""",
            (assignee, assigned_by, title, existing["id"]),
        )
        cid = int(existing["id"])
    else:
        conn.execute(
            """INSERT INTO day_reassignment_clones(
                original_responsibility_id, original_employee_id, assignee_employee_id,
                reassignment_date, title, status, assigned_by
            ) VALUES(?,?,?,?,?,'Pending',?)""",
            (
                original_responsibility_id,
                orig["employee_id"],
                assignee,
                day,
                title,
                assigned_by,
            ),
        )
        cid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    write_task_audit(
        "reassignment",
        cid,
        "created",
        old_value=str(orig["employee_id"]),
        new_value=str(assignee),
        actor=assigned_by,
        notes=f"day={day} resp={original_responsibility_id} backup={backup_id}",
        conn=conn,
    )
    # Pending DWR row on the backup so Start/Pause and performance credit go to them.
    _ensure_task_log_row(conn, original_responsibility_id, assignee, day)
    conn.commit()
    conn.close()
    return cid


def reassign_mandatory_for_range(
    *,
    original_responsibility_id: int,
    to_employee_id: int | None = None,
    date_from: str,
    date_to: str,
    assigned_by: str = "",
) -> list[int]:
    """One-day clones for each date in [date_from, date_to] inclusive."""
    d0 = date.fromisoformat(str(date_from)[:10])
    d1 = date.fromisoformat(str(date_to)[:10])
    if d1 < d0:
        raise ValueError("date_to must be on or after date_from")
    if (d1 - d0).days > 366:
        raise ValueError("Reassignment range cannot exceed 366 days")
    clone_ids: list[int] = []
    cur = d0
    while cur <= d1:
        clone_ids.append(
            reassign_mandatory_for_day(
                original_responsibility_id=original_responsibility_id,
                to_employee_id=to_employee_id,
                reassignment_date=cur.isoformat(),
                assigned_by=assigned_by,
            )
        )
        cur += timedelta(days=1)
    return clone_ids


def mark_reassignment_clone(
    clone_id: int,
    status: str,
    marked_by: str = "",
    remarks: str = "",
) -> str | bool:
    if status not in TASK_LOG_STATUSES:
        return "invalid_status"
    conn = _connect()
    row = conn.execute(
        "SELECT * FROM day_reassignment_clones WHERE id=?", (clone_id,)
    ).fetchone()
    if not row:
        conn.close()
        return False
    if not in_task_action_window(row["reassignment_date"]):
        conn.close()
        return "window_closed"
    conn.execute(
        """UPDATE day_reassignment_clones
           SET status=?, remarks=?, marked_by=?, marked_at=?
           WHERE id=?""",
        (status, remarks, marked_by, _now_iso(), clone_id),
    )
    # Credit the backup assignee (not the person on leave) for DWR / performance / time.
    day = str(row["reassignment_date"])[:10]
    rid = int(row["original_responsibility_id"])
    assignee = int(row["assignee_employee_id"])
    log_exists = conn.execute(
        """SELECT id, employee_id, started_at FROM task_logs
           WHERE responsibility_id=? AND log_date=?""",
        (rid, day),
    ).fetchone()
    if not log_exists and status in ("Done", "Partial", "Missed", "Leave", "N/A", "Pending"):
        conn.execute(
            """INSERT INTO task_logs(
                responsibility_id, employee_id, log_date, status, remarks, marked_by, marked_at,
                approval_status, approved_by, approved_at, is_reassignment,
                reassigned_from_employee_id, reassignment_clone_id)
               VALUES(?,?,?,?,?,?,?,?,?,?,1,?,?)""",
            (
                rid,
                assignee,
                day,
                status,
                remarks or f"Covered by reassignment assignee (clone {clone_id})",
                marked_by,
                _now_iso(),
                "Self" if status in ("Done", "Partial") else "",
                marked_by if status in ("Done", "Partial") else "",
                _now_iso() if status in ("Done", "Partial") else "",
                int(row["original_employee_id"]),
                clone_id,
            ),
        )
    elif log_exists:
        appr = "Self" if status in ("Done", "Partial") else ""
        conn.execute(
            """UPDATE task_logs
               SET status=?, remarks=?, marked_by=?, marked_at=?,
                   employee_id=?, is_reassignment=1, reassignment_clone_id=?,
                   reassigned_from_employee_id=?,
                   approval_status=CASE WHEN ? != '' THEN ? ELSE approval_status END,
                   approved_by=CASE WHEN ? != '' THEN ? ELSE approved_by END
               WHERE id=?""",
            (
                status,
                remarks or f"Covered by reassignment assignee (clone {clone_id})",
                marked_by,
                _now_iso(),
                assignee,
                clone_id,
                int(row["original_employee_id"]),
                appr,
                appr,
                appr,
                marked_by if appr else "",
                int(log_exists["id"]),
            ),
        )
    conn.commit()
    conn.close()
    return True


def process_auto_closures_ist(*, as_of: date | None = None, actor: str = "system-auto") -> dict:
    """Miss unmarked after task day + 2 IST days; auto-approve Pending linked after window."""
    as_of = as_of or today_ist()
    cutoff_task_date = (as_of - timedelta(days=TASK_WINDOW_EXTRA_DAYS + 0)).isoformat()
    # Window is task_date .. task_date+2 inclusive → after as_of > task_date+2
    # i.e. task_date < as_of - 2 days → task_date <= as_of - 3 days? Let's check:
    # Window closed when NOT (d0 <= as_of <= d0+2) for as_of > d0+2, i.e. d0 <= as_of-3
    # Actually: last day of window is d0+2. On as_of = d0+3, window closed.
    # So process when as_of > d0 + 2 → d0 <= as_of - 3... wait
    # d0 <= as_of, closed when as_of > d0+2 i.e. d0 < as_of - 2 → d0 <= as_of - 3 for integer dates
    # Example: task 01-Aug. Window: 1,2,3. On 4-Aug closed. as_of=4, d0 <= 4-3=1 → d0<=1. Yes.
    limit_date = (as_of - timedelta(days=TASK_WINDOW_EXTRA_DAYS + 1)).isoformat()

    approved_n = int(process_approval_auto_closures(actor=actor).get("auto_approved") or 0)
    conn = _connect()
    missed_n = 0

    # Auto-Missed: due scheduled responsibilities with no log after window
    # Only scan last 14 days of candidate due dates that already expired
    scan_from = (as_of - timedelta(days=14)).isoformat()
    resps = conn.execute(
        """
        SELECT r.id, r.employee_id, r.frequency, r.schedule_weekday, r.schedule_month_day,
               COALESCE(r.schedule_month, 0) as schedule_month,
               COALESCE(r.schedule_rule, '') as schedule_rule,
               r.mandatory, r.backup_employee_id
        FROM responsibilities r
        WHERE r.active=1
        """
    ).fetchall()
    due_ctx = DueContext(conn)
    cur = date.fromisoformat(scan_from)
    end = date.fromisoformat(limit_date)
    while cur <= end:
        dstr = cur.isoformat()
        if in_task_action_window(dstr, as_of=as_of):
            cur += timedelta(days=1)
            continue
        for r in resps:
            if not responsibility_due_on(dict(r), dstr, due_ctx):
                continue
            if dstr in due_ctx.leave_days(int(r["employee_id"])):
                continue
            # Skip Whenever Required for auto-missed
            if (r["frequency"] or "") == "Whenever Required":
                continue
            exists = conn.execute(
                "SELECT id FROM task_logs WHERE responsibility_id=? AND log_date=?",
                (r["id"], dstr),
            ).fetchone()
            if exists:
                continue
            conn.execute(
                """INSERT INTO task_logs(
                    responsibility_id, employee_id, log_date, status, remarks, marked_by, marked_at, approval_status)
                   VALUES(?,?,?,'Missed',?,?,?,'')""",
                (
                    r["id"],
                    r["employee_id"],
                    dstr,
                    "Auto-marked: not updated within 2 days after task date (IST)",
                    actor,
                    _now_iso(),
                ),
            )
            write_task_audit(
                "task_log",
                None,
                "auto_missed",
                old_value="Pending",
                new_value="Missed",
                actor=actor,
                notes=f"resp={r['id']} date={dstr}",
                conn=conn,
            )
            missed_n += 1
        cur += timedelta(days=1)

    # Reassignment clones
    clones = conn.execute(
        """SELECT id, reassignment_date FROM day_reassignment_clones
           WHERE status='Pending' AND reassignment_date <= ?""",
        (limit_date,),
    ).fetchall()
    for c in clones:
        if not in_task_action_window(c["reassignment_date"], as_of=as_of):
            conn.execute(
                "UPDATE day_reassignment_clones SET status='Missed', marked_by=?, marked_at=? WHERE id=?",
                (actor, _now_iso(), c["id"]),
            )
            missed_n += 1

    conn.commit()
    conn.close()
    return {"missed": missed_n, "auto_approved": approved_n, "as_of": as_of.isoformat()}

def get_task_logs(department_id=None, employee_id=None, from_date=None, to_date=None):
    conn = _connect()
    today = date.today().isoformat()
    fd = from_date or today
    td = to_date or today
    conditions = ["r.active=1", "tl.log_date BETWEEN ? AND ?"]
    params = [fd, td]
    if department_id:
        conditions.append("r.department_id=?")
        params.append(department_id)
    if employee_id:
        conditions.append("r.employee_id=?")
        params.append(employee_id)
    where = "WHERE " + " AND ".join(conditions)
    rows = conn.execute(
        f"""
        SELECT tl.*, r.title, r.frequency, r.category,
               e.name as employee_name, d.name as department_name,
               be.name as blocker_name
        FROM task_logs tl
        JOIN responsibilities r ON r.id=tl.responsibility_id
        JOIN employees e ON e.id=tl.employee_id
        LEFT JOIN departments d ON d.id=r.department_id
        LEFT JOIN employees be ON be.id=tl.blocker_employee_id
        {where}
        ORDER BY tl.log_date DESC, e.name
    """,
        params,
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def _now() -> str:
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")


def _normalize_issue_status(status: str | None) -> str:
    s = (status or "Open").strip()
    s = ISSUE_STATUS_ALIASES.get(s, s)
    if s not in ISSUE_STATUSES:
        raise ValueError(f"Invalid status '{status}'. Allowed: {', '.join(sorted(ISSUE_STATUSES))}")
    return s


def _append_issue_history(
    conn: sqlite3.Connection,
    issue_id: int,
    *,
    action: str,
    field_name: str = "",
    previous_value: str = "",
    new_value: str = "",
    user_id: int | None = None,
    user_name: str = "",
) -> None:
    conn.execute(
        """INSERT INTO issue_history(
            issue_id, action, field_name, previous_value, new_value, user_id, user_name, created_at
        ) VALUES (?,?,?,?,?,?,?,?)""",
        (
            issue_id,
            action,
            field_name or "",
            previous_value if previous_value is not None else "",
            new_value if new_value is not None else "",
            user_id,
            user_name or "",
            _now(),
        ),
    )


def _notify_issue(
    conn: sqlite3.Connection,
    issue_id: int | None,
    event_type: str,
    message: str,
    recipient_user_id: int | None = None,
) -> None:
    conn.execute(
        """INSERT INTO issue_notifications(issue_id, event_type, recipient_user_id, message, channel, is_read, created_at)
           VALUES (?,?,?,?,?,?,?)""",
        (issue_id, event_type, recipient_user_id, message, "in_app", 0, _now()),
    )


def list_issues(
    employee_id=None,
    department_id=None,
    from_date=None,
    to_date=None,
    *,
    status: str | None = None,
    caused_by_employee_id: int | None = None,
    caused_by_user_id: int | None = None,
    recorded_by_user_id: int | None = None,
    recorded_by: str | None = None,
    subject_user_id: int | None = None,
    designation: str | None = None,
    q: str | None = None,
):
    conn = _connect()
    conditions = []
    params: list = []
    if employee_id:
        conditions.append("il.employee_id=?")
        params.append(employee_id)
    if department_id:
        conditions.append("il.department_id=?")
        params.append(department_id)
    if from_date:
        conditions.append("il.issue_date >= ?")
        params.append(from_date)
    if to_date:
        conditions.append("il.issue_date <= ?")
        params.append(to_date)
    if status:
        st = _normalize_issue_status(status) if status not in ("", None) else None
        if st:
            conditions.append("il.status=?")
            params.append(st)
    if caused_by_employee_id:
        conditions.append("il.caused_by_employee_id=?")
        params.append(caused_by_employee_id)
    if caused_by_user_id:
        conditions.append("il.caused_by_user_id=?")
        params.append(caused_by_user_id)
    if recorded_by_user_id:
        conditions.append("il.recorded_by_user_id=?")
        params.append(recorded_by_user_id)
    if recorded_by:
        conditions.append("LOWER(il.recorded_by) LIKE ?")
        params.append(f"%{recorded_by.strip().lower()}%")
    if subject_user_id:
        conditions.append("il.subject_user_id=?")
        params.append(subject_user_id)
    if designation:
        conditions.append(
            "(LOWER(COALESCE(il.designation,'')) LIKE ? OR LOWER(COALESCE(e.designation,'')) LIKE ?)"
        )
        d = f"%{designation.strip().lower()}%"
        params.extend([d, d])
    if q and str(q).strip():
        like = f"%{str(q).strip().lower()}%"
        conditions.append(
            """(
            LOWER(e.name) LIKE ? OR LOWER(il.title) LIKE ? OR LOWER(COALESCE(il.description,'')) LIKE ?
            OR LOWER(COALESCE(il.recorded_by,'')) LIKE ? OR LOWER(COALESCE(il.subject_user_name,'')) LIKE ?
            OR LOWER(COALESCE(il.caused_by_user_name,'')) LIKE ? OR LOWER(COALESCE(e.emp_code,'')) LIKE ?
            OR LOWER(COALESCE(ce.name,'')) LIKE ?
            )"""
        )
        params.extend([like] * 8)
    where = "WHERE " + " AND ".join(conditions) if conditions else ""
    rows = conn.execute(
        f"""
        SELECT il.*,
               e.name as employee_name, e.emp_code as employee_code,
               e.designation as employee_designation, e.email as employee_email,
               e.phone as employee_phone,
               d.name as department_name,
               ce.name as caused_by_name, cd.name as caused_by_dept_name
        FROM issue_logs il
        JOIN employees e ON e.id=il.employee_id
        LEFT JOIN departments d ON d.id=il.department_id
        LEFT JOIN employees ce ON ce.id=il.caused_by_employee_id
        LEFT JOIN departments cd ON cd.id=il.caused_by_dept_id
        {where}
        ORDER BY COALESCE(NULLIF(il.updated_at,''), il.created_at) DESC, il.id DESC
    """,
        params,
    ).fetchall()
    conn.close()
    out = []
    for r in rows:
        d = dict(r)
        # Display helpers: prefer linked ERP user names when set
        d["display_employee"] = (d.get("subject_user_name") or d.get("employee_name") or "").strip()
        d["display_caused_by"] = (d.get("caused_by_user_name") or d.get("caused_by_name") or "").strip()
        d["display_recorded_by"] = (d.get("recorded_by") or "").strip()
        emp_disp = d["display_employee"].lower()
        rec_disp = d["display_recorded_by"].lower()
        d["show_recorded_by"] = bool(rec_disp and emp_disp and rec_disp != emp_disp)
        # Normalize legacy status for clients
        if d.get("status") == "Resolved":
            d["status"] = "Resolve"
        out.append(d)
    return out


def get_issue(issue_id: int) -> dict | None:
    rows = list_issues()
    for r in rows:
        if int(r["id"]) == int(issue_id):
            return r
    conn = _connect()
    row = conn.execute(
        """SELECT il.*, e.name as employee_name, d.name as department_name,
                  ce.name as caused_by_name
           FROM issue_logs il
           JOIN employees e ON e.id=il.employee_id
           LEFT JOIN departments d ON d.id=il.department_id
           LEFT JOIN employees ce ON ce.id=il.caused_by_employee_id
           WHERE il.id=?""",
        (issue_id,),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def create_issue(data: dict) -> int:
    conn = _connect()
    dept_id = data.get("department_id")
    if not dept_id and data.get("employee_id"):
        row = conn.execute(
            "SELECT department_id FROM employees WHERE id=?", (data["employee_id"],)
        ).fetchone()
        if row:
            dept_id = row["department_id"]
    title = (data.get("title") or "").strip()
    if not title:
        conn.close()
        raise ValueError("title is required")
    if not data.get("employee_id"):
        conn.close()
        raise ValueError("employee is required")
    status = _normalize_issue_status(data.get("status") or "Open")
    # recorded_by must come from auth layer — store what is provided but never allow override later
    recorded_by = (data.get("recorded_by") or "").strip()
    recorded_by_user_id = data.get("recorded_by_user_id")
    now = _now()
    emp = conn.execute(
        "SELECT name, designation FROM employees WHERE id=?", (data["employee_id"],)
    ).fetchone()
    designation = (data.get("designation") or (emp["designation"] if emp else "") or "").strip()
    cur = conn.execute(
        """INSERT INTO issue_logs(
        employee_id, department_id, issue_date, issue_type, severity,
        title, description, recorded_by, recorded_by_user_id,
        subject_user_id, subject_user_name, caused_by_user_id, caused_by_user_name,
        caused_by_employee_id, caused_by_dept_id, status, designation, updated_at)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            data["employee_id"],
            dept_id,
            data.get("issue_date") or date.today().isoformat(),
            data.get("issue_type", "General"),
            data.get("severity", "Minor"),
            title,
            data.get("description", "") or "",
            recorded_by,
            recorded_by_user_id,
            data.get("subject_user_id"),
            (data.get("subject_user_name") or "").strip(),
            data.get("caused_by_user_id"),
            (data.get("caused_by_user_name") or "").strip(),
            data.get("caused_by_employee_id"),
            data.get("caused_by_dept_id"),
            status,
            designation,
            now,
        ),
    )
    issue_id = int(cur.lastrowid)
    _append_issue_history(
        conn,
        issue_id,
        action="Issue Created",
        field_name="status",
        new_value=status,
        user_id=recorded_by_user_id,
        user_name=recorded_by,
    )
    _notify_issue(
        conn,
        issue_id,
        "created",
        f"New issue recorded: {title}",
        recipient_user_id=data.get("subject_user_id"),
    )
    conn.commit()
    conn.close()
    return issue_id


def get_issue_employee_id(issue_id: int) -> int | None:
    conn = _connect()
    row = conn.execute("SELECT employee_id FROM issue_logs WHERE id=?", (issue_id,)).fetchone()
    conn.close()
    return int(row["employee_id"]) if row else None


def get_issue_raw(issue_id: int) -> dict | None:
    conn = _connect()
    row = conn.execute("SELECT * FROM issue_logs WHERE id=?", (issue_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def resolve_issue(issue_id: int, resolution: str, *, user_id: int | None = None, user_name: str = ""):
    """Backward-compatible resolve → status Resolve."""
    return update_issue_status(
        issue_id,
        "Resolve",
        resolution=resolution,
        user_id=user_id,
        user_name=user_name,
    )


def update_issue_status(
    issue_id: int,
    status: str,
    *,
    resolution: str = "",
    user_id: int | None = None,
    user_name: str = "",
) -> dict:
    status = _normalize_issue_status(status)
    conn = _connect()
    row = conn.execute("SELECT * FROM issue_logs WHERE id=?", (issue_id,)).fetchone()
    if not row:
        conn.close()
        raise ValueError("Issue not found")
    old = dict(row)
    old_status = old.get("status") or ""
    if old_status == "Resolved":
        old_status = "Resolve"
    sets = ["status=?", "updated_at=?"]
    params: list = [status, _now()]
    if resolution:
        sets.append("resolution=?")
        params.append(resolution)
    params.append(issue_id)
    conn.execute(f"UPDATE issue_logs SET {', '.join(sets)} WHERE id=?", params)
    _append_issue_history(
        conn,
        issue_id,
        action="Status Changed",
        field_name="status",
        previous_value=old_status,
        new_value=status,
        user_id=user_id,
        user_name=user_name,
    )
    _notify_issue(
        conn,
        issue_id,
        f"status_{status.lower()}",
        f"Issue #{issue_id} status → {status}",
        recipient_user_id=old.get("subject_user_id") or old.get("recorded_by_user_id"),
    )
    conn.commit()
    conn.close()
    return {"ok": True, "id": issue_id, "status": status}


def accept_fault(
    issue_id: int, *, reason: str = "", user_id: int | None = None, user_name: str = "", employee_id: int | None = None
) -> dict:
    """Concerned employee accepts. Reason is optional. Accepted faults count in Reports."""
    conn = _connect()
    row = conn.execute("SELECT * FROM issue_logs WHERE id=?", (issue_id,)).fetchone()
    if not row:
        conn.close()
        raise ValueError("Fault not found")
    old = dict(row)
    if employee_id and int(old.get("employee_id") or 0) != int(employee_id):
        conn.close()
        raise PermissionError("Only the concerned employee can accept this fault")
    if (old.get("status") or "") not in ("Pending", "Disputed", "Open"):
        conn.close()
        raise ValueError("This fault is not waiting for acceptance")
    note = (reason or "").strip()
    kept = str(old.get("resolution") or "")
    if note and note not in kept:
        kept = (kept + "\n" if kept else "") + f"Accepted: {note}"
    conn.execute(
        "UPDATE issue_logs SET status='Accepted', resolution=?, updated_at=? WHERE id=?",
        (kept, _now(), issue_id),
    )
    _append_issue_history(
        conn, issue_id, action="Fault Accepted", field_name="status",
        previous_value=old.get("status") or "", new_value="Accepted",
        user_id=user_id, user_name=user_name,
    )
    _notify_issue(
        conn, issue_id, "accepted",
        f"{user_name or 'Employee'} accepted fault: {old.get('title') or ''}",
        recipient_user_id=old.get("recorded_by_user_id"),
    )
    conn.commit()
    conn.close()
    return {"ok": True, "id": issue_id, "status": "Accepted"}


def dispute_fault(
    issue_id: int, *, reply: str, user_id: int | None = None, user_name: str = "", employee_id: int | None = None
) -> dict:
    """Concerned employee disputes. The reply goes back to the person who recorded it."""
    text = (reply or "").strip()
    if not text:
        raise ValueError("A reply is required to dispute a fault")
    conn = _connect()
    row = conn.execute("SELECT * FROM issue_logs WHERE id=?", (issue_id,)).fetchone()
    if not row:
        conn.close()
        raise ValueError("Fault not found")
    old = dict(row)
    if employee_id and int(old.get("employee_id") or 0) != int(employee_id):
        conn.close()
        raise PermissionError("Only the concerned employee can dispute this fault")
    if (old.get("status") or "") not in ("Pending", "Disputed", "Open"):
        conn.close()
        raise ValueError("This fault is not open for a reply")
    kept = str(old.get("resolution") or "")
    kept = (kept + "\n" if kept else "") + f"Dispute: {text}"
    conn.execute(
        "UPDATE issue_logs SET status='Disputed', resolution=?, updated_at=? WHERE id=?",
        (kept, _now(), issue_id),
    )
    _append_issue_history(
        conn, issue_id, action="Fault Disputed", field_name="reply",
        previous_value=old.get("status") or "", new_value=text,
        user_id=user_id, user_name=user_name,
    )
    _notify_issue(
        conn, issue_id, "disputed",
        f"{user_name or 'Employee'} disputed '{old.get('title') or ''}': {text}",
        recipient_user_id=old.get("recorded_by_user_id"),
    )
    conn.commit()
    conn.close()
    return {"ok": True, "id": issue_id, "status": "Disputed"}


def update_issue(
    issue_id: int,
    data: dict,
    *,
    user_id: int | None = None,
    user_name: str = "",
) -> dict:
    """Edit mutable fields only — never recorded_by / created_at / id."""
    # recorded_by, created_at, id must never be editable
    forbidden = {"recorded_by", "recorded_by_user_id", "created_at", "id"}
    data = {k: v for k, v in (data or {}).items() if k not in forbidden and v is not None}

    conn = _connect()
    row = conn.execute("SELECT * FROM issue_logs WHERE id=?", (issue_id,)).fetchone()
    if not row:
        conn.close()
        raise ValueError("Issue not found")
    old = dict(row)

    field_map = {
        "title": "title",
        "description": "description",
        "employee_id": "employee_id",
        "department_id": "department_id",
        "issue_type": "issue_type",
        "severity": "severity",
        "caused_by_employee_id": "caused_by_employee_id",
        "caused_by_dept_id": "caused_by_dept_id",
        "caused_by_user_id": "caused_by_user_id",
        "caused_by_user_name": "caused_by_user_name",
        "subject_user_id": "subject_user_id",
        "subject_user_name": "subject_user_name",
        "issue_date": "issue_date",
        "designation": "designation",
        "resolution": "resolution",
    }
    updates = []
    params: list = []
    changes: list[tuple[str, str, str, str]] = []  # action, field, old, new

    if "status" in data and data["status"] is not None:
        new_st = _normalize_issue_status(data["status"])
        old_st = ISSUE_STATUS_ALIASES.get(old.get("status") or "", old.get("status") or "")
        if new_st != old_st:
            updates.append("status=?")
            params.append(new_st)
            changes.append(("Status Changed", "status", old_st, new_st))

    for src, col in field_map.items():
        if src not in data or data[src] is None:
            continue
        new_val = data[src]
        old_val = old.get(col)
        if str(new_val if new_val is not None else "") == str(old_val if old_val is not None else ""):
            continue
        updates.append(f"{col}=?")
        params.append(new_val)
        action = "Issue Updated"
        if col == "employee_id":
            action = "Employee Changed"
        elif col in ("caused_by_employee_id", "caused_by_user_id", "caused_by_user_name"):
            action = "Caused By Changed"
        changes.append((action, col, str(old_val if old_val is not None else ""), str(new_val if new_val is not None else "")))

    if "employee_id" in data and data["employee_id"] and not data.get("department_id"):
        er = conn.execute(
            "SELECT department_id FROM employees WHERE id=?", (data["employee_id"],)
        ).fetchone()
        if er and er["department_id"] != old.get("department_id"):
            updates.append("department_id=?")
            params.append(er["department_id"])
            changes.append(
                (
                    "Issue Updated",
                    "department_id",
                    str(old.get("department_id") or ""),
                    str(er["department_id"] or ""),
                )
            )

    if not updates:
        conn.close()
        return {"ok": True, "id": issue_id, "changed": False}

    updates.append("updated_at=?")
    params.append(_now())
    params.append(issue_id)
    conn.execute(f"UPDATE issue_logs SET {', '.join(updates)} WHERE id=?", params)
    for action, field, prev, new in changes:
        _append_issue_history(
            conn,
            issue_id,
            action=action,
            field_name=field,
            previous_value=prev,
            new_value=new,
            user_id=user_id,
            user_name=user_name,
        )
    _notify_issue(
        conn,
        issue_id,
        "updated",
        f"Issue #{issue_id} updated",
        recipient_user_id=old.get("subject_user_id"),
    )
    conn.commit()
    conn.close()
    return {"ok": True, "id": issue_id, "changed": True, "changes": len(changes)}


def add_issue_comment(
    issue_id: int,
    comment_text: str,
    *,
    user_id: int | None = None,
    user_name: str = "",
) -> int:
    text = (comment_text or "").strip()
    if not text:
        raise ValueError("comment is required")
    conn = _connect()
    if not conn.execute("SELECT id FROM issue_logs WHERE id=?", (issue_id,)).fetchone():
        conn.close()
        raise ValueError("Issue not found")
    cur = conn.execute(
        """INSERT INTO issue_comments(issue_id, comment_text, user_id, user_name, created_at)
           VALUES (?,?,?,?,?)""",
        (issue_id, text, user_id, user_name, _now()),
    )
    cid = int(cur.lastrowid)
    _append_issue_history(
        conn,
        issue_id,
        action="Comments Added",
        field_name="comment",
        new_value=text[:500],
        user_id=user_id,
        user_name=user_name,
    )
    _notify_issue(conn, issue_id, "comment", f"Comment on issue #{issue_id}", recipient_user_id=None)
    conn.execute("UPDATE issue_logs SET updated_at=? WHERE id=?", (_now(), issue_id))
    conn.commit()
    conn.close()
    return cid


def list_issue_comments(issue_id: int) -> list[dict]:
    conn = _connect()
    rows = conn.execute(
        "SELECT * FROM issue_comments WHERE issue_id=? ORDER BY id ASC", (issue_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def add_issue_attachment(
    issue_id: int,
    data: dict,
    *,
    user_id: int | None = None,
    user_name: str = "",
) -> int:
    file_name = (data.get("file_name") or "").strip()
    if not file_name:
        raise ValueError("file_name is required")
    conn = _connect()
    if not conn.execute("SELECT id FROM issue_logs WHERE id=?", (issue_id,)).fetchone():
        conn.close()
        raise ValueError("Issue not found")
    cur = conn.execute(
        """INSERT INTO issue_attachments(
            issue_id, file_name, file_url, content_type, file_size,
            uploaded_by, uploaded_by_user_id, created_at
        ) VALUES (?,?,?,?,?,?,?,?)""",
        (
            issue_id,
            file_name,
            data.get("file_url") or "",
            data.get("content_type") or "",
            int(data.get("file_size") or 0),
            user_name,
            user_id,
            _now(),
        ),
    )
    aid = int(cur.lastrowid)
    _append_issue_history(
        conn,
        issue_id,
        action="Attachments Added",
        field_name="attachment",
        new_value=file_name,
        user_id=user_id,
        user_name=user_name,
    )
    conn.execute("UPDATE issue_logs SET updated_at=? WHERE id=?", (_now(), issue_id))
    conn.commit()
    conn.close()
    return aid


def list_issue_attachments(issue_id: int) -> list[dict]:
    conn = _connect()
    rows = conn.execute(
        "SELECT * FROM issue_attachments WHERE issue_id=? ORDER BY id DESC", (issue_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def list_issue_history(issue_id: int) -> list[dict]:
    conn = _connect()
    rows = conn.execute(
        "SELECT * FROM issue_history WHERE issue_id=? ORDER BY id ASC", (issue_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def log_voice_transcription(data: dict) -> int:
    conn = _connect()
    cur = conn.execute(
        """INSERT INTO issue_voice_transcriptions(
            issue_id, target_field, transcript, status, error_message, user_id, user_name, created_at
        ) VALUES (?,?,?,?,?,?,?,?)""",
        (
            data.get("issue_id"),
            data.get("target_field") or "description",
            data.get("transcript") or "",
            data.get("status") or "success",
            data.get("error_message") or "",
            data.get("user_id"),
            data.get("user_name") or "",
            _now(),
        ),
    )
    tid = int(cur.lastrowid)
    if data.get("issue_id") and (data.get("status") or "success") == "success":
        _append_issue_history(
            conn,
            int(data["issue_id"]),
            action="Voice Transcription Created",
            field_name=data.get("target_field") or "description",
            new_value=(data.get("transcript") or "")[:500],
            user_id=data.get("user_id"),
            user_name=data.get("user_name") or "",
        )
    conn.commit()
    conn.close()
    return tid


def list_issue_notifications(*, limit: int = 50, unread_only: bool = False) -> list[dict]:
    conn = _connect()
    q = "SELECT * FROM issue_notifications WHERE 1=1"
    if unread_only:
        q += " AND is_read=0"
    q += " ORDER BY id DESC LIMIT ?"
    rows = conn.execute(q, (int(limit),)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_issue(issue_id: int, *, user_id: int | None = None, user_name: str = "") -> bool:
    """Soft-cancel via Cancel status rather than hard delete (audit preserved)."""
    update_issue_status(issue_id, "Cancel", user_id=user_id, user_name=user_name)
    return True


def get_hod_dashboard(
    department_id: int,
    from_date: str = None,
    to_date: str = None,
    employee_id: int | None = None,
):
    today = date.today().isoformat()
    fd = from_date or today
    td = to_date or today
    start = date.fromisoformat(fd)
    end = date.fromisoformat(td)
    dates = []
    cur = start
    while cur <= end:
        dates.append(cur.isoformat())
        cur += timedelta(days=1)

    conn = _connect()
    resp_sql = """
        SELECT r.*, e.name as employee_name,
               le.name as linked_to_employee_name
        FROM responsibilities r
        JOIN employees e ON e.id=r.employee_id
        LEFT JOIN employees le ON le.id=r.linked_to_employee_id
        WHERE r.department_id=? AND r.active=1
    """
    resp_params: list = [department_id]
    if employee_id:
        resp_sql += " AND r.employee_id=?"
        resp_params.append(employee_id)
    resp_sql += " ORDER BY e.name, r.frequency, r.title"
    resps = conn.execute(resp_sql, resp_params).fetchall()

    logs = conn.execute(
        """
        SELECT tl.responsibility_id, tl.log_date, tl.status, tl.remarks,
               tl.marked_by, tl.marked_at, tl.blocker_employee_id, tl.blocker_reason,
               be.name as blocker_name,
               COALESCE(tl.approval_status,'') as approval_status,
               COALESCE(tl.started_at,'') as started_at,
               COALESCE(tl.ended_at,'') as ended_at,
               COALESCE(tl.duration_minutes,0) as duration_minutes,
               tl.id as task_log_id,
               COALESCE(tl.hod_edited,0) as hod_edited,
               COALESCE(tl.hod_original_status,'') as hod_original_status,
               COALESCE(tl.hod_edited_by,'') as hod_edited_by,
               COALESCE(tl.hod_edited_role,'') as hod_edited_role,
               COALESCE(tl.hod_edited_at,'') as hod_edited_at
        FROM task_logs tl
        JOIN responsibilities r ON r.id=tl.responsibility_id
        LEFT JOIN employees be ON be.id=tl.blocker_employee_id
        WHERE r.department_id=? AND tl.log_date BETWEEN ? AND ?
    """,
        (department_id, fd, td),
    ).fetchall()
    due_ctx = DueContext(conn)
    for r in resps:
        due_ctx.leave_days(int(r["employee_id"]))
    conn.close()

    log_map = {}
    for l in logs:
        key = (l["responsibility_id"], l["log_date"])
        mat = l["marked_at"] if "marked_at" in l.keys() else ""
        ld = dict(l)
        status = l["status"]
        appr = str(l["approval_status"] or "").strip() if "approval_status" in l.keys() else ""
        quality_marked = str(status or "Pending").strip() not in ("Pending", "")
        display_status = status
        if appr == "Pending" and status in ("Done", "Partial"):
            display_status = "Approval Pending"
        log_map[key] = {
            "status": display_status,
            "raw_status": status,
            "approval_status": appr,
            "remarks": l["remarks"],
            "marked_by": l["marked_by"],
            "marked_at": mat or "",
            "blocker_name": l["blocker_name"] or "",
            "blocker_reason": l["blocker_reason"] or "",
            "marked": quality_marked,
            "editable": hod_status_editable(mat),
            **_timer_payload(ld),
            "task_log_id": l["task_log_id"],
            "hod_edited": bool(int(l["hod_edited"] or 0)),
            "hod_original_status": l["hod_original_status"] or "",
            "hod_edited_by": l["hod_edited_by"] or "",
            "hod_edited_role": l["hod_edited_role"] or "",
            "hod_edited_at": l["hod_edited_at"] or "",
        }

    result = []
    for r in resps:
        rd = dict(r)
        rd["dates"] = {}
        for d in dates:
            # Hide weekly/monthly etc. when not scheduled for that day (holiday/leave shifted)
            if not responsibility_due_on(rd, d, due_ctx):
                continue
            key = (r["id"], d)
            rd["dates"][d] = log_map.get(
                key,
                {
                    "status": "Pending",
                    "remarks": "",
                    "marked_by": "",
                    "marked_at": "",
                    "blocker_name": "",
                    "blocker_reason": "",
                    "marked": False,
                    "editable": True,
                    "started_at": "",
                    "ended_at": "",
                    "duration_minutes": 0,
                    "timer_status": "Not Started",
                },
            )
        if not rd["dates"] and dates:
            # Keep row but empty dates if none due in range — skip empty optional
            pass
        result.append(rd)

    return {"responsibilities": result, "dates": dates}


def get_appraisal(employee_id: int, from_date: str = None, to_date: str = None):
    today = date.today().isoformat()
    fd = from_date or date.today().replace(month=1, day=1).isoformat()
    td = to_date or today

    conn = _connect()
    emp = conn.execute(
        """
        SELECT e.*, d.name as department_name
        FROM employees e LEFT JOIN departments d ON d.id=e.department_id
        WHERE e.id=?""",
        (employee_id,),
    ).fetchone()
    if not emp:
        conn.close()
        return None
    emp = dict(emp)

    task_logs = conn.execute(
        """
        SELECT tl.*, r.title, r.frequency, r.linked_to_employee_id
        FROM task_logs tl
        JOIN responsibilities r ON r.id=tl.responsibility_id
        WHERE tl.employee_id=? AND tl.log_date BETWEEN ? AND ?
        ORDER BY tl.log_date DESC
    """,
        (employee_id, fd, td),
    ).fetchall()

    issues = conn.execute(
        """
        SELECT il.*, ce.name as caused_by_name
        FROM issue_logs il
        LEFT JOIN employees ce ON ce.id=il.caused_by_employee_id
        WHERE il.employee_id=? AND il.issue_date BETWEEN ? AND ?
        ORDER BY il.issue_date DESC
    """,
        (employee_id, fd, td),
    ).fetchall()

    blockers_caused = conn.execute(
        """
        SELECT tl.log_date, tl.blocker_reason, r.title as task_title,
               e.name as affected_employee
        FROM task_logs tl
        JOIN responsibilities r ON r.id=tl.responsibility_id
        JOIN employees e ON e.id=tl.employee_id
        WHERE tl.blocker_employee_id=? AND tl.status='Blocked'
        AND tl.log_date BETWEEN ? AND ?
        ORDER BY tl.log_date DESC
    """,
        (employee_id, fd, td),
    ).fetchall()

    ot_rows = conn.execute(
        """
        SELECT * FROM one_time_tasks
        WHERE employee_id=? AND active=1
        ORDER BY created_at DESC
        """,
        (employee_id,),
    ).fetchall()

    conn.close()

    done = partial = missed = blocked = leave = na = 0
    credit_done = credit_partial = 0
    total_counted = 0
    for t in task_logs:
        st = t["status"]
        if st == "Leave":
            leave += 1
        if st == "N/A":
            na += 1
        bucket = task_log_counts_for_performance(
            st,
            approval_status=(t["approval_status"] if "approval_status" in t.keys() else "") or "",
            log_date=t["log_date"] or "",
            linked_to_employee_id=t["linked_to_employee_id"]
            if "linked_to_employee_id" in t.keys()
            else None,
        )
        if bucket is None:
            continue
        total_counted += 1
        if bucket == "done":
            done += 1
            credit_done += 1
        elif bucket == "partial":
            partial += 1
            credit_partial += 1
        elif bucket == "missed":
            missed += 1
        elif bucket == "blocked":
            blocked += 1
        elif bucket == "rated":
            raw = t["achievement_pct"] if "achievement_pct" in t.keys() else None
            try:
                credit_done += float(raw) / 100.0 if raw is not None and str(raw) != "" else 0.0
            except (TypeError, ValueError):
                pass
    # Also count legacy raw statuses for display (exclude N/A from denominator)
    for t in task_logs:
        st = t["status"]
        if st == "Done" and credit_done == 0 and total_counted == 0:
            pass  # already handled
    resp_pct = (
        round((credit_done + credit_partial * 0.5) / total_counted * 100, 1)
        if total_counted > 0
        else 0
    )

    ot_summary, ot_period = _summarize_one_time_tasks(
        [_one_time_task_row(r) for r in ot_rows], fd, td, today
    )
    combined_pct = _combined_performance_pct(resp_pct, ot_summary)
    has_resp = total_counted > 0
    has_tasks = int(ot_summary.get("total") or 0) > 0
    if has_resp and has_tasks:
        resp_w, task_w = 70.0, 30.0
    elif has_resp:
        resp_w, task_w = 100.0, 0.0
    elif has_tasks:
        resp_w, task_w = 0.0, 100.0
    else:
        resp_w, task_w = 0.0, 0.0
    task_ach = float(ot_summary.get("performance_pct") or 0)
    resp_contrib = round(resp_w * float(resp_pct) / 100.0, 1)
    task_contrib = round(task_w * task_ach / 100.0, 1)
    appraisal_rows = [
        {
            "category": "Responsibilities",
            "appraisal_weightage_pct": resp_w,
            "achieved_pct": resp_pct,
            "final_contribution_pct": resp_contrib,
        },
        {
            "category": "Tasks",
            "appraisal_weightage_pct": task_w,
            "achieved_pct": task_ach if has_tasks else 0,
            "final_contribution_pct": task_contrib,
        },
    ]

    return {
        "employee": emp,
        "period": {"from": fd, "to": td},
        "task_summary": {
            "total": total_counted,
            "done": done,
            "partial": partial,
            "missed": missed,
            "blocked": blocked,
            "leave": leave,
            "na": na,
            "responsibility_performance_pct": resp_pct,
            "one_time_performance_pct": ot_summary["performance_pct"],
            "performance_pct": combined_pct,
            "cutover_date": PERFORMANCE_CUTOVER_DATE,
        },
        "one_time_summary": ot_summary,
        "one_time_tasks": ot_period,
        "issues": [dict(i) for i in issues],
        "blockers_caused": [dict(b) for b in blockers_caused],
        "task_logs": [dict(t) for t in task_logs],
        "appraisal_rows": appraisal_rows,
        "total_appraisal_pct": round(resp_contrib + task_contrib, 1),
    }


def get_employee_day_check(employee_id: int, check_date: str | None = None) -> dict | None:
    """
    Snapshot of what an employee worked on vs did not for a given day.
    Unmarked daily responsibilities appear under not_worked as Pending.
    Whenever Required items are listed last under whenever_required.
    Additional Work holds one-day HOD reassignment clones.
    """
    day = check_date or today_ist().isoformat()
    process_task_hold_resume()
    conn = _connect()
    emp = conn.execute(
        """
        SELECT e.*, d.name as department_name
        FROM employees e LEFT JOIN departments d ON d.id=e.department_id
        WHERE e.id=?
        """,
        (employee_id,),
    ).fetchone()
    if not emp:
        conn.close()
        return None
    # Only clean leftover open slots when viewing today. Historical DWR/report days
    # must not pause a timer that is still running now.
    if day == today_ist().isoformat():
        from .hrm_worktime import retire_stale_open_slots_for_employee
        if retire_stale_open_slots_for_employee(conn, employee_id, day=day, actor="system"):
            conn.commit()
    due_ctx = DueContext(conn)
    due_ctx.leave_days(employee_id)
    rollover_unfinished_nondaily(conn, employee_id, day, due_ctx)
    on_leave = employee_leave_on(employee_id, day, conn)
    carried = carried_forward_for_day(conn, employee_id, day)

    resps = conn.execute(
        """
        SELECT r.id, r.title, r.description, r.frequency, r.category,
               r.priority, r.mandatory, r.schedule_weekday, r.schedule_month_day, r.time_period,
               COALESCE(r.schedule_month, 0) as schedule_month,
               COALESCE(r.schedule_rule, '') as schedule_rule,
               r.linked_to_employee_id, le.name as linked_to_employee_name,
               r.backup_employee_id, be.name as backup_employee_name,
               COALESCE(r.backup_allocation_value, 0) as backup_allocation_value,
               COALESCE(r.backup_allocation_unit, 'days') as backup_allocation_unit
        FROM responsibilities r
        LEFT JOIN employees le ON le.id=r.linked_to_employee_id
        LEFT JOIN employees be ON be.id=r.backup_employee_id
        WHERE r.employee_id=? AND r.active=1
        ORDER BY
          CASE r.frequency
            WHEN 'Daily' THEN 0
            WHEN 'Twice a Week' THEN 1
            WHEN 'Weekly' THEN 1
            WHEN 'Fortnightly' THEN 2
            WHEN 'Monthly' THEN 3
            WHEN 'Quarterly' THEN 4
            WHEN 'Yearly' THEN 5
            WHEN 'Whenever Required' THEN 9
            ELSE 6
          END,
          r.title
        """,
        (employee_id,),
    ).fetchall()

    # Sundays: auto-mark ALL active responsibilities as N/A (does not delete prior data).
    # Also converts EOD Missed / Pending leftovers so Sundays never stay actionable.
    if is_sunday_ist(day):
        for r in resps:
            rdict = dict(r)
            freq = (rdict.get("frequency") or "Daily").strip()
            existing = conn.execute(
                "SELECT id, status FROM task_logs WHERE responsibility_id=? AND log_date=?",
                (int(rdict["id"]), day),
            ).fetchone()
            if existing:
                st = str(existing["status"] or "Pending").strip() or "Pending"
                if st in NEUTRAL_TASK_STATUSES:
                    continue
                conn.execute(
                    """UPDATE task_logs
                       SET status='N/A', remarks=?, marked_by='system-sunday',
                           marked_at=?, approval_status='N/A'
                       WHERE id=?""",
                    ("Auto: Sunday not applicable", _now_iso(), int(existing["id"])),
                )
            else:
                conn.execute(
                    """INSERT INTO task_logs(
                        responsibility_id, employee_id, log_date, status, remarks,
                        marked_by, marked_at, approval_status
                    ) VALUES (?,?,?,?,?,?,?,?)""",
                    (
                        int(rdict["id"]),
                        employee_id,
                        day,
                        "N/A",
                        "Auto: Sunday not applicable",
                        "system-sunday",
                        _now_iso(),
                        "N/A",
                    ),
                )
        conn.commit()

    logs = conn.execute(
        """
        SELECT id, responsibility_id, status, remarks, marked_by, marked_at,
               blocker_employee_id, blocker_reason,
               COALESCE(approval_status,'') as approval_status,
               COALESCE(approved_by,'') as approved_by,
               COALESCE(started_at,'') as started_at,
               COALESCE(ended_at,'') as ended_at,
               COALESCE(paused_at,'') as paused_at,
               COALESCE(duration_minutes,0) as duration_minutes,
               COALESCE(active_seconds,0) as active_seconds,
               COALESCE(paused_seconds,0) as paused_seconds,
               COALESCE(hod_edited,0) as hod_edited,
               COALESCE(hod_edit_count,0) as hod_edit_count,
               COALESCE(hod_original_status,'') as hod_original_status,
               COALESCE(hod_edited_by,'') as hod_edited_by,
               COALESCE(hod_edited_role,'') as hod_edited_role,
               COALESCE(hod_edited_at,'') as hod_edited_at,
               achievement_pct
        FROM task_logs
        WHERE employee_id=? AND log_date=?
        """,
        (employee_id, day),
    ).fetchall()
    log_map = {int(l["responsibility_id"]): dict(l) for l in logs}

    # Who took over original's mandatory tasks today
    reassigned_out = conn.execute(
        """
        SELECT original_responsibility_id, assignee_employee_id, e.name as assignee_name
        FROM day_reassignment_clones c
        JOIN employees e ON e.id=c.assignee_employee_id
        WHERE c.original_employee_id=? AND c.reassignment_date=?
        """,
        (employee_id, day),
    ).fetchall()
    reassign_out_map = {
        int(r["original_responsibility_id"]): dict(r) for r in reassigned_out
    }

    # Additional work assigned to this employee for the day
    additional = conn.execute(
        """
        SELECT c.*, e.name as original_employee_name, r.frequency, r.priority
        FROM day_reassignment_clones c
        JOIN employees e ON e.id=c.original_employee_id
        JOIN responsibilities r ON r.id=c.original_responsibility_id
        WHERE c.assignee_employee_id=? AND c.reassignment_date=?
        """,
        (employee_id, day),
    ).fetchall()

    ot_rows = conn.execute(
        """
        SELECT t.id, t.title, t.description, t.due_date, t.status, t.started_at, t.completed_at,
               t.priority, t.assigned_by, t.employee_id, t.duration_minutes,
               t.paused_at, t.active_seconds, t.paused_seconds, t.session_started_at, t.auto_paused,
               t.backup_employee_id, t.linked_to_employee_id,
               e.name AS employee_name,
               be.name AS backup_employee_name,
               le.name AS linked_to_employee_name
        FROM one_time_tasks t
        LEFT JOIN employees e ON e.id = t.employee_id
        LEFT JOIN employees be ON be.id = t.backup_employee_id
        LEFT JOIN employees le ON le.id = t.linked_to_employee_id
        WHERE t.employee_id=? AND t.active=1
          AND t.status IN ('Pending', 'In Progress', 'Done', 'Rejected')
        ORDER BY
          CASE t.status
            WHEN 'In Progress' THEN 0
            WHEN 'Pending' THEN 1
            WHEN 'Done' THEN 2
            ELSE 3
          END,
          t.due_date
        """,
        (employee_id,),
    ).fetchall()

    # Preload timer events while connection is open (conn closed before item build below).
    timer_events_by_log: dict[int, list[dict]] = {}
    for log in log_map.values():
        lid = log.get("id")
        if lid:
            timer_events_by_log[int(lid)] = _list_timer_events(conn, int(lid))
    slots_by_log = _slots_by_entity(conn, SLOT_RESP, list(timer_events_by_log.keys()))
    slots_by_task = _slots_by_entity(conn, SLOT_ONE_TIME, [int(r["id"]) for r in ot_rows])
    conn.close()
    slot_now = _now_iso()

    worked_on: list[dict] = []
    not_worked: list[dict] = []
    other: list[dict] = []
    whenever_required: list[dict] = []
    skipped_schedule: list[dict] = []
    submitted_for_approval: list[dict] = []

    def _bucket(item: dict, status: str):
        if (item.get("frequency") or "").strip().lower() == "whenever required":
            whenever_required.append(item)
            return
        if item.get("approval_status") in ("Pending", "Clarification") and status in (
            "Done", "Partial", "N/A", "Missed",
        ):
            submitted_for_approval.append(item)
        if status in ("Done", "Partial"):
            worked_on.append(item)
        elif status in ("Leave", "N/A"):
            other.append(item)
        else:
            not_worked.append(item)

    for r in resps:
        rid = int(r["id"])
        rdict = dict(r)
        carry = carried.get(rid)
        if not carry and not responsibility_due_on(rdict, day, due_ctx, employee_id=employee_id):
            skipped_schedule.append(
                {
                    "responsibility_id": rid,
                    "title": r["title"],
                    "frequency": r["frequency"],
                    "schedule_weekday": rdict.get("schedule_weekday") or "",
                    "schedule_month_day": rdict.get("schedule_month_day") or 0,
                    "schedule_month": rdict.get("schedule_month") or 0,
                    "schedule_rule": rdict.get("schedule_rule") or "",
                }
            )
            continue
        log = log_map.get(rid)
        status = (log or {}).get("status") or "Pending"
        re_out = reassign_out_map.get(rid)
        quality_marked = status not in ("Pending", "")
        lid = int(log["id"]) if log and log.get("id") else None
        events = timer_events_by_log.get(lid, []) if lid else []
        item = {
            "responsibility_id": rid,
            "task_log_id": (log or {}).get("id"),
            "title": r["title"],
            "description": r["description"] or "",
            "frequency": r["frequency"],
            "category": r["category"],
            "priority": rdict.get("priority") or "Medium",
            "mandatory": bool(int(rdict.get("mandatory") or 0)),
            "time_period": rdict.get("time_period") or "",
            "linked_to_employee_id": rdict.get("linked_to_employee_id"),
            "linked_to_employee_name": rdict.get("linked_to_employee_name") or "",
            "backup_employee_id": rdict.get("backup_employee_id"),
            "backup_employee_name": rdict.get("backup_employee_name") or "",
            "backup_allocation_value": float(rdict.get("backup_allocation_value") or 0),
            "backup_allocation_unit": rdict.get("backup_allocation_unit") or "days",
            "approval_status": (log or {}).get("approval_status") or "",
            "achievement_pct": (log or {}).get("achievement_pct"),
            "status": status,
            "marked": quality_marked,
            "quality_marked": quality_marked,
            "remarks": (log or {}).get("remarks") or "",
            "marked_by": (log or {}).get("marked_by") or "",
            "blocker_reason": (log or {}).get("blocker_reason") or "",
            "hod_edited": bool(int((log or {}).get("hod_edited") or 0)),
            "hod_edit_count": int((log or {}).get("hod_edit_count") or 0),
            "hod_original_status": (log or {}).get("hod_original_status") or "",
            "hod_edited_by": (log or {}).get("hod_edited_by") or "",
            "hod_edited_role": (log or {}).get("hod_edited_role") or "",
            "hod_edited_at": (log or {}).get("hod_edited_at") or "",
            "editable": hod_status_editable((log or {}).get("marked_at")),
            "in_action_window": in_task_action_window(day),
            "reassigned_out": bool(re_out),
            "reassigned_to_name": (re_out or {}).get("assignee_name") or "",
            "schedule_rule": rdict.get("schedule_rule") or "",
            "carried_forward": bool(carry),
            "pending_since": (carry or {}).get("pending_since") or "",
            **_apply_slots_to_payload(
                _timer_payload({**(log or {}), "log_date": day}, events=events),
                slots_by_log.get(lid, []) if lid else [],
                slot_now,
            ),
        }
        # Original still holds master — if reassigned for the day, don't force pending scoreboard
        if re_out and not log:
            item["status"] = "Reassigned"
            other.append(item)
            continue
        _bucket(item, status)

    additional_work = []
    for c in additional:
        cd = dict(c)
        rid = int(cd["original_responsibility_id"])
        log = log_map.get(rid) or {}
        lid = int(log["id"]) if log.get("id") else None
        events = timer_events_by_log.get(lid, []) if lid else []
        status = (log.get("status") if log else None) or cd.get("status") or "Pending"
        item = {
            "clone_id": cd["id"],
            "responsibility_id": rid,
            "task_log_id": lid,
            "title": cd.get("title") or "",
            "original_employee_name": cd.get("original_employee_name") or "",
            "assigned_by": cd.get("assigned_by") or "",
            "status": status,
            "remarks": (log.get("remarks") if log else None) or cd.get("remarks") or "",
            "frequency": cd.get("frequency") or "Daily",
            "priority": cd.get("priority") or "Medium",
            "section": "Additional Work (Assigned by HOD)",
            "cover_work": True,
            "in_action_window": in_task_action_window(day),
            "marked": status not in ("Pending", ""),
            "quality_marked": status not in ("Pending", ""),
            "approval_status": (log.get("approval_status") if log else "") or "",
            "achievement_pct": log.get("achievement_pct") if log else None,
            **_apply_slots_to_payload(
                _timer_payload({**log, "log_date": day} if log else {"log_date": day}, events=events),
                slots_by_log.get(lid, []) if lid else [],
                slot_now,
            ),
        }
        additional_work.append(item)

    one_time = [_one_time_task_row(r) for r in ot_rows]
    _overlay_one_time_slots(one_time, slots_by_task, slot_now)
    from .hrm_worktime import _day_bounds, _slot_net_in_window

    day0, day1 = _day_bounds(day)
    for it in [*one_time, *worked_on, *not_worked, *other, *whenever_required, *additional_work]:
        secs = sum(_slot_net_in_window(s, day0, day1, slot_now) for s in it.get("time_slots") or [])
        it["day_work_seconds"] = secs
        it["day_work_label"] = _format_duration_hm(secs)
    if on_leave:
        # Leave day: pending items leave the employee's actionable list (backup covers mandatory).
        for item in not_worked + whenever_required:
            item["status"] = "Leave"
            item["on_leave"] = True
            other.append(item)
        not_worked = []
        whenever_required = []
        one_time = [t for t in one_time if t.get("status") == "Done"]
    one_time.sort(
        key=lambda t: (
            0 if t.get("timer_status") == "Active" else 1 if t.get("timer_status") == "Paused" else 2,
            _priority_rank(t.get("priority") or "Medium"),
            str(t.get("due_date") or "9999"),
            str(t.get("title") or ""),
        )
    )
    working_tasks = [t for t in one_time if t.get("status") == "In Progress"]
    pending_tasks = [t for t in one_time if t.get("status") in ("Pending", "Rejected")]
    awaiting_approval = [t for t in one_time if t.get("status") == "Done"]
    actionable = [
        t
        for t in one_time
        if t.get("status") in ("Pending", "Rejected", "In Progress")
    ]

    expected_daily = [
        i
        for i in worked_on + not_worked + other
        if i["frequency"] == "Daily" or i.get("mandatory")
    ]
    done_daily = sum(1 for i in expected_daily if i["status"] == "Done")
    partial_daily = sum(1 for i in expected_daily if i["status"] == "Partial")
    pending_daily = sum(1 for i in expected_daily if i["status"] == "Pending")
    missed_daily = sum(1 for i in expected_daily if i["status"] == "Missed")

    from .hrm_worktime import day_time_summary

    return {
        "employee": dict(emp),
        "check_date": day,
        "on_leave": on_leave,
        "time_summary": day_time_summary(employee_id, day),
        "worked_on": worked_on,
        "submitted_for_approval": submitted_for_approval,
        "not_worked": not_worked,
        "other": other,
        "whenever_required": whenever_required,
        "additional_work": additional_work,
        "not_scheduled_today": skipped_schedule,
        "one_time_working": working_tasks,
        "one_time_pending": pending_tasks,
        "one_time_awaiting_approval": awaiting_approval,
        "one_time_tasks": actionable,
        "one_time_all": one_time,
        "summary": {
            "responsibilities_total": len(worked_on)
            + len(not_worked)
            + len(other)
            + len(whenever_required),
            "worked_on": len(worked_on),
            "not_worked": len(not_worked),
            "other": len(other),
            "whenever_required": len(whenever_required),
            "additional_work": len(additional_work),
            "daily_expected": len(expected_daily),
            "daily_done": done_daily,
            "daily_partial": partial_daily,
            "daily_pending": pending_daily,
            "daily_missed": missed_daily,
            "completion_pct": round(
                (done_daily + partial_daily * 0.5) / len(expected_daily) * 100, 1
            )
            if expected_daily
            else 0,
            "unmarked_daily": pending_daily,
        },
        "time_period_filter": TIME_PERIODS,
        "performance_cutover": PERFORMANCE_CUTOVER_DATE,
    }


def list_dwr_rows(
    *,
    employee_id: int | None = None,
    department_id: int | None = None,
    check_date: str | None = None,
    from_date: str | None = None,
    to_date: str | None = None,
) -> dict:
    """Daily Work Report for a date or inclusive date range (responsibilities + one-time
    tasks with their time slots), sorted by DWR duration descending."""
    from .hrm_worktime import list_dwr_report

    d0 = str(from_date or check_date or today_ist().isoformat())[:10]
    d1 = str(to_date or from_date or check_date or d0)[:10]
    return list_dwr_report(
        employee_ids=scoped_employee_ids(employee_id=employee_id, department_id=department_id),
        from_date=d0,
        to_date=d1,
    )


def scoped_employee_ids(*, employee_id: int | None = None, department_id: int | None = None) -> list[int]:
    if employee_id:
        return [int(employee_id)]
    conn = _connect()
    q = "SELECT id FROM employees WHERE IFNULL(status,'Active') != 'Inactive'"
    params: list = []
    if department_id:
        q += " AND department_id=?"
        params.append(int(department_id))
    ids = [int(r["id"]) for r in conn.execute(q + " ORDER BY name", params).fetchall()]
    conn.close()
    return ids


def mark_unmarked_daily_as_missed(
    employee_id: int,
    check_date: str | None = None,
    *,
    marked_by: str = "system",
) -> dict:
    """Auto-close unmarked Daily responsibilities for a day as Missed."""
    day = check_date or date.today().isoformat()
    if is_sunday_ist(day):
        # Sundays are N/A — never auto-miss
        snap = get_employee_day_check(employee_id, day)
        return {"ok": True, "marked": 0, "check_date": day, "employee_id": employee_id, "skipped": "sunday"}
    snap = get_employee_day_check(employee_id, day)
    if not snap:
        return {"ok": False, "marked": 0, "error": "Employee not found"}

    marked = 0
    for item in snap["not_worked"]:
        if item["frequency"] != "Daily":
            continue
        if item["status"] != "Pending" or item["marked"]:
            continue
        mark_task(
            item["responsibility_id"],
            day,
            "Missed",
            marked_by=marked_by,
            remarks="Auto-marked: not updated by end of day",
            allow_override=True,
        )
        marked += 1
    return {"ok": True, "marked": marked, "check_date": day, "employee_id": employee_id}


def process_end_of_day_missed_ist(*, as_of: date | None = None, actor: str = "system-eod") -> dict:
    """
    At IST day rollover, mark yesterday's due unmarked tasks as Missed.
    Does not overwrite Done/Partial/Missed/Leave/N/A/Blocked or Whenever Required.
    Sundays are skipped (N/A business day — never auto-missed).
    """
    as_of = as_of or today_ist()
    target_day = (as_of - timedelta(days=1)).isoformat()
    if is_sunday_ist(target_day):
        return {
            "ok": True,
            "target_day": target_day,
            "marked_missed": 0,
            "as_of": as_of.isoformat(),
            "skipped": "sunday",
        }
    if target_day in holiday_set():
        return {
            "ok": True,
            "target_day": target_day,
            "marked_missed": 0,
            "as_of": as_of.isoformat(),
            "skipped": "holiday",
        }
    missed_n = 0
    leave_n = 0
    conn = _connect()
    try:
        resps = conn.execute(
            """
            SELECT id, employee_id, frequency, schedule_weekday, schedule_month_day,
                   COALESCE(schedule_month, 0) as schedule_month,
                   COALESCE(schedule_rule, '') as schedule_rule,
                   mandatory, backup_employee_id
            FROM responsibilities WHERE active=1
            """
        ).fetchall()
        due_ctx = DueContext(conn)
        for r in resps:
            freq = (r["frequency"] or "Daily").strip()
            if freq.lower() == "whenever required":
                continue
            if not responsibility_due_on(dict(r), target_day, due_ctx):
                continue
            row = conn.execute(
                "SELECT id, status FROM task_logs WHERE responsibility_id=? AND log_date=?",
                (r["id"], target_day),
            ).fetchone()
            if row:
                st = str(row["status"] or "Pending").strip()
                if st not in ("Pending",):
                    continue
            on_leave = target_day in due_ctx.leave_days(int(r["employee_id"]))
            ok = mark_task(
                int(r["id"]),
                target_day,
                "Leave" if on_leave else "Missed",
                marked_by=actor,
                remarks="Auto: employee on approved leave"
                if on_leave
                else "Auto-missed: not updated by end of day (IST)",
                allow_override=True,
            )
            if ok is True:
                if on_leave:
                    leave_n += 1
                else:
                    missed_n += 1
    finally:
        conn.close()
    return {
        "ok": True,
        "target_day": target_day,
        "marked_missed": missed_n,
        "marked_leave": leave_n,
        "as_of": as_of.isoformat(),
    }


def get_performance(department_id=None, from_date=None, to_date=None):
    today = date.today().isoformat()
    fd = from_date or date.today().replace(day=1).isoformat()
    td = to_date or today
    start = date.fromisoformat(fd)
    end = date.fromisoformat(td)
    dates = []
    cur = start
    while cur <= end:
        if cur.weekday() != 6:  # exclude Sundays (IST business week)
            dates.append(cur.isoformat())
        cur += timedelta(days=1)
    total_days = len(dates)

    conn = _connect()
    cond = "WHERE r.active=1"
    params = []
    if department_id:
        cond += " AND r.department_id=?"
        params.append(department_id)

    resps = conn.execute(
        f"""
        SELECT r.id, r.title, r.employee_id, r.frequency, e.name as employee_name,
               d.name as department_name,
               COALESCE(r.kpi_weightage, 0) as kpi_weightage
        FROM responsibilities r
        JOIN employees e ON e.id=r.employee_id
        LEFT JOIN departments d ON d.id=r.department_id
        {cond}
    """,
        params,
    ).fetchall()

    logs = conn.execute(
        f"""
        SELECT tl.responsibility_id, tl.log_date, tl.status, tl.blocker_employee_id,
               COALESCE(tl.approval_status,'') as approval_status,
               tl.achievement_pct,
               tl.employee_id as log_employee_id,
               COALESCE(tl.is_reassignment,0) as is_reassignment,
               r.linked_to_employee_id
        FROM task_logs tl
        JOIN responsibilities r ON r.id=tl.responsibility_id
        {cond} AND tl.log_date BETWEEN ? AND ?
    """,
        params + [fd, td],
    ).fetchall()

    issue_cond = "WHERE 1=1"
    issue_params = []
    if department_id:
        issue_cond += " AND department_id=?"
        issue_params.append(department_id)
    issue_counts = conn.execute(
        f"""
        SELECT employee_id, COUNT(*) as cnt, severity
        FROM issue_logs
        {issue_cond} AND issue_date BETWEEN ? AND ?
          AND status IN ('Open','Resolve','Resolved','Accepted')
        GROUP BY employee_id, severity
    """,
        issue_params + [fd, td],
    ).fetchall()

    blocker_counts = conn.execute(
        """
        SELECT blocker_employee_id, COUNT(*) as cnt
        FROM task_logs
        WHERE status='Blocked' AND blocker_employee_id IS NOT NULL
        AND log_date BETWEEN ? AND ?
        GROUP BY blocker_employee_id
    """,
        [fd, td],
    ).fetchall()

    ot_cond = "WHERE t.active=1"
    ot_params: list = []
    if department_id:
        ot_cond += " AND t.department_id=?"
        ot_params.append(department_id)
    ot_rows = conn.execute(
        f"""
        SELECT t.*, e.name as employee_name, d.name as department_name
        FROM one_time_tasks t
        LEFT JOIN employees e ON e.id=t.employee_id
        LEFT JOIN departments d ON d.id=t.department_id
        {ot_cond}
        """,
        ot_params,
    ).fetchall()

    conn.close()

    log_map = {}
    for l in logs:
        log_map[(l["responsibility_id"], l["log_date"])] = {
            "status": l["status"],
            "approval_status": l["approval_status"] if "approval_status" in l.keys() else "",
            "linked_to_employee_id": l["linked_to_employee_id"]
            if "linked_to_employee_id" in l.keys()
            else None,
            "log_employee_id": int(l["log_employee_id"])
            if "log_employee_id" in l.keys() and l["log_employee_id"] is not None
            else None,
            "is_reassignment": bool(int(l["is_reassignment"] or 0))
            if "is_reassignment" in l.keys()
            else False,
            "achievement_pct": l["achievement_pct"] if "achievement_pct" in l.keys() else None,
        }
    issue_map: dict = {}
    for i in issue_counts:
        eid = i["employee_id"]
        if eid not in issue_map:
            issue_map[eid] = {"Minor": 0, "Moderate": 0, "Major": 0, "total": 0}
        issue_map[eid][i["severity"]] = i["cnt"]
        issue_map[eid]["total"] += i["cnt"]

    blocker_map = {b["blocker_employee_id"]: b["cnt"] for b in blocker_counts}

    ot_by_emp: dict[int, list] = {}
    for row in ot_rows:
        task = _one_time_task_row(row)
        ot_by_emp.setdefault(int(task["employee_id"]), []).append(task)

    emp_stats: dict = {}
    lines_by_emp: dict = {}
    for r in resps:
        eid = r["employee_id"]
        if eid not in emp_stats:
            emp_stats[eid] = {
                "employee_name": r["employee_name"],
                "department_name": r["department_name"],
                "total_tasks": 0,
                "done_tasks": 0,
                "missed_tasks": 0,
                "blocked_tasks": 0,
            }
        expected = (
            total_days
            if r["frequency"] == "Daily"
            else (total_days // 7 if r["frequency"] == "Weekly"
                  else (total_days // 7) * 2 if r["frequency"] == TWICE_A_WEEK else 1)
        )
        weight = float(r["kpi_weightage"] or 0) if "kpi_weightage" in r.keys() else 0.0
        unit_w = weight if weight > 0 else 1.0
        done_weight = 0.0
        missed = 0
        blocked = 0
        cover_days = 0
        for d in dates:
            entry = log_map.get((r["id"], d))
            if not entry:
                continue
            credit_eid = entry.get("log_employee_id") or eid
            covered = bool(entry.get("is_reassignment")) and int(credit_eid) != int(eid)
            if covered:
                cover_days += 1
            # Sundays already excluded from dates; N/A never counts via task_log_counts_for_performance
            bucket = task_log_counts_for_performance(
                entry["status"],
                approval_status=entry.get("approval_status") or "",
                log_date=d,
                linked_to_employee_id=entry.get("linked_to_employee_id"),
            )
            if bucket is None:
                continue
            target = int(credit_eid)
            if target not in emp_stats:
                name_row = next((x for x in resps if int(x["employee_id"]) == target), None)
                ot0 = (ot_by_emp.get(target) or [{}])[0]
                emp_stats[target] = {
                    "employee_name": (name_row["employee_name"] if name_row else "")
                    or ot0.get("employee_name")
                    or "",
                    "department_name": (name_row["department_name"] if name_row else "")
                    or ot0.get("department_name")
                    or "",
                    "total_tasks": 0,
                    "done_tasks": 0,
                    "missed_tasks": 0,
                    "blocked_tasks": 0,
                }
            if covered:
                emp_stats[target]["total_tasks"] += unit_w
            pct = entry.get("achievement_pct")
            credit = (float(pct) / 100.0) if pct is not None and str(pct) != "" else None
            if bucket == "done":
                factor = credit if credit is not None else 1.0
                if covered:
                    emp_stats[target]["done_tasks"] += factor * unit_w
                else:
                    done_weight += factor * unit_w
            elif bucket == "partial":
                factor = credit if credit is not None else 0.5
                if covered:
                    emp_stats[target]["done_tasks"] += factor * unit_w
                else:
                    done_weight += factor * unit_w
            elif bucket == "missed":
                if covered:
                    emp_stats[target]["missed_tasks"] += 1
                else:
                    missed += 1
            elif bucket == "blocked":
                if covered:
                    emp_stats[target]["blocked_tasks"] += 1
                else:
                    blocked += 1
            elif bucket == "rated":
                factor = credit if credit is not None else 0.0
                if covered:
                    emp_stats[target]["done_tasks"] += factor * unit_w
                else:
                    done_weight += factor * unit_w
        denom = max(0, expected - cover_days) * unit_w
        achieved = round((done_weight / denom) * 100, 1) if denom else 0
        weight = float(r["kpi_weightage"] or 0) if "kpi_weightage" in r.keys() else 0.0
        lines_by_emp.setdefault(int(eid), []).append(
            {
                "responsibility_id": int(r["id"]),
                "title": r["title"] if "title" in r.keys() else "",
                "frequency": r["frequency"],
                "weightage_pct": weight,
                "verified_achieved_pct": achieved,
                "contribution_pct": round(weight * achieved / 100.0, 2),
            }
        )
        emp_stats[eid]["total_tasks"] += max(0, expected - cover_days) * unit_w
        emp_stats[eid]["done_tasks"] += done_weight
        emp_stats[eid]["missed_tasks"] += missed
        emp_stats[eid]["blocked_tasks"] += blocked

    all_eids = set(emp_stats) | set(ot_by_emp)
    result = []
    for eid in all_eids:
        stats = emp_stats.get(
            eid,
            {
                "employee_name": ot_by_emp.get(eid, [{}])[0].get("employee_name", ""),
                "department_name": ot_by_emp.get(eid, [{}])[0].get("department_name", ""),
                "total_tasks": 0,
                "done_tasks": 0,
                "missed_tasks": 0,
                "blocked_tasks": 0,
            },
        )
        total = stats["total_tasks"]
        done = stats["done_tasks"]
        resp_pct = round((done / total * 100) if total > 0 else 0, 1)
        ot_summary, _ = _summarize_one_time_tasks(
            ot_by_emp.get(eid, []), fd, td, today
        )
        combined_pct = _combined_performance_pct(resp_pct, ot_summary)
        issues = issue_map.get(eid, {"Minor": 0, "Moderate": 0, "Major": 0, "total": 0})
        result.append(
            {
                "employee_id": eid,
                "employee_name": stats["employee_name"],
                "department_name": stats["department_name"],
                "total_tasks": total,
                "done_tasks": done,
                "missed_tasks": stats["missed_tasks"],
                "blocked_tasks": stats["blocked_tasks"],
                "pending_tasks": total - done,
                "responsibility_performance_pct": resp_pct,
                "one_time_performance_pct": ot_summary["performance_pct"],
                "one_time_summary": ot_summary,
                "performance_pct": combined_pct,
                "issues_total": issues["total"],
                "issues_minor": issues.get("Minor", 0),
                "issues_moderate": issues.get("Moderate", 0),
                "issues_major": issues.get("Major", 0),
                "blockers_caused": blocker_map.get(eid, 0),
                "responsibility_lines": lines_by_emp.get(eid, []),
            }
        )

    return sorted(result, key=lambda x: -x["performance_pct"])


# ── One-time Tasks (distinct from recurring responsibilities) ─────────────────


def _normalize_one_time_status(status: str) -> str:
    return "Done" if status == "Completed" else status


def _task_in_appraisal_period(task: dict, fd: str, td: str, today: str) -> bool:
    created = (task.get("created_at") or "")[:10]
    due = task.get("due_date") or ""
    completed = (task.get("completed_at") or "")[:10]
    approved = (task.get("approved_at") or "")[:10]
    status = _normalize_one_time_status(task.get("status") or "")
    if created and fd <= created <= td:
        return True
    if due and fd <= due <= td:
        return True
    if completed and fd <= completed <= td:
        return True
    if approved and fd <= approved <= td:
        return True
    if status in ("Pending", "In Progress", "Rejected") and due and due < today:
        return True
    if status == "Done" and completed and fd <= completed <= td:
        return True
    return False


def _task_completed_on_time(task: dict) -> bool:
    due = task.get("due_date") or ""
    completed = (task.get("completed_at") or "")[:10]
    if not due:
        return True
    return bool(completed and completed <= due)


def _summarize_one_time_tasks(tasks: list, fd: str, td: str, today: str):
    period_tasks = [t for t in tasks if _task_in_appraisal_period(t, fd, td, today)]
    # Approved N/A is outside the performance calculation.
    period_tasks = [
        t for t in period_tasks
        if not (
            (t.get("completion_status") or "") == "N/A"
            and _normalize_one_time_status(t.get("status") or "") == "Approved"
        )
    ]
    total = len(period_tasks)
    # Post-cutover: awaiting approval does not inflate performance (counts only after Approved)
    # Pre-cutover tasks (created before cutover) keep partial credit for Done awaiting HOD.
    period_pre = []
    period_post = []
    for t in period_tasks:
        created = (t.get("created_at") or "")[:10]
        if created and created < PERFORMANCE_CUTOVER_DATE:
            period_pre.append(t)
        else:
            period_post.append(t)

    def _score(tasks_subset, credit_awaiting: bool):
        aot = alate = aw = pend = ove = ip = rej = 0
        for task in tasks_subset:
            status = _normalize_one_time_status(task.get("status") or "")
            due = task.get("due_date") or ""
            is_overdue = bool(due and due < today and status in ("Pending", "In Progress"))
            if status == "Approved":
                if _task_completed_on_time(task):
                    aot += 1
                else:
                    alate += 1
            elif status == "Done":
                aw += 1
            elif status == "Rejected":
                rej += 1
            elif status == "In Progress":
                ip += 1
                if is_overdue:
                    ove += 1
            elif status == "Pending":
                pend += 1
                if is_overdue:
                    ove += 1
        pos = aot + alate * 0.6 + (aw * 0.25 if credit_awaiting else 0)
        neg = rej + ove + pend * 0.35 + ip * 0.15 + (0 if credit_awaiting else aw * 0.4)
        return pos, neg, aot, alate, aw, pend, ove, ip, rej

    pos1, neg1, aot1, alate1, aw1, pend1, ove1, ip1, rej1 = _score(period_pre, True)
    pos2, neg2, aot2, alate2, aw2, pend2, ove2, ip2, rej2 = _score(period_post, False)
    approved_on_time = aot1 + aot2
    approved_late = alate1 + alate2
    awaiting_approval = aw1 + aw2
    pending = pend1 + pend2
    overdue = ove1 + ove2
    in_progress = ip1 + ip2
    rejected = rej1 + rej2
    positive = pos1 + pos2
    negative = neg1 + neg2
    if total == 0:
        ot_pct = None
    else:
        ot_pct = round(max(0, min(100, (positive / max(positive + negative, 0.1)) * 100)), 1)

    summary = {
        "total": total,
        "approved_on_time": approved_on_time,
        "approved_late": approved_late,
        "awaiting_approval": awaiting_approval,
        "pending": pending,
        "overdue": overdue,
        "in_progress": in_progress,
        "rejected": rejected,
        "performance_pct": ot_pct,
    }
    return summary, period_tasks


def _combined_performance_pct(resp_pct: float, ot_summary: dict) -> float:
    ot_pct = ot_summary.get("performance_pct")
    if ot_summary.get("total", 0) == 0 or ot_pct is None:
        return resp_pct
    if resp_pct == 0 and ot_summary.get("total", 0) > 0:
        return ot_pct
    return round(resp_pct * 0.7 + ot_pct * 0.3, 1)


def _now_iso() -> str:
    return now_ist().strftime("%Y-%m-%d %H:%M:%S")


def _duration_minutes(started_at: str, completed_at: str) -> int:
    if not started_at or not completed_at:
        return 0
    try:
        fmt = "%Y-%m-%d %H:%M:%S"
        t0 = datetime.strptime(started_at[:19], fmt)
        t1 = datetime.strptime(completed_at[:19], fmt)
        return max(0, int((t1 - t0).total_seconds() // 60))
    except ValueError:
        return 0


def _one_time_task_row(row) -> dict:
    d = dict(row)
    d["status"] = _normalize_one_time_status(d.get("status") or "")
    if not d.get("duration_minutes") and d.get("started_at") and d.get("completed_at"):
        d["duration_minutes"] = _duration_minutes(d["started_at"], d["completed_at"])
    started = str(d.get("started_at") or "").strip()
    completed = str(d.get("completed_at") or "").strip()
    paused = str(d.get("paused_at") or "").strip()
    session_start = str(d.get("session_started_at") or "").strip() or started
    try:
        active_sec = int(d.get("active_seconds") or 0)
    except (TypeError, ValueError):
        active_sec = 0
    try:
        paused_sec = int(d.get("paused_seconds") or 0)
    except (TypeError, ValueError):
        paused_sec = 0
    now = _now_iso()
    status = d["status"]
    if status in ("Done", "Approved"):
        ts = "Completed"
        ended = completed
    elif status == "In Progress":
        if paused:
            ts = "Paused"
            paused_sec = paused_sec + _seconds_between(paused, now)
        else:
            ts = "Active"
            active_sec = active_sec + _seconds_between(session_start, now)
        ended = ""
    elif status in ("Pending", "Rejected"):
        ts = "Not Started"
        ended = ""
    elif status == "On Hold":
        ts = "On Hold"
        ended = ""
    else:
        ts = timer_status(started, completed, paused)
        ended = completed
    mins = int(d.get("duration_minutes") or 0)
    if ts in ("Active", "Paused") and active_sec:
        mins = active_sec // 60
    elif not mins and active_sec:
        mins = active_sec // 60
    d["timer_status"] = ts
    d["ended_at"] = ended
    d["active_seconds"] = active_sec
    d["paused_seconds"] = paused_sec
    d["active_minutes"] = active_sec // 60
    d["paused_minutes"] = paused_sec // 60
    d["duration_minutes"] = mins
    d["auto_paused"] = int(d.get("auto_paused") or 0)
    d["is_active"] = ts == "Active"
    return d


def _priority_rank(priority: str) -> int:
    p = str(priority or "Medium").strip().lower()
    order = {"urgent": 0, "critical": 0, "high": 1, "medium": 2, "low": 3}
    return order.get(p, 2)


def get_one_time_task_owner(task_id: int) -> int | None:
    conn = _connect()
    row = conn.execute(
        "SELECT employee_id FROM one_time_tasks WHERE id=? AND active=1",
        (task_id,),
    ).fetchone()
    conn.close()
    return int(row["employee_id"]) if row else None


def list_one_time_tasks(
    employee_id=None,
    department_id=None,
    status: str | None = None,
    active_only=True,
    include_hold: bool = False,
):
    process_task_hold_resume()
    conn = _connect()
    conditions = []
    params: list = []
    if active_only:
        conditions.append("t.active=1")
    if not include_hold and status != "On Hold":
        conditions.append("t.status != 'On Hold'")
    if employee_id:
        conditions.append("t.employee_id=?")
        params.append(int(employee_id))
    if department_id:
        conditions.append("t.department_id=?")
        params.append(int(department_id))
    if status:
        conditions.append("t.status=?")
        params.append(status)
    where = "WHERE " + " AND ".join(conditions) if conditions else ""
    rows = conn.execute(
        f"""
        SELECT t.*, e.name as employee_name, d.name as department_name,
               be.name as backup_employee_name
        FROM one_time_tasks t
        LEFT JOIN employees e ON e.id=t.employee_id
        LEFT JOIN departments d ON d.id=t.department_id
        LEFT JOIN employees be ON be.id=t.backup_employee_id
        {where}
        ORDER BY
            CASE t.status
                WHEN 'Pending' THEN 1
                WHEN 'In Progress' THEN 2
                WHEN 'Done' THEN 3
                WHEN 'Completed' THEN 3
                WHEN 'Rejected' THEN 4
                WHEN 'Approved' THEN 5
                ELSE 6
            END,
            t.due_date ASC,
            t.created_at DESC
        """,
        params,
    ).fetchall()
    slots_by_task = _slots_by_entity(conn, SLOT_ONE_TIME, [int(r["id"]) for r in rows])
    conn.close()
    tasks = [_one_time_task_row(r) for r in rows]
    _overlay_one_time_slots(tasks, slots_by_task)
    return tasks


def _overlay_one_time_slots(tasks: list[dict], slots_by_task: dict[int, list[dict]], now: str | None = None) -> None:
    if not now and any(slots_by_task.values()):
        now = _now_iso()
    for t in tasks:
        views = [_slot_view(s, now) for s in slots_by_task.get(int(t["id"]), [])]
        total = sum(v["net_seconds"] for v in views)
        t["time_slots"] = views
        t["has_manual_slots"] = any(v["manual_edited"] for v in views)
        t["total_work_seconds"] = total
        t["total_work_label"] = _format_duration_hm(total)


def create_one_time_task(data: dict) -> int:
    conn = _connect()
    dept_id = data.get("department_id")
    if not dept_id and data.get("employee_id"):
        row = conn.execute(
            "SELECT department_id FROM employees WHERE id=?",
            (data["employee_id"],),
        ).fetchone()
        if row:
            dept_id = row["department_id"]
    priority = data.get("priority") or "Medium"
    if priority not in PRIORITIES:
        priority = "Medium"
    require_backup = bool(data.get("require_backup", False))
    try:
        backup_id, backup_val, backup_unit = _parse_backup_fields(
            data, int(data["employee_id"]), require=require_backup
        )
    except ValueError:
        conn.close()
        raise
    linked = data.get("linked_to_employee_id")
    try:
        linked_id = int(linked) if linked not in (None, "", 0, "0") else None
    except (TypeError, ValueError):
        linked_id = None
    cur = conn.execute(
        """INSERT INTO one_time_tasks(
            employee_id, department_id, title, description, due_date, assigned_by, status, active, priority,
            linked_to_employee_id, backup_employee_id, backup_allocation_value, backup_allocation_unit
        ) VALUES(?,?,?,?,?,?,?,1,?,?,?,?,?)""",
        (
            data["employee_id"],
            dept_id,
            data["title"],
            data.get("description", ""),
            data.get("due_date", ""),
            data.get("assigned_by", ""),
            "Pending",
            priority,
            linked_id,
            backup_id,
            backup_val,
            backup_unit,
        ),
    )
    tid = int(cur.lastrowid)
    conn.commit()
    conn.close()
    return tid


def update_one_time_task(task_id: int, data: dict):
    conn = _connect()
    allowed = [
        "title",
        "description",
        "due_date",
        "employee_id",
        "department_id",
        "active",
        "assigned_by",
        "priority",
        "duration_minutes",
        "manual_duration_minutes",
        "linked_to_employee_id",
        "backup_employee_id",
        "backup_allocation_value",
        "backup_allocation_unit",
    ]
    payload = {k: data[k] for k in data if k in allowed}
    if "manual_duration_minutes" in payload and "duration_minutes" not in payload:
        try:
            payload["duration_minutes"] = parse_duration_to_minutes(payload["manual_duration_minutes"])
        except ValueError:
            pass
    backup_touched = any(
        k in payload
        for k in (
            "backup_employee_id",
            "backup_allocation_value",
            "backup_allocation_unit",
        )
    )
    emp_changed = False
    row0 = None
    if "employee_id" in payload or backup_touched:
        row0 = conn.execute("SELECT * FROM one_time_tasks WHERE id=?", (task_id,)).fetchone()
        if row0 and "employee_id" in payload:
            try:
                emp_changed = int(payload["employee_id"]) != int(row0["employee_id"])
            except (TypeError, ValueError):
                emp_changed = True
    if backup_touched or emp_changed:
        if row0 is None:
            row0 = conn.execute("SELECT * FROM one_time_tasks WHERE id=?", (task_id,)).fetchone()
        if row0:
            merged = dict(row0)
            merged.update(payload)
            try:
                bid, bval, bunit = _parse_backup_fields(
                    merged, int(merged["employee_id"]), require=False
                )
            except ValueError:
                conn.close()
                raise
            payload["backup_employee_id"] = bid
            payload["backup_allocation_value"] = bval
            payload["backup_allocation_unit"] = bunit
    sets = ", ".join(f"{k}=?" for k in payload)
    vals = list(payload.values())
    if sets:
        vals.append(_now_iso())
        vals.append(task_id)
        conn.execute(f"UPDATE one_time_tasks SET {sets}, updated_at=? WHERE id=?", vals)
        conn.commit()
    conn.close()


def set_manual_task_duration(task_id: int, duration_value) -> int:
    """Set manual duration on a one-time task; returns minutes stored."""
    mins = parse_duration_to_minutes(duration_value)
    conn = _connect()
    row = conn.execute(
        "SELECT id FROM one_time_tasks WHERE id=? AND active=1", (task_id,)
    ).fetchone()
    if not row:
        conn.close()
        raise ValueError("Task not found")
    now = _now_iso()
    conn.execute(
        """UPDATE one_time_tasks
           SET duration_minutes=?, manual_duration_minutes=?, updated_at=?
           WHERE id=?""",
        (mins, mins, now, task_id),
    )
    conn.commit()
    conn.close()
    return mins


def cancel_one_time_task(task_id: int):
    update_one_time_task(task_id, {"active": 0})


ONE_TIME_AUTO_PAUSE_SECONDS = 3 * 3600  # 3 hours per working session


def start_one_time_task(task_id: int, *, actor: str = "") -> bool | str:
    conn = _connect()
    row = conn.execute(
        "SELECT * FROM one_time_tasks WHERE id=? AND active=1",
        (task_id,),
    ).fetchone()
    if not row:
        conn.close()
        return False
    row = dict(row)
    status = _normalize_one_time_status(row.get("status"))
    if status == "In Progress" and not str(row.get("paused_at") or "").strip():
        conn.close()
        return True  # already active
    if status not in ("Pending", "Rejected") and not (
        status == "In Progress" and str(row.get("paused_at") or "").strip()
    ):
        # Allow resume path via resume_one_time_task; start only from Pending/Rejected
        if status == "In Progress" and str(row.get("paused_at") or "").strip():
            conn.close()
            return "paused"
        conn.close()
        return False
    emp_id = int(row["employee_id"])
    auto_pause_other_active_work(
        conn, emp_id, exclude_one_time_id=task_id, actor=actor or "auto"
    )
    now = _now_iso()
    # Rework keeps earlier slots: first start time and slot history are preserved.
    conn.execute(
        """UPDATE one_time_tasks
           SET status='In Progress',
               started_at=CASE WHEN IFNULL(started_at,'')='' THEN ? ELSE started_at END,
               completed_at='', approved_at='',
               paused_at='', paused_seconds=0,
               session_started_at=?, auto_paused=0, updated_at=?
           WHERE id=?""",
        (now, now, now, task_id),
    )
    _open_slot(
        conn,
        entity_type=SLOT_ONE_TIME,
        entity_id=task_id,
        employee_id=emp_id,
        log_date=now[:10],
        started_at=now,
    )
    if _recompute_entity_totals(conn, SLOT_ONE_TIME, task_id) is None:
        conn.execute(
            "UPDATE one_time_tasks SET active_seconds=0, duration_minutes=0 WHERE id=?",
            (task_id,),
        )
    write_task_audit(
        "one_time_task",
        task_id,
        "start",
        old_value=status,
        new_value="In Progress",
        actor=actor,
        conn=conn,
    )
    conn.commit()
    conn.close()
    return True


def pause_one_time_task(task_id: int, *, actor: str = "", auto: bool = False) -> bool | str:
    conn = _connect()
    row = conn.execute(
        "SELECT * FROM one_time_tasks WHERE id=? AND active=1",
        (task_id,),
    ).fetchone()
    if not row:
        conn.close()
        return False
    row = dict(row)
    if _normalize_one_time_status(row.get("status")) != "In Progress":
        conn.close()
        return "not_active"
    if str(row.get("paused_at") or "").strip():
        conn.close()
        return True  # already paused
    _pause_one_time_row(conn, row, actor=actor, auto=auto)
    conn.commit()
    conn.close()
    return True


def resume_one_time_task(task_id: int, *, actor: str = "") -> bool | str:
    conn = _connect()
    row = conn.execute(
        "SELECT * FROM one_time_tasks WHERE id=? AND active=1",
        (task_id,),
    ).fetchone()
    if not row:
        conn.close()
        return False
    row = dict(row)
    if _normalize_one_time_status(row.get("status")) != "In Progress":
        conn.close()
        return "not_active"
    paused = str(row.get("paused_at") or "").strip()
    if not paused:
        conn.close()
        return True  # already active
    emp_id = int(row["employee_id"])
    auto_pause_other_active_work(
        conn, emp_id, exclude_one_time_id=task_id, actor=actor or "auto"
    )
    now = _now_iso()
    add_pause = _seconds_between(paused, now)
    paused_sec = int(row.get("paused_seconds") or 0) + add_pause
    conn.execute(
        """UPDATE one_time_tasks
           SET paused_at='', paused_seconds=?, session_started_at=?, auto_paused=0, updated_at=?
           WHERE id=?""",
        (paused_sec, now, now, task_id),
    )
    _open_slot(
        conn,
        entity_type=SLOT_ONE_TIME,
        entity_id=task_id,
        employee_id=emp_id,
        log_date=now[:10],
        started_at=now,
    )
    write_task_audit(
        "one_time_task",
        task_id,
        "resume",
        old_value="Paused",
        new_value="In Progress",
        actor=actor,
        conn=conn,
    )
    conn.commit()
    conn.close()
    return True


def complete_one_time_task(
    task_id: int,
    completion_notes: str = "",
    *,
    break_decision: str | None = None,
    actor: str = "",
    outcome: str = "Done",
    blocker_employee_id: int | None = None,
) -> bool | dict | str:
    """Mark Done. Returns {"status": "break_confirm", ...} when slots overlap a break and
    no break_decision ('count' | 'deduct') was supplied."""
    conn = _connect()
    row = conn.execute(
        "SELECT * FROM one_time_tasks WHERE id=? AND active=1",
        (task_id,),
    ).fetchone()
    if not row or _normalize_one_time_status(row["status"]) != "In Progress":
        conn.close()
        return False
    row = dict(row)
    outcome = (outcome or "Done").strip()
    if outcome not in ("Done", "Partial", "N/A", "Missed", "Blocked"):
        outcome = "Done"
    if outcome == "Missed" and not (completion_notes or "").strip():
        conn.close()
        return "reason_required"
    if outcome == "Blocked" and not blocker_employee_id:
        conn.close()
        return "blocker_required"
    now = _now_iso()
    if break_decision not in ("count", "deduct"):
        breaks = entity_break_overlaps(conn, SLOT_ONE_TIME, task_id, now=now)
        if breaks:
            conn.close()
            return {"status": "break_confirm", "breaks": breaks}
    active = int(row.get("active_seconds") or 0)
    paused_at = str(row.get("paused_at") or "").strip()
    if paused_at:
        # Already paused — use accumulated active_seconds
        pass
    else:
        session_start = str(row.get("session_started_at") or row.get("started_at") or now).strip()
        active += _seconds_between(session_start, now)
    mins = active // 60
    if mins <= 0 and row.get("started_at"):
        mins = _duration_minutes(str(row["started_at"]), now)
    saved_status = "Blocked" if outcome == "Blocked" else "Done"
    conn.execute(
        """UPDATE one_time_tasks
           SET status=?, completed_at=?, duration_minutes=?, active_seconds=?,
               paused_at='', session_started_at='', auto_paused=0,
               completion_notes=?, completion_status=?, updated_at=?
           WHERE id=?""",
        (saved_status, now, mins, active, completion_notes or "", outcome, now, task_id),
    )
    if outcome == "Blocked" and blocker_employee_id:
        blocker = conn.execute(
            "SELECT department_id FROM employees WHERE id=?", (int(blocker_employee_id),)
        ).fetchone()
        conn.execute(
            """INSERT INTO issue_logs(
                employee_id, department_id, issue_date, issue_type, severity,
                title, description, recorded_by, caused_by_employee_id, status)
               VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (
                int(blocker_employee_id),
                blocker["department_id"] if blocker else None,
                now[:10],
                "Dependency Missed",
                "Moderate",
                f"Blocked task — {row.get('title') or 'Task'}",
                completion_notes or "",
                actor or "",
                row.get("employee_id"),
                "Pending",
            ),
        )
    _close_open_slots(conn, SLOT_ONE_TIME, task_id, now, reason="end")
    if break_decision in ("count", "deduct"):
        _apply_break_decision(conn, SLOT_ONE_TIME, task_id, break_decision, actor=actor)
    _recompute_entity_totals(conn, SLOT_ONE_TIME, task_id)
    conn.commit()
    conn.close()
    return True


def approve_one_time_task(
    task_id: int,
    approved_by: str = "",
    approval_notes: str = "",
    achievement_pct: int | None = None,
) -> bool | str:
    pct = parse_achievement_pct(achievement_pct)
    if pct == "bad_pct":
        return "bad_pct"
    conn = _connect()
    row = conn.execute(
        "SELECT status FROM one_time_tasks WHERE id=? AND active=1",
        (task_id,),
    ).fetchone()
    if not row or _normalize_one_time_status(row["status"]) != "Done":
        conn.close()
        return False
    now = _now_iso()
    conn.execute(
        """UPDATE one_time_tasks
           SET status='Approved', approved_at=?, approved_by=?, approval_notes=?,
               achievement_pct=COALESCE(?, achievement_pct), updated_at=?
           WHERE id=?""",
        (now, approved_by or "", approval_notes or "", pct, now, task_id),
    )
    conn.commit()
    conn.close()
    return True


def reject_one_time_task(
    task_id: int,
    approved_by: str = "",
    approval_notes: str = "",
    achievement_pct: int | None = None,
) -> bool | str:
    notes = str(approval_notes or "").strip()
    if not notes:
        return "reason_required"
    pct = parse_achievement_pct(achievement_pct)
    if pct == "bad_pct":
        return "bad_pct"
    conn = _connect()
    row = conn.execute(
        """SELECT t.*, e.name as assignee_name
           FROM one_time_tasks t
           LEFT JOIN employees e ON e.id=t.employee_id
           WHERE t.id=? AND t.active=1""",
        (task_id,),
    ).fetchone()
    if not row or _normalize_one_time_status(row["status"]) != "Done":
        conn.close()
        return False
    row = dict(row)
    now = _now_iso()
    conn.execute(
        """UPDATE one_time_tasks
           SET status='Rejected', approved_by=?, approval_notes=?,
               achievement_pct=COALESCE(?, achievement_pct), updated_at=?
           WHERE id=?""",
        (approved_by or "", notes, pct, now, task_id),
    )
    # Rework notification to assignee (reuse approval notifications table)
    assignee_id = int(row["employee_id"])
    title = str(row.get("title") or "Task")
    msg = (
        f"Your one-time task '{title}' was rejected by {approved_by or 'approver'}. "
        f"Reason: {notes}. Please update and resubmit."
    )
    try:
        conn.execute(
            """INSERT INTO task_approval_notifications(
                task_log_id, responsibility_id, linked_to_employee_id, assignee_employee_id,
                log_date, title, assignee_name, message, is_read, created_at
            ) VALUES (?,?,?,?,?,?,?,?,0,?)""",
            (
                0,
                0,
                assignee_id,
                assignee_id,
                today_ist().isoformat(),
                title,
                row.get("assignee_name") or "",
                msg,
                now,
            ),
        )
    except Exception:
        pass
    write_task_audit(
        "one_time_task",
        task_id,
        "reject_rework",
        old_value="Done",
        new_value="Rejected",
        actor=approved_by,
        notes=approval_notes or "Rework required",
        conn=conn,
    )
    conn.commit()
    conn.close()
    return True


def process_one_time_auto_pause(*, actor: str = "system-3h") -> dict:
    """Auto-pause one-time tasks whose current session exceeded 3 hours."""
    conn = _connect()
    now = _now_iso()
    rows = conn.execute(
        """
        SELECT * FROM one_time_tasks
        WHERE active=1 AND status='In Progress'
          AND IFNULL(paused_at,'') = ''
          AND IFNULL(session_started_at, IFNULL(started_at,'')) != ''
        """
    ).fetchall()
    paused_n = 0
    for r in rows:
        rd = dict(r)
        session_start = str(rd.get("session_started_at") or rd.get("started_at") or "").strip()
        if not session_start:
            continue
        if _seconds_between(session_start, now) < ONE_TIME_AUTO_PAUSE_SECONDS:
            continue
        _pause_one_time_row(conn, rd, actor=actor, auto=True)
        paused_n += 1
    conn.commit()
    conn.close()
    return {"ok": True, "auto_paused": paused_n, "as_of": now}


# ── Approval auto-closure (disabled) ─────────────────────────────────────────
# Pending verification requests must remain until an explicit Approve/Reject.
# Kept as a no-op so schedulers / callers stay safe without mutating history.

APPROVAL_AUTO_CLOSE_HOURS = 48  # legacy constant; no longer applied
AUTO_APPROVE_ACTOR = "system-auto-approve"


def _approval_cutoff_ts(now: str | None = None) -> str:
    """Legacy helper retained for callers/tests; auto-closure no longer uses it."""
    base = _ts(now) if now else now_ist().replace(tzinfo=None)
    return (base - timedelta(hours=APPROVAL_AUTO_CLOSE_HOURS)).strftime(_TS_FMT)


def process_approval_auto_closures(*, now: str | None = None, actor: str = AUTO_APPROVE_ACTOR) -> dict:
    """No-op: do not auto-approve, auto-reject, or remove pending verification requests."""
    return {"ok": True, "auto_approved": 0, "task_logs": 0, "one_time_tasks": 0, "disabled": True}


# ── One-time task Hold / auto-resume ─────────────────────────────────────────

HOLDABLE_STATUSES = frozenset({"Pending", "In Progress", "Rejected"})


def hold_one_time_task(task_id: int, resume_date: str, *, reason: str = "", actor: str = "") -> bool | str:
    try:
        rd = date.fromisoformat(str(resume_date or "")[:10])
    except ValueError:
        return "invalid_date"
    if rd <= today_ist():
        return "resume_in_past"
    conn = _connect()
    row = conn.execute("SELECT * FROM one_time_tasks WHERE id=? AND active=1", (task_id,)).fetchone()
    if not row:
        conn.close()
        return False
    row = dict(row)
    status = _normalize_one_time_status(row.get("status") or "")
    if status not in HOLDABLE_STATUSES:
        conn.close()
        return "not_holdable"
    if status == "In Progress" and not str(row.get("paused_at") or "").strip():
        _pause_one_time_row(conn, row, actor=actor, reason="hold_pause", notes="Paused: task put on hold")
    now = _now_iso()
    conn.execute(
        """UPDATE one_time_tasks
           SET status='On Hold', hold_until=?, hold_prev_status=?, hold_reason=?,
               held_at=?, held_by=?, updated_at=?
           WHERE id=?""",
        (rd.isoformat(), status, reason or "", now, actor or "", now, task_id),
    )
    write_task_audit(
        "one_time_task",
        task_id,
        "hold",
        old_value=status,
        new_value="On Hold",
        actor=actor,
        notes=f"Resume on {rd.isoformat()}" + (f" — {reason}" if reason else ""),
        conn=conn,
    )
    conn.commit()
    conn.close()
    return True


def _resume_held_row(conn, row: dict, *, actor: str, action: str) -> None:
    prev = str(row.get("hold_prev_status") or "Pending")
    if prev not in HOLDABLE_STATUSES:
        prev = "Pending"
    now = _now_iso()
    # A task held mid-work comes back paused; the hold period is not counted as paused time.
    conn.execute(
        """UPDATE one_time_tasks
           SET status=?, paused_at=CASE WHEN ?='In Progress' THEN ? ELSE paused_at END,
               hold_until='', hold_prev_status='', updated_at=?
           WHERE id=?""",
        (prev, prev, now, now, int(row["id"])),
    )
    write_task_audit(
        "one_time_task",
        int(row["id"]),
        action,
        old_value="On Hold",
        new_value=prev,
        actor=actor,
        notes=f"Hold until {row.get('hold_until') or ''} ended",
        conn=conn,
    )


def process_task_hold_resume(*, as_of: date | None = None, actor: str = "system-hold-resume") -> dict:
    day = (as_of or today_ist()).isoformat()
    conn = _connect()
    try:
        rows = conn.execute(
            """SELECT * FROM one_time_tasks
               WHERE status='On Hold' AND IFNULL(hold_until,'') != '' AND hold_until <= ?""",
            (day,),
        ).fetchall()
    except sqlite3.OperationalError:
        conn.close()
        return {"ok": True, "resumed": 0}
    for r in rows:
        _resume_held_row(conn, dict(r), actor=actor, action="auto_resume")
    if rows:
        conn.commit()
    conn.close()
    return {"ok": True, "resumed": len(rows)}


def resume_held_task_now(task_id: int, *, actor: str = "") -> bool:
    conn = _connect()
    row = conn.execute(
        "SELECT * FROM one_time_tasks WHERE id=? AND active=1 AND status='On Hold'", (task_id,)
    ).fetchone()
    if not row:
        conn.close()
        return False
    _resume_held_row(conn, dict(row), actor=actor, action="resume_from_hold")
    conn.commit()
    conn.close()
    return True


# ── Holidays ─────────────────────────────────────────────────────────────────


def holiday_set(conn=None) -> set[str]:
    owns = conn is None
    if owns:
        conn = _connect()
    try:
        rows = conn.execute("SELECT holiday_date FROM hrm_holidays").fetchall()
    except sqlite3.OperationalError:
        rows = []
    if owns:
        conn.close()
    return {str(r["holiday_date"])[:10] for r in rows}


def list_holidays() -> list[dict]:
    conn = _connect()
    rows = conn.execute("SELECT * FROM hrm_holidays ORDER BY holiday_date").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def upsert_holiday(holiday_date: str, name: str = "", *, actor: str = "") -> str:
    d = date.fromisoformat(str(holiday_date)[:10]).isoformat()
    conn = _connect()
    conn.execute(
        """INSERT INTO hrm_holidays(holiday_date, name, created_by) VALUES(?,?,?)
           ON CONFLICT(holiday_date) DO UPDATE SET name=excluded.name""",
        (d, name or "", actor or ""),
    )
    write_task_audit("holiday", None, "upsert", new_value=d, actor=actor, notes=name or "", conn=conn)
    conn.commit()
    conn.close()
    return d


def delete_holiday(holiday_date: str, *, actor: str = "") -> bool:
    d = str(holiday_date)[:10]
    conn = _connect()
    cur = conn.execute("DELETE FROM hrm_holidays WHERE holiday_date=?", (d,))
    write_task_audit("holiday", None, "delete", old_value=d, actor=actor, conn=conn)
    conn.commit()
    conn.close()
    return bool(cur.rowcount)


# ── Dynamic schedule rule + next-working-day shift ───────────────────────────

_ORDINALS = {
    "1st": 1, "first": 1, "2nd": 2, "second": 2, "3rd": 3, "third": 3,
    "4th": 4, "fourth": 4, "5th": 5, "fifth": 5, "last": -1,
}
_ORDINAL_LABEL = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th", 5: "5th", -1: "Last"}
SCHEDULE_RULE_FREQUENCIES = ("Monthly", "Fortnightly", "Yearly")
SHIFTABLE_FREQUENCIES = frozenset({TWICE_A_WEEK, "Weekly", "Fortnightly", "Monthly", "Yearly"})
SCHEDULE_RULE_EXAMPLES = (
    "1st Monday", "2nd Monday", "1st Saturday", "2nd Saturday", "2nd & 4th Saturday",
    "Last Friday", "Last Working Day", "First Working Day",
)


def parse_schedule_rule(rule: str | None) -> dict | None:
    s = re.sub(r"\s+", " ", str(rule or "").strip().lower())
    if not s:
        return None
    if s in ("last working day", "lwd"):
        return {"kind": "last_working_day"}
    if s in ("first working day", "fwd"):
        return {"kind": "first_working_day"}
    err = (
        f"Invalid schedule rule '{rule}'. Use e.g. '1st Monday', '2nd & 4th Saturday', "
        "'Last Friday', 'Last Working Day'"
    )
    m = re.fullmatch(r"(.+?) (monday|tuesday|wednesday|thursday|friday|saturday|sunday)", s)
    if not m:
        raise ValueError(err)
    tokens = [t for t in re.split(r"\s*(?:,|&|/|\+|\band\b)\s*", m.group(1)) if t]
    occ: list[int] = []
    for t in tokens:
        if t not in _ORDINALS:
            raise ValueError(err)
        occ.append(_ORDINALS[t])
    wd = [w.lower() for w in WEEKDAYS].index(m.group(2))
    return {"kind": "weekday", "occurrences": sorted(set(occ), key=lambda o: (o < 0, o)), "weekday": wd}


def normalize_schedule_rule(rule: str | None) -> str:
    p = parse_schedule_rule(rule)
    if not p:
        return ""
    if p["kind"] == "last_working_day":
        return "Last Working Day"
    if p["kind"] == "first_working_day":
        return "First Working Day"
    labels = " & ".join(_ORDINAL_LABEL[o] for o in p["occurrences"])
    return f"{labels} {WEEKDAYS[p['weekday']]}"


# ── Simplified import template: Frequency | Schedule Value | Occurrence Day ──

_NA_TOKENS = frozenset({"", "n/a", "na", "-", "none", "nil"})
_FREQUENCY_ALIASES = {
    "daily": "Daily",
    "twice in a week": TWICE_A_WEEK,
    "twice a week": TWICE_A_WEEK,
    "twice weekly": TWICE_A_WEEK,
    "weekly": "Weekly",
    "fortnightly": "Fortnightly",
    "monthly": "Monthly",
    "quarterly": "Quarterly",
    "yearly": "Yearly",
    "annually": "Yearly",
    "annual": "Yearly",
    "whenever required": "Whenever Required",
}
_FORTNIGHT_PAIR = {1: "1st & 3rd", 2: "2nd & 4th", 3: "3rd & 5th"}


def _is_na(value) -> bool:
    return str(value or "").strip().lower() in _NA_TOKENS


def _weekday_name(token: str) -> str | None:
    t = str(token or "").strip().lower()
    if len(t) < 3:
        return None
    for w in WEEKDAYS:
        if w.lower() == t or w.lower().startswith(t):
            return w
    return None


def parse_weekday_list(raw, *, strict: bool = False) -> list[str]:
    """'Monday/Thursday', 'Mon, Thu', 'Monday & Thursday' → ['Monday', 'Thursday'] (week order, unique)."""
    tokens = [t for t in re.split(r"\s*(?:,|/|&|\+|\band\b)\s*", str(raw or "").strip(), flags=re.I) if t]
    names: list[str] = []
    for t in tokens:
        w = _weekday_name(t)
        if not w:
            if strict:
                raise ValueError(f"'{t}' is not a weekday")
            continue
        if w not in names:
            names.append(w)
    return sorted(names, key=WEEKDAYS.index)


def _month_number(raw) -> int | None:
    t = str(raw or "").strip().lower()
    if t.isdigit() and 1 <= int(t) <= 12:
        return int(t)
    if len(t) >= 3:
        for i, m in enumerate(MONTH_NAMES, start=1):
            if m.lower() == t or m.lower().startswith(t):
                return i
    return None


def _ordinal_number(raw) -> int | None:
    t = str(raw or "").strip().lower()
    if t in _ORDINALS:
        return _ORDINALS[t]
    if t.isdigit() and 1 <= int(t) <= 5:
        return int(t)
    return None


def resolve_template_schedule(frequency, schedule_value, occurrence_day) -> dict:
    """Single source of truth for the import template schedule columns.

    Returns {frequency, schedule_weekday, schedule_month_day, schedule_month, schedule_rule}
    or raises ValueError with a message that names the invalid combination.
    """
    raw_freq = str(frequency or "").strip()
    freq = _FREQUENCY_ALIASES.get(raw_freq.lower())
    if not freq:
        raise ValueError(
            f"Unknown Frequency '{raw_freq}'. Use Daily, Twice in a week, Weekly, Fortnightly, "
            "Monthly, Quarterly, Yearly or Whenever Required"
        )
    value = str(schedule_value or "").strip()
    occ = str(occurrence_day or "").strip()
    out = {"frequency": freq, "schedule_weekday": "", "schedule_month_day": 0, "schedule_month": 0, "schedule_rule": ""}
    combo = f"{freq} | Schedule Value '{value or 'blank'}' | Occurrence Day '{occ or 'blank'}'"

    if freq in ("Daily", "Whenever Required"):
        if not (_is_na(value) or value.lower() == freq.lower()) or not _is_na(occ):
            raise ValueError(f"{combo}: use Schedule Value '{freq}' and Occurrence Day 'N/A'")
        return out

    if freq == TWICE_A_WEEK:
        try:
            days = parse_weekday_list(value, strict=True)
        except ValueError as e:
            raise ValueError(f"{combo}: {e}. Use two weekdays like 'Monday/Thursday'") from e
        if len(days) != 2 or not _is_na(occ):
            raise ValueError(f"{combo}: Schedule Value must be two different weekdays (e.g. 'Monday/Thursday') and Occurrence Day 'N/A'")
        out["schedule_weekday"] = ",".join(days)
        return out

    if freq == "Weekly":
        wd = _weekday_name(occ) if not _is_na(occ) else None
        if wd and (_is_na(value) or value.lower() == "all"):
            out["schedule_weekday"] = wd
            return out
        if not wd and _is_na(occ) and _weekday_name(value):
            out["schedule_weekday"] = _weekday_name(value)
            return out
        raise ValueError(f"{combo}: use Schedule Value 'All' and a weekday in Occurrence Day (e.g. Monday)")

    if freq == "Fortnightly":
        wd = _weekday_name(occ) if not _is_na(occ) else None
        if not wd:
            raise ValueError(f"{combo}: Occurrence Day must be a weekday (e.g. Monday)")
        if _is_na(value) or value.lower() == "all":
            out["schedule_weekday"] = wd  # legacy fortnightly = 2nd & 4th occurrence
            return out
        n = _ordinal_number(value)
        if n not in _FORTNIGHT_PAIR:
            raise ValueError(
                f"{combo}: Fortnightly Schedule Value must be 1st, 2nd or 3rd "
                "(paired two weeks later: 1st→1st & 3rd, 2nd→2nd & 4th, 3rd→3rd & 5th)"
            )
        out["schedule_weekday"] = wd
        out["schedule_rule"] = normalize_schedule_rule(f"{_ORDINAL_LABEL[n]} {wd}")
        return out

    if freq == "Monthly":
        v = value.lower()
        if v in ("fixed date", "fixed", "date", "day of month"):
            if not occ.isdigit() or not 1 <= int(occ) <= 31:
                raise ValueError(f"{combo}: Fixed Date needs a day number 1–31 in Occurrence Day")
            out["schedule_month_day"] = int(occ)
            return out
        if v in ("last working day", "lwd", "first working day", "fwd"):
            if not _is_na(occ):
                raise ValueError(f"{combo}: '{value}' needs Occurrence Day 'N/A'")
            out["schedule_rule"] = normalize_schedule_rule(value)
            return out
        n = _ordinal_number(value)
        wd = _weekday_name(occ) if not _is_na(occ) else None
        if n is None or not wd:
            raise ValueError(
                f"{combo}: use an ordinal (1st–5th or Last) with a weekday (e.g. 3rd | Thursday), "
                "'Fixed Date' with a day number, or 'Last Working Day'"
            )
        out["schedule_rule"] = normalize_schedule_rule(f"{_ORDINAL_LABEL[n]} {wd}")
        return out

    month = _month_number(value)
    if not month:
        raise ValueError(f"{combo}: Schedule Value must be a month name (e.g. March)")
    out["schedule_month"] = month
    if freq == "Quarterly":
        if not _is_na(occ):
            raise ValueError(f"{combo}: Quarterly uses the anchor month only — set Occurrence Day 'N/A'")
        return out
    # Yearly: N/A → 1st of the month; a day number; or a rule like '1st Monday' / 'Last Working Day'
    if _is_na(occ):
        out["schedule_month_day"] = 1
    elif occ.isdigit() and 1 <= int(occ) <= 31:
        out["schedule_month_day"] = int(occ)
    else:
        try:
            out["schedule_rule"] = normalize_schedule_rule(occ)
        except ValueError as e:
            raise ValueError(f"{combo}: Yearly Occurrence Day must be N/A, a day number or e.g. '1st Monday'") from e
    return out


def _is_company_working_day(d: date, holidays: set[str]) -> bool:
    return d.weekday() != 6 and d.isoformat() not in holidays


def _schedule_rule_matches(parsed: dict, d: date, *, holidays: set[str], frequency: str) -> bool:
    kind = parsed["kind"]
    if kind in ("last_working_day", "first_working_day"):
        if kind == "last_working_day":
            nxt = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
            cur = nxt - timedelta(days=1)
            step = -1
        else:
            cur = date(d.year, d.month, 1)
            step = 1
        for _ in range(31):
            if cur.month != d.month:
                return False
            if _is_company_working_day(cur, holidays):
                return cur == d
            cur += timedelta(days=step)
        return False
    if d.weekday() != parsed["weekday"]:
        return False
    wanted = list(parsed["occurrences"])
    if frequency == "Fortnightly" and len(wanted) == 1 and wanted[0] in (1, 2, 3):
        wanted.append(wanted[0] + 2)
    occ = weekday_occurrence_in_month(d)
    is_last = (d + timedelta(days=7)).month != d.month
    return occ in wanted or (-1 in wanted and is_last)


def nominal_schedule_due(r: dict, d: date, holidays: set[str] | None = None) -> bool:
    """Calendar schedule only (no Sunday/holiday/leave shifting)."""
    freq = (r.get("frequency") or "Daily").strip()
    rule = str(r.get("schedule_rule") or "").strip()
    if rule and freq in SCHEDULE_RULE_FREQUENCIES:
        try:
            parsed = parse_schedule_rule(rule)
        except ValueError:
            parsed = None
        if parsed:
            if freq == "Yearly":
                sm = int(r.get("schedule_month") or 0)
                if sm and d.month != sm:
                    return False
            return _schedule_rule_matches(parsed, d, holidays=holidays or set(), frequency=freq)
    return is_schedule_due(
        freq,
        d.isoformat(),
        r.get("schedule_weekday") or "",
        int(r.get("schedule_month_day") or 0),
        int(r.get("schedule_month") or 0),
    )


def _leave_day_set(conn, employee_id: int) -> set[str]:
    try:
        rows = conn.execute(
            "SELECT from_date, to_date FROM hrm_leaves WHERE employee_id=? AND status='Approved'",
            (int(employee_id),),
        ).fetchall()
    except sqlite3.OperationalError:
        return set()
    out: set[str] = set()
    for r in rows:
        try:
            d0 = date.fromisoformat(str(r["from_date"])[:10])
            d1 = date.fromisoformat(str(r["to_date"])[:10])
        except ValueError:
            continue
        cur = d0
        while cur <= d1 and (cur - d0).days <= 366:
            out.add(cur.isoformat())
            cur += timedelta(days=1)
    return out


class DueContext:
    """Caches holidays and per-employee leave days for schedule evaluation."""

    def __init__(self, conn):
        self.conn = conn
        self.holidays = holiday_set(conn)
        self._leave: dict[int, set[str]] = {}

    def leave_days(self, employee_id: int) -> set[str]:
        eid = int(employee_id or 0)
        if eid not in self._leave:
            self._leave[eid] = _leave_day_set(self.conn, eid) if eid else set()
        return self._leave[eid]

    def non_working(self, d: date, employee_id: int | None, *, backup_covers: bool = False) -> bool:
        if not _is_company_working_day(d, self.holidays):
            return True
        if not backup_covers and employee_id and d.isoformat() in self.leave_days(employee_id):
            return True
        return False


def responsibility_due_on(
    r: dict, day: str, ctx: DueContext, *, employee_id: int | None = None
) -> bool:
    """Schedule check with Sunday/holiday/leave moved to the next working day (never skipped).

    Daily / Quarterly / Whenever Required keep the calendar rule. Mandatory items with a
    Backup Person are covered by the backup on leave days, so leave does not shift them.
    """
    freq = (r.get("frequency") or "Daily").strip()
    try:
        d = date.fromisoformat(str(day)[:10])
    except ValueError:
        return True
    if freq not in SHIFTABLE_FREQUENCIES:
        return nominal_schedule_due(r, d, ctx.holidays)
    emp = employee_id or r.get("employee_id")
    backup_covers = bool(int(r.get("mandatory") or 0)) and bool(r.get("backup_employee_id"))
    if ctx.non_working(d, emp, backup_covers=backup_covers):
        return False
    if nominal_schedule_due(r, d, ctx.holidays):
        return True
    p = d - timedelta(days=1)
    for _ in range(62):
        if not ctx.non_working(p, emp, backup_covers=backup_covers):
            return False
        if nominal_schedule_due(r, p, ctx.holidays):
            return True
        p -= timedelta(days=1)
    return False


# ── Leave (Employee Check header) with Backup Person cover ───────────────────

LEAVE_MAX_DAYS = 90


def employee_leave_on(employee_id: int, day: str, conn=None) -> dict | None:
    owns = conn is None
    if owns:
        conn = _connect()
    try:
        row = conn.execute(
            """SELECT * FROM hrm_leaves WHERE employee_id=? AND status='Approved'
               AND from_date<=? AND to_date>=? ORDER BY id DESC LIMIT 1""",
            (int(employee_id), str(day)[:10], str(day)[:10]),
        ).fetchone()
    except sqlite3.OperationalError:
        row = None
    if owns:
        conn.close()
    return dict(row) if row else None


def list_leaves(
    *, employee_ids: list[int] | None = None, from_date: str | None = None, to_date: str | None = None,
    include_cancelled: bool = False,
) -> list[dict]:
    conn = _connect()
    q = """SELECT l.*, e.name AS employee_name, e.department_id
           FROM hrm_leaves l LEFT JOIN employees e ON e.id=l.employee_id WHERE 1=1"""
    params: list = []
    if not include_cancelled:
        q += " AND l.status='Approved'"
    if employee_ids is not None:
        if not employee_ids:
            conn.close()
            return []
        q += f" AND l.employee_id IN ({','.join('?' * len(employee_ids))})"
        params.extend(int(e) for e in employee_ids)
    if from_date:
        q += " AND l.to_date >= ?"
        params.append(str(from_date)[:10])
    if to_date:
        q += " AND l.from_date <= ?"
        params.append(str(to_date)[:10])
    q += " ORDER BY l.from_date DESC, l.id DESC"
    rows = conn.execute(q, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def _leave_marker(leave_id: int) -> str:
    return f"Leave #{int(leave_id)}"


def _assign_leave_backups(
    conn, leave_id: int, employee_id: int, d0: date, d1: date, actor: str,
    *, responsibility_id: int | None = None,
) -> tuple[int, list[str]]:
    q = """SELECT r.*, be.name AS backup_name FROM responsibilities r
           LEFT JOIN employees be ON be.id=r.backup_employee_id
           WHERE r.employee_id=? AND r.active=1 AND IFNULL(r.mandatory,0)=1"""
    params: list = [int(employee_id)]
    if responsibility_id is not None:
        q += " AND r.id=?"
        params.append(int(responsibility_id))
    resps = conn.execute(q, params).fetchall()
    ctx = DueContext(conn)
    created = 0
    no_backup: list[str] = []
    marker = _leave_marker(leave_id)
    for r in resps:
        rd = dict(r)
        if (rd.get("frequency") or "").strip() == "Whenever Required":
            continue
        backup = rd.get("backup_employee_id")
        if not backup or int(backup) == int(employee_id):
            no_backup.append(str(rd.get("title") or ""))
            continue
        cur = d0
        while cur <= d1:
            ds = cur.isoformat()
            if _is_company_working_day(cur, ctx.holidays) and responsibility_due_on(
                rd, ds, ctx, employee_id=int(employee_id)
            ):
                exists = conn.execute(
                    """SELECT id FROM day_reassignment_clones
                       WHERE original_responsibility_id=? AND reassignment_date=?""",
                    (int(rd["id"]), ds),
                ).fetchone()
                if not exists:
                    cur_ins = conn.execute(
                        """INSERT INTO day_reassignment_clones(
                            original_responsibility_id, original_employee_id, assignee_employee_id,
                            reassignment_date, title, status, assigned_by
                        ) VALUES(?,?,?,?,?,'Pending',?)""",
                        (
                            int(rd["id"]),
                            int(employee_id),
                            int(backup),
                            ds,
                            f"{rd['title']} (leave cover)",
                            marker,
                        ),
                    )
                    write_task_audit(
                        "reassignment",
                        int(cur_ins.lastrowid),
                        "leave_backup_assigned",
                        old_value=str(employee_id),
                        new_value=str(backup),
                        actor=actor,
                        notes=f"{marker} day={ds} resp={rd['id']}",
                        conn=conn,
                    )
                    created += 1
            cur += timedelta(days=1)
    return created, no_backup


def create_leave(
    employee_id: int, from_date: str, to_date: str, *, reason: str = "", actor: str = ""
) -> dict:
    try:
        d0 = date.fromisoformat(str(from_date)[:10])
        d1 = date.fromisoformat(str(to_date)[:10])
    except ValueError as e:
        raise ValueError("Leave dates must be YYYY-MM-DD") from e
    if d1 < d0:
        raise ValueError("Leave To Date must be on or after Leave From Date")
    days = (d1 - d0).days + 1
    if days > LEAVE_MAX_DAYS:
        raise ValueError(f"Leave cannot exceed {LEAVE_MAX_DAYS} days")
    conn = _connect()
    try:
        emp = conn.execute("SELECT id FROM employees WHERE id=?", (int(employee_id),)).fetchone()
        if not emp:
            raise ValueError("Employee not found")
        clash = conn.execute(
            """SELECT id, from_date, to_date FROM hrm_leaves
               WHERE employee_id=? AND status='Approved' AND from_date<=? AND to_date>=?""",
            (int(employee_id), d1.isoformat(), d0.isoformat()),
        ).fetchone()
        if clash:
            raise ValueError(
                f"Leave overlaps existing leave {clash['from_date']} → {clash['to_date']}"
            )
        sundays = sum(1 for i in range(days) if (d0 + timedelta(days=i)).weekday() == 6)
        cur = conn.execute(
            """INSERT INTO hrm_leaves(employee_id, from_date, to_date, days, reason, status, created_by)
               VALUES(?,?,?,?,?,'Approved',?)""",
            (int(employee_id), d0.isoformat(), d1.isoformat(), days, reason or "", actor or ""),
        )
        leave_id = int(cur.lastrowid)
        write_task_audit(
            "leave",
            leave_id,
            "created",
            new_value=f"{d0.isoformat()} → {d1.isoformat()} ({days} days incl. {sundays} Sunday)",
            actor=actor,
            notes=reason or "",
            conn=conn,
        )
        clones, no_backup = _assign_leave_backups(conn, leave_id, int(employee_id), d0, d1, actor)
        conn.execute("UPDATE hrm_leaves SET backup_clones=? WHERE id=?", (clones, leave_id))
        conn.commit()
    finally:
        conn.close()
    return {
        "id": leave_id,
        "from_date": d0.isoformat(),
        "to_date": d1.isoformat(),
        "days": days,
        "sundays_included": sundays,
        "backup_assignments": clones,
        "mandatory_without_backup": no_backup,
    }


def sync_leave_backups_for_responsibility(rid: int, *, actor: str = "") -> dict:
    """Keep leave cover in step when a responsibility changes during an approved leave.

    Leave cover used to be computed only when the leave was saved, so marking a responsibility
    Mandatory (or setting/changing its Backup Person) after that left the backup unassigned.
    Remaining leave days (today onward) are re-synced: new cover created, pending cover moved to
    the current backup, and pending cover removed if the item is no longer mandatory/active.
    """
    today = today_ist()
    conn = _connect()
    try:
        r = conn.execute("SELECT * FROM responsibilities WHERE id=?", (int(rid),)).fetchone()
        if not r:
            return {"created": 0, "moved": 0, "removed": 0}
        r = dict(r)
        try:
            leaves = conn.execute(
                """SELECT * FROM hrm_leaves WHERE employee_id=? AND status='Approved' AND to_date>=?""",
                (int(r["employee_id"]), today.isoformat()),
            ).fetchall()
        except sqlite3.OperationalError:
            return {"created": 0, "moved": 0, "removed": 0}
        backup = int(r["backup_employee_id"]) if r.get("backup_employee_id") else None
        covered = (
            int(r.get("active") or 0) == 1
            and int(r.get("mandatory") or 0) == 1
            and backup is not None
            and backup != int(r["employee_id"])
            and (r.get("frequency") or "").strip() != "Whenever Required"
        )
        created = moved = removed = 0
        for lv in leaves:
            marker = _leave_marker(int(lv["id"]))
            start = max(date.fromisoformat(str(lv["from_date"])[:10]), today)
            end = date.fromisoformat(str(lv["to_date"])[:10])
            if not covered:
                removed += conn.execute(
                    """DELETE FROM day_reassignment_clones
                       WHERE original_responsibility_id=? AND assigned_by=? AND status='Pending'
                         AND reassignment_date>=?""",
                    (int(rid), marker, start.isoformat()),
                ).rowcount or 0
                continue
            moved += conn.execute(
                """UPDATE day_reassignment_clones SET assignee_employee_id=?
                   WHERE original_responsibility_id=? AND assigned_by=? AND status='Pending'
                     AND reassignment_date>=? AND assignee_employee_id<>?""",
                (backup, int(rid), marker, start.isoformat(), backup),
            ).rowcount or 0
            n, _ = _assign_leave_backups(
                conn, int(lv["id"]), int(r["employee_id"]), start, end, actor, responsibility_id=int(rid)
            )
            if n:
                conn.execute(
                    "UPDATE hrm_leaves SET backup_clones=IFNULL(backup_clones,0)+? WHERE id=?",
                    (n, int(lv["id"])),
                )
            created += n
        if created or moved or removed:
            write_task_audit(
                "responsibility", int(rid), "leave_cover_synced",
                new_value=f"created={created} moved={moved} removed={removed}", actor=actor, conn=conn,
            )
        conn.commit()
        return {"created": created, "moved": moved, "removed": removed}
    finally:
        conn.close()


def get_leave(leave_id: int) -> dict | None:
    conn = _connect()
    row = conn.execute("SELECT * FROM hrm_leaves WHERE id=?", (int(leave_id),)).fetchone()
    conn.close()
    return dict(row) if row else None


def cancel_leave(leave_id: int, *, actor: str = "") -> bool:
    conn = _connect()
    row = conn.execute(
        "SELECT * FROM hrm_leaves WHERE id=? AND status='Approved'", (int(leave_id),)
    ).fetchone()
    if not row:
        conn.close()
        return False
    today = today_ist().isoformat()
    cur = conn.execute(
        """DELETE FROM day_reassignment_clones
           WHERE assigned_by=? AND status='Pending' AND reassignment_date>=?""",
        (_leave_marker(leave_id), today),
    )
    conn.execute(
        "UPDATE hrm_leaves SET status='Cancelled', cancelled_by=?, cancelled_at=? WHERE id=?",
        (actor or "", _now_iso(), int(leave_id)),
    )
    write_task_audit(
        "leave",
        int(leave_id),
        "cancelled",
        old_value="Approved",
        new_value="Cancelled",
        actor=actor,
        notes=f"Removed {cur.rowcount or 0} future backup assignment(s); owner restored",
        conn=conn,
    )
    conn.commit()
    conn.close()
    return True


def process_leave_restorations(*, as_of: date | None = None, actor: str = "system-leave") -> dict:
    """After a leave ends, backup cover is inactive (clones are per-day); record the restore."""
    day = (as_of or today_ist()).isoformat()
    conn = _connect()
    try:
        rows = conn.execute(
            """SELECT * FROM hrm_leaves
               WHERE status='Approved' AND to_date < ? AND IFNULL(restored_at,'')=''""",
            (day,),
        ).fetchall()
    except sqlite3.OperationalError:
        conn.close()
        return {"ok": True, "restored": 0}
    now = _now_iso()
    for r in rows:
        leftover = conn.execute(
            """DELETE FROM day_reassignment_clones
               WHERE assigned_by=? AND status='Pending' AND reassignment_date>?""",
            (_leave_marker(int(r["id"])), str(r["to_date"])),
        ).rowcount
        conn.execute("UPDATE hrm_leaves SET restored_at=? WHERE id=?", (now, int(r["id"])))
        write_task_audit(
            "leave",
            int(r["id"]),
            "responsibility_restored",
            old_value="backup",
            new_value=str(r["employee_id"]),
            actor=actor,
            notes=f"Leave ended {r['to_date']}; mandatory responsibilities back with owner"
            + (f" (removed {leftover} stray clone(s))" if leftover else ""),
            conn=conn,
        )
    if rows:
        conn.commit()
    conn.close()
    return {"ok": True, "restored": len(rows)}


def run_hrm_automations() -> dict:
    """Scheduler entry: approval auto-closure, hold auto-resume, leave restoration."""
    from ..services import hrm_assignment_workflow as _aw

    backfill = {}
    try:
        backfill = _aw.backfill_assigned_by_employee_ids()
    except Exception:
        backfill = {"ok": False}
    return {
        "approvals": process_approval_auto_closures(),
        "hold": process_task_hold_resume(),
        "leave": process_leave_restorations(),
        "assigned_by_backfill": backfill,
    }

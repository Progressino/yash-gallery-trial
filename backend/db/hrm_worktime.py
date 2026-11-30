"""HRM work time — office sessions, time-slot edits, working hours, free time, DWR range.

All working-time figures come from ``hrm_time_slots`` (see hrm_db time-slot helpers).
Office time is tracked separately in ``hrm_office_sessions`` and never counted as work.
Timestamps are IST-local strings ("YYYY-MM-DD HH:MM:SS") like the rest of HRM.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta

from . import hrm_db as H

DWR_MAX_DAYS = 31
DWR_MAX_DAYS_SINGLE = 93  # one employee: up to ~3 months for month-wise comparison
REPORT_MAX_DAYS = 62


PREV_DAY_APPROVALS_MSG = (
    "Please verify previous-day pending Tasks/Responsibilities before closing Office Time."
)


class OfficeCloseBlocked(Exception):
    def __init__(self, pending: list[dict]):
        self.pending = pending
        self.code = "pending_responsibilities"
        names = ", ".join(p["title"] for p in pending[:8])
        more = f" (+{len(pending) - 8} more)" if len(pending) > 8 else ""
        super().__init__(
            f"Update the status of {len(pending)} pending responsibilit"
            f"{'y' if len(pending) == 1 else 'ies'} before Office Close: {names}{more}"
        )


class OfficeCloseApprovalBlocked(Exception):
    """Verifier/linked person still has previous-day (or older) pending verifications."""

    def __init__(self, pending: list[dict]):
        self.pending = pending
        self.code = "previous_day_approvals"
        super().__init__(PREV_DAY_APPROVALS_MSG)


def _day_bounds(day: str) -> tuple[str, str]:
    d = date.fromisoformat(str(day)[:10])
    return f"{d.isoformat()} 00:00:00", f"{(d + timedelta(days=1)).isoformat()} 00:00:00"


def _date_range(from_date: str, to_date: str, max_days: int) -> list[str]:
    d0 = date.fromisoformat(str(from_date)[:10])
    d1 = date.fromisoformat(str(to_date)[:10])
    if d1 < d0:
        raise ValueError("To date must be on or after From date")
    if (d1 - d0).days + 1 > max_days:
        raise ValueError(f"Date range cannot exceed {max_days} days")
    return [(d0 + timedelta(days=i)).isoformat() for i in range((d1 - d0).days + 1)]


# ── Office sessions ──────────────────────────────────────────────────────────


def get_office_session(employee_id: int, day: str, conn=None) -> dict | None:
    owns = conn is None
    if owns:
        conn = H._connect()
    row = conn.execute(
        "SELECT * FROM hrm_office_sessions WHERE employee_id=? AND work_date=?",
        (int(employee_id), str(day)[:10]),
    ).fetchone()
    if owns:
        conn.close()
    return dict(row) if row else None


def office_start(employee_id: int, *, actor: str = "") -> dict:
    day = H.today_ist().isoformat()
    conn = H._connect()
    try:
        if H.employee_leave_on(employee_id, day, conn):
            raise ValueError("You are on approved leave today")
        existing = get_office_session(employee_id, day, conn)
        if existing and existing.get("office_start"):
            if existing.get("office_close"):
                raise ValueError("Office time is already closed for today")
            raise ValueError("Office time already started")
        now = H._now_iso()
        if existing:
            conn.execute(
                "UPDATE hrm_office_sessions SET office_start=?, started_by=?, updated_at=? WHERE id=?",
                (now, actor or "", now, int(existing["id"])),
            )
        else:
            conn.execute(
                """INSERT INTO hrm_office_sessions(employee_id, work_date, office_start, started_by, updated_at)
                   VALUES(?,?,?,?,?)""",
                (int(employee_id), day, now, actor or "", now),
            )
        H.write_task_audit("office", int(employee_id), "office_start", new_value=now, actor=actor, conn=conn)
        conn.commit()
    finally:
        conn.close()
    return day_time_summary(employee_id, day)


def office_close_pending(employee_id: int, day: str) -> list[dict]:
    """Responsibilities visible in Employee Check that still have no status."""
    snap = H.get_employee_day_check(employee_id, day)
    if not snap:
        return []
    pending: list[dict] = []
    for bucket in ("not_worked", "whenever_required"):
        for i in snap.get(bucket) or []:
            if str(i.get("status") or "Pending") == "Pending":
                pending.append(
                    {"responsibility_id": i.get("responsibility_id"), "title": i.get("title") or "",
                     "frequency": i.get("frequency") or "", "section": bucket}
                )
    for c in snap.get("additional_work") or []:
        if str(c.get("status") or "Pending") == "Pending":
            pending.append(
                {"responsibility_id": c.get("responsibility_id"), "title": c.get("title") or "",
                 "frequency": c.get("frequency") or "", "section": "additional_work"}
            )
    return pending


def office_close_pending_verifications(employee_id: int, *, as_of: str | None = None) -> list[dict]:
    """Pending Tasks/Responsibilities verifications for this verifier/linked person
    whose work date is before today (previous day or older).

    Covers Linked To and approval_employee_id (Verifier) via list_linked_approval_bucket.
    """
    today = str(as_of or H.today_ist().isoformat())[:10]
    out: list[dict] = []
    for it in H.list_linked_approval_bucket(int(employee_id)):
        kind = str(it.get("kind") or "responsibility")
        if kind not in ("responsibility", "one_time"):
            continue
        log_date = str(it.get("log_date") or "")[:10]
        if not log_date or log_date >= today:
            continue
        out.append(
            {
                "kind": kind,
                "title": it.get("title") or "",
                "log_date": log_date,
                "task_log_id": it.get("task_log_id"),
                "task_id": it.get("task_id"),
                "assignee_name": it.get("assignee_name") or "",
                "status": it.get("status") or "",
            }
        )
    return out


def office_close(employee_id: int, *, actor: str = "") -> dict:
    day = H.today_ist().isoformat()
    session = get_office_session(employee_id, day)
    if not session or not session.get("office_start"):
        raise ValueError("Start office time before closing it")
    if session.get("office_close"):
        raise ValueError("Office time is already closed for today")
    # Critical: previous-day (or older) pending verifications for this verifier/linked person
    prior = office_close_pending_verifications(int(employee_id), as_of=day)
    if prior:
        raise OfficeCloseApprovalBlocked(prior)
    pending = office_close_pending(employee_id, day)
    if pending:
        raise OfficeCloseBlocked(pending)
    conn = H._connect()
    try:
        close_ts = H._now_iso()
        paused_resp = 0
        for r in conn.execute(
            """SELECT * FROM task_logs WHERE employee_id=?
               AND IFNULL(started_at,'')!='' AND IFNULL(ended_at,'')='' AND IFNULL(paused_at,'')=''""",
            (int(employee_id),),
        ).fetchall():
            H._pause_task_log_row(
                conn, dict(r), actor=actor or "office-close",
                notes="Auto-paused at Office Close", reason="office_close", at=close_ts,
            )
            paused_resp += 1
        paused_tasks = 0
        for r in conn.execute(
            """SELECT * FROM one_time_tasks WHERE employee_id=? AND active=1
               AND status='In Progress' AND IFNULL(paused_at,'')=''""",
            (int(employee_id),),
        ).fetchall():
            H._pause_one_time_row(
                conn, dict(r), actor=actor or "office-close", reason="office_close",
                notes="Auto-paused at Office Close", at=close_ts,
            )
            paused_tasks += 1
        conn.execute(
            "UPDATE hrm_office_sessions SET office_close=?, closed_by=?, updated_at=? WHERE id=?",
            (close_ts, actor or "", close_ts, int(session["id"])),
        )
        H.write_task_audit(
            "office", int(employee_id), "office_close", new_value=close_ts, actor=actor,
            notes=f"Auto-paused {paused_tasks} one-time task(s), {paused_resp} responsibility timer(s)",
            conn=conn,
        )
        conn.commit()
    finally:
        conn.close()
    out = day_time_summary(employee_id, day)
    out["auto_paused_tasks"] = paused_tasks
    out["auto_paused_responsibilities"] = paused_resp
    return out


# ── Slot math ────────────────────────────────────────────────────────────────


def _slot_net_in_window(slot: dict, w0: str, w1: str, now: str) -> int:
    """Net working seconds of a slot inside [w0, w1) — clipped, break-deducted, legacy-scaled."""
    start = str(slot["started_at"])
    end = str(slot.get("ended_at") or "").strip() or now
    lo, hi = max(start, w0), min(end, w1)
    if hi <= lo:
        return 0
    clipped = H._seconds_between(lo, hi)
    span = H._seconds_between(start, end)
    if slot.get("ended_at") and span > 0:
        stored = int(slot.get("duration_seconds") or 0)
        if 0 <= stored < span:
            clipped = int(clipped * stored / span)
    if str(slot.get("break_mode") or "") == "deduct" and slot.get("ended_at"):
        clipped -= sum(o["overlap_seconds"] for o in H.break_overlaps(lo, hi))
    return max(0, clipped)


def _employee_slots_between(conn, employee_id: int, w0: str, w1: str) -> list[dict]:
    rows = conn.execute(
        """SELECT * FROM hrm_time_slots
           WHERE employee_id=? AND started_at < ?
             AND (IFNULL(ended_at,'')='' OR ended_at > ?)
           ORDER BY started_at, id""",
        (int(employee_id), w1, w0),
    ).fetchall()
    return [dict(r) for r in rows]


def _merge_intervals(intervals: list[tuple[str, str]]) -> list[tuple[str, str]]:
    merged: list[list[str]] = []
    for a, b in sorted(i for i in intervals if i[1] > i[0]):
        if merged and a <= merged[-1][1]:
            if b > merged[-1][1]:
                merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def free_time_gaps(window_start: str, window_end: str, busy: list[tuple[str, str]]) -> list[dict]:
    """Office window minus the union of busy intervals (overlaps never double-counted)."""
    if not window_start or not window_end or window_end <= window_start:
        return []
    clipped = [(max(a, window_start), min(b, window_end)) for a, b in busy]
    gaps: list[dict] = []
    cursor = window_start
    for a, b in _merge_intervals(clipped):
        if a > cursor:
            gaps.append({"start": cursor, "end": a, "seconds": H._seconds_between(cursor, a)})
        cursor = max(cursor, b)
    if cursor < window_end:
        gaps.append({"start": cursor, "end": window_end, "seconds": H._seconds_between(cursor, window_end)})
    for g in gaps:
        g["minutes"] = g["seconds"] // 60
        g["label"] = H._format_duration_hm(g["seconds"])
    return [g for g in gaps if g["seconds"] > 0]


def _slot_interval(slot: dict, now: str) -> tuple[str, str]:
    """Worked span of a slot; legacy rows whose stored duration is shorter than the span end early."""
    start = str(slot["started_at"])
    end = str(slot.get("ended_at") or "").strip() or now
    if slot.get("ended_at"):
        span = H._seconds_between(start, end)
        stored = int(slot.get("duration_seconds") or 0)
        if 0 <= stored < span:
            end = (H._ts(start) + timedelta(seconds=stored)).strftime(H._TS_FMT)
    return start, end


def _break_intervals(w0: str, w1: str) -> list[tuple[str, str]]:
    if not w0 or not w1 or w1 <= w0:
        return []
    out: list[tuple[str, str]] = []
    d, last = H._ts(w0).date(), H._ts(w1).date()
    while d <= last:
        for _name, s, e in H.BREAK_WINDOWS:
            a, b = max(f"{d.isoformat()} {s}", w0), min(f"{d.isoformat()} {e}", w1)
            if b > a:
                out.append((a, b))
        d += timedelta(days=1)
    return out


def _subtract(intervals: list[tuple[str, str]], holes: list[tuple[str, str]]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for a, b in intervals:
        pieces = [(a, b)]
        for h0, h1 in holes:
            nxt = []
            for p0, p1 in pieces:
                if h1 <= p0 or h0 >= p1:
                    nxt.append((p0, p1))
                    continue
                if h0 > p0:
                    nxt.append((p0, h0))
                if h1 < p1:
                    nxt.append((h1, p1))
            pieces = nxt
        out.extend(pieces)
    return out


def _union_seconds(intervals: list[tuple[str, str]]) -> int:
    return sum(H._seconds_between(a, b) for a, b in _merge_intervals(intervals))


def day_time_summary(employee_id: int, day: str, *, conn=None, now: str | None = None) -> dict:
    """Office window, actual working and free time for one date.

    Working = union of slot time (one minute counts once even if two items overlap), inside the
    office window when one exists, so it never exceeds Total Office Time.
    Free = Total Office Time − Actual Working Time. Lunch and tea count as free time when
    nobody worked through them, and as working time when they did.
    """
    owns = conn is None
    if owns:
        conn = H._connect()
    try:
        day = str(day)[:10]
        now = now or H._now_iso()
        d0, d1 = _day_bounds(day)
        session = get_office_session(employee_id, day, conn) or {}
        slots = _employee_slots_between(conn, employee_id, d0, d1)
        leave = H.employee_leave_on(employee_id, day, conn)
    finally:
        if owns:
            conn.close()
    spans = [_slot_interval(s, now) for s in slots]
    o_start = str(session.get("office_start") or "")
    o_close = str(session.get("office_close") or "")
    office_open = bool(o_start and not o_close)
    if o_start:
        if o_close:
            o_end = o_close
        elif day == H.today_ist().isoformat():
            o_end = max(o_start, min(now, d1))
        else:
            o_end = max([o_start, *[min(e, d1) for _, e in spans]])
    else:
        o_end = ""
    office_seconds = H._seconds_between(o_start, o_end) if o_start and o_end else 0
    w0, w1 = (max(o_start, d0), min(o_end, d1)) if o_start else (d0, d1)
    plain: list[tuple[str, str]] = []
    deduct: list[tuple[str, str]] = []
    for s, (a, b) in zip(slots, spans):
        lo, hi = max(a, w0), min(b, w1)
        if hi <= lo:
            continue
        is_deduct = str(s.get("break_mode") or "") == "deduct" and s.get("ended_at")
        (deduct if is_deduct else plain).append((lo, hi))
    # Working excludes lunch/tea when a deduct-mode slot covers them (attested break).
    # Free gaps only cover true idle (no timer). Deducted break overlap is Break Time,
    # not Free Time — so a Responsibility slot is never also listed as a free gap.
    break_holes = _break_intervals(w0, w1)
    busy_for_work = plain + _subtract(deduct, break_holes)
    busy_for_gaps = plain + deduct  # full timer spans, including deduct overlaps
    working = _union_seconds(busy_for_work)
    if office_seconds:
        working = min(working, office_seconds)
    timed_seconds = _union_seconds(
        [(max(a, w0), min(b, w1)) for a, b in busy_for_gaps if min(b, w1) > max(a, w0)]
    )
    if office_seconds:
        timed_seconds = min(timed_seconds, office_seconds)
    break_seconds = max(0, timed_seconds - working)
    gaps = free_time_gaps(o_start, o_end, busy_for_gaps) if office_seconds else []
    free_seconds = (
        max(0, office_seconds - timed_seconds) if office_seconds else sum(g["seconds"] for g in gaps)
    )
    return {
        "employee_id": int(employee_id),
        "work_date": day,
        "office_start": o_start,
        "office_close": o_close,
        "office_open": office_open,
        "office_seconds": office_seconds,
        "office_label": H._format_duration_hm(office_seconds),
        "working_seconds": working,
        "working_label": H._format_duration_hm(working),
        "free_seconds": free_seconds,
        "free_label": H._format_duration_hm(free_seconds),
        "break_seconds": break_seconds,
        "break_label": H._format_duration_hm(break_seconds),
        "free_gaps": gaps,
        "slot_count": len(slots),
        "on_leave": bool(leave),
        "leave_id": (leave or {}).get("id"),
    }


def working_hours_report(employee_ids: list[int], from_date: str, to_date: str) -> dict:
    days = _date_range(from_date, to_date, REPORT_MAX_DAYS)
    conn = H._connect()
    try:
        names = {
            int(r["id"]): dict(r)
            for r in conn.execute(
                f"""SELECT e.id, e.name, d.name AS department_name FROM employees e
                    LEFT JOIN departments d ON d.id=e.department_id
                    WHERE e.id IN ({','.join('?' * len(employee_ids)) or 'NULL'})""",
                [int(e) for e in employee_ids],
            ).fetchall()
        }
        now = H._now_iso()
        rows: list[dict] = []
        per_emp: dict[int, dict] = {}
        for eid in employee_ids:
            for day in days:
                s = day_time_summary(eid, day, conn=conn, now=now)
                if not (s["office_start"] or s["slot_count"] or s["on_leave"]):
                    continue
                emp = names.get(int(eid), {})
                s["employee_name"] = emp.get("name") or ""
                s["department_name"] = emp.get("department_name") or ""
                rows.append(s)
                t = per_emp.setdefault(
                    int(eid),
                    {"employee_id": int(eid), "employee_name": s["employee_name"],
                     "department_name": s["department_name"], "office_seconds": 0,
                     "working_seconds": 0, "free_seconds": 0, "days": 0, "leave_days": 0},
                )
                t["office_seconds"] += s["office_seconds"]
                t["working_seconds"] += s["working_seconds"]
                t["free_seconds"] += s["free_seconds"]
                t["days"] += 1
                t["leave_days"] += 1 if s["on_leave"] else 0
    finally:
        conn.close()
    totals = {
        "office_seconds": sum(t["office_seconds"] for t in per_emp.values()),
        "working_seconds": sum(t["working_seconds"] for t in per_emp.values()),
        "free_seconds": sum(t["free_seconds"] for t in per_emp.values()),
    }
    for t in [*per_emp.values(), totals]:
        for k in ("office", "working", "free"):
            t[f"{k}_label"] = H._format_duration_hm(t[f"{k}_seconds"])
    return {
        "from_date": days[0],
        "to_date": days[-1],
        "rows": rows,
        "employees": sorted(per_emp.values(), key=lambda t: -t["working_seconds"]),
        "totals": totals,
    }


def attendance_report(employee_ids: list[int], from_date: str, to_date: str) -> dict:
    """Daily attendance and time for the Reports tab. Every date in the range is listed."""
    days = _date_range(from_date, to_date, REPORT_MAX_DAYS)
    conn = H._connect()
    try:
        names = {
            int(r["id"]): dict(r)
            for r in conn.execute(
                f"""SELECT e.id, e.name, d.name AS department_name FROM employees e
                    LEFT JOIN departments d ON d.id=e.department_id
                    WHERE e.id IN ({','.join('?' * len(employee_ids)) or 'NULL'})""",
                [int(e) for e in employee_ids],
            ).fetchall()
        }
        holidays = H.holiday_set(conn)
        now = H._now_iso()
        people = []
        for eid in employee_ids:
            day_rows = []
            counts = {"Present": 0, "Absent": 0, "Leave": 0, "Holiday": 0, "Weekoff": 0}
            office = working = free = 0
            most = least = None
            for day in days:
                s = day_time_summary(int(eid), day, conn=conn, now=now)
                d = date.fromisoformat(day)
                if s["on_leave"]:
                    status = "Leave"
                elif day in holidays:
                    status = "Holiday"
                elif d.weekday() == 6:
                    status = "Weekoff"
                elif s["office_start"]:
                    status = "Present"
                else:
                    status = "Absent"
                counts[status] += 1
                office += s["office_seconds"]
                working += s["working_seconds"]
                free += s["free_seconds"]
                if status == "Present":
                    if most is None or s["free_seconds"] > most[1]:
                        most = (day, s["free_seconds"])
                    if least is None or s["free_seconds"] < least[1]:
                        least = (day, s["free_seconds"])
                day_rows.append({
                    "date": day,
                    "status": status,
                    "office_seconds": s["office_seconds"],
                    "working_seconds": s["working_seconds"],
                    "free_seconds": s["free_seconds"],
                    "office_label": s["office_label"],
                    "working_label": s["working_label"],
                    "free_label": s["free_label"],
                })
            present = counts["Present"]
            expected = present * 8 * 3600
            emp = names.get(int(eid), {})
            people.append({
                "employee_id": int(eid),
                "employee_name": emp.get("name") or "",
                "department_name": emp.get("department_name") or "",
                "present_days": present,
                "absent_days": counts["Absent"],
                "leave_days": counts["Leave"],
                "holiday_days": counts["Holiday"],
                "weekoff_days": counts["Weekoff"],
                "total_days": len(days),
                "office_seconds": office,
                "working_seconds": working,
                "free_seconds": free,
                "expected_seconds": expected,
                "gap_seconds": expected - working,
                "productivity_pct": round(working / expected * 100, 2) if expected else None,
                "avg_free_seconds": round(free / present) if present else 0,
                "most_free_day": most[0] if most else "",
                "least_free_day": least[0] if least else "",
                "days": day_rows,
            })
    finally:
        conn.close()
    return {"from_date": days[0], "to_date": days[-1], "employees": people}


# ── Overlap resolution for manual time entries ───────────────────────────────

OVERLAP_MESSAGE = (
    "Selected time slot overlaps an existing Responsibility/Task time slot. "
    "On confirmation, the overlapping duration will be removed from the previous entry"
    " (a timer that is still running is split, and keeps going after this time)."
)


class SlotOverlap(Exception):
    """Manual entry overlaps other slots of the same employee; caller must confirm."""

    def __init__(self, conflicts: list[dict]):
        super().__init__(OVERLAP_MESSAGE)
        self.conflicts = conflicts


def _slot_title(conn, slot: dict) -> str:
    if slot["entity_type"] == H.SLOT_RESP:
        row = conn.execute(
            """SELECT r.title FROM task_logs l JOIN responsibilities r ON r.id=l.responsibility_id
               WHERE l.id=?""",
            (int(slot["entity_id"]),),
        ).fetchone()
    else:
        row = conn.execute("SELECT title FROM one_time_tasks WHERE id=?", (int(slot["entity_id"]),)).fetchone()
    return str(row["title"]) if row and row["title"] else ""


def _set_slot_span(conn, slot: dict, start: str, end: str, actor: str, now: str) -> None:
    span = H._seconds_between(str(slot["started_at"]), str(slot["ended_at"]))
    stored = int(slot.get("duration_seconds") or 0)
    new_span = H._seconds_between(start, end)
    dur = int(new_span * stored / span) if span > 0 and 0 <= stored < span else new_span
    ded = 0
    if str(slot.get("break_mode") or "") == "deduct":
        ded = min(dur, sum(o["overlap_seconds"] for o in H.break_overlaps(start, end)))
    first_edit = not int(slot.get("manual_edited") or 0)
    conn.execute(
        """UPDATE hrm_time_slots
           SET started_at=?, ended_at=?, duration_seconds=?, break_deduct_seconds=?,
               manual_edited=1, edited_by=?, edited_at=?,
               original_started_at=CASE WHEN ?=1 THEN started_at ELSE original_started_at END,
               original_ended_at=CASE WHEN ?=1 THEN IFNULL(ended_at,'') ELSE original_ended_at END
           WHERE id=?""",
        (start, end, dur, ded, actor or "", now, 1 if first_edit else 0, 1 if first_edit else 0, int(slot["id"])),
    )


def _copy_slot(conn, slot: dict) -> int:
    cols = [r[1] for r in conn.execute("PRAGMA table_info(hrm_time_slots)").fetchall() if r[1] not in ("id", "created_at")]
    cur = conn.execute(
        f"INSERT INTO hrm_time_slots({','.join(cols)}) SELECT {','.join(cols)} FROM hrm_time_slots WHERE id=?",
        (int(slot["id"]),),
    )
    return int(cur.lastrowid)


def _parent_timer_is_live(conn, slot: dict, day: str | None = None) -> bool:
    """True when this open slot belongs to a timer that is still running.

    Do not use the report/check ``day`` here. Loading Daily Working Report for an
    older date must not treat today's Active timer as stale and pause it.
    """
    del day  # kept for callers; liveness is about the parent timer, not the viewed day
    if slot["entity_type"] == H.SLOT_RESP:
        row = conn.execute(
            "SELECT started_at, paused_at, ended_at FROM task_logs WHERE id=?",
            (int(slot["entity_id"]),),
        ).fetchone()
        if not row or not str(row["started_at"] or "").strip():
            return False
        if str(row["paused_at"] or "").strip() or str(row["ended_at"] or "").strip():
            return False
        return True
    row = conn.execute(
        "SELECT status, paused_at, started_at FROM one_time_tasks WHERE id=?",
        (int(slot["entity_id"]),),
    ).fetchone()
    if not row or str(row["paused_at"] or "").strip():
        return False
    if not str(row["started_at"] or "").strip():
        return False
    return str(row["status"] or "") == "In Progress"


def _pause_parent_without_open_slot(conn, slot: dict, at: str) -> None:
    et, eid = str(slot["entity_type"]), int(slot["entity_id"])
    still = conn.execute(
        """SELECT 1 FROM hrm_time_slots
           WHERE entity_type=? AND entity_id=? AND IFNULL(ended_at,'')='' LIMIT 1""",
        (et, eid),
    ).fetchone()
    if still:
        return
    if et == H.SLOT_RESP:
        row = conn.execute(
            "SELECT started_at, paused_at, ended_at FROM task_logs WHERE id=?", (eid,)
        ).fetchone()
        if (
            row
            and str(row["started_at"] or "").strip()
            and not str(row["paused_at"] or "").strip()
            and not str(row["ended_at"] or "").strip()
        ):
            conn.execute("UPDATE task_logs SET paused_at=? WHERE id=?", (at, eid))
        return
    row = conn.execute(
        "SELECT status, paused_at FROM one_time_tasks WHERE id=?", (eid,)
    ).fetchone()
    if row and str(row["status"] or "") == "In Progress" and not str(row["paused_at"] or "").strip():
        conn.execute(
            "UPDATE one_time_tasks SET paused_at=?, session_started_at='' WHERE id=?",
            (at, eid),
        )


def _retire_stale_open_slot(conn, slot: dict, at: str) -> None:
    """Close a leftover open slot that is not a live timer. Recorded time stays 0."""
    start = str(slot["started_at"])
    conn.execute(
        """UPDATE hrm_time_slots
           SET ended_at=?, duration_seconds=0, end_reason='stale_open'
           WHERE id=? AND IFNULL(ended_at,'')=''""",
        (start, int(slot["id"])),
    )
    _pause_parent_without_open_slot(conn, slot, at or start)


def retire_stale_open_slots_for_employee(conn, employee_id: int, *, day: str, actor: str = "") -> int:
    """Close open slots that are not a timer still running on ``day``. Returns how many closed."""
    rows = conn.execute(
        """SELECT * FROM hrm_time_slots
           WHERE employee_id=? AND IFNULL(ended_at,'')=''""",
        (int(employee_id),),
    ).fetchall()
    n = 0
    at = H._now_iso()
    for raw in rows:
        slot = dict(raw)
        if _parent_timer_is_live(conn, slot, day):
            continue
        _retire_stale_open_slot(conn, slot, str(slot["started_at"]) or at)
        H.write_task_audit(
            "time_slot", int(slot["id"]), "stale_open_closed",
            old_value=f"{slot['started_at']} → running", new_value=str(slot["started_at"]),
            actor=actor or "system", notes="Leftover timer was not still running", conn=conn,
        )
        n += 1
    return n


def resolve_slot_overlaps(
    conn,
    employee_id: int,
    start: str,
    end: str,
    *,
    exclude_slot_id: int | None = None,
    exclude_entity: tuple[str, int] | None = None,
    resolve: bool = False,
    actor: str = "",
) -> set[tuple[str, int]] | str:
    """Make [start, end) exclusive to the new entry: one minute counts for one item only.

    Leftover open slots from earlier days (or timers that are already paused / missed) are
    closed first — they are not a timer that is still running. A timer that really is running
    on this day is split on confirmation, and keeps running after the new entry.
    Without ``resolve`` an overlap raises SlotOverlap (UI asks Yes/No). With it, older slots are
    trimmed, split (notes carried to both parts) or removed when fully covered.
    """
    if not start or not end or end <= start:
        return set()
    day = str(start)[:10]
    if retire_stale_open_slots_for_employee(conn, employee_id, day=day, actor=actor):
        conn.commit()
    others = [
        s for s in _employee_slots_between(conn, employee_id, start, end)
        if int(s["id"]) != int(exclude_slot_id or 0)
        and (str(s["entity_type"]), int(s["entity_id"])) != exclude_entity
    ]
    if not others:
        return set()
    now = H._now_iso()
    if not resolve:
        raise SlotOverlap([
            {
                "slot_id": int(s["id"]),
                "entity_type": s["entity_type"],
                "title": _slot_title(conn, s),
                "started_at": s["started_at"],
                "ended_at": s["ended_at"],
                "running": not str(s.get("ended_at") or "").strip(),
            }
            for s in others
        ])
    touched: set[tuple[str, int]] = set()
    for s in others:
        a = str(s["started_at"])
        raw_end = str(s.get("ended_at") or "").strip()
        open_slot = not raw_end
        b = now if open_slot else raw_end
        old = f"{a} → {raw_end or 'running'}"
        if open_slot:
            if a >= end or b <= start:
                continue
            if a < start:
                _set_slot_span(conn, s, a, start, actor, now)
                action, new = "overlap_trimmed", f"{a} → {start}"
                if end < now:
                    tail_id = _copy_slot(conn, s)
                    conn.execute(
                        """UPDATE hrm_time_slots
                           SET started_at=?, ended_at='', duration_seconds=0, break_deduct_seconds=0,
                               end_reason=''
                           WHERE id=?""",
                        (end, tail_id),
                    )
                    action, new = "overlap_split", f"{a} → {start} + {end} → running"
            elif end < now:
                conn.execute(
                    """UPDATE hrm_time_slots
                       SET started_at=?, duration_seconds=0, end_reason=''
                       WHERE id=?""",
                    (end, int(s["id"])),
                )
                action, new = "overlap_trimmed", f"{end} → running"
            else:
                conn.execute("DELETE FROM hrm_time_slots WHERE id=?", (int(s["id"]),))
                action, new = "overlap_removed", ""
            _pause_parent_without_open_slot(conn, s, now)
        elif a >= start and b <= end:
            conn.execute("DELETE FROM hrm_time_slots WHERE id=?", (int(s["id"]),))
            action, new = "overlap_removed", ""
        elif a < start and b > end:
            tail_id = _copy_slot(conn, s)
            _set_slot_span(conn, s, a, start, actor, now)
            tail = dict(conn.execute("SELECT * FROM hrm_time_slots WHERE id=?", (tail_id,)).fetchone())
            _set_slot_span(conn, tail, end, b, actor, now)
            action, new = "overlap_split", f"{a} → {start} + {end} → {b}"
        elif a < start:
            _set_slot_span(conn, s, a, start, actor, now)
            action, new = "overlap_trimmed", f"{a} → {start}"
        else:
            _set_slot_span(conn, s, end, b, actor, now)
            action, new = "overlap_trimmed", f"{end} → {b}"
        H.write_task_audit(
            "time_slot", int(s["id"]), action, old_value=old, new_value=new, actor=actor,
            notes=f"Overlap moved to manual entry {start} → {end}", conn=conn,
        )
        touched.add((str(s["entity_type"]), int(s["entity_id"])))
    return touched


def _sync_touched(conn, touched: set[tuple[str, int]]) -> None:
    for etype, eid in touched:
        if H._recompute_entity_totals(conn, etype, eid) is None:
            if etype == H.SLOT_RESP:
                conn.execute("UPDATE task_logs SET active_seconds=0, duration_minutes=0 WHERE id=?", (eid,))
            else:
                conn.execute("UPDATE one_time_tasks SET active_seconds=0, duration_minutes=0 WHERE id=?", (eid,))
        else:
            _sync_parent_after_slot_change(conn, etype, eid)


# ── Time-slot manual edit / notes / add ──────────────────────────────────────


def get_slot(slot_id: int) -> dict | None:
    conn = H._connect()
    row = conn.execute("SELECT * FROM hrm_time_slots WHERE id=?", (int(slot_id),)).fetchone()
    conn.close()
    return dict(row) if row else None


def _entity_time_locked(conn, entity_type: str, entity_id: int) -> bool:
    if entity_type == H.SLOT_RESP:
        row = conn.execute("SELECT status FROM task_logs WHERE id=?", (int(entity_id),)).fetchone()
        return bool(row) and str(row["status"] or "Pending").strip() not in ("Pending", "")
    row = conn.execute("SELECT status FROM one_time_tasks WHERE id=?", (int(entity_id),)).fetchone()
    return bool(row) and str(row["status"] or "") in ("Done", "Approved")


def _sync_parent_after_slot_change(conn, entity_type: str, entity_id: int) -> None:
    H._recompute_entity_totals(conn, entity_type, entity_id)
    if entity_type != H.SLOT_RESP:
        return
    agg = conn.execute(
        """SELECT MIN(started_at) AS s, MAX(CASE WHEN IFNULL(ended_at,'')='' THEN NULL ELSE ended_at END) AS e,
                  SUM(CASE WHEN IFNULL(ended_at,'')='' THEN 1 ELSE 0 END) AS open_n
           FROM hrm_time_slots WHERE entity_type=? AND entity_id=?""",
        (entity_type, int(entity_id)),
    ).fetchone()
    log = conn.execute("SELECT ended_at FROM task_logs WHERE id=?", (int(entity_id),)).fetchone()
    if not agg or not log:
        return
    if agg["s"]:
        conn.execute("UPDATE task_logs SET started_at=? WHERE id=?", (agg["s"], int(entity_id)))
    if str(log["ended_at"] or "").strip() and agg["e"] and not int(agg["open_n"] or 0):
        conn.execute("UPDATE task_logs SET ended_at=? WHERE id=?", (agg["e"], int(entity_id)))


def _clock_on(value: str, base: str) -> str:
    """Accept 'HH:MM' (anchored to base's date) or a full 'YYYY-MM-DD HH:MM[:SS]'."""
    raw = str(value or "").strip()
    if len(raw) <= 8 and ":" in raw:
        raw = f"{str(base)[:10]} {raw}"
    return H._parse_clock(raw)


def edit_time_slot(
    slot_id: int,
    *,
    started_at: str | None = None,
    ended_at: str | None = None,
    notes: str | None = None,
    actor: str = "",
    allow_override: bool = False,
    resolve_overlap: bool = False,
) -> dict | str:
    conn = H._connect()
    try:
        row = conn.execute("SELECT * FROM hrm_time_slots WHERE id=?", (int(slot_id),)).fetchone()
        if not row:
            return "not_found"
        slot = dict(row)
        is_open = not str(slot.get("ended_at") or "").strip()
        try:
            new_start = (
                _clock_on(started_at, slot["started_at"]) if started_at not in (None, "") else str(slot["started_at"])
            )
            new_end = (
                _clock_on(ended_at, slot.get("ended_at") or new_start)
                if ended_at not in (None, "") else str(slot.get("ended_at") or "")
            )
        except ValueError:
            return "invalid_time"
        times_changed = new_start != str(slot["started_at"]) or new_end != str(slot.get("ended_at") or "")
        now = H._now_iso()
        if times_changed:
            if is_open and new_end:
                return "slot_open"
            if not allow_override and _entity_time_locked(conn, slot["entity_type"], int(slot["entity_id"])):
                return "status_locked"
            if new_end and new_end < new_start:
                return "invalid_range"
            limit = (H._ts(now) + timedelta(minutes=1)).strftime(H._TS_FMT)
            if new_start > limit or (new_end and new_end > limit):
                return "future_time"
            touched = resolve_slot_overlaps(
                conn, int(slot["employee_id"]), new_start, new_end,
                exclude_slot_id=int(slot_id), resolve=resolve_overlap, actor=actor,
            )
            if isinstance(touched, str):
                return touched
            first_edit = not int(slot.get("manual_edited") or 0)
            dur = H._seconds_between(new_start, new_end) if new_end else 0
            ded = int(slot.get("break_deduct_seconds") or 0)
            if str(slot.get("break_mode") or "") == "deduct" and new_end:
                ded = min(dur, sum(o["overlap_seconds"] for o in H.break_overlaps(new_start, new_end)))
            conn.execute(
                """UPDATE hrm_time_slots
                   SET started_at=?, ended_at=?, duration_seconds=?, break_deduct_seconds=?,
                       manual_edited=1, edited_by=?, edited_at=?,
                       original_started_at=CASE WHEN ?=1 THEN started_at ELSE original_started_at END,
                       original_ended_at=CASE WHEN ?=1 THEN IFNULL(ended_at,'') ELSE original_ended_at END
                   WHERE id=?""",
                (new_start, new_end, dur, ded, actor or "", now,
                 1 if first_edit else 0, 1 if first_edit else 0, int(slot_id)),
            )
            H.write_task_audit(
                "time_slot",
                int(slot_id),
                "manual_edit",
                old_value=f"{slot['started_at']} → {slot.get('ended_at') or ''}",
                new_value=f"{new_start} → {new_end}",
                actor=actor,
                notes=f"{slot['entity_type']}#{slot['entity_id']}",
                conn=conn,
            )
            _sync_parent_after_slot_change(conn, slot["entity_type"], int(slot["entity_id"]))
            _sync_touched(conn, touched)
        if notes is not None and str(notes) != str(slot.get("notes") or ""):
            conn.execute("UPDATE hrm_time_slots SET notes=? WHERE id=?", (str(notes)[:2000], int(slot_id)))
            H.write_task_audit(
                "time_slot",
                int(slot_id),
                "notes",
                old_value=str(slot.get("notes") or ""),
                new_value=str(notes)[:2000],
                actor=actor,
                conn=conn,
            )
        conn.commit()
        out = conn.execute("SELECT * FROM hrm_time_slots WHERE id=?", (int(slot_id),)).fetchone()
        return H._slot_view(dict(out))
    finally:
        conn.close()


def add_manual_slot(
    *,
    entity_type: str,
    entity_id: int | None = None,
    responsibility_id: int | None = None,
    log_date: str | None = None,
    started_at: str,
    ended_at: str,
    notes: str = "",
    actor: str = "",
    allow_override: bool = False,
    resolve_overlap: bool = False,
) -> dict | str:
    if entity_type not in H.SLOT_ENTITY_TYPES:
        return "invalid_entity"
    try:
        start = H._parse_clock(started_at)
        end = H._parse_clock(ended_at)
    except ValueError:
        return "invalid_time"
    if not start or not end:
        return "missing_time"
    if end < start:
        return "invalid_range"
    now = H._now_iso()
    if end > (H._ts(now) + timedelta(minutes=1)).strftime(H._TS_FMT):
        return "future_time"
    conn = H._connect()
    try:
        if entity_type == H.SLOT_RESP:
            owner = H._responsibility_owner(conn, int(responsibility_id or 0))
            if not owner:
                return "not_found"
            day = str(log_date or start[:10])[:10]
            emp_id = H._timer_employee_id(conn, int(responsibility_id), day)
            log = H._ensure_task_log_row(conn, int(responsibility_id), emp_id, day)
            eid, rid = int(log["id"]), int(responsibility_id)
        else:
            t = conn.execute(
                "SELECT id, employee_id FROM one_time_tasks WHERE id=? AND active=1", (int(entity_id or 0),)
            ).fetchone()
            if not t:
                return "not_found"
            eid, emp_id, rid, day = int(t["id"]), int(t["employee_id"]), None, start[:10]
        if not allow_override and _entity_time_locked(conn, entity_type, eid):
            return "status_locked"
        touched = resolve_slot_overlaps(conn, emp_id, start, end, resolve=resolve_overlap, actor=actor)
        if isinstance(touched, str):
            return touched
        sid = H._insert_closed_slot(
            conn, entity_type=entity_type, entity_id=eid, employee_id=emp_id, log_date=day,
            started_at=start, ended_at=end, responsibility_id=rid, source="manual",
            manual=True, notes=notes, actor=actor,
        )
        conn.execute(
            "UPDATE hrm_time_slots SET original_started_at='', original_ended_at='' WHERE id=?", (sid,)
        )
        if entity_type == H.SLOT_RESP:
            log_row = conn.execute("SELECT started_at FROM task_logs WHERE id=?", (eid,)).fetchone()
            if log_row and not str(log_row["started_at"] or "").strip():
                conn.execute(
                    "UPDATE task_logs SET started_at=?, ended_at=?, paused_at='' WHERE id=?",
                    (start, end, eid),
                )
        H.write_task_audit(
            "time_slot", sid, "manual_add", new_value=f"{start} → {end}", actor=actor,
            notes=f"{entity_type}#{eid}", conn=conn,
        )
        _sync_parent_after_slot_change(conn, entity_type, eid)
        _sync_touched(conn, touched - {(entity_type, eid)})
        conn.commit()
        out = conn.execute("SELECT * FROM hrm_time_slots WHERE id=?", (sid,)).fetchone()
        return H._slot_view(dict(out))
    finally:
        conn.close()


def slot_audit(slot_id: int) -> list[dict]:
    conn = H._connect()
    rows = conn.execute(
        "SELECT * FROM hrm_task_audit WHERE entity_type='time_slot' AND entity_id=? ORDER BY id",
        (int(slot_id),),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ── Daily Working Report (date / range) ──────────────────────────────────────


def _day_slot_views(employee_id: int, d0: str, d1: str, now: str) -> tuple[dict[int, list[dict]], dict[int, list[dict]]]:
    """Slots intersecting [d0, d1) grouped by entity, each with its in-day net seconds.

    Returns (responsibility slots by task_log id, one-time slots by task id).
    """
    conn = H._connect()
    try:
        raw = _employee_slots_between(conn, employee_id, d0, d1)
    finally:
        conn.close()
    resp: dict[int, list[dict]] = {}
    ot: dict[int, list[dict]] = {}
    for s in raw:
        secs = _slot_net_in_window(s, d0, d1, now)
        v = H._slot_view(s, now)
        v["day_net_seconds"] = secs
        v["day_duration_label"] = H._format_duration_hm(secs)
        v["crosses_day"] = str(s["started_at"]) < d0 or (str(s.get("ended_at") or "") or now) > d1
        bucket = resp if s["entity_type"] == H.SLOT_RESP else ot
        bucket.setdefault(int(s["entity_id"]), []).append(v)
    return resp, ot


def _one_time_rows_for_slots(by_task: dict[int, list[dict]]) -> list[tuple[dict, list[dict]]]:
    if not by_task:
        return []
    ids = list(by_task)
    conn = H._connect()
    try:
        tasks = conn.execute(
            f"""SELECT t.*, le.name AS linked_to_employee_name FROM one_time_tasks t
                LEFT JOIN employees le ON le.id=t.linked_to_employee_id
                WHERE t.id IN ({','.join('?' * len(ids))})""",
            ids,
        ).fetchall()
    finally:
        conn.close()
    out = []
    for t in tasks:
        td = H._one_time_task_row(t)
        td["linked_to_employee_name"] = t["linked_to_employee_name"] or ""
        out.append((td, by_task.get(int(t["id"]), [])))
    return out


def _carried_resp_rows(by_log: dict[int, list[dict]]) -> list[tuple[dict, list[dict]]]:
    """Responsibility logs of another date whose time was worked on this date."""
    if not by_log:
        return []
    ids = list(by_log)
    conn = H._connect()
    try:
        logs = conn.execute(
            f"""SELECT l.id, l.responsibility_id, l.log_date, l.status, l.remarks,
                       COALESCE(l.approval_status,'') AS approval_status,
                       COALESCE(l.hod_edited,0) AS hod_edited,
                       COALESCE(l.hod_original_status,'') AS hod_original_status,
                       COALESCE(l.hod_edited_by,'') AS hod_edited_by,
                       COALESCE(l.hod_edited_role,'') AS hod_edited_role,
                       COALESCE(l.hod_edited_at,'') AS hod_edited_at,
                       COALESCE(l.hod_edit_count,0) AS hod_edit_count,
                       r.title, r.frequency, r.linked_to_employee_id, le.name AS linked_to_employee_name
                FROM task_logs l
                JOIN responsibilities r ON r.id=l.responsibility_id
                LEFT JOIN employees le ON le.id=r.linked_to_employee_id
                WHERE l.id IN ({','.join('?' * len(ids))})""",
            ids,
        ).fetchall()
    finally:
        conn.close()
    return [(dict(l), by_log.get(int(l["id"]), [])) for l in logs]


def _hod_fields(src: dict) -> dict:
    return {
        "hod_edited": bool(int(src.get("hod_edited") or 0)),
        "hod_edit_count": int(src.get("hod_edit_count") or 0),
        "hod_original_status": src.get("hod_original_status") or "",
        "hod_edited_by": src.get("hod_edited_by") or "",
        "hod_edited_role": src.get("hod_edited_role") or "",
        "hod_edited_at": src.get("hod_edited_at") or "",
    }


def _slot_span(day_slots: list[dict]) -> tuple[str, str]:
    if not day_slots:
        return "", ""
    return str(day_slots[0]["started_at"]), str(day_slots[-1].get("ended_at") or "")


def _user_updated(item: dict) -> bool:
    by = str(item.get("marked_by") or "").lower()
    marked = str(item.get("status") or "Pending") not in ("Pending", "", "Reassigned") and not by.startswith("system")
    return marked or bool(item.get("time_slots"))


def list_dwr_report(*, employee_ids: list[int], from_date: str, to_date: str) -> dict:
    days = _date_range(from_date, to_date, DWR_MAX_DAYS_SINGLE if len(employee_ids) == 1 else DWR_MAX_DAYS)
    now = H._now_iso()
    rows: list[dict] = []
    leave_rows: list[dict] = []
    for eid in employee_ids:
        for day in days:
            leave = H.employee_leave_on(eid, day)
            if leave:
                conn = H._connect()
                emp = conn.execute(
                    """SELECT e.name, d.name AS department_name FROM employees e
                       LEFT JOIN departments d ON d.id=e.department_id WHERE e.id=?""",
                    (int(eid),),
                ).fetchone()
                conn.close()
                leave_rows.append(
                    {
                        "row_type": "leave",
                        "employee_id": int(eid),
                        "employee_name": (emp["name"] if emp else "") or "",
                        "department_name": (emp["department_name"] if emp else "") or "",
                        "check_date": day,
                        "title": "Leave",
                        "status": "Leave",
                        "leave_id": leave["id"],
                        "leave_from": leave["from_date"],
                        "leave_to": leave["to_date"],
                        "duration_seconds": 0,
                        "duration_minutes": 0,
                        "slots": [],
                    }
                )
                continue
            snap = H.get_employee_day_check(eid, day)
            if not snap:
                continue
            emp = snap.get("employee") or {}
            resp_items = [
                *(snap.get("worked_on") or []),
                *(snap.get("not_worked") or []),
                *(snap.get("other") or []),
                *[i for i in (snap.get("whenever_required") or []) if _user_updated(i)],
            ]
            d0, d1 = _day_bounds(day)
            resp_slots_by_log, ot_slots_by_task = _day_slot_views(int(eid), d0, d1, now)
            ot_items = _one_time_rows_for_slots(ot_slots_by_task)
            clone_items = [
                c for c in (snap.get("additional_work") or [])
                if str(c.get("status") or "Pending") != "Pending"
            ]
            snap_log_ids = {int(i["task_log_id"]) for i in resp_items if i.get("task_log_id")}
            carried = _carried_resp_rows(
                {lid: v for lid, v in resp_slots_by_log.items() if lid not in snap_log_ids}
            )
            updated = (
                any(_user_updated(i) for i in resp_items) or bool(ot_items) or bool(clone_items) or bool(carried)
            )
            if not updated:
                continue
            base = {
                "employee_id": int(eid),
                "employee_name": emp.get("name") or "",
                "department_name": emp.get("department_name") or "",
                "check_date": day,
            }
            for i in resp_items:
                lid = int(i["task_log_id"]) if i.get("task_log_id") else None
                slots = resp_slots_by_log.get(lid, []) if lid else []
                if i.get("time_slots"):
                    # Only time actually worked within this calendar date counts
                    secs = sum(int(s["day_net_seconds"]) for s in slots)
                else:
                    secs = int(i.get("active_seconds") or 0)  # legacy rows without slots
                linked = i.get("linked_to_employee_name") or ""
                s0, s1 = _slot_span(slots)
                rows.append(
                    {
                        **base,
                        "row_type": "responsibility",
                        "responsibility_id": i.get("responsibility_id"),
                        "task_log_id": i.get("task_log_id"),
                        "log_date": day,
                        "title": i.get("title"),
                        "frequency": i.get("frequency"),
                        "status": i.get("status"),
                        "approval_status": i.get("approval_status") or "",
                        "auto_approved": (i.get("approval_status") or "") == "Auto-Approved",
                        "timer_status": i.get("timer_status") or "Not Started",
                        "started_at": s0 or (i.get("started_at") or "" if not i.get("time_slots") else ""),
                        "ended_at": s1 or (i.get("ended_at") or "" if not i.get("time_slots") else ""),
                        "duration_seconds": secs,
                        "duration_minutes": secs // 60,
                        "duration_label": H._format_duration_hm(secs),
                        "linked_to_employee_id": i.get("linked_to_employee_id"),
                        "linked_to_employee_name": linked,
                        "linked_person": linked or "Self-complete",
                        "remarks": i.get("remarks") or "",
                        "slots": slots,
                        "has_manual_slots": any(int(s.get("manual_edited") or 0) for s in slots),
                        **_hod_fields(i),
                    }
                )
            for log, slots in carried:
                secs = sum(int(s["day_net_seconds"]) for s in slots)
                linked = log.get("linked_to_employee_name") or ""
                s0, s1 = _slot_span(slots)
                rows.append(
                    {
                        **base,
                        "row_type": "responsibility",
                        "responsibility_id": log.get("responsibility_id"),
                        "task_log_id": log.get("id"),
                        "log_date": log.get("log_date") or "",
                        "carried_from_date": log.get("log_date") or "",
                        "title": log.get("title"),
                        "frequency": log.get("frequency"),
                        "status": log.get("status") or "Pending",
                        "approval_status": log.get("approval_status") or "",
                        "auto_approved": (log.get("approval_status") or "") == "Auto-Approved",
                        "timer_status": "",
                        "started_at": s0,
                        "ended_at": s1,
                        "duration_seconds": secs,
                        "duration_minutes": secs // 60,
                        "duration_label": H._format_duration_hm(secs),
                        "linked_to_employee_id": log.get("linked_to_employee_id"),
                        "linked_to_employee_name": linked,
                        "linked_person": linked or "Self-complete",
                        "remarks": log.get("remarks") or "",
                        "slots": slots,
                        "has_manual_slots": any(int(s.get("manual_edited") or 0) for s in slots),
                        **_hod_fields(log),
                    }
                )
            for c in clone_items:
                rows.append(
                    {
                        **base,
                        "row_type": "backup_cover",
                        "responsibility_id": c.get("responsibility_id"),
                        "title": c.get("title"),
                        "frequency": c.get("frequency"),
                        "status": c.get("status"),
                        "approval_status": "",
                        "auto_approved": False,
                        "timer_status": "",
                        "started_at": "",
                        "ended_at": "",
                        "duration_seconds": 0,
                        "duration_minutes": 0,
                        "duration_label": H._format_duration_hm(0),
                        "linked_person": f"Cover for {c.get('original_employee_name') or ''}",
                        "remarks": c.get("remarks") or "",
                        "slots": [],
                        "has_manual_slots": False,
                    }
                )
            for t, day_slots in ot_items:
                secs = sum(int(s["day_net_seconds"]) for s in day_slots)
                linked = t.get("linked_to_employee_name") or ""
                rows.append(
                    {
                        **base,
                        "row_type": "one_time",
                        "task_id": t.get("id"),
                        "title": t.get("title"),
                        "frequency": "One-time",
                        "status": t.get("status"),
                        "approval_status": "Auto-Approved" if int(t.get("auto_approved") or 0) else (
                            "Approved" if t.get("status") == "Approved" else ""
                        ),
                        "auto_approved": bool(int(t.get("auto_approved") or 0)),
                        "timer_status": t.get("timer_status") or "",
                        "started_at": day_slots[0]["started_at"],
                        "ended_at": day_slots[-1].get("ended_at") or "",
                        "duration_seconds": secs,
                        "duration_minutes": secs // 60,
                        "duration_label": H._format_duration_hm(secs),
                        "linked_to_employee_id": t.get("linked_to_employee_id"),
                        "linked_to_employee_name": linked,
                        "linked_person": linked or (t.get("assigned_by") or ""),
                        "remarks": t.get("completion_notes") or "",
                        "slots": day_slots,
                        "has_manual_slots": any(int(s.get("manual_edited") or 0) for s in day_slots),
                    }
                )
    rows.sort(key=lambda r: (-int(r.get("duration_seconds") or 0), r.get("check_date") or "",
                             r.get("employee_name") or "", str(r.get("title") or "")))
    return {
        "from_date": days[0],
        "to_date": days[-1],
        "check_date": days[0],
        "rows": rows,
        "leave_rows": sorted(leave_rows, key=lambda r: (r["check_date"], r["employee_name"])),
        "total_seconds": sum(int(r.get("duration_seconds") or 0) for r in rows),
    }

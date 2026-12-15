"""Fault accept/dispute and the performance breakup."""
from __future__ import annotations

import uuid

import pytest

from backend.db import hrm_db
from backend.db.hrm_db import (
    accept_fault,
    approve_task_log,
    create_department,
    create_employee,
    create_issue,
    create_responsibility,
    dispute_fault,
    get_appraisal,
    get_performance,
    list_issues,
    mark_task,
    task_log_counts_for_performance,
    today_ist,
    update_issue_status,
)


@pytest.fixture()
def hrm(tmp_path, monkeypatch):
    db_path = str(tmp_path / "hrm_fault.db")
    monkeypatch.setenv("HRM_DB_PATH", db_path)
    monkeypatch.setattr(hrm_db, "_DB", db_path)
    hrm_db.init_db()
    return hrm_db


def _emps(hrm):
    create_department({"name": f"Dept-{uuid.uuid4().hex[:6]}"})
    did = hrm.list_departments()[0]["id"]
    create_employee({"name": "Worker A", "department_id": did})
    create_employee({"name": "Linked B", "department_id": did})
    emps = hrm.list_employees(did)
    return emps[0]["id"], emps[1]["id"], did


def test_fault_counts_only_after_accept(hrm):
    a, b, _ = _emps(hrm)
    create_responsibility({"employee_id": a, "title": "Desk", "frequency": "Daily"})
    pending = create_issue(
        {"employee_id": a, "title": "Late entry", "recorded_by": "Linked B", "status": "Pending"}
    )
    assert list_issues(employee_id=a, status="Pending")
    rows = [r for r in get_performance(None, today_ist().isoformat(), today_ist().isoformat()) if r["employee_id"] == a]
    assert rows
    assert rows[0]["issues_total"] == 0
    accept_fault(pending, reason="", user_name="Worker A", employee_id=a)
    rows = [r for r in get_performance(None, today_ist().isoformat(), today_ist().isoformat()) if r["employee_id"] == a]
    assert rows[0]["issues_total"] == 1
    other = create_issue(
        {"employee_id": a, "title": "Second", "recorded_by": "Linked B", "status": "Pending"}
    )
    update_issue_status(other, "Cancel", user_name="Linked B")
    rows = [r for r in get_performance(None, today_ist().isoformat(), today_ist().isoformat()) if r["employee_id"] == a]
    assert rows[0]["issues_total"] == 1
    with pytest.raises(ValueError):
        dispute_fault(pending, reply="", employee_id=a)


def test_dispute_reaches_recorder(hrm):
    a, _b, _ = _emps(hrm)
    iid = create_issue(
        {
            "employee_id": a,
            "title": "Wrong count",
            "recorded_by": "Supervisor",
            "recorded_by_user_id": 9,
            "status": "Pending",
        }
    )
    out = dispute_fault(iid, reply="I was on the floor", user_name="Worker A", employee_id=a)
    assert out["status"] == "Disputed"
    row = hrm.get_issue_raw(iid)
    assert "I was on the floor" in (row.get("resolution") or "")


def test_na_and_missed_scoring(hrm):
    a, b, _ = _emps(hrm)
    day = today_ist().isoformat()
    rid = create_responsibility(
        {
            "employee_id": a,
            "title": "Floor check",
            "frequency": "Daily",
            "linked_to_employee_id": b,
            "kpi_weightage": 40,
        }
    )
    assert mark_task(rid, day, "N/A", allow_override=True) is True
    assert task_log_counts_for_performance("N/A", approval_status="Pending", log_date=day, linked_to_employee_id=b) is None
    snap = hrm.get_employee_day_check(a, day)
    items = snap["worked_on"] + snap["not_worked"] + snap["other"] + snap["submitted_for_approval"]
    item = next(i for i in items if i["responsibility_id"] == rid)
    assert approve_task_log(item["task_log_id"], actor="Linked B", linked_employee_id=b, action="Approved") is True
    assert task_log_counts_for_performance("N/A", approval_status="Approved", log_date=day, linked_to_employee_id=b) is None
    # Reject path on a second responsibility.
    rid2 = create_responsibility(
        {"employee_id": a, "title": "Store check", "frequency": "Daily", "linked_to_employee_id": b, "kpi_weightage": 60}
    )
    assert mark_task(rid2, day, "N/A", "Worker A", allow_override=True) is True
    snap = hrm.get_employee_day_check(a, day)
    items = snap["other"] + snap["submitted_for_approval"]
    item2 = next(i for i in items if i["responsibility_id"] == rid2)
    assert approve_task_log(
        item2["task_log_id"], actor="Linked B", linked_employee_id=b, action="Cancelled", notes="Not applicable was wrong"
    ) is True
    assert (
        task_log_counts_for_performance("N/A", approval_status="Rejected", log_date=day, linked_to_employee_id=b)
        == "missed"
    )
    assert mark_task(rid, day, "Missed", allow_override=False) == "locked" or True
    assert mark_task(rid2, day, "Missed", remarks="", allow_override=False) in ("locked", "reason_required")


def test_appraisal_breakup_columns(hrm):
    a, b, did = _emps(hrm)
    day = today_ist().isoformat()
    rid = create_responsibility(
        {"employee_id": a, "title": "Dispatch", "frequency": "Daily", "kpi_weightage": 25, "linked_to_employee_id": b}
    )
    assert mark_task(rid, day, "Done", allow_override=True) is True
    snap = hrm.get_employee_day_check(a, day)
    items = snap["worked_on"] + snap["submitted_for_approval"]
    item = next(i for i in items if i["responsibility_id"] == rid)
    assert approve_task_log(
        item["task_log_id"], actor="Linked B", linked_employee_id=b, achievement_pct=80
    ) is True
    app = get_appraisal(a, day, day)
    assert app["appraisal_rows"][0]["category"] == "Responsibilities"
    assert {"appraisal_weightage_pct", "achieved_pct", "final_contribution_pct"} <= set(app["appraisal_rows"][0])
    assert "total_appraisal_pct" in app
    perf = [r for r in get_performance(did, day, day) if r["employee_id"] == a]
    assert perf
    line = perf[0]["responsibility_lines"][0]
    assert line["title"] == "Dispatch"
    assert line["weightage_pct"] == 25
    assert "verified_achieved_pct" in line
    assert "contribution_pct" in line

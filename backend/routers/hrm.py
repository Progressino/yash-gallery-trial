"""HRM Module Router — task tracking, issues, appraisal (RBAC-scoped)."""
import io
from contextlib import contextmanager

import pandas as pd
from fastapi import APIRouter, Body, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, field_validator
from typing import Any, Optional

from ..db.hrm_db import (
    list_departments,
    create_department,
    update_department,
    list_employees,
    create_employee,
    update_employee,
    delete_employee,
    import_responsibilities,
    import_one_time_tasks,
    responsibility_import_template_csv,
    task_import_template_csv,
    list_responsibilities,
    create_responsibility,
    update_responsibility,
    delete_responsibility,
    mark_task,
    approve_task_log,
    reply_task_clarification,
    accept_fault,
    dispute_fault,
    reassign_mandatory_for_day,
    reassign_mandatory_for_range,
    mark_reassignment_clone,
    process_auto_closures_ist,
    process_end_of_day_missed_ist,
    get_task_logs,
    list_issues,
    create_issue,
    resolve_issue,
    update_issue,
    update_issue_status,
    get_issue_raw,
    add_issue_comment,
    list_issue_comments,
    add_issue_attachment,
    list_issue_attachments,
    list_issue_history,
    log_voice_transcription,
    list_issue_notifications,
    delete_issue,
    get_hod_dashboard,
    get_appraisal,
    get_employee_day_check,
    list_dwr_rows,
    mark_unmarked_daily_as_missed,
    get_performance,
    employee_department_id,
    list_one_time_tasks,
    create_one_time_task,
    update_one_time_task,
    cancel_one_time_task,
    get_one_time_task_owner,
    start_one_time_task,
    pause_one_time_task,
    resume_one_time_task,
    complete_one_time_task,
    approve_one_time_task,
    reject_one_time_task,
    process_one_time_auto_pause,
    get_dashboard_stats,
    get_org_hierarchy,
    get_task_based_report,
    find_employees_by_name_prefix,
    set_manual_task_duration,
    start_responsibility_timer,
    end_responsibility_timer,
    pause_responsibility_timer,
    resume_responsibility_timer,
    set_responsibility_manual_time,
    get_responsibility_timer_detail,
    list_linked_approval_bucket,
    extend_one_time_deadline,
    list_approval_notifications,
    mark_approval_notifications_read,
    self_check_today_only,
    today_ist,
    get_responsibility_owner,
    hold_one_time_task,
    resume_held_task_now,
    list_leaves,
    create_leave,
    cancel_leave,
    get_leave,
    list_holidays,
    upsert_holiday,
    delete_holiday,
    scoped_employee_ids,
    run_hrm_automations,
    SCHEDULE_RULE_EXAMPLES,
    SCHEDULE_RULE_FREQUENCIES,
    BREAK_WINDOWS,
    SLOT_RESP,
    FREQUENCIES,
    PRIORITIES,
    TIME_PERIODS,
    WEEKDAYS,
    MONTH_NAMES,
    PERFORMANCE_CUTOVER_DATE,
)
from ..db import hrm_db as H
from ..db import hrm_worktime
from ..services import hrm_assignment_workflow as assignment_wf
from ..db.users_db import get_user_auth_profile, search_active_users, get_user_by_id
from ..services.rbac import (
    build_hrm_scope,
    hrm_scope_filters,
    assert_department_in_scope,
    assert_employee_in_scope,
    assert_assignment_target_employee,
    assert_hrm_write_org,
    assert_hrm_hod_or_admin,
    assert_hrm_admin_mutate_records,
    assert_hrm_mutate_responsibility,
    assert_employee_check_access,
    assert_hrm_delete_allowed,
    assert_can_view_employee_list,
    assert_responsibility_in_scope,
    HrmScope,
)

router = APIRouter()


def _scope_from_request(request: Request) -> HrmScope:
    payload = getattr(request.state, "auth", None) or {}
    username = payload.get("sub")
    profile = get_user_auth_profile(username) if username else None
    role = (profile or {}).get("role_name") or payload.get("role")
    return build_hrm_scope(profile, role=role)


def _recorder_from_request(request: Request) -> tuple[int | None, str]:
    """Immutable Recorded By = current logged-in user (id + display name)."""
    payload = getattr(request.state, "auth", None) or {}
    username = payload.get("sub")
    profile = get_user_auth_profile(username) if username else None
    if profile:
        uid = profile.get("id")
        try:
            uid = int(uid) if uid is not None else None
        except (TypeError, ValueError):
            uid = None
        name = (
            (profile.get("full_name") or "").strip()
            or (profile.get("username") or username or "").strip()
            or "Unknown"
        )
        return uid, name
    name = (payload.get("full_name") or payload.get("sub") or "Unknown").strip()
    return None, name


def _enforce_self_check_today(scope: HrmScope, log_date: str) -> str:
    """Employees may only act on today's tasks in Employee Check."""
    if scope.level == "self" and not scope.can_edit_assignments:
        try:
            return self_check_today_only(log_date)
        except ValueError as e:
            raise HTTPException(403, str(e)) from e
    return str(log_date or today_ist().isoformat())[:10]


def _resolve_subject_from_user(subject_user_id: int | None, employee_id: int | None) -> dict:
    """Map ERP user selection to HR employee_id + display names for issue create/update."""
    result: dict = {
        "employee_id": employee_id,
        "subject_user_id": subject_user_id,
        "subject_user_name": "",
        "department_id": None,
        "designation": "",
        "caused_by_user_id": None,
        "caused_by_user_name": "",
        "caused_by_employee_id": None,
    }
    if subject_user_id:
        u = get_user_by_id(int(subject_user_id))
        if not u or not int(u.get("active") or 0):
            raise HTTPException(400, "Employee user is inactive or not found")
        result["subject_user_id"] = int(u["id"])
        result["subject_user_name"] = (u.get("full_name") or u.get("username") or "").strip()
        if u.get("employee_id"):
            result["employee_id"] = int(u["employee_id"])
        if u.get("hrm_department_id"):
            result["department_id"] = int(u["hrm_department_id"])
        result["designation"] = (u.get("role_name") or u.get("department") or "").strip()
    if not result["employee_id"]:
        raise HTTPException(
            400,
            "Selected user is not linked to an HR employee profile. "
            "Link employee_id on the ERP user (Admin) or pick a linked user / HR employee.",
        )
    return result


def _enforce_list_employee_scope(scope: HrmScope, employee_id: int | None) -> None:
    if employee_id is not None and int(employee_id) > 0:
        assert_employee_in_scope(scope, employee_id)


def _clean_assignment_attachments(data: dict) -> tuple[list[str], str]:
    """Validate attachment URLs / voice note link; strip workflow-only keys from the create payload."""
    try:
        links = assignment_wf.clean_attachment_links(data.pop("attachment_links", None))
        voice = assignment_wf._clean_voice_url(data.pop("voice_note_url", ""))
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return links, voice


class DepartmentIn(BaseModel):
    name: str
    description: Optional[str] = ""
    hod_name: Optional[str] = ""


class DepartmentUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    hod_name: Optional[str] = None


def _empty_str_to_none(v: Any) -> Any:
    """UI forms often send '' for unset optional ints — coerce before int parsing."""
    if v is None:
        return None
    if isinstance(v, str) and not v.strip():
        return None
    return v


class EmployeeIn(BaseModel):
    name: str
    department_id: Optional[int] = None
    designation: Optional[str] = ""
    phone: Optional[str] = ""
    email: Optional[str] = ""
    join_date: Optional[str] = ""
    emp_code: Optional[str] = ""
    biometric_code: Optional[str] = ""
    reports_to_employee_id: Optional[int] = None

    @field_validator("department_id", "reports_to_employee_id", mode="before")
    @classmethod
    def _optional_int_empty(cls, v: Any) -> Any:
        return _empty_str_to_none(v)


class EmployeeUpdate(BaseModel):
    name: Optional[str] = None
    department_id: Optional[int] = None
    designation: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[str] = None
    join_date: Optional[str] = None
    status: Optional[str] = None
    emp_code: Optional[str] = None
    biometric_code: Optional[str] = None
    reports_to_employee_id: Optional[int] = None

    @field_validator("department_id", "reports_to_employee_id", mode="before")
    @classmethod
    def _optional_int_empty(cls, v: Any) -> Any:
        return _empty_str_to_none(v)


class ResponsibilityIn(BaseModel):
    employee_id: int
    department_id: Optional[int] = None
    title: str
    description: Optional[str] = ""
    frequency: Optional[str] = "Daily"
    category: Optional[str] = "General"
    added_by: Optional[str] = ""
    assigned_by_employee_id: Optional[int] = None  # Assigned By person (may differ from login)
    priority: Optional[str] = "Medium"
    mandatory: Optional[bool] = False
    schedule_weekday: Optional[str] = ""
    schedule_month_day: Optional[int] = 0
    schedule_month: Optional[int] = 0
    schedule_rule: Optional[str] = ""
    time_period: Optional[str] = ""  # legacy; prefer expected_time
    expected_time: Optional[str] = ""
    kpi_weightage: Optional[float] = 0
    linked_to_employee_id: Optional[int] = None
    backup_employee_id: Optional[int] = None
    backup_allocation_value: Optional[float] = None
    backup_allocation_unit: Optional[str] = "days"
    attachment_links: Optional[list[str]] = None
    assign_remarks: Optional[str] = ""
    voice_note_url: Optional[str] = ""


class ResponsibilityUpdate(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    frequency: Optional[str] = None
    category: Optional[str] = None
    employee_id: Optional[int] = None
    active: Optional[int] = None
    added_by: Optional[str] = None
    priority: Optional[str] = None
    mandatory: Optional[bool] = None
    schedule_weekday: Optional[str] = None
    schedule_month_day: Optional[int] = None
    schedule_month: Optional[int] = None
    schedule_rule: Optional[str] = None
    time_period: Optional[str] = None
    expected_time: Optional[str] = None
    kpi_weightage: Optional[float] = None
    linked_to_employee_id: Optional[int] = None
    backup_employee_id: Optional[int] = None
    backup_allocation_value: Optional[float] = None
    backup_allocation_unit: Optional[str] = None


class TaskApproveIn(BaseModel):
    action: str = "Approved"  # Approved | Cancelled | Clarification
    notes: Optional[str] = ""
    approved_by: Optional[str] = ""
    achievement_pct: Optional[int] = None


class ReassignDayIn(BaseModel):
    original_responsibility_id: int
    to_employee_id: Optional[int] = None  # defaults to Backup Person
    reassignment_date: str
    assigned_by: Optional[str] = ""


class ReassignRangeIn(BaseModel):
    original_responsibility_id: int
    to_employee_id: Optional[int] = None  # defaults to Backup Person
    date_from: str
    date_to: str
    assigned_by: Optional[str] = ""


class ReassignMarkIn(BaseModel):
    status: str = "Done"
    remarks: Optional[str] = ""
    marked_by: Optional[str] = ""


class ManualDurationIn(BaseModel):
    duration: str  # minutes or HH:MM


class HierarchyDeptIn(BaseModel):
    department_id: int
    parent_department_id: Optional[int] = None
    hod_name: Optional[str] = None


class HierarchyReportIn(BaseModel):
    employee_id: int
    reports_to_employee_id: Optional[int] = None


class TaskMarkIn(BaseModel):
    responsibility_id: int
    log_date: str
    status: str = "Done"
    marked_by: Optional[str] = ""
    remarks: Optional[str] = ""
    blocker_employee_id: Optional[int] = None
    blocker_reason: Optional[str] = ""


class ResponsibilityTimerIn(BaseModel):
    log_date: str
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    break_decision: Optional[str] = None  # count | deduct (Lunch/Tea overlap on Complete)
    resolve_overlap: bool = False


class TimeSlotEditIn(BaseModel):
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    notes: Optional[str] = None
    resolve_overlap: bool = False


class TimeSlotAddIn(BaseModel):
    entity_type: str  # responsibility | one_time
    responsibility_id: Optional[int] = None
    log_date: Optional[str] = None
    task_id: Optional[int] = None
    started_at: str
    ended_at: str
    notes: Optional[str] = ""
    resolve_overlap: bool = False


class OfficeActionIn(BaseModel):
    employee_id: Optional[int] = None


class LeaveIn(BaseModel):
    employee_id: Optional[int] = None
    from_date: str
    to_date: str
    reason: Optional[str] = ""


class HolidayIn(BaseModel):
    holiday_date: str
    name: Optional[str] = ""


class TaskHoldIn(BaseModel):
    resume_date: str
    reason: Optional[str] = ""


class IssueIn(BaseModel):
    employee_id: Optional[int] = None
    subject_user_id: Optional[int] = None
    department_id: Optional[int] = None
    issue_date: Optional[str] = None
    issue_type: Optional[str] = "General"
    severity: Optional[str] = "Minor"
    title: str
    description: Optional[str] = ""
    # recorded_by ignored from client — always set from auth
    recorded_by: Optional[str] = None
    caused_by_employee_id: Optional[int] = None
    caused_by_user_id: Optional[int] = None
    caused_by_dept_id: Optional[int] = None
    status: Optional[str] = "Open"
    designation: Optional[str] = None


class IssueUpdateIn(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    employee_id: Optional[int] = None
    subject_user_id: Optional[int] = None
    caused_by_employee_id: Optional[int] = None
    caused_by_user_id: Optional[int] = None
    department_id: Optional[int] = None
    issue_type: Optional[str] = None
    severity: Optional[str] = None
    status: Optional[str] = None
    resolution: Optional[str] = None
    issue_date: Optional[str] = None
    designation: Optional[str] = None
    # must be ignored even if sent
    recorded_by: Optional[str] = None
    recorded_by_user_id: Optional[int] = None


class IssueResolveIn(BaseModel):
    resolution: str = ""


class IssueStatusIn(BaseModel):
    status: str
    resolution: Optional[str] = ""


class IssueCommentIn(BaseModel):
    comment_text: str


class IssueAttachmentIn(BaseModel):
    file_name: str
    file_url: Optional[str] = ""
    content_type: Optional[str] = ""
    file_size: Optional[int] = 0


class VoiceTranscriptionIn(BaseModel):
    transcript: str = ""
    target_field: str = "description"
    status: str = "success"
    error_message: str = ""
    issue_id: Optional[int] = None


class OneTimeTaskIn(BaseModel):
    employee_id: int
    department_id: Optional[int] = None
    title: str
    description: Optional[str] = ""
    due_date: Optional[str] = ""
    assigned_by: Optional[str] = ""
    assigned_by_employee_id: Optional[int] = None  # Assigned By person (may differ from login)
    priority: Optional[str] = "Medium"
    linked_to_employee_id: Optional[int] = None
    backup_employee_id: Optional[int] = None
    backup_allocation_value: Optional[float] = None
    backup_allocation_unit: Optional[str] = "days"
    attachment_links: Optional[list[str]] = None
    assign_remarks: Optional[str] = ""
    voice_note_url: Optional[str] = ""


class OneTimeTaskUpdate(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    due_date: Optional[str] = None
    employee_id: Optional[int] = None
    assigned_by: Optional[str] = None
    priority: Optional[str] = None
    duration_minutes: Optional[int] = None
    manual_duration_minutes: Optional[int] = None
    linked_to_employee_id: Optional[int] = None
    backup_employee_id: Optional[int] = None
    backup_allocation_value: Optional[float] = None
    backup_allocation_unit: Optional[str] = None


class AssignmentActionIn(BaseModel):
    entity_type: str  # responsibility | task
    entity_id: int
    remarks: Optional[str] = ""


class ExtendDeadlineIn(BaseModel):
    due_date: str


class OneTimeTaskNotesIn(BaseModel):
    notes: Optional[str] = ""
    break_decision: Optional[str] = None  # count | deduct
    outcome: Optional[str] = "Done"  # Done | Partial | N/A | Missed | Blocked
    blocker_employee_id: Optional[int] = None


class OneTimeTaskApprovalIn(BaseModel):
    approved_by: Optional[str] = ""
    notes: Optional[str] = ""
    achievement_pct: Optional[int] = None


@router.get("/scope")
def get_hrm_scope(request: Request):
    """Current user's HRM visibility (for UI defaults)."""
    scope = _scope_from_request(request)
    return {
        "level": scope.level,
        "role": scope.role,
        "employee_id": scope.employee_id,
        "department_id": scope.department_id,
        "can_manage_org": scope.can_manage_org,
        "can_edit_assignments": scope.can_edit_assignments,
        "can_assign_work": scope.can_assign_work,
        "can_mutate_assignment_records": scope.can_mutate_assignment_records,
        "can_view_employee_list": scope.can_view_employee_list,
        "can_delete_hrm_records": scope.can_delete_hrm_records,
        "can_use_employee_check": scope.can_use_employee_check,
        "can_view_dashboard": scope.can_view_dashboard,
        "can_create_issues": scope.can_create_issues,
        "can_edit_issues": scope.can_edit_issues,
        "can_change_issue_status": scope.can_change_issue_status,
        "can_delete_issues": scope.can_delete_issues,
    }


@router.get("/meta")
def get_hrm_meta():
    """Dropdown options for forms (frequencies, priorities, etc.)."""
    return {
        "frequencies": list(FREQUENCIES),
        "priorities": list(PRIORITIES),
        "time_periods": list(TIME_PERIODS),
        "weekdays": list(WEEKDAYS),
        "months": [{"value": i + 1, "label": n} for i, n in enumerate(MONTH_NAMES)],
        "performance_cutover": PERFORMANCE_CUTOVER_DATE,
        "schedule_rule_examples": list(SCHEDULE_RULE_EXAMPLES),
        "schedule_rule_frequencies": list(SCHEDULE_RULE_FREQUENCIES),
        "break_windows": [{"name": n, "start": s, "end": e} for n, s, e in BREAK_WINDOWS],
    }


@router.get("/departments")
def get_departments(request: Request):
    scope = _scope_from_request(request)
    dept_f, _ = hrm_scope_filters(scope)
    if dept_f == -1:
        return []
    return list_departments(dept_f)


@router.post("/departments")
def post_department(body: DepartmentIn, request: Request):
    assert_hrm_write_org(_scope_from_request(request))
    create_department(body.model_dump())
    return {"ok": True}


@router.patch("/departments/{did}")
def patch_department(did: int, body: DepartmentUpdate, request: Request):
    assert_hrm_write_org(_scope_from_request(request))
    update_department(did, {k: v for k, v in body.model_dump().items() if v is not None})
    return {"ok": True}


@router.get("/employees")
def get_employees(
    request: Request,
    department_id: Optional[int] = None,
    status: str = "Active",
):
    scope = _scope_from_request(request)
    dept_f, emp_f = hrm_scope_filters(scope, department_id=department_id)
    if emp_f == -1 or dept_f == -1:
        return []
    # Full org roster is Admin / Super Admin only; others get scoped rows for dropdowns.
    if not scope.can_view_employee_list and dept_f is None and emp_f is None:
        if scope.level == "department" and scope.department_id is not None:
            dept_f = scope.department_id
        elif scope.level == "self" and scope.employee_id is not None:
            emp_f = scope.employee_id
        else:
            raise HTTPException(403, "Only Admin can view the employees list")
    if emp_f is not None:
        return list_employees(dept_f, status, employee_id=emp_f)
    return list_employees(dept_f, status)


@router.post("/employees")
def post_employee(body: EmployeeIn, request: Request):
    scope = _scope_from_request(request)
    if scope.can_manage_org:
        pass
    elif scope.is_hod and scope.department_id is not None:
        if body.department_id is None or int(body.department_id) != int(scope.department_id):
            raise HTTPException(403, "HOD can only add employees to their department")
    else:
        raise HTTPException(403, "Not allowed to create employees")
    try:
        code = create_employee(body.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True, "emp_code": code}


@router.patch("/employees/{eid}")
def patch_employee(eid: int, body: EmployeeUpdate, request: Request):
    scope = _scope_from_request(request)
    assert_employee_in_scope(scope, eid)
    if not scope.can_manage_org and not scope.is_hod:
        raise HTTPException(403, "Not allowed to edit employees")
    data = {k: v for k, v in body.model_dump().items() if v is not None}
    if scope.is_hod and "department_id" in data and scope.department_id is not None:
        if int(data["department_id"]) != int(scope.department_id):
            raise HTTPException(403, "Cannot move employee out of your department")
    if "emp_code" in data and not scope.can_manage_org:
        raise HTTPException(403, "Only Admin can change Employee ID")
    try:
        update_employee(eid, data)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True}


@router.get("/employees/autocomplete")
def employee_autocomplete(request: Request, q: str = ""):
    scope = _scope_from_request(request)
    if not q.strip():
        return []
    rows = find_employees_by_name_prefix(q, limit=20)
    if scope.level == "department" and scope.department_id is not None:
        rows = [r for r in rows if r.get("department_id") == scope.department_id]
    elif scope.level == "self" and scope.employee_id is not None:
        rows = [r for r in rows if r.get("id") == scope.employee_id]
    return rows


@router.delete("/employees/{eid}")
def del_employee(eid: int, request: Request):
    scope = _scope_from_request(request)
    if not scope.can_view_employee_list:
        raise HTTPException(403, "Only Admin can delete employees")
    assert_employee_in_scope(scope, eid)
    if not delete_employee(eid):
        raise HTTPException(404, "Employee not found")
    return {"ok": True}


def _parse_import_rows(content: bytes, filename: str) -> list[dict]:
    name = (filename or "").lower()
    if name.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(content))
    elif name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(content))
    else:
        raise HTTPException(400, "Upload .csv, .xlsx, or .xls")
    if df.empty:
        return []
    return df.fillna("").to_dict(orient="records")


@router.get("/import/responsibilities/template")
def download_responsibility_import_template(request: Request):
    scope = _scope_from_request(request)
    if not scope.can_edit_assignments:
        raise HTTPException(403, "Not allowed to import responsibilities")
    return Response(
        content=responsibility_import_template_csv(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="hrm_responsibilities_import_template.csv"'},
    )


@router.get("/import/one-time-tasks/template")
def download_task_import_template(request: Request):
    scope = _scope_from_request(request)
    if scope.is_employee:
        raise HTTPException(403, "Not allowed to import tasks")
    return Response(
        content=task_import_template_csv(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="hrm_tasks_import_template.csv"'},
    )


@router.post("/import/responsibilities")
async def post_import_responsibilities(request: Request, file: UploadFile = File(...)):
    scope = _scope_from_request(request)
    if not scope.can_edit_assignments:
        raise HTTPException(403, "Not allowed to import responsibilities")
    content = await file.read()
    try:
        rows = _parse_import_rows(content, file.filename or "")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f"Could not read file: {e}") from e
    if not rows:
        raise HTTPException(400, "Import file is empty")
    result = import_responsibilities(rows)
    return {"ok": True, **result}


@router.post("/import/one-time-tasks")
async def post_import_one_time_tasks(request: Request, file: UploadFile = File(...)):
    scope = _scope_from_request(request)
    if scope.is_employee:
        raise HTTPException(403, "Not allowed to import tasks")
    content = await file.read()
    try:
        rows = _parse_import_rows(content, file.filename or "")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f"Could not read file: {e}") from e
    if not rows:
        raise HTTPException(400, "Import file is empty")
    result = import_one_time_tasks(rows)
    return {"ok": True, **result}


@router.get("/responsibilities")
def get_responsibilities(
    request: Request,
    employee_id: Optional[int] = None,
    department_id: Optional[int] = None,
    assigned_by_me: Optional[int] = None,
):
    scope = _scope_from_request(request)
    if assigned_by_me:
        # Cross-department: only what *I* assigned, never the assignee's other records.
        return assignment_wf.list_assigned_by_me(assignment_wf.ENTITY_RESPONSIBILITY, scope.employee_id)
    dept_f, emp_f = hrm_scope_filters(scope, department_id=department_id, employee_id=employee_id)
    if emp_f == -1 or dept_f == -1:
        return []
    _enforce_list_employee_scope(scope, emp_f)
    return list_responsibilities(emp_f, dept_f)


@router.post("/responsibilities")
def post_responsibility(body: ResponsibilityIn, request: Request):
    scope = _scope_from_request(request)
    if not scope.can_assign_work:
        raise HTTPException(403, "You are not allowed to assign responsibilities")
    if scope.is_hod and scope.employee_id and int(body.employee_id) == int(scope.employee_id):
        raise HTTPException(403, "HOD cannot add a responsibility for themselves")
    if scope.is_employee and int(body.employee_id) == int(scope.employee_id or 0):
        raise HTTPException(403, "Employees cannot add a responsibility for themselves")
    assert_assignment_target_employee(scope, body.employee_id)
    data = body.model_dump()
    links, voice = _clean_assignment_attachments(data)
    is_mandatory = bool(data.get("mandatory"))
    backup_id = data.get("backup_employee_id")
    if is_mandatory:
        if not backup_id:
            raise HTTPException(400, "Backup person is required for mandatory responsibilities")
        assert_assignment_target_employee(scope, int(backup_id))
        if int(backup_id) == int(body.employee_id):
            raise HTTPException(400, "Backup person must be different from the assigned employee")
    elif backup_id:
        assert_assignment_target_employee(scope, int(backup_id))
        if int(backup_id) == int(body.employee_id):
            raise HTTPException(400, "Backup person must be different from the assigned employee")
    linked_id = data.get("linked_to_employee_id")
    # Accountable person is optional when we know who assigned it: completion approval then
    # goes to the assigner.
    if not linked_id and not scope.employee_id:
        raise HTTPException(400, "Accountable person is required")
    if linked_id:
        if int(linked_id) == int(body.employee_id):
            raise HTTPException(400, "Accountable person must be different from the assigned employee")
        assert_assignment_target_employee(scope, int(linked_id))
    data["require_backup"] = is_mandatory
    _, name = _recorder_from_request(request)
    if not (data.get("added_by") or "").strip():
        data["added_by"] = name
    assigner_id, assigner_name = assignment_wf.resolve_assigned_by(
        assigned_by_employee_id=data.get("assigned_by_employee_id"),
        assigned_by_name=data.get("added_by") or "",
        fallback_employee_id=scope.employee_id,
        fallback_name=name,
    )
    data["added_by"] = assigner_name or data.get("added_by") or name
    try:
        rid = create_responsibility(data)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    wf = assignment_wf.start_assignment_workflow(
        assignment_wf.ENTITY_RESPONSIBILITY,
        int(rid),
        assigner_employee_id=assigner_id,
        assigner_name=assigner_name or name,
        is_org_manager=scope.can_manage_org,
        remarks=data.get("assign_remarks") or "",
        attachment_links=links,
        voice_note_url=voice,
        created_by_name=name,
        created_by_employee_id=scope.employee_id,
    )
    return {"ok": True, "id": rid, **wf}


@router.patch("/responsibilities/{rid}")
def patch_responsibility(rid: int, body: ResponsibilityUpdate, request: Request):
    scope = _scope_from_request(request)
    from ..db.hrm_db import get_responsibility_owner

    owner = get_responsibility_owner(rid)
    if owner is None:
        raise HTTPException(404, "Responsibility not found")
    assert_hrm_mutate_responsibility(scope, owner)
    if body.employee_id is not None:
        if scope.is_hod and scope.employee_id and int(body.employee_id) == int(scope.employee_id):
            raise HTTPException(403, "HOD cannot assign a responsibility to themselves")
        assert_employee_in_scope(scope, body.employee_id)
    if body.backup_employee_id is not None:
        assert_employee_in_scope(scope, body.backup_employee_id)
    try:
        # exclude_unset: only fields the client sent; keep False/0/"" so mandatory
        # and schedule clears persist (do not drop falsy values).
        payload = body.model_dump(exclude_unset=True)
        if "linked_to_employee_id" in payload and not payload.get("linked_to_employee_id"):
            raise HTTPException(400, "Accountable person is required")
        update_responsibility(rid, payload)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True}


@router.delete("/responsibilities/{rid}")
def del_responsibility(rid: int, request: Request):
    scope = _scope_from_request(request)
    assert_hrm_delete_allowed(scope)
    from ..db.hrm_db import get_responsibility_owner

    owner = get_responsibility_owner(rid)
    if owner is None:
        raise HTTPException(404, "Responsibility not found")
    assert_employee_in_scope(scope, owner)
    delete_responsibility(rid)
    assignment_wf.mark_cancelled_if_open(assignment_wf.ENTITY_RESPONSIBILITY, rid)
    return {"ok": True}


def _assert_blocker_allowed(scope: HrmScope, owner_employee_id: int, blocker_id: int) -> None:
    """Any active employee can be named as the blocker."""
    del scope, owner_employee_id
    if not any(int(e["id"]) == int(blocker_id) for e in list_employees(None, "Active")):
        raise HTTPException(400, "Blocker must be an active employee")


@router.post("/tasks/mark")
def post_mark_task(body: TaskMarkIn, request: Request):
    scope = _scope_from_request(request)
    log_date = _enforce_self_check_today(scope, body.log_date)
    owner = assert_responsibility_in_scope(scope, body.responsibility_id, log_date=log_date)
    if body.blocker_employee_id:
        _assert_blocker_allowed(scope, owner, int(body.blocker_employee_id))
    editor = None
    if scope.can_edit_assignments and (scope.employee_id is None or int(owner) != int(scope.employee_id)):
        _, editor_name = _recorder_from_request(request)
        editor = {"name": editor_name, "role": scope.role}
    ok = mark_task(
        body.responsibility_id,
        log_date,
        body.status,
        body.marked_by or "",
        body.remarks or "",
        body.blocker_employee_id,
        body.blocker_reason or "",
        allow_override=scope.can_edit_assignments,
        editor=editor,
    )
    if ok is True:
        return {"ok": True}
    if ok == "locked":
        raise HTTPException(409, "Status already set and cannot be changed")
    if ok == "window_closed":
        raise HTTPException(
            409,
            "Status edit window closed (editable task date through next 2 IST days)",
        )
    if ok == "invalid_status":
        raise HTTPException(400, "Invalid status")
    if ok == "timer_required":
        raise HTTPException(400, "Please record working time before marking Done or Partial.")
    if ok == "reason_required":
        raise HTTPException(400, "A reason is required for Missed")
    raise HTTPException(404, "Responsibility not found")


def _break_confirm_payload(res: dict) -> dict:
    return {"ok": False, "needs_break_confirmation": True, "breaks": res.get("breaks") or []}


def _clean_break_decision(value: Optional[str]) -> Optional[str]:
    v = (value or "").strip().lower()
    if not v:
        return None
    if v not in ("count", "deduct"):
        raise HTTPException(400, "break_decision must be 'count' or 'deduct'")
    return v


OFFICE_NOT_STARTED_MSG = "Please start Office Time before starting a Responsibility or Task."


def _assert_office_open_for_timer(scope: HrmScope, owner_employee_id: Optional[int] = None) -> None:
    """Starting/resuming your own work needs today's Office Time started and not closed.

    HOD/Admin acting on someone else's item (corrections) is not gated; HOD/Admin may also
    keep working on their own items after their Office Close.
    """
    if not scope.employee_id:
        return
    if owner_employee_id is not None and int(owner_employee_id) != int(scope.employee_id):
        if scope.can_edit_assignments:
            return
    session = hrm_worktime.get_office_session(scope.employee_id, today_ist().isoformat())
    if not session or not str(session.get("office_start") or "").strip():
        raise HTTPException(409, OFFICE_NOT_STARTED_MSG)
    if session.get("office_close") and not scope.can_edit_assignments:
        raise HTTPException(
            409,
            "Office time is closed for today — work can't be started or resumed after Office Close",
        )


def _timer_http_result(ok):
    if ok is True:
        return {"ok": True}
    if isinstance(ok, dict) and ok.get("status") == "break_confirm":
        return _break_confirm_payload(ok)
    if ok == "window_closed":
        raise HTTPException(
            409,
            "Time can be recorded on the task date through the next 2 IST days",
        )
    if ok == "not_found":
        raise HTTPException(404, "Responsibility not found")
    if ok == "already_ended":
        raise HTTPException(400, "Already completed — use Manual Time to edit")
    if ok == "not_started":
        raise HTTPException(400, "Start the timer first, or enter start time manually")
    if ok == "missing_start":
        raise HTTPException(400, "Start time is required when entering an end time")
    if ok == "invalid_range":
        raise HTTPException(400, "End time cannot be earlier than start time")
    if ok == "invalid_time":
        raise HTTPException(400, "Invalid time. Use YYYY-MM-DD HH:MM")
    if ok == "status_locked":
        raise HTTPException(
            409,
            "Time cannot be edited after status has been submitted",
        )
    if ok == "already_active":
        raise HTTPException(
            409,
            "You already have an Active timer on another responsibility — pause or end it first",
        )
    if ok == "already_paused":
        raise HTTPException(400, "Timer is already paused")
    if ok == "pause_limit":
        raise HTTPException(409, "Maximum 3 pauses reached for this task today")
    if ok == "resume_limit":
        raise HTTPException(409, "Maximum 2 resumes reached for this task today")
    if ok == "complete_limit":
        raise HTTPException(409, "Task already completed for today")
    raise HTTPException(400, str(ok))


def _timer_scope_employee(responsibility_id: int, log_date: str) -> int | None:
    """Office / scope employee for timers — cover backup when leave cover is active."""
    from ..db.hrm_db import cover_assignee_for_day

    return cover_assignee_for_day(responsibility_id, log_date) or get_responsibility_owner(responsibility_id)


@router.post("/tasks/{responsibility_id}/start")
def post_start_responsibility_timer(responsibility_id: int, body: ResponsibilityTimerIn, request: Request):
    scope = _scope_from_request(request)
    log_date = _enforce_self_check_today(scope, body.log_date)
    assert_responsibility_in_scope(scope, responsibility_id, log_date=log_date)
    _, name = _recorder_from_request(request)
    _assert_office_open_for_timer(scope, _timer_scope_employee(responsibility_id, log_date))
    return _timer_http_result(
        start_responsibility_timer(
            responsibility_id,
            log_date,
            allow_override=scope.can_edit_assignments,
            actor=name,
        )
    )


@router.post("/tasks/{responsibility_id}/pause")
def post_pause_responsibility_timer(responsibility_id: int, body: ResponsibilityTimerIn, request: Request):
    scope = _scope_from_request(request)
    log_date = _enforce_self_check_today(scope, body.log_date)
    assert_responsibility_in_scope(scope, responsibility_id, log_date=log_date)
    _, name = _recorder_from_request(request)
    return _timer_http_result(
        pause_responsibility_timer(
            responsibility_id,
            log_date,
            allow_override=scope.can_edit_assignments,
            actor=name,
        )
    )


@router.post("/tasks/{responsibility_id}/resume")
def post_resume_responsibility_timer(responsibility_id: int, body: ResponsibilityTimerIn, request: Request):
    scope = _scope_from_request(request)
    log_date = _enforce_self_check_today(scope, body.log_date)
    assert_responsibility_in_scope(scope, responsibility_id, log_date=log_date)
    _, name = _recorder_from_request(request)
    _assert_office_open_for_timer(scope, _timer_scope_employee(responsibility_id, log_date))
    return _timer_http_result(
        resume_responsibility_timer(
            responsibility_id,
            log_date,
            allow_override=scope.can_edit_assignments,
            actor=name,
        )
    )


@router.post("/tasks/{responsibility_id}/end")
def post_end_responsibility_timer(responsibility_id: int, body: ResponsibilityTimerIn, request: Request):
    scope = _scope_from_request(request)
    log_date = _enforce_self_check_today(scope, body.log_date)
    assert_responsibility_in_scope(scope, responsibility_id, log_date=log_date)
    _, name = _recorder_from_request(request)
    return _timer_http_result(
        end_responsibility_timer(
            responsibility_id,
            log_date,
            allow_override=scope.can_edit_assignments,
            actor=name,
            break_decision=_clean_break_decision(body.break_decision),
        )
    )


@router.get("/tasks/{responsibility_id}/timer")
def get_timer_detail(responsibility_id: int, log_date: str, request: Request):
    scope = _scope_from_request(request)
    assert_responsibility_in_scope(scope, responsibility_id, log_date=log_date)
    detail = get_responsibility_timer_detail(responsibility_id, log_date)
    if not detail:
        return {
            "timer_status": "Not Started",
            "started_at": "",
            "ended_at": "",
            "paused_at": "",
            "active_seconds": 0,
            "paused_seconds": 0,
            "timer_events": [],
            "daily_time": [],
        }
    return detail


@router.post("/tasks/{responsibility_id}/manual-time")
def post_responsibility_manual_time(responsibility_id: int, body: ResponsibilityTimerIn, request: Request):
    scope = _scope_from_request(request)
    log_date = _enforce_self_check_today(scope, body.log_date)
    assert_responsibility_in_scope(scope, responsibility_id, log_date=log_date)
    _, name = _recorder_from_request(request)
    with _overlap_http():
        res = set_responsibility_manual_time(
            responsibility_id,
            log_date,
            body.started_at,
            body.ended_at,
            allow_override=scope.can_edit_assignments,
            actor=name,
            resolve_overlap=body.resolve_overlap,
        )
    if res == "overlap_running":
        _slot_result(res)
    return _timer_http_result(res)


@router.post("/tasks/logs/{log_id}/approve")
def post_approve_task_log(log_id: int, body: TaskApproveIn, request: Request):
    """Linked person (or HOD/Admin) approves or cancels a Done/Partial mark."""
    scope = _scope_from_request(request)
    _, name = _recorder_from_request(request)
    action = body.action or "Approved"
    notes = (body.notes or "").strip()
    if action == "Approved" and body.achievement_pct is not None:
        if not 0 <= body.achievement_pct <= 100:
            raise HTTPException(400, "Enter achieved % from 0 to 100")
    elif action in ("Cancelled", "Clarification"):
        # Reject and clarification need a reason. Achieved % is not asked.
        if not notes:
            raise HTTPException(400, "Enter a reason")
    elif action != "Approved":
        raise HTTPException(400, "action must be Approved, Cancelled, or Clarification")
    ok = approve_task_log(
        log_id,
        actor=body.approved_by or name,
        linked_employee_id=scope.employee_id,
        action=action,
        notes=notes,
        allow_override=scope.can_edit_assignments,
        achievement_pct=body.achievement_pct if action == "Approved" else None,
    )
    if ok is True:
        return {"ok": True, "achievement_pct": body.achievement_pct if action == "Approved" else None}
    if ok == "self_forbidden":
        raise HTTPException(403, "You cannot approve or cancel your own responsibility")
    if ok == "forbidden":
        raise HTTPException(403, "Only the Linked To person (or HOD/Admin) can approve")
    if ok == "not_pending":
        raise HTTPException(409, "Task is not awaiting linked approval")
    if ok == "window_closed":
        # Legacy path — approve_task_log no longer returns window_closed.
        raise HTTPException(409, "This verification request can no longer be updated")
    if ok == "invalid_action":
        raise HTTPException(400, "action must be Approved, Cancelled, or Clarification")
    if ok in ("bad_pct", "pct_required"):
        raise HTTPException(400, "Enter achieved % from 0 to 100")
    if ok == "reason_required":
        raise HTTPException(400, "Enter a reason")
    raise HTTPException(404, "Task log not found")


@router.get("/approvals/pending")
def get_pending_approvals(request: Request):
    """Inbox for the Linked To person: Done/Partial marks awaiting their Approve/Cancel."""
    scope = _scope_from_request(request)
    if not scope.employee_id:
        return {"pending": [], "notifications": [], "unread": 0, "assignment_reviews": [], "assignment_unread": 0}
    pending = list_linked_approval_bucket(int(scope.employee_id))
    notes = list_approval_notifications(int(scope.employee_id), unread_only=False, limit=40)
    unread = sum(1 for n in notes if not int(n.get("is_read") or 0))
    # HOD inbox: cross-department work waiting for this person's review
    reviews = assignment_wf.list_tracker(
        view=assignment_wf.VIEW_HOD_INBOX,
        viewer_employee_id=int(scope.employee_id),
        status=assignment_wf.PENDING_HOD_REVIEW,
    )["rows"]
    return {
        "pending": pending,
        "notifications": notes,
        "unread": unread,
        "assignment_reviews": reviews,
        "assignment_unread": assignment_wf.unread_count(int(scope.employee_id)),
    }


@router.post("/approvals/notifications/read")
def post_mark_approval_notifications_read(
    request: Request, task_log_id: Optional[int] = None
):
    scope = _scope_from_request(request)
    if not scope.employee_id:
        raise HTTPException(400, "No employee linked to this login")
    n = mark_approval_notifications_read(
        int(scope.employee_id), task_log_id=task_log_id
    )
    return {"ok": True, "marked": n}


# ── Cross-department assignment workflow ─────────────────────────────────────


def _assignment_actor(request: Request) -> dict:
    scope = _scope_from_request(request)
    _, name = _recorder_from_request(request)
    return {
        "actor_employee_id": scope.employee_id,
        "actor_name": name,
        "is_org_manager": scope.can_manage_org,
    }


@router.get("/assignments/summary")
def get_assignment_summary(request: Request):
    scope = _scope_from_request(request)
    return assignment_wf.summary(viewer_employee_id=scope.employee_id, is_org_manager=scope.can_manage_org)


@router.get("/assignments/tracker")
def get_assignment_tracker(
    request: Request,
    view: str = "assigned_to_me",
    status: Optional[str] = None,
    entity_type: Optional[str] = None,
    priority: Optional[str] = None,
    department_id: Optional[int] = None,
    employee_id: Optional[int] = None,
    overdue: Optional[int] = None,
    q: Optional[str] = None,
):
    scope = _scope_from_request(request)
    return assignment_wf.list_tracker(
        view=view,
        viewer_employee_id=scope.employee_id,
        is_org_manager=scope.can_manage_org,
        status=status,
        entity_type=entity_type,
        priority=priority,
        department_id=department_id,
        employee_id=employee_id,
        overdue=bool(overdue),
        q=q,
    )


@router.get("/assignments/notifications")
def get_assignment_notifications(request: Request, unread_only: Optional[int] = None, limit: int = 50):
    scope = _scope_from_request(request)
    rows = assignment_wf.list_notifications(scope.employee_id, unread_only=bool(unread_only), limit=limit)
    return {"notifications": rows, "unread": assignment_wf.unread_count(scope.employee_id)}


@router.post("/assignments/notifications/read")
def post_assignment_notifications_read(request: Request, notification_id: Optional[int] = None):
    scope = _scope_from_request(request)
    if not scope.employee_id:
        raise HTTPException(400, "No employee linked to this login")
    return {"ok": True, "marked": assignment_wf.mark_notifications_read(scope.employee_id, notification_id)}


@router.post("/assignments/hod-forward")
def post_assignment_hod_forward(body: AssignmentActionIn, request: Request):
    return {"ok": True, **assignment_wf.hod_forward(
        body.entity_type, body.entity_id, remarks=body.remarks or "", **_assignment_actor(request))}


@router.post("/assignments/hod-reject")
def post_assignment_hod_reject(body: AssignmentActionIn, request: Request):
    return {"ok": True, **assignment_wf.hod_reject(
        body.entity_type, body.entity_id, remarks=body.remarks or "", **_assignment_actor(request))}


@router.post("/assignments/accept")
def post_assignment_accept(body: AssignmentActionIn, request: Request):
    actor = _assignment_actor(request)
    actor.pop("is_org_manager")
    return {"ok": True, **assignment_wf.employee_accept(
        body.entity_type, body.entity_id, remarks=body.remarks or "", **actor)}


@router.post("/assignments/clarify")
def post_assignment_clarify(body: AssignmentActionIn, request: Request):
    return {"ok": True, **assignment_wf.request_clarification(
        body.entity_type, body.entity_id, remarks=body.remarks or "", **_assignment_actor(request))}


@router.post("/assignments/clarify-reply")
def post_assignment_clarify_reply(body: AssignmentActionIn, request: Request):
    return {"ok": True, **assignment_wf.assigner_reply_clarification(
        body.entity_type, body.entity_id, remarks=body.remarks or "", **_assignment_actor(request))}


@router.post("/assignments/remind")
def post_assignment_remind(body: AssignmentActionIn, request: Request):
    return {"ok": True, **assignment_wf.remind_hod(
        body.entity_type, body.entity_id, remarks=body.remarks or "", **_assignment_actor(request))}


@router.post("/assignments/cancel")
def post_assignment_cancel(body: AssignmentActionIn, request: Request):
    return {"ok": True, **assignment_wf.cancel_assignment(
        body.entity_type, body.entity_id, remarks=body.remarks or "", **_assignment_actor(request))}


@router.get("/assignments/history")
def get_assignment_history(entity_type: str, entity_id: int, request: Request):
    scope = _scope_from_request(request)
    return {"events": assignment_wf.list_history(
        entity_type, entity_id, viewer_employee_id=scope.employee_id, is_org_manager=scope.can_manage_org)}


@router.get("/employees/for-pickers")
def get_employees_for_pickers(request: Request, department_id: Optional[int] = None):
    """Everyone active in the org for Employee / Linked Person / Backup on assign forms.

    Optional department_id only narrows the list; it never hides other departments by default.
    """
    scope = _scope_from_request(request)
    if not (
        scope.can_view_employee_list
        or scope.can_manage_org
        or scope.can_edit_assignments
        or scope.level in ("department", "self", "all")
    ):
        raise HTTPException(403, "Not allowed")
    del department_id  # assign tags can be any active employee in the organization
    return list_employees(None, "Active")


@router.get("/employees/blocker-choices")
def get_blocker_choices(request: Request):
    """Every active employee. A block can name anyone, not only the same department."""
    _scope_from_request(request)
    return [
        {"id": e["id"], "name": e["name"], "department_name": e.get("department_name") or ""}
        for e in list_employees(None, "Active")
    ]


@router.post("/tasks/reassign-day")
def post_reassign_day(body: ReassignDayIn, request: Request):
    """One-day mandatory reassignment clone to the Backup Person (or optional override)."""
    scope = _scope_from_request(request)
    from ..db.hrm_db import get_responsibility_owner

    assert_responsibility_in_scope(scope, body.original_responsibility_id)
    if not scope.can_edit_assignments:
        owner = get_responsibility_owner(body.original_responsibility_id)
        if owner is None or int(scope.employee_id or 0) != int(owner):
            raise HTTPException(403, "You can only reassign your own responsibilities")
    if body.to_employee_id:
        assert_employee_in_scope(scope, body.to_employee_id)
    _, name = _recorder_from_request(request)
    try:
        cid = reassign_mandatory_for_day(
            original_responsibility_id=body.original_responsibility_id,
            to_employee_id=body.to_employee_id,
            reassignment_date=body.reassignment_date,
            assigned_by=body.assigned_by or name,
        )
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True, "clone_id": cid}


@router.post("/tasks/reassign-range")
def post_reassign_range(body: ReassignRangeIn, request: Request):
    """Mandatory reassignment clones for each day in [date_from, date_to] → Backup Person."""
    scope = _scope_from_request(request)
    from ..db.hrm_db import get_responsibility_owner

    assert_responsibility_in_scope(scope, body.original_responsibility_id)
    if not scope.can_edit_assignments:
        owner = get_responsibility_owner(body.original_responsibility_id)
        if owner is None or int(scope.employee_id or 0) != int(owner):
            raise HTTPException(403, "You can only reassign your own responsibilities")
    if body.to_employee_id:
        assert_employee_in_scope(scope, body.to_employee_id)
    _, name = _recorder_from_request(request)
    try:
        ids = reassign_mandatory_for_range(
            original_responsibility_id=body.original_responsibility_id,
            to_employee_id=body.to_employee_id,
            date_from=body.date_from,
            date_to=body.date_to,
            assigned_by=body.assigned_by or name,
        )
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True, "clone_ids": ids, "days": len(ids)}


@router.post("/tasks/reassign-clones/{clone_id}/mark")
def post_mark_reassignment(clone_id: int, body: ReassignMarkIn, request: Request):
    scope = _scope_from_request(request)
    _, name = _recorder_from_request(request)
    ok = mark_reassignment_clone(
        clone_id,
        body.status,
        marked_by=body.marked_by or name,
        remarks=body.remarks or "",
    )
    if ok is True:
        return {"ok": True}
    if ok == "window_closed":
        raise HTTPException(409, "Reassignment mark window closed")
    if ok == "invalid_status":
        raise HTTPException(400, "Invalid status")
    raise HTTPException(404, "Reassignment not found")


@router.post("/tasks/process-auto-closures")
def post_process_auto_closures(request: Request):
    """HOD/Admin: auto-Missed + auto-Approve linked after IST task date + 2 days."""
    scope = _scope_from_request(request)
    assert_hrm_hod_or_admin(scope)
    _, name = _recorder_from_request(request)
    return process_auto_closures_ist(actor=name or "system-auto")


@router.get("/tasks/logs")
def get_logs(
    request: Request,
    department_id: Optional[int] = None,
    employee_id: Optional[int] = None,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
):
    scope = _scope_from_request(request)
    dept_f, emp_f = hrm_scope_filters(scope, department_id=department_id, employee_id=employee_id)
    if emp_f == -1 or dept_f == -1:
        return []
    return get_task_logs(dept_f, emp_f, from_date, to_date)


@router.get("/issues/users")
def get_issue_users(request: Request, q: Optional[str] = None, limit: int = 100):
    """Active ERP users for Employee / Caused By searchable pickers."""
    _scope_from_request(request)  # must be authenticated
    return search_active_users(q or "", limit=min(max(limit, 1), 500))


@router.get("/issues/meta")
def get_issue_meta(request: Request):
    _scope_from_request(request)
    return {
        "statuses": ["Open", "Resolve", "Hold", "Cancel"],
        "status_colors": {
            "Open": "blue",
            "Resolve": "green",
            "Hold": "orange",
            "Cancel": "red",
        },
        "issue_types": [
            "General",
            "Discipline",
            "Quality",
            "Attendance",
            "Behaviour",
            "Task Failure",
            "Dependency Missed",
            "Policy Violation",
            "Workplace Incident",
            "Performance",
            "Complaint",
        ],
        "severities": ["Minor", "Moderate", "Major"],
    }


@router.get("/issues")
def get_issues(
    request: Request,
    employee_id: Optional[int] = None,
    department_id: Optional[int] = None,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
    status: Optional[str] = None,
    caused_by_employee_id: Optional[int] = None,
    caused_by_user_id: Optional[int] = None,
    recorded_by_user_id: Optional[int] = None,
    recorded_by: Optional[str] = None,
    subject_user_id: Optional[int] = None,
    designation: Optional[str] = None,
    q: Optional[str] = None,
):
    scope = _scope_from_request(request)
    dept_f, emp_f = hrm_scope_filters(scope, department_id=department_id, employee_id=employee_id)
    if emp_f == -1 or dept_f == -1:
        return []
    _enforce_list_employee_scope(scope, emp_f)
    return list_issues(
        emp_f,
        dept_f,
        from_date,
        to_date,
        status=status,
        caused_by_employee_id=caused_by_employee_id,
        caused_by_user_id=caused_by_user_id,
        recorded_by_user_id=recorded_by_user_id,
        recorded_by=recorded_by,
        subject_user_id=subject_user_id,
        designation=designation,
        q=q,
    )


@router.get("/issues/notifications")
def get_issue_notifications(request: Request, limit: int = 50, unread_only: bool = False):
    _scope_from_request(request)
    return list_issue_notifications(limit=limit, unread_only=unread_only)


@router.get("/issues/{issue_id}/history")
def get_issue_history(issue_id: int, request: Request):
    scope = _scope_from_request(request)
    from ..db.hrm_db import get_issue_employee_id

    eid = get_issue_employee_id(issue_id)
    if eid is None:
        raise HTTPException(404, "Issue not found")
    assert_employee_in_scope(scope, eid)
    return list_issue_history(issue_id)


@router.get("/issues/{issue_id}/comments")
def get_issue_comments_route(issue_id: int, request: Request):
    scope = _scope_from_request(request)
    from ..db.hrm_db import get_issue_employee_id

    eid = get_issue_employee_id(issue_id)
    if eid is None:
        raise HTTPException(404, "Issue not found")
    assert_employee_in_scope(scope, eid)
    return list_issue_comments(issue_id)


@router.post("/issues/{issue_id}/comments")
def post_issue_comment(issue_id: int, body: IssueCommentIn, request: Request):
    scope = _scope_from_request(request)
    from ..db.hrm_db import get_issue_employee_id

    eid = get_issue_employee_id(issue_id)
    if eid is None:
        raise HTTPException(404, "Issue not found")
    assert_employee_in_scope(scope, eid)
    uid, uname = _recorder_from_request(request)
    try:
        cid = add_issue_comment(issue_id, body.comment_text, user_id=uid, user_name=uname)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True, "id": cid}


@router.get("/issues/{issue_id}/attachments")
def get_issue_attachments_route(issue_id: int, request: Request):
    scope = _scope_from_request(request)
    from ..db.hrm_db import get_issue_employee_id

    eid = get_issue_employee_id(issue_id)
    if eid is None:
        raise HTTPException(404, "Issue not found")
    assert_employee_in_scope(scope, eid)
    return list_issue_attachments(issue_id)


@router.post("/issues/{issue_id}/attachments")
def post_issue_attachment(issue_id: int, body: IssueAttachmentIn, request: Request):
    scope = _scope_from_request(request)
    if not scope.can_edit_issues:
        raise HTTPException(403, "Not permitted to add attachments")
    from ..db.hrm_db import get_issue_employee_id

    eid = get_issue_employee_id(issue_id)
    if eid is None:
        raise HTTPException(404, "Issue not found")
    assert_employee_in_scope(scope, eid)
    uid, uname = _recorder_from_request(request)
    try:
        aid = add_issue_attachment(
            issue_id, body.model_dump(), user_id=uid, user_name=uname
        )
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True, "id": aid}


@router.post("/issues")
def post_issue(body: IssueIn, request: Request):
    scope = _scope_from_request(request)
    if not scope.can_create_issues:
        raise HTTPException(403, "Not permitted to create issues")
    payload = body.model_dump()
    # Never trust client recorded_by
    payload.pop("recorded_by", None)
    uid, uname = _recorder_from_request(request)
    payload["recorded_by"] = uname
    payload["recorded_by_user_id"] = uid

    employee_id = body.employee_id
    subject_user_id = body.subject_user_id
    if subject_user_id:
        try:
            resolved = _resolve_subject_from_user(subject_user_id, employee_id)
        except HTTPException:
            raise
        payload["employee_id"] = resolved["employee_id"]
        payload["subject_user_id"] = resolved["subject_user_id"]
        payload["subject_user_name"] = resolved["subject_user_name"]
        if not payload.get("department_id") and resolved.get("department_id"):
            payload["department_id"] = resolved["department_id"]
        if not payload.get("designation") and resolved.get("designation"):
            payload["designation"] = resolved["designation"]
        employee_id = resolved["employee_id"]
    if not employee_id:
        raise HTTPException(400, "employee_id or subject_user_id is required")
    assert_employee_in_scope(scope, int(employee_id))

    if body.caused_by_user_id:
        cu = get_user_by_id(int(body.caused_by_user_id))
        if not cu or not int(cu.get("active") or 0):
            raise HTTPException(400, "Caused By user is inactive or not found")
        payload["caused_by_user_id"] = int(cu["id"])
        payload["caused_by_user_name"] = (cu.get("full_name") or cu.get("username") or "").strip()
        if cu.get("employee_id"):
            payload["caused_by_employee_id"] = int(cu["employee_id"])
            try:
                assert_employee_in_scope(scope, int(cu["employee_id"]))
            except HTTPException:
                # Caused-by may be outside scope (cross-dept) when recording for own team — allow name store
                pass
    elif body.caused_by_employee_id:
        assert_employee_in_scope(scope, body.caused_by_employee_id)

    try:
        iid = create_issue(payload)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True, "id": iid, "recorded_by": uname, "recorded_by_user_id": uid}


@router.patch("/issues/{issue_id}")
def patch_issue(issue_id: int, body: IssueUpdateIn, request: Request):
    scope = _scope_from_request(request)
    if not scope.can_edit_issues:
        raise HTTPException(403, "Not permitted to edit issues")
    from ..db.hrm_db import get_issue_employee_id

    eid = get_issue_employee_id(issue_id)
    if eid is None:
        raise HTTPException(404, "Issue not found")
    assert_employee_in_scope(scope, eid)
    uid, uname = _recorder_from_request(request)
    data = body.model_dump(exclude_unset=True)
    # Strip immutable fields if client tries
    data.pop("recorded_by", None)
    data.pop("recorded_by_user_id", None)
    if data.get("subject_user_id"):
        resolved = _resolve_subject_from_user(int(data["subject_user_id"]), data.get("employee_id"))
        data["employee_id"] = resolved["employee_id"]
        data["subject_user_id"] = resolved["subject_user_id"]
        data["subject_user_name"] = resolved["subject_user_name"]
        assert_employee_in_scope(scope, int(data["employee_id"]))
    elif data.get("employee_id"):
        assert_employee_in_scope(scope, int(data["employee_id"]))
    if data.get("caused_by_user_id"):
        cu = get_user_by_id(int(data["caused_by_user_id"]))
        if not cu or not int(cu.get("active") or 0):
            raise HTTPException(400, "Caused By user is inactive or not found")
        data["caused_by_user_id"] = int(cu["id"])
        data["caused_by_user_name"] = (cu.get("full_name") or cu.get("username") or "").strip()
        if cu.get("employee_id"):
            data["caused_by_employee_id"] = int(cu["employee_id"])
    try:
        result = update_issue(issue_id, data, user_id=uid, user_name=uname)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return result


@router.patch("/issues/{issue_id}/status")
def patch_issue_status(issue_id: int, body: IssueStatusIn, request: Request):
    scope = _scope_from_request(request)
    uid, uname = _recorder_from_request(request)
    raw = get_issue_raw(issue_id)
    recorder = bool(raw and (
        (raw.get("recorded_by_user_id") and uid and int(raw["recorded_by_user_id"]) == int(uid))
        or (uname and str(raw.get("recorded_by") or "").strip().lower() == uname.strip().lower())
    ))
    cancelling = (body.status or "") in ("Cancel", "Cancelled")
    if not scope.can_change_issue_status and not (cancelling and recorder):
        raise HTTPException(403, "Not permitted to change issue status")
    from ..db.hrm_db import get_issue_employee_id

    eid = get_issue_employee_id(issue_id)
    if eid is None:
        raise HTTPException(404, "Issue not found")
    if not (cancelling and recorder):
        assert_employee_in_scope(scope, eid)
    try:
        return update_issue_status(
            issue_id,
            body.status,
            resolution=body.resolution or "",
            user_id=uid,
            user_name=uname,
        )
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/issues/{issue_id}/accept")
def post_accept_fault(issue_id: int, request: Request, body: IssueResolveIn):
    scope = _scope_from_request(request)
    from ..db.hrm_db import get_issue_employee_id

    eid = get_issue_employee_id(issue_id)
    if eid is None:
        raise HTTPException(404, "Fault not found")
    if scope.employee_id and int(scope.employee_id) != int(eid) and not scope.can_change_issue_status:
        raise HTTPException(403, "Only the concerned employee can accept this fault")
    uid, uname = _recorder_from_request(request)
    try:
        return accept_fault(
            issue_id, reason=body.resolution or "", user_id=uid, user_name=uname, employee_id=eid
        )
    except PermissionError as e:
        raise HTTPException(403, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/issues/{issue_id}/dispute")
def post_dispute_fault(issue_id: int, request: Request, body: IssueResolveIn):
    scope = _scope_from_request(request)
    from ..db.hrm_db import get_issue_employee_id

    eid = get_issue_employee_id(issue_id)
    if eid is None:
        raise HTTPException(404, "Fault not found")
    if scope.employee_id and int(scope.employee_id) != int(eid) and not scope.can_change_issue_status:
        raise HTTPException(403, "Only the concerned employee can dispute this fault")
    uid, uname = _recorder_from_request(request)
    try:
        return dispute_fault(
            issue_id, reply=body.resolution or "", user_id=uid, user_name=uname, employee_id=eid
        )
    except PermissionError as e:
        raise HTTPException(403, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/tasks/logs/{log_id}/clarification-reply")
def post_clarification_reply(log_id: int, request: Request, body: IssueResolveIn):
    scope = _scope_from_request(request)
    if not scope.employee_id:
        raise HTTPException(403, "No employee linked to this login")
    _, name = _recorder_from_request(request)
    ok = reply_task_clarification(
        log_id, body.resolution or "", employee_id=int(scope.employee_id), actor=name
    )
    if ok is True:
        return {"ok": True}
    if ok == "reason_required":
        raise HTTPException(400, "Enter your reply")
    if ok == "forbidden":
        raise HTTPException(403, "Only the employee can reply")
    if ok == "not_pending":
        raise HTTPException(409, "This request is not waiting for a reply")
    raise HTTPException(404, "Task log not found")


@router.patch("/issues/{issue_id}/resolve")
def patch_resolve_issue(issue_id: int, body: IssueResolveIn, request: Request):
    scope = _scope_from_request(request)
    assert_hrm_hod_or_admin(scope)
    from ..db.hrm_db import get_issue_employee_id

    eid = get_issue_employee_id(issue_id)
    if eid is None:
        raise HTTPException(404, "Issue not found")
    assert_employee_in_scope(scope, eid)
    uid, uname = _recorder_from_request(request)
    resolve_issue(issue_id, body.resolution or "", user_id=uid, user_name=uname)
    return {"ok": True, "status": "Resolve"}


@router.delete("/issues/{issue_id}")
def delete_issue_route(issue_id: int, request: Request):
    scope = _scope_from_request(request)
    if not scope.can_delete_issues:
        raise HTTPException(403, "Only Admin can cancel/delete issues via this action")
    from ..db.hrm_db import get_issue_employee_id

    eid = get_issue_employee_id(issue_id)
    if eid is None:
        raise HTTPException(404, "Issue not found")
    assert_employee_in_scope(scope, eid)
    uid, uname = _recorder_from_request(request)
    delete_issue(issue_id, user_id=uid, user_name=uname)
    return {"ok": True, "status": "Cancel"}


@router.post("/issues/voice-log")
def post_voice_log(body: VoiceTranscriptionIn, request: Request):
    """Audit voice transcription (success or failure). Failures never block issue create."""
    uid, uname = _recorder_from_request(request)
    tid = log_voice_transcription(
        {
            **body.model_dump(),
            "user_id": uid,
            "user_name": uname,
        }
    )
    return {"ok": True, "id": tid}


@router.get("/hod-dashboard/{department_id}")
def hod_dashboard(
    department_id: int,
    request: Request,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
    employee_id: Optional[int] = None,
):
    scope = _scope_from_request(request)
    assert_department_in_scope(scope, department_id)
    if employee_id is not None:
        assert_employee_in_scope(scope, employee_id)
    return get_hod_dashboard(department_id, from_date, to_date, employee_id=employee_id)


@router.get("/appraisal/{employee_id}")
def appraisal(
    employee_id: int,
    request: Request,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
):
    scope = _scope_from_request(request)
    assert_employee_in_scope(scope, employee_id)
    data = get_appraisal(employee_id, from_date, to_date)
    if not data:
        raise HTTPException(404, "Employee not found")
    return data


@router.get("/employee-check/{employee_id}")
def employee_day_check(
    employee_id: int,
    request: Request,
    check_date: Optional[str] = None,
):
    """What the employee worked on vs did not for a given day (default today)."""
    scope = _scope_from_request(request)
    assert_employee_check_access(scope, employee_id)
    # Employees and HOD (self-check) are limited to today
    if (scope.level == "self" and not scope.can_edit_assignments) or scope.is_hod:
        if check_date and str(check_date)[:10] != today_ist().isoformat():
            raise HTTPException(403, "Employee Check is limited to today's tasks only")
        check_date = today_ist().isoformat()
    data = get_employee_day_check(employee_id, check_date)
    if not data:
        raise HTTPException(404, "Employee not found")
    return data


@router.get("/dwr")
def get_dwr(
    request: Request,
    employee_id: Optional[int] = None,
    department_id: Optional[int] = None,
    check_date: Optional[str] = None,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
):
    """Daily Work Report for a date or date range — scoped by role (self / department / org)."""
    scope = _scope_from_request(request)
    emp_f, dept_f = _report_scope(scope, employee_id, department_id)
    if emp_f == -1:
        return {"check_date": check_date or today_ist().isoformat(), "rows": [], "leave_rows": []}
    try:
        return list_dwr_rows(
            employee_id=emp_f,
            department_id=dept_f,
            check_date=check_date,
            from_date=from_date,
            to_date=to_date,
        )
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


def _report_scope(
    scope: HrmScope, employee_id: Optional[int], department_id: Optional[int]
) -> tuple[Optional[int], Optional[int]]:
    """(employee_id, department_id) filters for reports; employee_id -1 = empty result."""
    if scope.is_employee:
        if not scope.employee_id:
            raise HTTPException(403, "No employee linked to this login")
        if employee_id is not None and int(employee_id) != int(scope.employee_id):
            raise HTTPException(403, "You can only view your own working report")
        return int(scope.employee_id), None
    if scope.is_hod:
        dept_f, emp_f = hrm_scope_filters(scope, department_id=department_id, employee_id=employee_id)
        if emp_f == -1 or dept_f == -1:
            return -1, None
        if emp_f:
            assert_employee_in_scope(scope, emp_f)
        return emp_f, (dept_f if not emp_f else None)
    if not scope.can_manage_org and not scope.can_edit_assignments:
        raise HTTPException(403, "Not allowed to view this report")
    if employee_id is not None:
        assert_employee_in_scope(scope, employee_id)
    if department_id is not None:
        assert_department_in_scope(scope, department_id)
    return employee_id, department_id


@router.get("/reports/working-hours")
def get_working_hours_report(
    request: Request,
    employee_id: Optional[int] = None,
    department_id: Optional[int] = None,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
):
    """Total Office Time vs Actual Working Hours (time slots) vs Free Time, with free gaps."""
    scope = _scope_from_request(request)
    emp_f, dept_f = _report_scope(scope, employee_id, department_id)
    d0 = str(from_date or today_ist().isoformat())[:10]
    d1 = str(to_date or d0)[:10]
    if emp_f == -1:
        return {"from_date": d0, "to_date": d1, "rows": [], "employees": [], "totals": {}}
    try:
        return hrm_worktime.working_hours_report(
            scoped_employee_ids(employee_id=emp_f, department_id=dept_f), d0, d1
        )
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/reports/attendance")
def get_attendance_report(
    request: Request,
    employee_id: Optional[int] = None,
    department_id: Optional[int] = None,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
):
    """Attendance, office time, working time and free time. No task or approval data."""
    scope = _scope_from_request(request)
    emp_f, dept_f = _report_scope(scope, employee_id, department_id)
    d0 = str(from_date or today_ist().isoformat())[:10]
    d1 = str(to_date or d0)[:10]
    if emp_f == -1:
        return {"from_date": d0, "to_date": d1, "employees": []}
    try:
        return hrm_worktime.attendance_report(
            scoped_employee_ids(employee_id=emp_f, department_id=dept_f), d0, d1
        )
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/employee-check/{employee_id}/mark-unmarked-missed")
def employee_mark_unmarked_missed(
    employee_id: int,
    request: Request,
    check_date: Optional[str] = None,
):
    """HOD/Admin: auto-mark unmarked Daily responsibilities as Missed for the day."""
    scope = _scope_from_request(request)
    assert_hrm_hod_or_admin(scope)
    assert_employee_in_scope(scope, employee_id)
    user = getattr(request.state, "user", None) or {}
    marked_by = str(user.get("full_name") or user.get("sub") or user.get("username") or "admin")
    return mark_unmarked_daily_as_missed(employee_id, check_date, marked_by=marked_by)


@router.get("/performance")
def performance(
    request: Request,
    department_id: Optional[int] = None,
    employee_id: Optional[int] = None,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
):
    scope = _scope_from_request(request)
    dept_f, emp_f = hrm_scope_filters(scope, department_id=department_id, employee_id=employee_id)
    if dept_f == -1 or emp_f == -1:
        return []
    _enforce_list_employee_scope(scope, emp_f)
    rows = get_performance(dept_f, from_date, to_date)
    if emp_f is not None and emp_f > 0:
        rows = [r for r in rows if int(r.get("employee_id") or 0) == int(emp_f)]
    return rows


@router.get("/one-time-tasks")
def get_one_time_tasks(
    request: Request,
    employee_id: Optional[int] = None,
    department_id: Optional[int] = None,
    status: Optional[str] = None,
    assigned_by_me: Optional[int] = None,
):
    scope = _scope_from_request(request)
    if assigned_by_me:
        rows = assignment_wf.list_assigned_by_me(assignment_wf.ENTITY_TASK, scope.employee_id)
        return [r for r in rows if not status or r.get("status") == status]
    dept_f, emp_f = hrm_scope_filters(scope, department_id=department_id, employee_id=employee_id)
    if emp_f == -1 or dept_f == -1:
        return []
    _enforce_list_employee_scope(scope, emp_f)
    return list_one_time_tasks(emp_f, dept_f, status=status)


@router.post("/one-time-tasks")
def post_one_time_task(body: OneTimeTaskIn, request: Request):
    scope = _scope_from_request(request)
    if not scope.can_assign_work:
        raise HTTPException(403, "You are not allowed to assign tasks")
    if scope.is_hod and scope.employee_id and int(body.employee_id) == int(scope.employee_id):
        raise HTTPException(403, "HOD cannot add a task for themselves")
    if scope.is_employee and int(body.employee_id) == int(scope.employee_id or 0):
        raise HTTPException(403, "Employees cannot add a task for themselves")
    assert_assignment_target_employee(scope, body.employee_id)
    data = body.model_dump()
    links, voice = _clean_assignment_attachments(data)
    # Backup person is no longer collected on Assign Task — ignore if sent
    data.pop("backup_employee_id", None)
    data.pop("backup_allocation_value", None)
    data.pop("backup_allocation_unit", None)
    data["require_backup"] = False
    linked_id = data.get("linked_to_employee_id")
    if linked_id:
        if int(linked_id) == int(body.employee_id):
            raise HTTPException(400, "Linked person must be different from the assigned employee")
        assert_assignment_target_employee(scope, int(linked_id))
    _, name = _recorder_from_request(request)
    if not (data.get("assigned_by") or "").strip():
        data["assigned_by"] = name if not scope.is_employee else (name or "Self")
    assigner_id, assigner_name = assignment_wf.resolve_assigned_by(
        assigned_by_employee_id=data.get("assigned_by_employee_id"),
        assigned_by_name=data.get("assigned_by") or "",
        fallback_employee_id=scope.employee_id,
        fallback_name=name,
    )
    data["assigned_by"] = assigner_name or data.get("assigned_by") or name
    try:
        tid = create_one_time_task(data)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    wf = assignment_wf.start_assignment_workflow(
        assignment_wf.ENTITY_TASK,
        int(tid),
        assigner_employee_id=assigner_id,
        assigner_name=assigner_name or data.get("assigned_by") or "",
        is_org_manager=scope.can_manage_org,
        remarks=data.get("assign_remarks") or "",
        attachment_links=links,
        voice_note_url=voice,
        created_by_name=name,
        created_by_employee_id=scope.employee_id,
    )
    return {"ok": True, "id": tid, **wf}


@router.patch("/one-time-tasks/{task_id}")
def patch_one_time_task(task_id: int, body: OneTimeTaskUpdate, request: Request):
    scope = _scope_from_request(request)
    owner = get_one_time_task_owner(task_id)
    if owner is None:
        raise HTTPException(404, "Task not found")
    assert_hrm_mutate_responsibility(scope, owner)
    assert_employee_in_scope(scope, owner)
    data = {k: v for k, v in body.model_dump().items() if v is not None}
    if "employee_id" in data:
        assert_employee_in_scope(scope, int(data["employee_id"]))
    update_one_time_task(task_id, data)
    return {"ok": True}


@router.post("/one-time-tasks/{task_id}/extend-deadline")
def post_extend_one_time_deadline(task_id: int, body: ExtendDeadlineIn, request: Request):
    scope = _scope_from_request(request)
    if not scope.employee_id:
        raise HTTPException(400, "No employee linked to this login")
    ok = extend_one_time_deadline(task_id, body.due_date, int(scope.employee_id))
    if ok is True:
        return {"ok": True, "due_date": str(body.due_date)[:10]}
    if ok == "forbidden":
        raise HTTPException(403, "Only the accountable person can extend this deadline")
    if ok == "bad_date":
        raise HTTPException(400, "Enter a valid deadline date")
    if ok == "not_later":
        raise HTTPException(400, "New deadline must be later than the current deadline")
    if ok == "not_open":
        raise HTTPException(409, "This task is not waiting on a deadline")
    raise HTTPException(404, "Task not found")


@router.delete("/one-time-tasks/{task_id}")
def del_one_time_task(task_id: int, request: Request):
    scope = _scope_from_request(request)
    owner = get_one_time_task_owner(task_id)
    if owner is None:
        raise HTTPException(404, "Task not found")
    assert_employee_in_scope(scope, owner)
    assert_hrm_delete_allowed(scope)
    cancel_one_time_task(task_id)
    assignment_wf.mark_cancelled_if_open(assignment_wf.ENTITY_TASK, task_id)
    return {"ok": True}


@router.post("/one-time-tasks/{task_id}/start")
def post_start_one_time_task(task_id: int, request: Request):
    scope = _scope_from_request(request)
    owner = get_one_time_task_owner(task_id)
    if owner is None:
        raise HTTPException(404, "Task not found")
    assert_employee_in_scope(scope, owner)
    if scope.is_employee and scope.employee_id != owner:
        raise HTTPException(403, "You can only start your own tasks")
    _assert_office_open_for_timer(scope, owner)
    _, name = _recorder_from_request(request)
    ok = start_one_time_task(task_id, actor=name)
    if ok is True:
        return {"ok": True}
    if ok == "paused":
        raise HTTPException(400, "Task is paused — use Resume")
    raise HTTPException(400, "Task cannot be started (must be Pending or Rejected)")


@router.post("/one-time-tasks/{task_id}/pause")
def post_pause_one_time_task(task_id: int, request: Request):
    scope = _scope_from_request(request)
    owner = get_one_time_task_owner(task_id)
    if owner is None:
        raise HTTPException(404, "Task not found")
    assert_employee_in_scope(scope, owner)
    if scope.is_employee and scope.employee_id != owner:
        raise HTTPException(403, "You can only pause your own tasks")
    _, name = _recorder_from_request(request)
    ok = pause_one_time_task(task_id, actor=name)
    if ok is True:
        return {"ok": True}
    if ok == "not_active":
        raise HTTPException(400, "Task must be In Progress to pause")
    raise HTTPException(400, "Could not pause task")


@router.post("/one-time-tasks/{task_id}/resume")
def post_resume_one_time_task(task_id: int, request: Request):
    scope = _scope_from_request(request)
    owner = get_one_time_task_owner(task_id)
    if owner is None:
        raise HTTPException(404, "Task not found")
    assert_employee_in_scope(scope, owner)
    if scope.is_employee and scope.employee_id != owner:
        raise HTTPException(403, "You can only resume your own tasks")
    _assert_office_open_for_timer(scope, owner)
    _, name = _recorder_from_request(request)
    ok = resume_one_time_task(task_id, actor=name)
    if ok is True:
        return {"ok": True}
    if ok == "not_active":
        raise HTTPException(400, "Task must be In Progress (paused) to resume")
    raise HTTPException(400, "Could not resume task")


@router.post("/one-time-tasks/{task_id}/complete")
def post_complete_one_time_task(task_id: int, body: OneTimeTaskNotesIn, request: Request):
    scope = _scope_from_request(request)
    owner = get_one_time_task_owner(task_id)
    if owner is None:
        raise HTTPException(404, "Task not found")
    assert_employee_in_scope(scope, owner)
    if scope.is_employee and scope.employee_id != owner:
        raise HTTPException(403, "You can only complete your own tasks")
    _, name = _recorder_from_request(request)
    res = complete_one_time_task(
        task_id,
        body.notes or "",
        break_decision=_clean_break_decision(body.break_decision),
        actor=name,
        outcome=body.outcome or "Done",
        blocker_employee_id=body.blocker_employee_id,
    )
    if isinstance(res, dict) and res.get("status") == "break_confirm":
        return _break_confirm_payload(res)
    if res == "reason_required":
        raise HTTPException(400, "A reason is required for Missed")
    if res == "blocker_required":
        raise HTTPException(400, "Select the employee who is blocking this task, and a reason")
    if res is not True:
        raise HTTPException(400, "Task must be In Progress to mark complete")
    return {"ok": True}


def _assert_may_review_one_time(scope: HrmScope, task_id: int, owner: int) -> None:
    """HOD/Admin in scope, or the person who assigned the task / its accountable person."""
    if scope.employee_id and int(scope.employee_id) != int(owner):
        conn = H._connect()
        try:
            row = conn.execute(
                "SELECT assigned_by_employee_id, linked_to_employee_id FROM one_time_tasks WHERE id=?",
                (int(task_id),),
            ).fetchone()
        finally:
            conn.close()
        if row:
            approver = row["linked_to_employee_id"] or row["assigned_by_employee_id"]
            if approver and int(approver) == int(scope.employee_id):
                return
    assert_employee_in_scope(scope, owner)
    if scope.is_employee:
        raise HTTPException(403, "HOD approval required")


@router.post("/one-time-tasks/{task_id}/approve")
def post_approve_one_time_task(task_id: int, body: OneTimeTaskApprovalIn, request: Request):
    # Approve requires Achieved %; Reject is handled by the reject endpoint.
    scope = _scope_from_request(request)
    owner = get_one_time_task_owner(task_id)
    if owner is None:
        raise HTTPException(404, "Task not found")
    _assert_may_review_one_time(scope, task_id, owner)
    outcome = ""
    conn = H._connect()
    try:
        got = conn.execute(
            "SELECT COALESCE(completion_status,'') AS completion_status FROM one_time_tasks WHERE id=?",
            (int(task_id),),
        ).fetchone()
        outcome = str(got["completion_status"] or "") if got else ""
    finally:
        conn.close()
    if outcome != "N/A" and (body.achievement_pct is None or not 0 <= body.achievement_pct <= 100):
        raise HTTPException(400, "Enter achieved % from 0 to 100")
    ok = approve_one_time_task(task_id, body.approved_by or "", body.notes or "", body.achievement_pct)
    if ok == "bad_pct":
        raise HTTPException(400, "Enter achieved % from 0 to 100")
    if not ok:
        raise HTTPException(400, "Task must be Done to approve")
    return {"ok": True, "achievement_pct": body.achievement_pct}


@router.post("/one-time-tasks/{task_id}/reject")
def post_reject_one_time_task(task_id: int, body: OneTimeTaskApprovalIn, request: Request):
    scope = _scope_from_request(request)
    owner = get_one_time_task_owner(task_id)
    if owner is None:
        raise HTTPException(404, "Task not found")
    _assert_may_review_one_time(scope, task_id, owner)
    notes = (body.notes or "").strip()
    if not notes:
        raise HTTPException(400, "Enter a rejection reason")
    # Reject: reason mandatory; Achieved % is not required.
    ok = reject_one_time_task(task_id, body.approved_by or "", notes, None)
    if ok == "reason_required":
        raise HTTPException(400, "Enter a rejection reason")
    if not ok:
        raise HTTPException(400, "Task must be Done to reject")
    return {"ok": True}


@router.post("/one-time-tasks/{task_id}/manual-duration")
def post_manual_duration(task_id: int, body: ManualDurationIn, request: Request):
    scope = _scope_from_request(request)
    owner = get_one_time_task_owner(task_id)
    if owner is None:
        raise HTTPException(404, "Task not found")
    assert_employee_in_scope(scope, owner)
    # Assignee or assigners with edit rights can set duration
    if scope.is_employee and scope.employee_id != owner and not scope.can_edit_assignments:
        raise HTTPException(403, "Not allowed to set duration")
    try:
        mins = set_manual_task_duration(task_id, body.duration)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True, "duration_minutes": mins}


@router.post("/one-time-tasks/{task_id}/hold")
def post_hold_one_time_task(task_id: int, body: TaskHoldIn, request: Request):
    """Put a task On Hold until resume_date — hidden from Task tab / Employee Check, no time accrues."""
    scope = _scope_from_request(request)
    assert_hrm_hod_or_admin(scope)
    owner = get_one_time_task_owner(task_id)
    if owner is None:
        raise HTTPException(404, "Task not found")
    assert_employee_in_scope(scope, owner)
    _, name = _recorder_from_request(request)
    res = hold_one_time_task(task_id, body.resume_date, reason=body.reason or "", actor=name)
    if res is True:
        return {"ok": True}
    messages = {
        "invalid_date": "Resume Date must be YYYY-MM-DD",
        "resume_in_past": "Resume Date must be after today",
        "not_holdable": "Only Pending, In Progress or Rejected tasks can be put on hold",
    }
    raise HTTPException(400, messages.get(res, "Could not put task on hold"))


@router.post("/one-time-tasks/{task_id}/unhold")
def post_unhold_one_time_task(task_id: int, request: Request):
    scope = _scope_from_request(request)
    assert_hrm_hod_or_admin(scope)
    owner = get_one_time_task_owner(task_id)
    if owner is None:
        raise HTTPException(404, "Task not found")
    assert_employee_in_scope(scope, owner)
    _, name = _recorder_from_request(request)
    if not resume_held_task_now(task_id, actor=name):
        raise HTTPException(400, "Task is not on hold")
    return {"ok": True}


# ── Time slots (pause/resume work periods) ───────────────────────────────────

_SLOT_ERRORS = {
    "not_found": (404, "Time slot not found"),
    "invalid_time": (400, "Invalid time — use HH:MM or YYYY-MM-DD HH:MM"),
    "missing_time": (400, "Start and end time are required"),
    "slot_open": (400, "Slot is still running — pause the timer before editing its end time"),
    "status_locked": (400, "Status already marked — ask your HOD to edit time"),
    "invalid_range": (400, "End time must be after start time"),
    "future_time": (400, "Time cannot be in the future"),
    "invalid_entity": (400, "entity_type must be responsibility or one_time"),
    "overlap_running": (409, "This time overlaps a timer that is still running — pause it first, then enter the time"),
}


@contextmanager
def _overlap_http():
    try:
        yield
    except hrm_worktime.SlotOverlap as e:
        raise HTTPException(
            409, {"code": "overlap", "message": str(e), "conflicts": e.conflicts}
        ) from e


def _slot_result(res):
    if isinstance(res, str):
        code, msg = _SLOT_ERRORS.get(res, (400, "Could not save time slot"))
        raise HTTPException(code, msg)
    return {"ok": True, "slot": res}


def _assert_slot_access(scope: HrmScope, employee_id: int, log_date: str) -> bool:
    """Returns allow_override. Owners edit own slots (today only for employees); HOD/Admin in scope."""
    is_owner = bool(scope.employee_id) and int(scope.employee_id) == int(employee_id)
    if scope.can_edit_assignments:
        if not is_owner:
            assert_employee_in_scope(scope, employee_id)
        return True
    if not is_owner:
        raise HTTPException(403, "You can only edit your own time slots")
    _enforce_self_check_today(scope, log_date)
    return False


@router.patch("/time-slots/{slot_id}")
def patch_time_slot(slot_id: int, body: TimeSlotEditIn, request: Request):
    scope = _scope_from_request(request)
    slot = hrm_worktime.get_slot(slot_id)
    if not slot:
        raise HTTPException(404, "Time slot not found")
    allow = _assert_slot_access(scope, int(slot["employee_id"]), str(slot.get("log_date") or ""))
    _, name = _recorder_from_request(request)
    with _overlap_http():
        res = hrm_worktime.edit_time_slot(
            slot_id,
            started_at=body.started_at,
            ended_at=body.ended_at,
            notes=body.notes,
            actor=name,
            allow_override=allow,
            resolve_overlap=body.resolve_overlap,
        )
    return _slot_result(res)


@router.post("/time-slots")
def post_time_slot(body: TimeSlotAddIn, request: Request):
    scope = _scope_from_request(request)
    if body.entity_type == SLOT_RESP:
        if not body.responsibility_id:
            raise HTTPException(400, "responsibility_id is required")
        log_date = str(body.log_date or today_ist().isoformat())[:10]
        assert_responsibility_in_scope(scope, int(body.responsibility_id), log_date=log_date)
        owner = _timer_scope_employee(int(body.responsibility_id), log_date)
    else:
        if not body.task_id:
            raise HTTPException(400, "task_id is required")
        owner = get_one_time_task_owner(int(body.task_id))
        log_date = str(body.started_at or "")[:10] if len(str(body.started_at or "")) >= 10 else today_ist().isoformat()
    if owner is None:
        raise HTTPException(404, "Not found")
    allow = _assert_slot_access(scope, int(owner), log_date)
    _, name = _recorder_from_request(request)
    started = body.started_at if len(body.started_at) > 5 else f"{log_date} {body.started_at}"
    ended = body.ended_at if len(body.ended_at) > 5 else f"{log_date} {body.ended_at}"
    with _overlap_http():
        res = hrm_worktime.add_manual_slot(
            entity_type=body.entity_type,
            entity_id=body.task_id,
            responsibility_id=body.responsibility_id,
            log_date=log_date,
            started_at=started,
            ended_at=ended,
            notes=body.notes or "",
            actor=name,
            allow_override=allow,
            resolve_overlap=body.resolve_overlap,
        )
    return _slot_result(res)


@router.get("/time-slots/{slot_id}/audit")
def get_time_slot_audit(slot_id: int, request: Request):
    scope = _scope_from_request(request)
    slot = hrm_worktime.get_slot(slot_id)
    if not slot:
        raise HTTPException(404, "Time slot not found")
    if not (scope.employee_id and int(scope.employee_id) == int(slot["employee_id"])):
        assert_employee_in_scope(scope, int(slot["employee_id"]))
    return {"slot": slot, "audit": hrm_worktime.slot_audit(slot_id)}


@router.get("/task-logs/{task_log_id}/status-audit")
def get_task_log_status_audit(task_log_id: int, request: Request):
    scope = _scope_from_request(request)
    emp = H.get_task_log_employee(task_log_id)
    if emp is None:
        raise HTTPException(404, "Status record not found")
    if not (scope.employee_id and int(scope.employee_id) == int(emp)):
        assert_employee_in_scope(scope, emp)
    return {"task_log_id": task_log_id, "employee_id": emp, "audit": H.task_log_status_audit(task_log_id)}


# ── Office time (independent of work time) ───────────────────────────────────


def _office_subject(scope: HrmScope, employee_id: Optional[int]) -> int:
    if employee_id is None or (scope.employee_id and int(employee_id) == int(scope.employee_id)):
        if not scope.employee_id:
            raise HTTPException(403, "No employee linked to this login")
        return int(scope.employee_id)
    if not scope.can_edit_assignments:
        raise HTTPException(403, "You can only manage your own office time")
    assert_employee_in_scope(scope, int(employee_id))
    return int(employee_id)


@router.get("/office/{employee_id}")
def get_office_summary(employee_id: int, request: Request, check_date: Optional[str] = None):
    scope = _scope_from_request(request)
    if not (scope.employee_id and int(scope.employee_id) == int(employee_id)):
        assert_employee_in_scope(scope, employee_id)
    day = str(check_date or today_ist().isoformat())[:10]
    return hrm_worktime.day_time_summary(employee_id, day)


@router.get("/office/{employee_id}/close-check")
def get_office_close_check(employee_id: int, request: Request):
    scope = _scope_from_request(request)
    if not (scope.employee_id and int(scope.employee_id) == int(employee_id)):
        assert_employee_in_scope(scope, employee_id)
    day = today_ist().isoformat()
    pending = hrm_worktime.office_close_pending(employee_id, day)
    prior = hrm_worktime.office_close_pending_verifications(employee_id, as_of=day)
    return {
        "can_close": not pending and not prior,
        "pending": pending,
        "pending_verifications": prior,
    }


@router.post("/office/start")
def post_office_start(body: OfficeActionIn, request: Request):
    scope = _scope_from_request(request)
    emp = _office_subject(scope, body.employee_id)
    _, name = _recorder_from_request(request)
    try:
        return hrm_worktime.office_start(emp, actor=name)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/office/close")
def post_office_close(body: OfficeActionIn, request: Request):
    scope = _scope_from_request(request)
    emp = _office_subject(scope, body.employee_id)
    _, name = _recorder_from_request(request)
    try:
        return hrm_worktime.office_close(emp, actor=name)
    except hrm_worktime.OfficeCloseApprovalBlocked as e:
        return JSONResponse(
            status_code=409,
            content={
                "detail": str(e),
                "code": e.code,
                "pending": e.pending,
                "open_approvals": True,
            },
        )
    except hrm_worktime.OfficeCloseBlocked as e:
        return JSONResponse(
            status_code=409,
            content={"detail": str(e), "code": e.code, "pending": e.pending},
        )
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


# ── Leave (backup cover, no ownership change) ────────────────────────────────


@router.get("/leaves")
def get_leaves(
    request: Request,
    employee_id: Optional[int] = None,
    department_id: Optional[int] = None,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
    include_cancelled: bool = False,
):
    scope = _scope_from_request(request)
    emp_f, dept_f = _report_scope(scope, employee_id, department_id)
    if emp_f == -1:
        return []
    return list_leaves(
        employee_ids=scoped_employee_ids(employee_id=emp_f, department_id=dept_f),
        from_date=from_date,
        to_date=to_date,
        include_cancelled=include_cancelled,
    )


@router.post("/leaves")
def post_leave(body: LeaveIn, request: Request):
    scope = _scope_from_request(request)
    emp = _office_subject(scope, body.employee_id)
    _, name = _recorder_from_request(request)
    try:
        return {"ok": True, **create_leave(emp, body.from_date, body.to_date, reason=body.reason or "", actor=name)}
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/leaves/{leave_id}/cancel")
def post_cancel_leave(leave_id: int, request: Request):
    scope = _scope_from_request(request)
    lv = get_leave(leave_id)
    if not lv:
        raise HTTPException(404, "Leave not found")
    _office_subject(scope, int(lv["employee_id"]))
    _, name = _recorder_from_request(request)
    if not cancel_leave(leave_id, actor=name):
        raise HTTPException(400, "Leave is already cancelled")
    return {"ok": True}


# ── Holidays (company calendar for schedule shifting) ────────────────────────


@router.get("/holidays")
def get_holidays(request: Request, year: Optional[int] = None):
    _scope_from_request(request)
    rows = list_holidays()
    if year:
        rows = [r for r in rows if str(r.get("holiday_date") or "").startswith(f"{int(year)}-")]
    return rows


@router.post("/holidays")
def post_holiday(body: HolidayIn, request: Request):
    scope = _scope_from_request(request)
    if not scope.can_manage_org:
        raise HTTPException(403, "Only Admin can manage holidays")
    _, name = _recorder_from_request(request)
    try:
        d = upsert_holiday(body.holiday_date, body.name or "", actor=name)
    except ValueError as e:
        raise HTTPException(400, "Holiday date must be YYYY-MM-DD") from e
    return {"ok": True, "holiday_date": d}


@router.delete("/holidays/{holiday_date}")
def del_holiday(holiday_date: str, request: Request):
    scope = _scope_from_request(request)
    if not scope.can_manage_org:
        raise HTTPException(403, "Only Admin can manage holidays")
    _, name = _recorder_from_request(request)
    if not delete_holiday(holiday_date, actor=name):
        raise HTTPException(404, "Holiday not found")
    return {"ok": True}


@router.post("/automations/run")
def post_run_automations(request: Request):
    """Admin: run auto-approve (2 days), hold auto-resume and leave restoration now."""
    scope = _scope_from_request(request)
    if not scope.can_manage_org:
        raise HTTPException(403, "Admin only")
    return run_hrm_automations()


@router.get("/dashboard-stats")
def dashboard_stats(request: Request):
    scope = _scope_from_request(request)
    dept_f, emp_f = hrm_scope_filters(scope)
    if dept_f == -1 or emp_f == -1:
        return {"department_count": 0, "total_employees": 0, "hods": []}
    return get_dashboard_stats(
        department_id=dept_f if scope.level == "department" else None,
        employee_id=emp_f if scope.level == "self" else None,
    )


@router.get("/hierarchy")
def hierarchy_get(request: Request):
    scope = _scope_from_request(request)
    if not scope.can_manage_org and not scope.is_hod:
        raise HTTPException(403, "Hierarchy view requires HOD or Admin")
    # Full company chart for Admin and HOD (pictorial tree + all active employees).
    return get_org_hierarchy()


@router.get("/hierarchy/org-chart")
def hierarchy_get_org_chart(request: Request):
    scope = _scope_from_request(request)
    if not scope.can_manage_org and not scope.is_hod:
        raise HTTPException(403, "Hierarchy view requires HOD or Admin")
    from ..db.hrm_db import get_org_chart

    return get_org_chart()


@router.put("/hierarchy/org-chart")
def hierarchy_put_org_chart(request: Request, body: dict = Body(...)):
    """Admin replaces the pictorial Hierarchy chart (rename / add child / remove boxes)."""
    assert_hrm_write_org(_scope_from_request(request))
    from ..db.hrm_db import save_org_chart

    try:
        chart = save_org_chart(body if isinstance(body, dict) else {})
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True, "org_chart": chart}


@router.patch("/hierarchy/department")
def hierarchy_patch_dept(body: HierarchyDeptIn, request: Request):
    assert_hrm_write_org(_scope_from_request(request))
    data = {}
    if body.parent_department_id is not None:
        data["parent_department_id"] = body.parent_department_id
    if body.hod_name is not None:
        data["hod_name"] = body.hod_name
    if data:
        update_department(body.department_id, data)
    return {"ok": True}


@router.patch("/hierarchy/reporting")
def hierarchy_patch_report(body: HierarchyReportIn, request: Request):
    assert_hrm_write_org(_scope_from_request(request))
    try:
        update_employee(
            body.employee_id,
            {"reports_to_employee_id": body.reports_to_employee_id},
        )
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True}


@router.get("/reports/tasks")
def task_based_report(
    request: Request,
    department_id: Optional[int] = None,
    employee_id: Optional[int] = None,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
    priority: Optional[str] = None,
    status: Optional[str] = None,
):
    scope = _scope_from_request(request)
    dept_f, emp_f = hrm_scope_filters(scope, department_id=department_id, employee_id=employee_id)
    if dept_f == -1 or emp_f == -1:
        return []
    _enforce_list_employee_scope(scope, emp_f)
    return get_task_based_report(
        department_id=dept_f,
        employee_id=emp_f,
        from_date=from_date,
        to_date=to_date,
        priority=priority,
        status=status,
    )


@router.get("/reports/attendance-monitor")
def get_attendance_monitor(
    request: Request,
    work_date: Optional[str] = None,
    department_id: Optional[int] = None,
    employee_id: Optional[int] = None,
    reporting_hod_id: Optional[int] = None,
    attendance_status: str = "",
    hrm_started: str = "",
    work_started: str = "",
):
    """Sir / HR / Admin: biometric + HRM office + work-start monitoring for one day."""
    scope = _scope_from_request(request)
    if not (scope.can_manage_org or scope.can_edit_assignments):
        raise HTTPException(403, "Attendance monitor is available to Sir, HR and Admin only")
    from ..services.hrm_attendance_monitor import attendance_monitor_dashboard
    dept_f, emp_f = hrm_scope_filters(scope, department_id=department_id, employee_id=employee_id)
    if dept_f == -1 or emp_f == -1:
        return {"work_date": work_date or "", "rows": [], "summary": {}, "sync": {}}
    return attendance_monitor_dashboard(
        work_date=work_date or "",
        department_id=dept_f,
        employee_id=emp_f,
        reporting_hod_id=reporting_hod_id,
        attendance_status=attendance_status or "",
        hrm_started=hrm_started or "",
        work_started=work_started or "",
    )


@router.post("/reports/attendance-monitor/remind")
def post_attendance_reminder(request: Request, body: dict):
    scope = _scope_from_request(request)
    if not (scope.can_manage_org or scope.can_edit_assignments):
        raise HTTPException(403, "Only Sir, HR and Admin can send attendance reminders")
    from ..services.hrm_attendance_monitor import send_attendance_reminder
    _, name = _recorder_from_request(request)
    res = send_attendance_reminder(
        int(body.get("employee_id") or 0),
        work_date=str(body.get("work_date") or ""),
        kind=str(body.get("kind") or ""),
        actor=name,
        actor_employee_id=scope.employee_id,
    )
    if res == "bad_kind":
        raise HTTPException(400, "kind must be start_hrm or start_work")
    if res == "not_found":
        raise HTTPException(404, "Employee not found")
    return res


class AttendancePunchIn(BaseModel):
    employee_id: Optional[int] = None
    punch_type: str
    punch_at: Optional[str] = ""

    @field_validator("employee_id", mode="before")
    @classmethod
    def _optional_emp(cls, v: Any) -> Any:
        return _empty_str_to_none(v)


@router.get("/attendance/me")
def get_my_attendance(request: Request):
    scope = _scope_from_request(request)
    if not scope.employee_id:
        raise HTTPException(400, "Your login is not linked to an employee")
    from ..services.hrm_attendance_monitor import attendance_today
    state = attendance_today(int(scope.employee_id))
    if not state:
        raise HTTPException(404, "Employee not found")
    return state


@router.post("/attendance/punch")
def post_attendance_punch(request: Request, body: AttendancePunchIn):
    """Punch In or Punch Out. Employees punch themselves. Sir, HR and HOD can punch someone in their scope."""
    scope = _scope_from_request(request)
    target = body.employee_id or scope.employee_id
    if not target:
        raise HTTPException(400, "Choose an employee to punch")
    is_self = scope.employee_id is not None and int(target) == int(scope.employee_id)
    if not is_self:
        if not (scope.can_manage_org or scope.can_edit_assignments):
            raise HTTPException(403, "You can only punch your own attendance")
        assert_employee_in_scope(scope, int(target))
    from ..services.hrm_attendance_monitor import record_hrm_punch
    _, name = _recorder_from_request(request)
    result = record_hrm_punch(
        int(target),
        punch_type=body.punch_type,
        punch_at="" if is_self else str(body.punch_at or ""),
        actor=name,
        source="hrm",
    )
    if result == "bad_type":
        raise HTTPException(400, "punch_type must be in or out")
    if result == "bad_time":
        raise HTTPException(400, "Punch time is not a valid date and time")
    if result == "not_found":
        raise HTTPException(404, "Employee not found")
    if result == "already_in":
        raise HTTPException(400, "Already punched in. Punch out first.")
    if result == "not_in":
        raise HTTPException(400, "Punch in before punching out.")
    return result


@router.post("/reports/attendance-monitor/import-punches")
def post_import_biometric_punches(request: Request, body: dict):
    scope = _scope_from_request(request)
    if not (scope.can_manage_org or scope.can_edit_assignments):
        raise HTTPException(403, "Only Sir, HR and Admin can import biometric punches")
    from ..services.hrm_attendance_monitor import import_biometric_punches
    _, name = _recorder_from_request(request)
    rows = body.get("rows") or []
    if not isinstance(rows, list) or not rows:
        raise HTTPException(400, "Provide rows: [{biometric_code|emp_code|employee_id, punch_at, punch_type?}]")
    return import_biometric_punches(rows, source=str(body.get("source") or "import"), actor=name)


@router.get("/assignees")
def list_assignees(request: Request, q: str = ""):
    """Assigned By picker: Active employees (with id) plus ERP users that have a linked employee.

    Prefer employee records so Assigned By Me always keys off ``assigned_by_employee_id``.
    """
    _scope_from_request(request)
    needle = (q or "").strip().lower()
    out: list[dict] = []
    seen_eid: set[int] = set()
    for e in list_employees(None, "Active"):
        name = str(e.get("name") or "").strip()
        if not name:
            continue
        if needle and needle not in name.lower():
            continue
        eid = int(e["id"])
        seen_eid.add(eid)
        out.append({
            "id": eid,
            "name": name,
            "username": "",
            "role": "Employee",
            "employee_id": eid,
            "department_name": e.get("department_name") or "",
        })
    # Also surface ERP users whose linked employee was missed above (name variants).
    for u in search_active_users(q or "", limit=80):
        eid = u.get("employee_id")
        try:
            eid_i = int(eid) if eid not in (None, "", 0, "0") else 0
        except (TypeError, ValueError):
            eid_i = 0
        if not eid_i or eid_i in seen_eid:
            continue
        name = (u.get("full_name") or u.get("username") or "").strip()
        if not name:
            continue
        seen_eid.add(eid_i)
        out.append({
            "id": u.get("id"),
            "name": name,
            "username": u.get("username"),
            "role": u.get("role_name"),
            "employee_id": eid_i,
            "department_name": "",
        })
    out.sort(key=lambda r: str(r.get("name") or "").lower())
    return out[:200]

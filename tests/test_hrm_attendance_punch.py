"""HRM attendance punches replace the old attendance machine."""
from __future__ import annotations

import pytest

from backend.db import hrm_db, users_db
from backend.db.hrm_db import init_db as init_hrm_db
from backend.db.users_db import init_db as init_users_db
from backend.services.hrm_attendance_monitor import import_biometric_punches


@pytest.fixture(autouse=True)
def isolated_dbs(tmp_path, monkeypatch):
    users_path = str(tmp_path / "users.db")
    hrm_path = str(tmp_path / "hrm.db")
    monkeypatch.setenv("USERS_DB_PATH", users_path)
    monkeypatch.setenv("HRM_DB_PATH", hrm_path)
    monkeypatch.setattr(users_db, "_DB", users_path)
    monkeypatch.setattr(hrm_db, "_DB", hrm_path)
    init_users_db()
    init_hrm_db()
    yield


def _employees():
    a = hrm_db.create_employee({"name": "Vikash Yadav", "biometric_code": "125"})
    b = hrm_db.create_employee({"name": "Farhan Khan", "biometric_code": "149"})
    rows = {e["name"]: e for e in hrm_db.list_employees()}
    assert a and b
    assert rows["Vikash Yadav"]["biometric_code"] == "125"
    return rows["Vikash Yadav"], rows["Farhan Khan"]


def _client(monkeypatch, vikash_id: int):
    profiles = {
        "worker": {
            "role_name": "Employee",
            "id": 2,
            "employee_id": vikash_id,
            "hrm_department_id": None,
            "reporting_hod_user_id": None,
            "module_access": None,
        },
        "admin1": {
            "role_name": "Admin",
            "id": 1,
            "employee_id": None,
            "hrm_department_id": None,
            "reporting_hod_user_id": None,
            "module_access": None,
        },
    }

    def _decode(token: str | None):
        if token == "worker":
            return {"sub": "worker", "role": "Employee"}
        if token == "admin1":
            return {"sub": "admin1", "role": "Admin"}
        return None

    def _profile(name: str):
        return profiles.get(name)

    monkeypatch.setattr("backend.main.decode_token", _decode)
    monkeypatch.setattr("backend.routers.auth.decode_token", _decode)
    monkeypatch.setattr("backend.routers.hrm.get_user_auth_profile", _profile)
    monkeypatch.setattr("backend.db.users_db.get_user_auth_profile", _profile)

    from starlette.testclient import TestClient
    from backend.main import app

    client = TestClient(app)

    class _Session:
        def __init__(self, token: str):
            self.token = token

        def get(self, path, **kwargs):
            return client.get(path, cookies={"auth_token": self.token}, **kwargs)

        def post(self, path, **kwargs):
            return client.post(path, cookies={"auth_token": self.token}, **kwargs)

        def patch(self, path, **kwargs):
            return client.patch(path, cookies={"auth_token": self.token}, **kwargs)

    return _Session("worker"), _Session("admin1")


def test_employee_punch_in_and_out_marks_present(monkeypatch):
    vikash, _farhan = _employees()
    worker, admin = _client(monkeypatch, vikash["id"])

    me = worker.get("/api/hrm/attendance/me")
    assert me.status_code == 200
    assert me.json()["can_punch_in"] is True
    assert me.json()["punch_in"] == ""

    punched = worker.post("/api/hrm/attendance/punch", json={"punch_type": "in"})
    assert punched.status_code == 200, punched.text
    body = punched.json()
    assert body["punch_type"] == "in"
    assert body["today"]["open"] is True
    assert body["today"]["punch_in"]

    again = worker.post("/api/hrm/attendance/punch", json={"punch_type": "in"})
    assert again.status_code == 400

    out = worker.post("/api/hrm/attendance/punch", json={"punch_type": "out"})
    assert out.status_code == 200, out.text
    assert out.json()["today"]["open"] is False
    assert out.json()["today"]["punch_out"]

    closed = worker.post("/api/hrm/attendance/punch", json={"punch_type": "out"})
    assert closed.status_code == 400

    board = admin.get("/api/hrm/reports/attendance-monitor")
    assert board.status_code == 200
    row = next(r for r in board.json()["rows"] if r["employee_id"] == vikash["id"])
    assert row["attendance_status"] == "Present"
    assert row["biometric_in"]
    assert row["biometric_out"]
    assert row["attendance_code"] == "125"


def test_employee_cannot_punch_for_someone_else(monkeypatch):
    vikash, farhan = _employees()
    worker, admin = _client(monkeypatch, vikash["id"])

    denied = worker.post("/api/hrm/attendance/punch", json={"employee_id": farhan["id"], "punch_type": "in"})
    assert denied.status_code == 403

    allowed = admin.post("/api/hrm/attendance/punch", json={"employee_id": farhan["id"], "punch_type": "in"})
    assert allowed.status_code == 200, allowed.text
    assert allowed.json()["today"]["employee_id"] == farhan["id"]
    assert allowed.json()["today"]["open"] is True


def test_import_skips_duplicate_punches():
    vikash, _farhan = _employees()
    row = {
        "biometric_code": "125",
        "punch_at": "2026-12-15 08:29:00",
        "punch_type": "in",
    }
    first = import_biometric_punches([row], source="essl-etime", actor="test")
    assert first["ok"] is True
    assert first["inserted"] == 1
    assert first["mapped_employees"] == 1
    second = import_biometric_punches([row], source="essl-etime", actor="test")
    assert second["inserted"] == 0
    assert second["skipped"] == 1
    saved = hrm_db._connect()
    try:
        count = saved.execute(
            "SELECT COUNT(*) FROM hrm_biometric_punches WHERE employee_id=?",
            (vikash["id"],),
        ).fetchone()[0]
    finally:
        saved.close()
    assert count == 1


def test_attendance_code_must_be_unique():
    _employees()
    with pytest.raises(ValueError, match="already used"):
        hrm_db.create_employee({"name": "Another Vikash", "biometric_code": "125"})


def test_fingerprint_machine_punch_shows_in_and_out():
    vikash, _farhan = _employees()
    from backend.services.hrm_attendance_monitor import attendance_monitor_dashboard
    from backend.services.hrm_device_push import ingest_attlog

    body = (
        "000000125\t2026-12-18 08:29:00\t0\t1\n"
        "000000125\t2026-12-18 17:34:00\t0\t1\n"
    )
    assert ingest_attlog("YGJAIPUR", body, "15") == "OK:2"
    assert ingest_attlog("YGJAIPUR", body, "15") == "OK:2"

    board = attendance_monitor_dashboard(work_date="2026-12-18")
    row = next(r for r in board["rows"] if r["employee_id"] == vikash["id"])
    assert row["attendance_status"] == "Present"
    assert row["biometric_in"].endswith("08:29:00")
    assert row["biometric_out"].endswith("17:34:00")
    assert row["attendance_open"] is False

    saved = hrm_db._connect()
    try:
        count = saved.execute("SELECT COUNT(*) FROM hrm_biometric_punches").fetchone()[0]
    finally:
        saved.close()
    assert count == 2


def test_iclock_accepts_machine_without_login(monkeypatch):
    _employees()
    from starlette.testclient import TestClient
    from backend.main import app

    client = TestClient(app)
    hello = client.get("/iclock/cdata", params={"SN": "YG1", "options": "all"})
    assert hello.status_code == 200
    assert "GET OPTION FROM: YG1" in hello.text
    assert "AttLog" in hello.text

    posted = client.post(
        "/iclock/cdata",
        params={"SN": "YG1", "table": "ATTLOG", "Stamp": "9"},
        content="125\t2026-12-18 09:10:00\t1\t1\n9999\t2026-12-18 09:11:00\t0\t1\n",
    )
    assert posted.status_code == 200
    assert posted.text == "OK:2"

    ignored = client.post(
        "/iclock/cdata.aspx",
        params={"SN": "YG1", "table": "OPERLOG"},
        content="FP\tfinger-template",
    )
    assert ignored.status_code == 200
    assert ignored.text == "OK"

    board = client.get("/iclock/getrequest", params={"SN": "YG1"})
    assert board.text == "OK"

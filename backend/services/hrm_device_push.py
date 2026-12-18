"""Receive punches from an eSSL / ZK fingerprint machine.

The machine calls the standard push address ``/iclock/cdata``. Finger templates
are ignored. Each attendance line is saved against the employee's attendance code.
"""
from __future__ import annotations

from ..db import hrm_db as H
from .hrm_attendance_monitor import ensure_attendance_tables, import_biometric_punches

_IN = {"0", "3", "4", "i", "in"}
_OUT = {"1", "2", "5", "o", "out"}


def parse_attlog(body: str) -> list[dict]:
    rows: list[dict] = []
    text = str(body or "").replace("\r\n", "\n").replace("\r", "\n")
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        parts = line.split("\t") if "\t" in line else line.split()
        if len(parts) < 2:
            continue
        code = parts[0].strip()
        when = parts[1].strip()
        if not code or not when[:1].isdigit():
            continue
        status = parts[2].strip().lower() if len(parts) > 2 else ""
        if status in _OUT:
            kind = "out"
        elif status in _IN:
            kind = "in"
        else:
            kind = ""
        rows.append({"biometric_code": code, "punch_at": when, "punch_type": kind})
    return rows


def handshake(sn: str, attlog_stamp: str = "0") -> str:
    serial = (sn or "DEVICE").strip()
    stamp = (attlog_stamp or "0").strip() or "0"
    lines = [
        f"GET OPTION FROM: {serial}",
        f"ATTLOGStamp={stamp}",
        f"OPERLOGStamp={stamp}",
        "ATTPHOTOStamp=0",
        "ErrorDelay=60",
        "Delay=30",
        "TransInterval=1",
        "TransFlag=TransData AttLog",
        "Realtime=1",
        "Encrypt=None",
        "ServerVer=2.2.14",
    ]
    return "\r\n".join(lines) + "\r\n"


def _device_stamp(conn, sn: str) -> str:
    row = conn.execute(
        "SELECT last_attlog_stamp FROM hrm_biometric_devices WHERE sn=?",
        (sn,),
    ).fetchone()
    if not row:
        return "0"
    return str(row["last_attlog_stamp"] or "0")


def _touch_device(conn, sn: str, stamp: str, note: str) -> None:
    now = H._now_iso()
    conn.execute(
        """INSERT INTO hrm_biometric_devices(sn, last_attlog_stamp, last_seen_at, note)
           VALUES(?,?,?,?)
           ON CONFLICT(sn) DO UPDATE SET
             last_attlog_stamp=excluded.last_attlog_stamp,
             last_seen_at=excluded.last_seen_at,
             note=excluded.note""",
        (sn, stamp or "0", now, note[:300]),
    )
    conn.commit()


def device_handshake(sn: str) -> str:
    serial = (sn or "").strip()
    conn = H._connect()
    try:
        ensure_attendance_tables(conn)
        stamp = _device_stamp(conn, serial) if serial else "0"
        if serial:
            _touch_device(conn, serial, stamp, "Machine connected")
        return handshake(serial, stamp)
    finally:
        conn.close()


def ingest_attlog(sn: str, body: str, stamp: str = "") -> str:
    """Save one machine upload. Reply OK so the machine does not send it again."""
    serial = (sn or "").strip() or "unknown"
    rows = parse_attlog(body)
    result = import_biometric_punches(rows, source="fingerprint", actor=f"fingerprint {serial}")
    conn = H._connect()
    try:
        ensure_attendance_tables(conn)
        if result.get("ok"):
            saved = int(result.get("inserted") or 0)
            skipped = int(result.get("skipped") or 0)
            unknown = result.get("unknown_codes") or []
            note = f"Saved {saved} punches ({skipped} already saved)"
            if unknown:
                note += ". Unknown codes: " + ", ".join(unknown[:8])
            _touch_device(conn, serial, (stamp or "").strip() or _device_stamp(conn, serial), note)
        else:
            _touch_device(conn, serial, _device_stamp(conn, serial), str(result.get("error") or "import failed")[:300])
            return "ERROR"
    finally:
        conn.close()
    return f"OK:{len(rows)}"

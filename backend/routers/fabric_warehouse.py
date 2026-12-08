"""Fabric Warehouse API — read-only dashboard, stock and ledger over existing records.

Mounted at ``/api/fabric-warehouse``. No stock is posted here; see
``backend/services/fabric_warehouse.py`` for the source map.
"""
from __future__ import annotations

import re
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from ..services import fabric_ops_reports as ops
from ..services import fabric_rejection as rej
from ..services import fabric_warehouse as fw

router = APIRouter()

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _d(value: Optional[str], name: str) -> str:
    v = (value or "").strip()
    if not v:
        return ""
    if not _DATE_RE.match(v):
        raise HTTPException(status_code=400, detail=f"{name} must be YYYY-MM-DD")
    return v


def _wh(value: str) -> str:
    v = (value or "all").strip().lower()
    if v not in fw.WAREHOUSES:
        raise HTTPException(status_code=400, detail=f"warehouse must be one of {', '.join(fw.WAREHOUSES)}")
    return v


def _dir(value: str) -> str:
    v = (value or "all").strip().lower()
    if v not in fw.DIRECTIONS:
        raise HTTPException(status_code=400, detail=f"direction must be one of {', '.join(fw.DIRECTIONS)}")
    return v


def _cat(value: str) -> str:
    v = (value or fw.DEFAULT_STOCK_CATEGORY).strip().lower()
    if v not in fw.STOCK_CATEGORIES:
        raise HTTPException(
            status_code=400, detail=f"stock_category must be one of {', '.join(fw.STOCK_CATEGORIES)}",
        )
    return v


@router.get("/dashboard")
def get_dashboard(
    from_date: str = "",
    to_date: str = "",
    pcode: str = "",
    warehouse: str = "all",
    txn_type: str = "",
    stock_category: str = "sfg",
):
    """Opening, Today IN/OUT, Closing, SO Allocated, Advance Reserved, Free, Returns/Adj, Pending Unchecked."""
    return fw.dashboard(
        from_date=_d(from_date, "from_date"),
        to_date=_d(to_date, "to_date"),
        pcode=pcode,
        warehouse=_wh(warehouse),
        txn_type=txn_type,
        stock_category=_cat(stock_category),
    )


@router.get("/stock")
def get_stock(pcode: str = "", q: str = "", stock_category: str = "sfg"):
    """Per P-Code: physical, checked, unchecked, SO allocated, advance reserved, free, location."""
    rows = fw.stock_by_pcode(pcode=pcode, q=q, stock_category=_cat(stock_category))
    return {"rows": rows, "count": len(rows)}


@router.get("/ledger")
def get_ledger(
    from_date: str = "",
    to_date: str = "",
    pcode: str = "",
    warehouse: str = "all",
    direction: str = "all",
    txn_type: str = "",
    q: str = "",
    stock_category: str = "sfg",
    order: str = "desc",
    limit: int = Query(200, ge=1, le=2000),
    offset: int = Query(0, ge=0),
):
    """Date-wise register — union of GRN, QC, opening, MIN, JO issue/return, adjustments, reservations."""
    res = fw.build_ledger(
        from_date=_d(from_date, "from_date"),
        to_date=_d(to_date, "to_date"),
        pcode=pcode,
        warehouse=_wh(warehouse),
        direction=_dir(direction),
        txn_type=txn_type,
        q=q,
        stock_category=_cat(stock_category),
    )
    rows = res["rows"]
    if (order or "desc").lower() != "asc":
        rows = list(reversed(rows))
    total = len(rows)
    return {
        **{k: v for k, v in res.items() if k != "rows"},
        "total": total,
        "limit": limit,
        "offset": offset,
        "rows": rows[offset: offset + limit],
        "txn_types": fw.ALL_TXN_TYPES,
    }


@router.get("/ledger/export")
def export_ledger(
    format: str = "xlsx",
    from_date: str = "",
    to_date: str = "",
    pcode: str = "",
    warehouse: str = "all",
    direction: str = "all",
    txn_type: str = "",
    q: str = "",
    stock_category: str = "sfg",
):
    fmt = (format or "xlsx").strip().lower()
    if fmt not in ("csv", "xlsx"):
        raise HTTPException(status_code=400, detail="format must be csv or xlsx")
    res = fw.build_ledger(
        from_date=_d(from_date, "from_date"),
        to_date=_d(to_date, "to_date"),
        pcode=pcode,
        warehouse=_wh(warehouse),
        direction=_dir(direction),
        txn_type=txn_type,
        q=q,
        stock_category=_cat(stock_category),
    )
    rows = res["rows"]
    name = f"fabric_ledger_{res['stock_category']}_{fw.stamp()}"
    if fmt == "csv":
        return Response(
            content=fw.export_csv(rows),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{name}.csv"'},
        )
    return Response(
        content=fw.export_xlsx(rows),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{name}.xlsx"'},
    )


def _file(fmt: str, rows: list, title: str):
    csv_bytes, xlsx = ops.export_table(rows, title)
    name = f"{title}_{fw.stamp()}".replace(" ", "_")
    if fmt == "csv":
        return Response(
            content=csv_bytes,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{name}.csv"'},
        )
    return Response(
        content=xlsx,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{name}.xlsx"'},
    )


@router.get("/ops/summary")
def ops_summary():
    return ops.ops_summary()


@router.get("/ops/checking")
def ops_checking(from_date: str = "", to_date: str = "", pcode: str = "", view: str = "date"):
    data = ops.checking_report(
        from_date=_d(from_date, "from_date"), to_date=_d(to_date, "to_date"), pcode=pcode, view=view,
    )
    live = ops.live_checked_unchecked(pcode)
    return {**data, "live": live}


@router.get("/ops/aging")
def ops_aging(stage: str = "unchecked", bucket: str = "", pcode: str = ""):
    return ops.aging_report(stage=stage, bucket=bucket, pcode=pcode)


@router.get("/ops/printing-jo")
def ops_printing_jo(
    from_date: str = "",
    to_date: str = "",
    processor: str = "",
    grey_code: str = "",
    pcode: str = "",
    status: str = "",
    jwo_number: str = "",
):
    if (jwo_number or "").strip():
        return ops.printing_jo_detail(jwo_number)
    return ops.printing_jo_report(
        from_date=_d(from_date, "from_date"),
        to_date=_d(to_date, "to_date"),
        processor=processor,
        grey_code=grey_code,
        pcode=pcode,
        status=status,
    )


@router.get("/ops/grey-issue")
def ops_grey_issue(
    from_date: str = "",
    to_date: str = "",
    so_number: str = "",
    grey_code: str = "",
    pcode: str = "",
    processor: str = "",
    jo_created: str = "",
    availability: str = "",
    pending_kind: str = "",
    view: str = "summary",
):
    data = ops.grey_issue_pending(
        from_date=_d(from_date, "from_date"),
        to_date=_d(to_date, "to_date"),
        so_number=so_number,
        grey_code=grey_code,
        pcode=pcode,
        processor=processor,
        jo_created=jo_created,
        availability=availability,
        pending_kind=pending_kind,
    )
    if (view or "summary") == "detail":
        return data
    return {"summary": data["summary"], "totals": data["totals"], "note": data["note"], "rows": data["rows"]}


@router.get("/ops/processors")
def ops_processors(processor: str = "", grey_code: str = "", pcode: str = "", detail: int = 0):
    if detail and processor.strip():
        return ops.processor_detail(processor)
    return ops.processor_report(processor=processor, grey_code=grey_code, pcode=pcode)


@router.get("/ops/export")
def ops_export(
    report: str,
    format: str = "xlsx",
    from_date: str = "",
    to_date: str = "",
    pcode: str = "",
    processor: str = "",
    grey_code: str = "",
    status: str = "",
    so_number: str = "",
    jo_created: str = "",
    availability: str = "",
    pending_kind: str = "",
    stage: str = "unchecked",
    bucket: str = "",
    view: str = "summary",
):
    fmt = (format or "xlsx").strip().lower()
    if fmt not in ("csv", "xlsx"):
        raise HTTPException(status_code=400, detail="format must be csv or xlsx")
    key = (report or "").strip().lower()
    if key == "checking":
        data = ops.checking_report(
            from_date=_d(from_date, "from_date"), to_date=_d(to_date, "to_date"), pcode=pcode, view=view or "date",
        )
        rows = data["rows"]
    elif key == "aging":
        data = ops.aging_report(stage=stage, bucket=bucket, pcode=pcode)
        rows = data["lines"]
    elif key == "printing":
        data = ops.printing_jo_report(
            from_date=_d(from_date, "from_date"), to_date=_d(to_date, "to_date"),
            processor=processor, grey_code=grey_code, pcode=pcode, status=status,
        )
        rows = data["rows"]
    elif key == "grey-issue":
        data = ops.grey_issue_pending(
            from_date=_d(from_date, "from_date"), to_date=_d(to_date, "to_date"),
            so_number=so_number, grey_code=grey_code, pcode=pcode, processor=processor,
            jo_created=jo_created, availability=availability, pending_kind=pending_kind,
        )
        rows = data["rows"] if view == "detail" else data["summary"]
    elif key == "processors":
        data = ops.processor_report(processor=processor, grey_code=grey_code, pcode=pcode)
        rows = data["lines"] if view == "detail" else data["rows"]
    elif key == "rejections":
        data = rej.rejection_report(
            from_date=_d(from_date, "from_date"), to_date=_d(to_date, "to_date"),
            pcode=pcode, vendor=processor, grn=grey_code, jwo=so_number,
        )
        section = (view or "qc").strip().lower()
        rows = data.get(section) or data["qc"]
        if isinstance(rows, dict):
            rows = [rows]
    else:
        raise HTTPException(status_code=400, detail="Unknown report")
    return _file(fmt, rows, key)


class ReprocessIn(BaseModel):
    qc_id: int
    qty: float
    expected_date: str = ""
    vendor: str = ""


class QtyDocIn(BaseModel):
    doc_no: str
    qty: float
    doc_date: str = ""


class ReturnIn(BaseModel):
    qc_id: int
    qty: float
    remarks: str = ""


class DebitIn(BaseModel):
    qc_id: int | None = None
    return_id: int | None = None
    debit_date: str = ""
    jwo_ref: str = ""
    grn_ref: str = ""
    vendor: str = ""
    fabric_code: str = ""
    rejected_qty: float = 0
    grey_qty: float = 0
    grey_rate: float = 0
    grey_value: float | None = None
    process_charges: float = 0
    transport_charges: float = 0
    other_charges: float = 0
    remarks: str = ""


def _value_error(exc: ValueError) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


@router.get("/ops/rejections")
def ops_rejections(
    from_date: str = "",
    to_date: str = "",
    pcode: str = "",
    vendor: str = "",
    grn: str = "",
    jwo: str = "",
):
    return rej.rejection_report(
        from_date=_d(from_date, "from_date"),
        to_date=_d(to_date, "to_date"),
        pcode=pcode,
        vendor=vendor,
        grn=grn,
        jwo=jwo,
    )


@router.post("/ops/rejections/reprocess")
def ops_create_reprocess(body: ReprocessIn):
    try:
        return rej.create_reprocess(body.qc_id, body.qty, expected_date=body.expected_date, vendor=body.vendor)
    except ValueError as exc:
        raise _value_error(exc) from exc


@router.post("/ops/rejections/reprocess/dispatch")
def ops_dispatch_reprocess(body: QtyDocIn):
    try:
        return rej.dispatch_reprocess(body.doc_no, body.qty, doc_date=body.doc_date)
    except ValueError as exc:
        raise _value_error(exc) from exc


@router.post("/ops/rejections/reprocess/receive")
def ops_receive_reprocess(body: QtyDocIn):
    try:
        return rej.receive_reprocess(body.doc_no, body.qty, doc_date=body.doc_date)
    except ValueError as exc:
        raise _value_error(exc) from exc


@router.post("/ops/rejections/return")
def ops_create_return(body: ReturnIn):
    try:
        return rej.create_vendor_return(body.qc_id, body.qty, remarks=body.remarks)
    except ValueError as exc:
        raise _value_error(exc) from exc


@router.post("/ops/rejections/return/dispatch")
def ops_dispatch_return(body: QtyDocIn):
    try:
        return rej.dispatch_vendor_return(body.doc_no, body.qty, doc_date=body.doc_date)
    except ValueError as exc:
        raise _value_error(exc) from exc


@router.post("/ops/rejections/debit")
def ops_create_debit(body: DebitIn):
    try:
        return rej.create_debit_note(body.model_dump())
    except ValueError as exc:
        raise _value_error(exc) from exc


@router.post("/ops/rejections/debit/{debit_no}/approve")
def ops_approve_debit(debit_no: str, approved_by: str = ""):
    try:
        return rej.approve_debit_note(debit_no, approved_by)
    except ValueError as exc:
        raise _value_error(exc) from exc


@router.get("/ops/rejections/challan/{doc_no}", response_class=HTMLResponse)
def ops_challan(doc_no: str):
    try:
        return rej.challan_html(doc_no)
    except ValueError as exc:
        raise _value_error(exc) from exc


@router.get("/ops/rejections/debit/{debit_no}/print", response_class=HTMLResponse)
def ops_debit_print(debit_no: str):
    try:
        return rej.debit_html(debit_no)
    except ValueError as exc:
        raise _value_error(exc) from exc

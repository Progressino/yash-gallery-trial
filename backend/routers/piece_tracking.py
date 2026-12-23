"""Piece barcodes, finishing scan, and finished-goods warehouse receiving."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from ..services import piece_tracking as svc

router = APIRouter()


class GenerateIn(BaseModel):
    jo_number: str
    user_name: str = ""
    line_id: int | None = None


class ScanIn(BaseModel):
    code: str
    user_name: str


class SessionUserIn(BaseModel):
    session_id: int
    user_name: str


class RemoveIn(BaseModel):
    session_id: int
    piece_code: str
    user_name: str
    reason: str


class ReturnIn(BaseModel):
    session_id: int
    user_name: str
    reason: str


class SplitIn(BaseModel):
    sku: str
    size: str = ""
    warehouse: str
    qty: int


class AllotIn(BaseModel):
    session_id: int
    user_name: str
    splits: list[SplitIn]


class ReceiveLineIn(BaseModel):
    sku: str
    size: str = ""
    qty: int


class WarehouseIn(BaseModel):
    doc_no: str
    user_name: str
    lines: list[ReceiveLineIn]
    short_close: bool = False


def _run(fn):
    try:
        return fn()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/barcodes/generate")
def generate(body: GenerateIn):
    return _run(lambda: svc.generate_barcodes(body.jo_number, user=body.user_name, line_id=body.line_id))


@router.get("/barcodes")
def barcodes(jo_number: str):
    return _run(lambda: svc.list_barcodes(jo_number))


@router.get("/barcodes/print", response_class=HTMLResponse)
def print_tags(jo_number: str):
    return _run(lambda: svc.tag_sheet_html(jo_number))


@router.post("/scan")
def scan(body: ScanIn):
    return _run(lambda: svc.scan_piece(body.code, user=body.user_name))


@router.get("/session")
def open_session(user_name: str = ""):
    return _run(lambda: svc.current_session(user_name))


@router.get("/sessions")
def sessions(status: str = ""):
    return _run(lambda: svc.list_sessions(status))


@router.get("/sessions/{session_id}")
def one_session(session_id: int):
    return _run(lambda: svc.get_session(session_id))


@router.get("/sessions/{session_id}/invoice", response_class=HTMLResponse)
def invoice(session_id: int):
    return _run(lambda: svc.invoice_html(session_id))


@router.post("/session/remove")
def remove(body: RemoveIn):
    return _run(lambda: svc.remove_scan(body.session_id, body.piece_code, user=body.user_name, reason=body.reason))


@router.post("/session/return")
def return_doc(body: ReturnIn):
    return _run(lambda: svc.return_for_correction(body.session_id, user=body.user_name, reason=body.reason))


@router.post("/session/submit")
def submit(body: SessionUserIn):
    return _run(lambda: svc.submit_session(body.session_id, user=body.user_name))


@router.post("/session/verify")
def verify(body: SessionUserIn):
    return _run(lambda: svc.verify_session(body.session_id, user=body.user_name))


@router.post("/session/confirm")
def confirm(body: SessionUserIn):
    return _run(lambda: svc.confirm_session(body.session_id, user=body.user_name))


@router.get("/allot/pending")
def allot_pending(session_id: int = 0):
    return _run(lambda: svc.unallotted_summary(session_id or None))


@router.get("/allot/board")
def allot_board():
    return _run(svc.allotment_board)


@router.get("/inventory")
def inventory():
    return _run(svc.fg_inventory)


@router.get("/allot/suggest")
def suggest(sku: str, qty: int):
    return _run(lambda: svc.recommend_allotment(sku, qty))


@router.post("/allot")
def allot(body: AllotIn):
    return _run(lambda: svc.create_allotment(
        body.session_id, [s.model_dump() for s in body.splits], user=body.user_name,
    ))


@router.get("/warehouse")
def warehouse(warehouse: str = "", status: str = ""):
    return _run(lambda: svc.list_warehouse_docs(warehouse, status))


@router.post("/warehouse/receive")
def warehouse_receive(body: WarehouseIn):
    return _run(lambda: svc.confirm_warehouse(
        body.doc_no, [ln.model_dump() for ln in body.lines], user=body.user_name, short_close=body.short_close,
    ))

"""Purchase Module router — Suppliers, Processors, PR, PO, JWO, GRN,list_mins, create_min, update_min_status, get_min_by_number, create_gate_pass, list_gate_passes, get_gate_pass_by_number,"""
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from typing import Optional, List
from ..db.purchase_db import (
    list_suppliers, create_supplier, update_supplier,
    list_processors, create_processor,
    list_prs, create_pr, approve_pr, reject_pr, update_pr_status, create_pos_from_pr, mark_pr_lines_ordered,
    list_pos, create_po, update_po_status, update_po,
    list_jwos, create_jwo, update_jwo_status, update_jwo, get_po_by_number, get_jwo_by_number,
    cancel_duplicate_jwo, list_jwo_cancel_audit,
    list_grns, create_grn, update_grn_status, get_po_receive_balance, get_jwo_receive_balance,
    approve_excess_grn, confirm_excess_grn,
    list_mins, create_min, update_min_status, get_min_by_number,
    list_gate_passes, create_gate_pass, get_gate_pass_by_number,
    get_purchase_stats,
    sync_grey_trackers_from_existing_pos,
)

router = APIRouter()


def _auth(request: Request) -> dict:
    return getattr(request.state, "auth", None) or {}


def _actor(request: Request) -> str:
    return str(_auth(request).get("sub", "") or "")

class SupplierIn(BaseModel):
    supplier_code: Optional[str] = None
    supplier_name: str
    supplier_type: Optional[str] = 'Others'
    contact_person: Optional[str] = ''
    email: Optional[str] = ''
    phone: Optional[str] = ''
    address: Optional[str] = ''
    gst_number: Optional[str] = ''
    payment_terms: Optional[str] = 'Net 30'

class ProcessorIn(BaseModel):
    processor_code: Optional[str] = None
    processor_name: str
    processor_type: Optional[str] = 'Others'
    contact_person: Optional[str] = ''
    email: Optional[str] = ''
    phone: Optional[str] = ''
    address: Optional[str] = ''

class PRLineIn(BaseModel):
    material_code: str
    material_name: Optional[str] = ''
    material_type: Optional[str] = 'RM'
    required_qty: float = 0
    unit: Optional[str] = 'PCS'
    required_by_date: Optional[str] = ''
    purpose: Optional[str] = ''
    remarks: Optional[str] = ''

class PRIn(BaseModel):
    pr_date: Optional[str] = None
    requested_by: Optional[str] = ''
    department: Optional[str] = 'Production'
    priority: Optional[str] = 'Normal'
    so_reference: Optional[str] = ''
    pr_type: Optional[str] = 'Purchase'
    source: Optional[str] = 'Manual'
    required_by_date: Optional[str] = ''
    notes: Optional[str] = ''
    lines: List[PRLineIn] = []

class ApproveIn(BaseModel):
    approver: str
    remarks: Optional[str] = ''

class RejectIn(BaseModel):
    remarks: Optional[str] = ''

class POFromPRLineIn(BaseModel):
    material_code: str
    material_name: Optional[str] = ''
    material_type: Optional[str] = 'RM'
    unit: Optional[str] = 'PCS'
    qty: float = 0
    rate: float = 0
    gst_pct: Optional[int] = 0
    supplier_id: Optional[int] = None
    supplier_name: Optional[str] = ''

class POFromPRIn(BaseModel):
    pr_id: int
    delivery_date: Optional[str] = ''
    payment_terms: Optional[str] = 'Immediate'
    lines: List[POFromPRLineIn] = []

class POLineIn(BaseModel):
    material_code: str
    material_name: Optional[str] = ''
    material_type: Optional[str] = 'RM'
    po_qty: float = 0
    unit: Optional[str] = 'PCS'
    rate: float = 0
    gst_pct: Optional[int] = 0
    amount: Optional[float] = None
    remarks: Optional[str] = ''

class POIn(BaseModel):
    po_date: Optional[str] = None
    supplier_id: Optional[int] = None
    supplier_name: Optional[str] = ''
    currency: Optional[str] = 'INR'
    payment_terms: Optional[str] = ''
    delivery_location: Optional[str] = ''
    delivery_date: Optional[str] = ''
    pr_reference: Optional[str] = ''
    so_reference: Optional[str] = ''
    remarks: Optional[str] = ''
    bill_to_name: Optional[str] = ''
    bill_to_address: Optional[str] = ''
    bill_to_gst: Optional[str] = ''
    ship_to_name: Optional[str] = ''
    ship_to_address: Optional[str] = ''
    ship_to_contact: Optional[str] = ''
    ship_to_phone: Optional[str] = ''
    ship_to_gst: Optional[str] = ''
    lines: List[POLineIn] = []

class JWOLineIn(BaseModel):
    input_material: str
    input_qty: float = 0
    input_unit: Optional[str] = 'MTR'
    output_material: str
    output_qty: float = 0
    output_unit: Optional[str] = 'MTR'
    process_type: Optional[str] = 'Printing'
    rate: float = 0
    amount: Optional[float] = None
    remarks: Optional[str] = ''
    variance_reason: Optional[str] = ''
    variance_remarks: Optional[str] = ''

class JWOIn(BaseModel):
    jwo_date: Optional[str] = None
    processor_id: Optional[int] = None
    processor_name: Optional[str] = ''
    pr_reference: Optional[str] = ''
    so_reference: Optional[str] = ''
    expected_return_date: Optional[str] = ''
    remarks: Optional[str] = ''
    issued_by: Optional[str] = ''
    lines: List[JWOLineIn] = []

# ── NEW: JWO Update model (same as JWOIn but all optional) ────────────────────
class JWOUpdateIn(BaseModel):
    processor_id: Optional[int] = None
    processor_name: Optional[str] = None
    pr_reference: Optional[str] = None
    so_reference: Optional[str] = None
    expected_return_date: Optional[str] = None
    remarks: Optional[str] = None
    issued_by: Optional[str] = None
    lines: Optional[List[JWOLineIn]] = None

class GRNLineIn(BaseModel):
    material_code: str
    material_name: Optional[str] = ''
    material_type: Optional[str] = 'RM'
    po_qty: Optional[float] = 0
    received_qty: float = 0
    accepted_qty: float = 0
    rejected_qty: Optional[float] = 0
    unit: Optional[str] = 'PCS'
    rate: float = 0
    amount: Optional[float] = None
    qc_status: Optional[str] = 'Pending'
    rejection_reason: Optional[str] = ''

class GRNIn(BaseModel):
    grn_date: Optional[str] = None
    grn_type: Optional[str] = 'PO Receipt'
    reference_number: Optional[str] = ''
    party_name: Optional[str] = ''
    challan_no: Optional[str] = ''
    invoice_no: Optional[str] = ''
    invoice_date: Optional[str] = ''
    vehicle_no: Optional[str] = ''
    transporter: Optional[str] = ''
    warehouse: Optional[str] = ''
    so_reference: Optional[str] = ''
    remarks: Optional[str] = ''
    excess_reason: Optional[str] = ''
    lines: List[GRNLineIn] = []

class StatusUpdate(BaseModel):
    status: str

class GRNVerify(BaseModel):
    status: str
    qc_checked_by: Optional[str] = ''

# ── Stats ─────────────────────────────────────────────────────────────────────
@router.get("/stats")
def get_stats():
    return get_purchase_stats()

# ── Suppliers ─────────────────────────────────────────────────────────────────
@router.get("/suppliers")
def get_suppliers(active_only: bool = True):
    return list_suppliers(active_only)

@router.post("/suppliers")
def post_supplier(body: SupplierIn):
    create_supplier(body.model_dump())
    return {"ok": True}

@router.patch("/suppliers/{sid}")
def patch_supplier(sid: int, body: dict):
    update_supplier(sid, body)
    return {"ok": True}

# ── Processors ────────────────────────────────────────────────────────────────
@router.get("/processors")
def get_processors(active_only: bool = True):
    return list_processors(active_only)

@router.post("/processors")
def post_processor(body: ProcessorIn):
    create_processor(body.model_dump())
    return {"ok": True}

# ── Purchase Requisitions ─────────────────────────────────────────────────────
@router.get("/pr")
def get_prs(status: Optional[str] = None):
    return list_prs(status)

@router.post("/pr")
def post_pr(body: PRIn):
    try:
        num = create_pr(body.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"pr_number": num}

@router.post("/pr/{prid}/approve")
def post_approve_pr(prid: int, body: ApproveIn):
    approve_pr(prid, body.approver, body.remarks or '')
    return {"ok": True}

@router.post("/pr/{prid}/reject")
def post_reject_pr(prid: int, body: RejectIn):
    reject_pr(prid, body.remarks or '')
    return {"ok": True}

@router.patch("/pr/{prid}/status")
def patch_pr_status(prid: int, body: StatusUpdate):
    update_pr_status(prid, body.status)
    return {"ok": True}

class MarkOrderedIn(BaseModel):
    updates: List[dict] = []

@router.post("/pr/{prid}/mark-ordered")
def post_mark_pr_ordered(prid: int, body: MarkOrderedIn):
    mark_pr_lines_ordered(prid, body.updates)
    return {"ok": True}

@router.post("/po/from-pr")
def post_po_from_pr(body: POFromPRIn):
    try:
        po_numbers = create_pos_from_pr(
            body.pr_id,
            [l.model_dump() for l in body.lines],
            body.delivery_date or '',
            body.payment_terms or 'Immediate',
        )
    except ValueError as e:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"po_numbers": po_numbers, "count": len(po_numbers)}

# ── Purchase Orders ───────────────────────────────────────────────────────────
@router.get("/po")
def get_pos(status: Optional[str] = None):
    return list_pos(status)

@router.post("/po")
def post_po(body: POIn):
    try:
        num = create_po(body.model_dump())
    except ValueError as e:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"po_number": num}

@router.patch("/po/{poid}/status")
def patch_po_status(poid: int, body: StatusUpdate):
    try:
        update_po_status(poid, body.status)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"ok": True}

@router.patch("/po/{poid}")
def patch_po(poid: int, body: dict):
    try:
        update_po(poid, body)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"ok": True}


@router.post("/po/sync-grey-trackers")
def sync_grey_trackers():
    """Backfill: create missing grey_tracker rows for every existing PO line that
    looks like grey fabric (by material_type / code / name). Idempotent."""
    return sync_grey_trackers_from_existing_pos()


# ── Job Work Orders ───────────────────────────────────────────────────────────
@router.get("/jwo")
def get_jwos(status: Optional[str] = None):
    return list_jwos(status)

@router.post("/jwo")
def post_jwo(body: JWOIn):
    try:
        num = create_jwo(body.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    issue_note = None
    try:
        from ..db.purchase_db import get_jwo_by_number

        doc = get_jwo_by_number(num)
        issue_note = doc.get("issue_note") if doc else None
    except Exception:
        pass
    return {"jwo_number": num, "ok": True, "issue_note": issue_note}

@router.patch("/jwo/{jwoid}/status")
def patch_jwo_status(jwoid: int, body: StatusUpdate):
    try:
        update_jwo_status(jwoid, body.status)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"ok": True}


class JwoCancelIn(BaseModel):
    reason: str
    material_returned: bool = False
    reverse_receipts: bool = False


@router.post("/jwo/{jwoid}/cancel-duplicate")
def post_cancel_duplicate_jwo(jwoid: int, body: JwoCancelIn, request: Request):
    """Cancel a duplicate Job Order and reverse confirmed issues when authorized."""
    from ..services.min_tolerance import may_approve

    if not may_approve(str(_auth(request).get("role", "") or "")):
        raise HTTPException(403, "Only Manager / Admin can cancel a duplicate Job Order and restore stock.")
    try:
        return cancel_duplicate_jwo(
            jwoid,
            reason=body.reason,
            actor=_actor(request),
            material_returned=body.material_returned,
            reverse_receipts=body.reverse_receipts,
        )
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/jwo/{jwoid}/cancel-history")
def get_jwo_cancel_history(jwoid: int):
    return list_jwo_cancel_audit(jwoid)

# ── NEW: Update JWO (header + lines) — mirrors PATCH /po/{poid} ──────────────
@router.patch("/jwo/{jwoid}")
def patch_jwo(jwoid: int, body: JWOUpdateIn, request: Request):
    data = {k: v for k, v in body.model_dump().items() if v is not None}
    data["user_name"] = _actor(request)
    if "lines" in data:
        # Compute amount for each line before saving
        for ln in data["lines"]:
            if ln.get("amount") is None:
                ln["amount"] = ln.get("output_qty", 0) * ln.get("rate", 0)
    try:
        update_jwo(jwoid, data)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"ok": True}
# ── Material Issue Notes (MIN) ────────────────────────────────────────────────
class MINLineIn(BaseModel):
    material_code: str
    material_name: Optional[str] = ''
    material_type: Optional[str] = 'GF'
    issue_qty: float = 0
    unit: Optional[str] = 'MTR'
    rate: Optional[float] = 0
    remarks: Optional[str] = ''

class MINIn(BaseModel):
    min_date: Optional[str] = None
    jwo_reference: Optional[str] = ''
    so_reference: Optional[str] = ''
    from_location: Optional[str] = 'Grey Warehouse'
    to_location: Optional[str] = ''
    to_vendor: Optional[str] = ''
    issued_by: Optional[str] = ''
    remarks: Optional[str] = ''
    lines: List[MINLineIn] = []

@router.get("/min")
def get_mins(status: Optional[str] = None):
    return list_mins(status)

@router.post("/min")
def post_min(body: MINIn):
    num = create_min(body.model_dump())
    return {"min_number": num}

@router.patch("/min/{minid}/status")
def patch_min_status(minid: int, body: StatusUpdate):
    from fastapi import HTTPException
    try:
        update_min_status(minid, body.status)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True}

@router.get("/min/by-number/{min_number}")
def get_min_by_num(min_number: str):
    doc = get_min_by_number(min_number)
    if not doc:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="MIN not found")
    return doc
# ── GRN Auto-fill helpers ─────────────────────────────────────────────────────
@router.get("/po/by-number/{po_number}")
def get_po_by_num(po_number: str):
    doc = get_po_by_number(po_number)
    if not doc:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="PO not found")
    return doc


@router.get("/po/{po_number}/receive-balance")
def po_receive_balance(po_number: str):
    bal = get_po_receive_balance(po_number)
    if not bal:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="PO not found")
    return bal


@router.get("/jwo/{jwo_number}/receive-balance")
def jwo_receive_balance(jwo_number: str):
    bal = get_jwo_receive_balance(jwo_number)
    if not bal:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="JWO not found")
    return bal


@router.get("/audit/document-chain")
def document_chain_audit(so_number: str = ""):
    from ..services.document_chain_audit import get_document_chain_audit
    from fastapi import HTTPException
    if not so_number.strip():
        raise HTTPException(400, detail="so_number is required")
    return get_document_chain_audit(so_number.strip())

@router.get("/jwo/by-number/{jwo_number}")
def get_jwo_by_num(jwo_number: str):
    doc = get_jwo_by_number(jwo_number)
    if not doc:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="JWO not found")
    return doc


@router.get("/jwo/{jwoid}/issue-note")
def get_jwo_issue_note(jwoid: int):
    from ..services.jwo_min_notes import get_min_by_jwo_id

    note = get_min_by_jwo_id(jwoid)
    if not note:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="No issue note for this JWO")
    return note


@router.post("/jwo/{jwoid}/issue-note/regenerate")
def regenerate_jwo_issue_note(jwoid: int):
    from ..db.purchase_db import get_jwo_by_id
    from ..services.jwo_min_notes import create_min_for_jwo

    jwo = get_jwo_by_id(jwoid)
    if not jwo:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="JWO not found")
    note = create_min_for_jwo(jwoid, jwo["jwo_number"], jwo, jwo.get("lines") or [])
    return {"ok": True, "issue_note": note}


# ── Grey issue variance (revise before issue / authorized correction after) ──
class IssueQtyChangeIn(BaseModel):
    issue_qty: float
    reason: Optional[str] = ''
    remarks: Optional[str] = ''
    advance_qty: Optional[float] = None


@router.get("/variance-reasons")
def variance_reasons():
    from ..services.jwo_issue_variance import VARIANCE_REASONS

    return list(VARIANCE_REASONS)


@router.post("/min/{minid}/lines/{line_id}/revise")
def revise_min_line(minid: int, line_id: int, body: IssueQtyChangeIn, request: Request):
    from ..services.jwo_issue_variance import revise_issue_qty

    try:
        return revise_issue_qty(minid, line_id, body.issue_qty, reason=body.reason or "",
                                remarks=body.remarks or "", user_name=_actor(request),
                                advance_qty=body.advance_qty)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/min/{minid}/lines/{line_id}/correct")
def correct_min_line(minid: int, line_id: int, body: IssueQtyChangeIn, request: Request):
    from ..services.jwo_issue_variance import correct_confirmed_issue
    from ..services.permissions import may_access_erp_admin

    if not may_access_erp_admin(str(_auth(request).get("role", "") or "")):
        raise HTTPException(status_code=403, detail="Only Admin / Manager can correct a confirmed Material Issue.")
    try:
        return correct_confirmed_issue(minid, line_id, body.issue_qty, reason=body.reason or "",
                                       remarks=body.remarks or "", user_name=_actor(request),
                                       advance_qty=body.advance_qty)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/min-tolerance")
def min_tolerance_settings():
    from ..services.min_tolerance import get_tolerance_pct

    return {"tolerance_pct": get_tolerance_pct()}


@router.post("/min/{minid}/approve")
def approve_min_issue(minid: int, request: Request):
    """Manager+ approval for a Pending Approval (over-tolerance) MIN."""
    from ..services.jwo_issue_variance import approve_min
    from ..services.min_tolerance import may_approve

    if not may_approve(str(_auth(request).get("role", "") or "")):
        raise HTTPException(status_code=403, detail="Only Manager / Admin can approve an over-tolerance Material Issue.")
    try:
        return approve_min(minid, user_name=_actor(request))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/min/{minid}/adjustments")
def min_adjustments(minid: int):
    from ..services.jwo_issue_variance import list_adjustments

    return list_adjustments(minid)


@router.get("/reports/printing-variance")
def printing_variance(from_date: str = "", to_date: str = "", processor: str = "",
                      reason: str = "", only_variance: bool = False):
    from ..services.jwo_issue_variance import printing_variance_report

    return printing_variance_report(from_date=from_date, to_date=to_date, processor=processor,
                                    reason=reason, only_variance=only_variance)
# ── GRN ───────────────────────────────────────────────────────────────────────
@router.get("/grn")
def get_grns(status: Optional[str] = None):
    return list_grns(status)

@router.post("/grn")
def post_grn(body: GRNIn):
    try:
        num = create_grn(body.model_dump())
    except ValueError as e:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"grn_number": num}

@router.patch("/grn/{grnid}/verify")
def patch_grn_verify(grnid: int, body: GRNVerify):
    try:
        update_grn_status(grnid, body.status, body.qc_checked_by or '')
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"ok": True}


@router.post("/grn/{grnid}/approve-excess")
def post_approve_excess_grn(grnid: int, request: Request):
    from ..services.min_tolerance import may_approve

    if not may_approve(str(_auth(request).get("role", "") or "")):
        raise HTTPException(status_code=403, detail="Only Manager / Admin can approve excess receiving.")
    try:
        approve_excess_grn(grnid, _actor(request))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"ok": True}


@router.post("/grn/{grnid}/confirm-excess")
def post_confirm_excess_grn(grnid: int, request: Request):
    try:
        confirm_excess_grn(grnid, _actor(request))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"ok": True}


@router.get("/settings/po-excess-tolerance")
def get_po_excess_tolerance():
    from ..services.receive_control import get_po_excess_tolerance_pct

    return {"tolerance_pct": get_po_excess_tolerance_pct()}


@router.put("/settings/po-excess-tolerance")
def put_po_excess_tolerance(body: dict, request: Request):
    from ..services.min_tolerance import may_approve
    from ..services.receive_control import set_po_excess_tolerance_pct

    if not may_approve(str(_auth(request).get("role", "") or "")):
        raise HTTPException(status_code=403, detail="Only Manager / Admin can change the excess tolerance.")
    try:
        pct = set_po_excess_tolerance_pct(float(body.get("tolerance_pct")))
    except (TypeError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"tolerance_pct": pct}
# ── Gate Pass ──────────────────────────────────────────────────────────────
class GPLineIn(BaseModel):
    material_code: str
    material_name: Optional[str] = ''
    qty: float = 0
    unit: Optional[str] = 'MTR'
    remarks: Optional[str] = ''

class GatePassIn(BaseModel):
    gp_date: Optional[str] = None
    min_reference: Optional[str] = ''
    jwo_reference: Optional[str] = ''
    from_location: Optional[str] = 'Factory'
    to_location: Optional[str] = ''
    party_name: Optional[str] = ''
    vehicle_no: Optional[str] = ''
    driver_name: Optional[str] = ''
    material_desc: Optional[str] = ''
    unit: Optional[str] = 'MTR'
    purpose: Optional[str] = 'Job Work'
    remarks: Optional[str] = ''
    lines: List[GPLineIn] = []

@router.get("/gate-pass")
def get_gate_passes():
    return list_gate_passes()

@router.post("/gate-pass")
def post_gate_pass(body: GatePassIn):
    num = create_gate_pass(body.model_dump())
    return {"gp_number": num}

@router.get("/gate-pass/by-number/{gp_number}")
def get_gp_by_number(gp_number: str):
    doc = get_gate_pass_by_number(gp_number)
    if not doc:
        raise HTTPException(status_code=404, detail="Gate pass not found")
    return doc
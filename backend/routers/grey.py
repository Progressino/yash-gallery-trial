"""Grey Fabric Module router — lifecycle, MRP lines, job work, QC, reports."""
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..db import grey_db as gdb

router = APIRouter()


class GreyEntryIn(BaseModel):
    po_number: str = ""
    material_code: str = ""
    material_name: str = ""
    supplier: str = ""
    so_reference: str = ""
    ordered_qty: float = 0
    rate: float = 0
    delivery_location: str = ""


class GreyUpdateIn(BaseModel):
    status: Optional[str] = None
    dispatched_qty: Optional[float] = None
    received_qty: Optional[float] = None
    transport_qty: Optional[float] = None
    factory_qty: Optional[float] = None
    printer_qty: Optional[float] = None
    checked_qty: Optional[float] = None
    rejected_qty: Optional[float] = None
    rework_qty: Optional[float] = None
    passed_qty: Optional[float] = None
    dispatch_date: Optional[str] = None
    bilty_no: Optional[str] = None
    vendor_invoice: Optional[str] = None
    vendor_challan: Optional[str] = None
    vehicle_no: Optional[str] = None
    transporter: Optional[str] = None
    expected_arrival: Optional[str] = None
    qc_status: Optional[str] = None
    qc_checked_by: Optional[str] = None
    qc_date: Optional[str] = None
    qc_remarks: Optional[str] = None
    delivery_location: Optional[str] = None
    rate: Optional[float] = None
    in_transit_qty: Optional[float] = None
    return_to_vendor_qty: Optional[float] = None
    rework_issue_qty: Optional[float] = None
    rework_receive_qty: Optional[float] = None
    debit_note_no: Optional[str] = None
    return_challan_no: Optional[str] = None
    gate_pass_no: Optional[str] = None
    job_work_order_no: Optional[str] = None
    printed_fabric_qty: Optional[float] = None


class VendorDispatchIn(BaseModel):
    bilty_no: str
    transporter: str = ""
    dispatch_date: str = ""
    expected_arrival: str = ""
    dispatched_qty: float = 0
    vehicle_no: str = ""


class ArriveTransportIn(BaseModel):
    qty: Optional[float] = None


class ReverseQtyIn(BaseModel):
    qty: Optional[float] = None


class TransferIn(BaseModel):
    to_location: str = Field(..., description="'factory' or 'printer'")
    qty: float = 0


class QCIn(BaseModel):
    received_qty: float = 0
    checked_qty: float = 0
    passed_qty: float = 0
    rejected_qty: float = 0
    rework_qty: float = 0
    outcome: str = ""
    qc_remarks: str = ""
    qc_by: str = ""
    qc_date: str = ""


class ReturnVendorIn(BaseModel):
    return_qty: float = 0
    debit_note_no: str = ""
    return_challan: str = ""
    return_date: str = ""
    remarks: str = ""


class PrinterIssueIn(BaseModel):
    tracker_id: int
    job_order_no: str = ""
    material_code: str = ""
    issue_qty: float = 0
    from_location: str = "Transport Location"
    to_vendor: str = ""
    issue_date: str = ""
    challan_no: str = ""
    gate_pass: str = ""
    remarks: str = ""


class PrintedReceiveIn(BaseModel):
    received_back_qty: float = 0
    grey_input_mtr: float = 0
    printed_item_code: str = ""
    printed_output_mtr: float = 0
    wastage_mtr: float = 0
    conversion_date: str = ""
    remarks: str = ""


class MRPRequirementIn(BaseModel):
    material_code: str
    material_name: str = ""
    so_number: str = ""
    sku: str = ""
    qty_required: float = 0
    run_label: str = ""
    notes: str = ""


class HardReservationIn(BaseModel):
    fabric_code: str
    fabric_name: str = ""
    so_number: str = ""
    sku: str = ""
    qty: float = 0
    unit: str = "MTR"
    remarks: str = ""


class FabricCheckIn(BaseModel):
    fabric_code: str
    fabric_name: Optional[str] = ''
    printer: Optional[str] = ''
    check_date: Optional[str] = ''
    checked_by: Optional[str] = ''
    checked_qty: float = 0
    passed_qty: float = 0
    rejected_qty: float = 0
    rework_qty: float = 0
    remarks: Optional[str] = ''


class ReserveFabricIn(BaseModel):
    fabric_code: str
    fabric_name: str = ''
    so_number: str = ''
    sku: str = ''
    qty: float = 0
    remarks: str = ''


class PrintedFabricQCIn(BaseModel):
    fabric_code: Optional[str] = ''
    fabric_name: Optional[str] = ''
    jwo_ref: Optional[str] = ''
    passed_qty: float = 0
    failed_qty: float = 0
    qc_by: Optional[str] = ''
    qc_date: Optional[str] = ''


class PrintedFabricReserveIn(BaseModel):
    fabric_code: str
    fabric_name: str = ''
    so_number: str = ''
    sku: str = ''
    qty: float = 0
    remarks: str = ''


# ── Basic routes ──────────────────────────────────────────────────────────────
@router.get("/meta")
def grey_meta():
    return {"statuses": gdb.GREY_STATUSES}


@router.get("/stats")
def get_stats():
    return gdb.get_grey_stats()


@router.get("/locations")
def location_summary():
    return gdb.get_location_summary()


@router.get("/ledger")
def get_ledger(material_code: Optional[str] = None):
    return gdb.list_ledger(material_code)


@router.get("/qc-events")
def list_qc_events(tracker_id: Optional[int] = None):
    return gdb.list_qc_events(tracker_id)


@router.get("/conversions/list")
def list_conversions(tracker_id: Optional[int] = None):
    return gdb.list_conversions(tracker_id)


# ── Grey Fabric Check (Grey fabric ki QC) ─────────────────────────────────────
@router.post("/fabric-check")
def post_fabric_check(body: FabricCheckIn):
    gdb.save_fabric_check(body.model_dump())
    return {"ok": True}


@router.get("/fabric-check/unchecked")
def get_unchecked():
    return gdb.list_unchecked_fabric()


@router.get("/fabric-check/checked")
def get_checked():
    return gdb.list_checked_fabric()


@router.post("/fabric-check/reserve")
def post_reserve_fabric(body: ReserveFabricIn):
    gdb.reserve_checked_fabric(body.model_dump())
    return {"ok": True}


@router.get("/fabric-check/ready-to-cut")
def get_ready_to_cut():
    return gdb.list_ready_to_cut()


# ── Printed Fabric (JWO GRN ke baad — alag warehouse) ─────────────────────────
@router.get("/printed-fabric/unchecked")
def get_printed_fabric_unchecked():
    return gdb.list_printed_fabric_unchecked()


@router.post("/printed-fabric/qc")
def post_printed_fabric_qc(body: PrintedFabricQCIn):
    try:
        return gdb.do_printed_fabric_qc(body.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.get("/printed-fabric/checked")
def get_printed_fabric_checked():
    return gdb.list_printed_fabric_checked()


@router.get("/printed-fabric/reserve-options")
def get_printed_fabric_reserve_options(fabric_code: Optional[str] = None):
    """Checked fabrics (available only) + open sales orders with SKUs for reserve form.

    Optional ``fabric_code`` filters SO lines to SKUs that use that fabric (BOM/Set BOM).
    """
    return gdb.printed_fabric_reserve_options(fabric_code=fabric_code)


@router.post("/printed-fabric/reserve")
def post_printed_fabric_reserve(body: PrintedFabricReserveIn):
    try:
        gdb.reserve_printed_fabric(body.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"ok": True}


@router.get("/printed-fabric/ready-to-cut")
def get_printed_fabric_ready_to_cut():
    return gdb.list_printed_fabric_ready_to_cut()


@router.get("/printed-fabric/stock-visibility")
def get_printed_stock_visibility(fabric_code: Optional[str] = None):
    return gdb.printed_stock_visibility(fabric_code or "")


class AdvanceReserveIn(BaseModel):
    fabric_code: str
    fabric_name: str = ""
    style_code: str
    sku: str = ""
    qty: float
    reason: str = ""
    user_name: str = ""


class AdvanceQtyIn(BaseModel):
    qty: float
    reason: str = ""
    user_name: str = ""
    to_style: str = ""


class AdvanceConvertLineIn(BaseModel):
    so_number: str
    sku: str
    qty: float


class AdvanceConvertIn(BaseModel):
    lines: list[AdvanceConvertLineIn]
    reason: str = ""
    user_name: str = ""


@router.get("/printed-fabric/advance")
def get_advance_reservations(fabric_code: Optional[str] = None):
    from ..services.printed_flexibility import list_advance_reservations
    return list_advance_reservations(fabric_code or "")


@router.get("/printed-fabric/advance-options")
def get_advance_options(fabric_code: Optional[str] = None):
    """Free fabrics (checked + opening) plus BOM-linked styles/SKUs and matching SOs."""
    from ..services.printed_flexibility import advance_options
    return advance_options(fabric_code or "")


@router.post("/printed-fabric/advance")
def post_advance_reservation(body: AdvanceReserveIn):
    from ..services.printed_flexibility import reserve_for_style
    try:
        rid = reserve_for_style(body.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True, "id": rid}


@router.post("/printed-fabric/advance/{reservation_id}/release")
def post_advance_release(reservation_id: int, body: AdvanceQtyIn):
    from ..services.printed_flexibility import release_advance
    try:
        return release_advance(reservation_id, body.qty, body.reason, body.user_name)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/printed-fabric/advance/{reservation_id}/transfer")
def post_advance_transfer(reservation_id: int, body: AdvanceQtyIn):
    from ..services.printed_flexibility import transfer_advance
    try:
        return transfer_advance(reservation_id, body.to_style, body.qty, body.reason, body.user_name)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/printed-fabric/advance/{reservation_id}/convert")
def post_advance_convert(reservation_id: int, body: AdvanceConvertIn):
    from ..services.printed_flexibility import convert_advance_to_so
    try:
        return convert_advance_to_so(
            reservation_id,
            [ln.model_dump() for ln in body.lines],
            body.reason,
            body.user_name,
        )
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


# ── Reservations ──────────────────────────────────────────────────────────────
@router.get("/reservations")
def get_hard_reservations(status: str = "Active"):
    return gdb.list_hard_reservations(status)


@router.post("/reservations")
def post_hard_reservation(body: HardReservationIn):
    gdb.create_hard_reservation(body.model_dump())
    return {"ok": True}


@router.delete("/reservations/{rid}")
def delete_hard_reservation(rid: int):
    gdb.release_hard_reservation(rid)
    return {"ok": True}


# ── MRP ───────────────────────────────────────────────────────────────────────
@router.get("/mrp/requirements")
def mrp_requirements(material_code: Optional[str] = None):
    return gdb.list_mrp_requirements(material_code)


@router.post("/mrp/requirements")
def mrp_requirements_post(body: MRPRequirementIn):
    iid = gdb.create_mrp_requirement(body.model_dump())
    return {"ok": True, "id": iid}


@router.get("/mrp/by-material/{material_code}")
def mrp_drilldown(material_code: str):
    return gdb.mrp_drilldown_by_material(material_code)


@router.get("/mrp/totals")
def mrp_totals():
    return gdb.mrp_totals_by_material()


@router.get("/mrp/availability/{fabric_code}")
def mrp_availability(fabric_code: str):
    return gdb.available_for_other_so(fabric_code)


@router.get("/mrp/stock-snapshot")
def mrp_stock_snapshot():
    return gdb.mrp_stock_snapshot()


# ── Planning / Allocation / Reallocation (Grey → P-Code → FG → SO) ───────────
class GreyAllocateIn(BaseModel):
    grey_code: str
    printed_code: str
    qty: float
    grey_name: str = ""
    printed_name: str = ""
    so_number: str = ""
    fg_sku: str = ""
    unit: str = "MTR"
    jwo_ref: str = ""
    user_name: str = ""
    reason: str = ""
    remarks: str = ""
    document_ref: str = ""


class GreyReleaseIn(BaseModel):
    user_name: str = ""
    reason: str = ""


class PrintedAllocateIn(BaseModel):
    printed_code: str = ""
    fabric_code: str = ""
    printed_name: str = ""
    fabric_name: str = ""
    so_number: str
    fg_sku: str = ""
    sku: str = ""
    qty: float
    remarks: str = ""
    reason: str = ""
    user_name: str = ""


class PrintedReallocateIn(BaseModel):
    reservation_id: Optional[int] = None
    from_reservation_id: Optional[int] = None
    from_so: str = ""
    from_sku: str = ""
    to_so: str
    to_sku: str
    printed_code: str = ""
    fabric_code: str = ""
    qty: Optional[float] = None
    reason: str
    user_name: str = ""
    remarks: str = ""
    document_ref: str = ""


class PrintedReleaseIn(BaseModel):
    user_name: str = ""
    reason: str = ""
    qty: Optional[float] = None


class PrintedBulkReleaseIn(BaseModel):
    reservation_ids: list[int]
    user_name: str = ""
    reason: str = ""


class PrintedBulkRowIn(BaseModel):
    so_number: str
    fg_sku: str = ""
    sku: str = ""
    qty: float = 0


class PrintedBulkAllocateIn(BaseModel):
    printed_code: str
    rows: list[PrintedBulkRowIn] = Field(default_factory=list)
    reason: str = ""
    user_name: str = ""


@router.get("/planning/tree")
def planning_tree(so_numbers: Optional[str] = None):
    """MRP tree: Grey → Printed (P-Code/SFG) → FG SKU → Sales Order."""
    from ..services.fabric_allocation_engine import build_planning_tree

    sos = [s.strip() for s in (so_numbers or "").split(",") if s.strip()] or None
    return build_planning_tree(so_numbers=sos)


@router.get("/planning/grey-stock")
def planning_grey_stock(grey_code: Optional[str] = None):
    from ..services.fabric_allocation_engine import grey_stock_snapshot

    return grey_stock_snapshot(grey_code)


@router.get("/planning/grey-allocations")
def planning_grey_allocations(status: str = "Active"):
    from ..services.fabric_allocation_engine import list_grey_allocations

    return list_grey_allocations(status)


@router.post("/planning/allocate-grey")
def planning_allocate_grey(body: GreyAllocateIn):
    from ..services.fabric_allocation_engine import FabricAllocationError, allocate_grey

    try:
        return allocate_grey(body.model_dump())
    except FabricAllocationError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/planning/release-grey/{allocation_id}")
def planning_release_grey(allocation_id: int, body: GreyReleaseIn):
    from ..services.fabric_allocation_engine import FabricAllocationError, release_grey_allocation

    try:
        return release_grey_allocation(
            allocation_id, user_name=body.user_name, reason=body.reason
        )
    except FabricAllocationError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/planning/allocate-printed")
def planning_allocate_printed(body: PrintedAllocateIn):
    from ..services.fabric_allocation_engine import FabricAllocationError, allocate_printed

    try:
        return allocate_printed(body.model_dump())
    except FabricAllocationError as e:
        raise HTTPException(400, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/planning/allocate-printed-bulk")
def planning_allocate_printed_bulk(body: PrintedBulkAllocateIn):
    """MRP → free checked printed fabric → SO/SKU reservations (Ready to Cut)."""
    from ..services.fabric_allocation_engine import allocate_printed_bulk

    try:
        return allocate_printed_bulk(body.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/planning/reallocate-printed")
def planning_reallocate_printed(body: PrintedReallocateIn):
    from ..services.fabric_allocation_engine import FabricAllocationError, reallocate_printed

    try:
        return reallocate_printed(body.model_dump())
    except FabricAllocationError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/planning/release-printed/{reservation_id}")
def planning_release_printed(reservation_id: int, body: PrintedReleaseIn):
    from ..services.fabric_allocation_engine import FabricAllocationError, release_printed_allocation

    try:
        return release_printed_allocation(
            reservation_id,
            user_name=body.user_name,
            reason=body.reason,
            qty=body.qty,
        )
    except FabricAllocationError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/planning/release-printed-bulk")
def planning_release_printed_bulk(body: PrintedBulkReleaseIn):
    from ..services.fabric_allocation_engine import (
        FabricAllocationError,
        release_printed_allocations_bulk,
    )

    try:
        return release_printed_allocations_bulk(
            body.reservation_ids, user_name=body.user_name, reason=body.reason
        )
    except FabricAllocationError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/planning/printed-allocations")
def planning_printed_allocations(
    status: str = "",
    fabric_code: Optional[str] = None,
    so_number: Optional[str] = None,
    closed_jo_only: bool = False,
    kind: str = "so",
):
    from ..services.fabric_allocation_engine import list_printed_allocations

    return list_printed_allocations(
        status,
        fabric_code=fabric_code or "",
        so_number=so_number or "",
        closed_jo_only=bool(closed_jo_only),
        kind=kind or "so",
    )


@router.post("/planning/merge-case-duplicates")
def planning_merge_case_duplicates(dry_run: bool = False):
    """Admin repair: merge printed stock rows that differ only by P-Code casing."""
    from ..services.fabric_code_normalize import merge_printed_fabric_case_duplicates

    return merge_printed_fabric_case_duplicates(dry_run=bool(dry_run))


@router.post("/planning/reconcile-checked-reservations")
def planning_reconcile_checked_reservations(dry_run: bool = False):
    """Admin repair: set reserved/available from open Active+JO Created reservation rows."""
    from ..services.fabric_code_normalize import reconcile_printed_checked_vs_reservations

    return reconcile_printed_checked_vs_reservations(dry_run=bool(dry_run))


@router.post("/planning/align-sfg-to-item-master")
def planning_align_sfg_to_item_master(dry_run: bool = False):
    """Set Fabric Warehouse checked stock to Item Master for bulk-uploaded SFG codes.

    Does not post new IN/OUT adjustments and does not delete open reservations.
    """
    from ..services.fabric_code_normalize import align_bulk_sfg_checked_to_item_master

    return align_bulk_sfg_checked_to_item_master(dry_run=bool(dry_run))


@router.post("/planning/sync-grey-qc-to-checked")
def planning_sync_grey_qc(dry_run: bool = False):
    """Backfill grey checked/free stock from tracker rows already QC-passed."""
    return gdb.sync_grey_tracker_qc_to_checked_stock(dry_run=bool(dry_run))


class GreyOpeningCheckedIn(BaseModel):
    fabric_code: str
    qty: Optional[float] = None
    reason: str = ""
    user_name: str = ""


@router.post("/planning/grey-opening-to-checked")
def planning_grey_opening_to_checked(body: GreyOpeningCheckedIn):
    """Treat Item Master grey physical/opening stock as Checked + Free in Warehouse."""
    try:
        return gdb.convert_grey_opening_to_checked(
            body.fabric_code,
            body.qty,
            user_name=body.user_name,
            reason=body.reason,
        )
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/planning/history")
def planning_history(
    limit: int = 200,
    printed_code: Optional[str] = None,
    grey_code: Optional[str] = None,
):
    from ..services.fabric_allocation_engine import list_allocation_history

    return list_allocation_history(
        limit=limit,
        printed_code=printed_code or "",
        grey_code=grey_code or "",
    )


@router.get("/planning/printing-jo-status")
def planning_printing_jo_status(printed_code: Optional[str] = None):
    """Grey allocated per P-code — for Printing department / JO display."""
    from ..services.fabric_allocation_engine import printing_jo_grey_status

    return printing_jo_grey_status(printed_code or "")


@router.get("/planning/fg-status-report")
def planning_fg_status_report(printed_code: Optional[str] = None):
    """FG status from *current* printed allocation (not original grey intent)."""
    from ..services.fabric_allocation_engine import fg_status_report

    return fg_status_report(printed_code or "")


# ── Printer Issues ────────────────────────────────────────────────────────────
@router.post("/printer-issue")
def post_printer_issue(body: PrinterIssueIn):
    iid = gdb.create_printer_issue(body.model_dump())
    return {"ok": True, "id": iid}


@router.get("/printer-issue/list")
def get_printer_issue_list(tracker_id: Optional[int] = None):
    return gdb.list_printer_issues(tracker_id)


@router.post("/printer-issue/{issue_id}/receive-printed")
def post_receive_printed(issue_id: int, body: PrintedReceiveIn):
    conv: Optional[Dict[str, Any]] = None
    if body.printed_item_code or body.printed_output_mtr or body.grey_input_mtr:
        conv = {
            "grey_input_mtr": body.grey_input_mtr,
            "printed_item_code": body.printed_item_code,
            "printed_output_mtr": body.printed_output_mtr,
            "wastage_mtr": body.wastage_mtr,
            "conversion_date": body.conversion_date,
            "remarks": body.remarks,
        }
    ok = gdb.receive_printed_fabric(issue_id, body.received_back_qty, conv)
    if not ok:
        raise HTTPException(404, "Printer issue not found")
    return {"ok": True}


# ── Reports ───────────────────────────────────────────────────────────────────
@router.get("/reports/transit")
def rep_transit():
    return gdb.report_transit()


@router.get("/reports/stock-locations")
def rep_stock_locations():
    return gdb.report_stock_by_location()


@router.get("/reports/qc")
def rep_qc():
    return gdb.report_qc()


@router.get("/reports/rejects-returns")
def rep_rejects():
    return gdb.report_rejects_returns()


@router.get("/reports/printer-issues")
def rep_printer():
    return gdb.report_printer_issues()


@router.get("/reports/consumption")
def rep_consumption():
    return gdb.report_grey_consumption()


# ── Grey Tracker CRUD — dynamic {gid} routes LAST ────────────────────────────
@router.get("")
def get_grey(status: Optional[str] = None):
    return gdb.list_grey(status)


@router.post("")
def post_grey(body: GreyEntryIn):
    key = gdb.create_grey_entry(body.model_dump())
    if key is None:
        return {"error": "Entry already exists for this PO + material combination"}
    return {"tracker_key": key}


@router.get("/{gid:int}")
def get_one(gid: int):
    row = gdb.get_grey(gid)
    if not row:
        raise HTTPException(404, "Not found")
    return row


@router.patch("/{gid}")
def patch_grey(gid: int, body: GreyUpdateIn):
    gdb.update_grey_status(gid, {k: v for k, v in body.model_dump().items() if v is not None})
    return {"ok": True}


@router.post("/{gid}/vendor-dispatch")
def post_vendor_dispatch(gid: int, body: VendorDispatchIn):
    try:
        ok = gdb.vendor_dispatch(gid, body.bilty_no, body.transporter, body.dispatch_date,
                                  body.expected_arrival, body.dispatched_qty, body.vehicle_no)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if not ok:
        raise HTTPException(404, "Tracker not found")
    row = gdb.get_grey(gid) or {}
    return {"ok": True, "status": row.get("status", "In Transit")}


@router.post("/{gid}/arrive-transport")
def post_arrive_transport(gid: int, body: ArriveTransportIn):
    try:
        ok = gdb.arrive_at_transport(gid, body.qty)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if not ok:
        raise HTTPException(404, "Tracker not found")
    row = gdb.get_grey(gid) or {}
    return {"ok": True, "status": row.get("status", "At Transport Location")}


@router.post("/{gid}/reverse-arrive-transport")
def post_reverse_arrive_transport(gid: int, body: ReverseQtyIn):
    try:
        ok = gdb.reverse_arrive_transport(gid, body.qty)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if not ok:
        raise HTTPException(404, "Tracker not found")
    row = gdb.get_grey(gid) or {}
    return {"ok": True, "status": row.get("status")}


@router.post("/{gid}/reverse-vendor-dispatch")
def post_reverse_vendor_dispatch(gid: int):
    try:
        ok = gdb.reverse_vendor_dispatch(gid)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if not ok:
        raise HTTPException(404, "Tracker not found")
    row = gdb.get_grey(gid) or {}
    return {"ok": True, "status": row.get("status", "PO Created")}


@router.post("/{gid}/transfer")
def post_transfer(gid: int, body: TransferIn):
    ok = gdb.transfer_qty(gid, body.to_location, body.qty)
    if not ok:
        raise HTTPException(400, "Tracker not found, invalid destination, or insufficient transport qty")
    return {"ok": True}


@router.post("/{gid}/qc")
def post_qc(gid: int, body: QCIn):
    ok = gdb.record_qc(gid, body.received_qty, body.checked_qty, body.passed_qty,
                        body.rejected_qty, body.rework_qty, body.outcome,
                        body.qc_remarks, body.qc_by, body.qc_date)
    if not ok:
        raise HTTPException(404, "Tracker not found")
    return {"ok": True}


@router.post("/{gid}/return-vendor")
def post_return_vendor(gid: int, body: ReturnVendorIn):
    ok = gdb.return_to_vendor(gid, body.return_qty, body.debit_note_no,
                               body.return_challan, body.return_date, body.remarks)
    if not ok:
        raise HTTPException(404, "Tracker not found")
    return {"ok": True}
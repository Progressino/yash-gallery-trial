import { Fragment, useState, useRef, useEffect, useCallback } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import api from '../api/client'
import { useTrackTab } from '../lib/usageTracker'
import { useAuth, mayAccessErpAdmin } from '../store/auth'
import { barcodePrintBlock, fetchDocBarcode } from '../lib/docBarcode'
import { fetchItemImageDataUrlMap, printThumbHtml } from '../lib/itemImage'
import { YASH_GALLERY, brandLogoDataUrl, brandPrintHeaderHtml, BRAND_PRINT_CSS } from '../lib/printBrand'

type Tab = 'dashboard' | 'suppliers' | 'processors' | 'pr' | 'po' | 'jwo' | 'grn' | 'min' | 'gate-pass' | 'audit' | 'variance'
type PRSubTab = 'list' | 'new' | 'from-mrp'

interface Stats { open_prs: number; open_pos: number; open_jwos: number; pending_grns: number; total_suppliers: number; total_processors: number }
interface Supplier { id: number; supplier_code: string; supplier_name: string; supplier_type: string; contact_person: string; email: string; phone: string; payment_terms: string; active: number }
interface Processor { id: number; processor_code: string; processor_name: string; processor_type: string; contact_person: string; phone: string }
interface PRLine { id: number; material_code: string; material_name: string; material_type: string; required_qty: number; po_qty: number; unit: string; required_by_date: string; converted_qty?: number; pending_qty?: number; line_status?: string; linked_docs?: { doc_type: string; doc_number: string; qty: number; status: string }[] }
interface PR { id: number; pr_number: string; pr_date: string; requested_by: string; department: string; priority: string; status: string; so_reference: string; pr_type: string; source: string; required_by_date: string; lines: PRLine[] }
interface PO {
  id: number
  po_number: string
  po_date: string
  supplier_name: string
  status: string
  total: number
  delivery_date: string
  pr_reference: string
  so_reference: string
  payment_terms?: string
  delivery_location?: string
  bill_to_name?: string
  bill_to_address?: string
  bill_to_gst?: string
  ship_to_name?: string
  ship_to_address?: string
  ship_to_contact?: string
  ship_to_phone?: string
  ship_to_gst?: string
  accounts_verified?: boolean
  lines: POLine[]
}
interface POLine { id: number; material_code: string; material_name: string; material_type: string; po_qty: number; unit: string; rate: number; gst_pct: number; amount: number }
interface JWO { id: number; jwo_number: string; jwo_date: string; processor_name: string; processor_id?: number; status: string; total: number; expected_return_date: string; pr_reference?: string; so_reference?: string; issued_by?: string; remarks?: string; lines: JWOLine[] }
interface JWOLine { id: number; input_material: string; input_qty?: number; output_material: string; output_qty: number; output_unit?: string; process_type: string; rate: number; amount: number; unit?: string; original_input_qty?: number | null; original_output_qty?: number | null; variance_reason?: string; variance_remarks?: string }
interface MINLine {
  id?: number
  material_code: string
  material_name?: string
  material_type?: string
  issue_qty: number
  unit?: string
  output_material?: string
  output_material_name?: string
  output_qty?: number
  bom_qty_per_unit?: number
  remarks?: string
  bom_issue_qty?: number | null
  original_output_qty?: number | null
  expected_output_qty?: number | null
  variance_reason?: string
  variance_remarks?: string
  revised_by?: string
  revised_at?: string
  advance_qty?: number
}
interface IssueNote {
  id: number
  min_number: string
  min_date: string
  jwo_reference?: string
  jwo_date?: string
  so_reference?: string
  to_vendor?: string
  to_location?: string
  from_location?: string
  status: string
  remarks?: string
  approval_required?: number
  approved_by?: string
  approved_at?: string
  lines: MINLine[]
}
interface GRN { id: number; grn_number: string; grn_date: string; grn_type: string; party_name: string; status: string; total_value: number; reference_number?: string; challan_no?: string; invoice_no?: string; lines: GRNLine[] }
interface GRNLine { id: number; material_code: string; material_name?: string; po_qty?: number; received_qty: number; accepted_qty: number; rejected_qty: number; qc_status: string; rate: number; amount: number; unit?: string }
interface MRPLineItem {
  material_code: string; material_name: string; material_type: string
  required_qty: number; net_req: number; unit: string
  total_req?: number; stock?: number; available?: number
  mrp_qty?: number; po_committed_qty?: number; jo_committed_qty?: number
  remaining_qty?: number; can_create_po?: boolean; can_create_jo?: boolean
  inputs?: { material_code: string; material_name: string; quantity: number; unit: string }[]
}
interface MRPLinesResult { so_number: string; purchase_items: MRPLineItem[]; sfg_items: MRPLineItem[]; error?: string; warning?: string }
interface POFromPRLine { supplier_id?: number; supplier_name: string; processor_id?: number; processor_name?: string; qty: number; rate: number; gst_pct: number; order_type?: 'PO' | 'JWO' }

const SUP_TYPES = ['Fabric Supplier', 'Accessories Supplier', 'Job Work', 'Others']
const PROC_TYPES = ['Printing Unit', 'Dyeing Unit', 'Embroidery', 'Others']
const DEPTS = ['Production', 'Stores', 'Others']
const MAT_TYPES = ['RM', 'ACC', 'PKG', 'SFG', 'FG', 'GF']
const MAT_TYPE_LABELS: Record<string, string> = {
  RM: 'RM — Raw Material',
  ACC: 'ACC — Accessories',
  PKG: 'PKG — Packaging',
  SFG: 'SFG — Semi-Finished',
  FG: 'FG — Finished Goods',
  GF: 'GF — Grey Fabric (Tracker)',
}
const PROC_TYPES2 = ['Printing', 'Dyeing', 'Embroidery', 'Other']
const GRN_TYPES = ['PO Receipt', 'JWO Receipt']
const PAYMENT_TERMS = ['Immediate', 'Net 15', 'Net 30', 'Net 45', 'Net 60']
const GST_RATES = [0, 5, 12, 18, 28]

const defaultBillTo = () => ({
  bill_to_name: YASH_GALLERY.name,
  bill_to_address: YASH_GALLERY.address,
  bill_to_gst: YASH_GALLERY.gst,
})

const fmtRate = (n: number) =>
  '₹' + Number(n || 0).toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
const fmtMoney = fmtRate
/** @deprecated use fmtMoney — kept for gradual migration */
const fmt = fmtMoney

const statusColor = (s: string) => {
  if (['Approved', 'Received', 'Verified', 'Posted', 'Closed', 'Completed', 'Fully Converted'].includes(s)) return 'bg-green-100 text-green-700'
  if (['Draft', 'Pending Approval', 'Issue Pending'].includes(s)) return 'bg-yellow-100 text-yellow-700'
  if (['Partial PO', 'Partially Issued', 'Partially Received', 'Partially Converted'].includes(s)) return 'bg-orange-100 text-orange-700'
  if (['PO Created', 'Sent to Supplier', 'In Process', 'Confirmed', 'Issued to Processor'].includes(s)) return 'bg-blue-100 text-blue-700'
  if (['Rejected', 'Cancelled'].includes(s)) return 'bg-red-100 text-red-700'
  return 'bg-gray-100 text-gray-600'
}

const today = () => new Date().toLocaleDateString('en-IN', { day: '2-digit', month: 'short', year: 'numeric' })

// ── Print helpers ─────────────────────────────────────────────────────────────
const printDocument = (html: string, title: string) => {
  const win = window.open('', '_blank', 'width=900,height=700')
  if (!win) { alert('Please allow popups to print.'); return }
  win.document.write(`<!DOCTYPE html><html><head><title>${title}</title>
  <style>
    *{margin:0;padding:0;box-sizing:border-box}
    body{font-family:'Segoe UI',sans-serif;font-size:12px;color:#1a1a1a;padding:24px}
    ${BRAND_PRINT_CSS}
    .party-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:16px}
    .party-box{border:1px solid #cbd5e1;border-radius:6px;padding:10px;background:#fff}
    .party-title{font-size:10px;font-weight:700;text-transform:uppercase;color:#002B5B;margin-bottom:6px;letter-spacing:.04em}
    .party-line{font-size:12px;color:#1e293b;line-height:1.45}
    .info-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:16px}
    .info-box{background:#f8fafc;border:1px solid #e2e8f0;border-radius:6px;padding:10px}
    .info-label{font-size:10px;text-transform:uppercase;color:#64748b;font-weight:600;margin-bottom:4px}
    .info-value{font-size:13px;font-weight:600;color:#1e293b}
    table{width:100%;border-collapse:collapse;margin-bottom:16px}
    th{background:#002B5B;color:white;padding:7px 10px;text-align:left;font-size:11px;font-weight:600}
    th.right,td.right{text-align:right}
    td{padding:6px 10px;border-bottom:1px solid #e2e8f0;font-size:12px}
    tr:nth-child(even) td{background:#f8fafc}
    .totals{margin-left:auto;width:260px;border:1px solid #e2e8f0;border-radius:6px;overflow:hidden}
    .total-row{display:flex;justify-content:space-between;padding:7px 12px;border-bottom:1px solid #e2e8f0;font-size:12px}
    .total-row.grand{background:#002B5B;color:white;font-weight:700;font-size:14px}
    .badge{display:inline-block;padding:2px 8px;border-radius:12px;font-size:10px;font-weight:600;background:#dbeafe;color:#1d4ed8}
    .footer{margin-top:32px;display:grid;grid-template-columns:1fr 1fr 1fr;gap:24px;border-top:1px solid #e2e8f0;padding-top:16px}
    .sign-box{text-align:center}
    .sign-line{border-top:1px solid #64748b;margin-top:32px;padding-top:6px;font-size:10px;color:#64748b}
    .status-chip{display:inline-block;padding:2px 8px;border-radius:12px;font-size:10px;font-weight:600}
    .qc-pass{background:#dcfce7;color:#166534}
    .qc-fail{background:#fee2e2;color:#991b1b}
    .qc-pending{background:#fef9c3;color:#854d0e}
    @media print{body{padding:12px}button{display:none}}
  </style>
  </head><body>${html}
  <script>window.onload=()=>window.print()<\/script>
  </body></html>`)
  win.document.close()
}

async function printWithBarcode(
  docType: string,
  docNumber: string,
  buildHtml: (barcodeHtml: string) => string | Promise<string>,
  title: string,
) {
  let barcodeHtml = ''
  try {
    const bundle = await fetchDocBarcode(docType, docNumber)
    barcodeHtml = barcodePrintBlock(bundle)
  } catch {
    /* print without barcode if API unavailable */
  }
  printDocument(await buildHtml(barcodeHtml), title)
}

const buildPOPrintHTML = async (po: PO, barcodeHtml = '', imageMap: Record<string, string> = {}) => {
  const logoSrc = await brandLogoDataUrl()
  const subtotal = po.lines.reduce((s, l) => s + l.amount, 0)
  const gstTotal = po.lines.reduce((s, l) => s + (l.amount * (l.gst_pct || 0) / 100), 0)
  const grand = subtotal + gstTotal
  const billName = po.bill_to_name || YASH_GALLERY.name
  const billAddr = po.bill_to_address || YASH_GALLERY.address
  const billGst = po.bill_to_gst || YASH_GALLERY.gst
  const shipName = po.ship_to_name || po.delivery_location || '—'
  const shipAddr = po.ship_to_address || '—'
  const shipContact = [po.ship_to_contact, po.ship_to_phone].filter(Boolean).join(' · ')
  const shipGst = po.ship_to_gst || ''
  return `
    ${brandPrintHeaderHtml({
      logoSrc,
      department: 'Purchase Department',
      docTitle: 'PURCHASE ORDER',
      docNumber: po.po_number,
      barcodeHtml,
    })}
    <div class="party-grid">
      <div class="party-box">
        <div class="party-title">Bill To</div>
        <div class="party-line"><strong>${billName}</strong></div>
        <div class="party-line">${billAddr.replace(/\n/g, '<br/>')}</div>
        ${billGst ? `<div class="party-line" style="margin-top:6px"><strong>GSTIN:</strong> ${billGst}</div>` : ''}
      </div>
      <div class="party-box">
        <div class="party-title">Ship To</div>
        <div class="party-line"><strong>${shipName}</strong></div>
        <div class="party-line">${shipAddr.replace(/\n/g, '<br/>')}</div>
        ${shipContact ? `<div class="party-line" style="margin-top:6px">${shipContact}</div>` : ''}
        ${shipGst ? `<div class="party-line"><strong>GSTIN:</strong> ${shipGst}</div>` : ''}
      </div>
    </div>
    <div class="info-grid">
      <div class="info-box">
        <div class="info-label">Supplier / Vendor</div>
        <div class="info-value">${po.supplier_name}</div>
      </div>
      <div class="info-box">
        <div class="info-label">Delivery Date</div>
        <div class="info-value">${po.delivery_date || '—'}</div>
        <div class="info-label" style="margin-top:8px">Payment Terms</div>
        <div class="info-value">${po.payment_terms || '—'}</div>
      </div>
      <div class="info-box">
        <div class="info-label">SO Reference</div>
        <div class="info-value">${po.so_reference || '—'}</div>
        <div class="info-label" style="margin-top:8px">PR Reference</div>
        <div class="info-value">${po.pr_reference || '—'}</div>
      </div>
      <div class="info-box">
        <div class="info-label">Status</div>
        <div class="info-value"><span class="badge">${po.status}</span></div>
        ${po.delivery_location ? `<div class="info-label" style="margin-top:8px">Delivery Location</div><div class="info-value">${po.delivery_location}</div>` : ''}
      </div>
    </div>
    <table>
      <thead><tr>
        <th>#</th><th>Material Code</th><th>Description</th><th>Type</th>
        <th class="right">Qty</th><th>Unit</th><th class="right">Rate (₹)</th>
        <th class="right">GST%</th><th class="right">Amount (₹)</th>
      </tr></thead>
      <tbody>
        ${po.lines.map((l, i) => `<tr>
          <td>${i + 1}</td>
          <td>${printThumbHtml(imageMap[l.material_code], 40)}<strong>${l.material_code}</strong></td>
          <td>${l.material_name}</td>
          <td>${l.material_type || '—'}</td>
          <td class="right">${l.po_qty}</td>
          <td>${l.unit || 'PCS'}</td>
          <td class="right">${fmtRate(l.rate)}</td>
          <td class="right">${l.gst_pct || 0}%</td>
          <td class="right"><strong>${fmtMoney(l.amount)}</strong></td>
        </tr>`).join('')}
      </tbody>
    </table>
    <div style="display:flex;justify-content:flex-end">
      <div class="totals">
        <div class="total-row"><span>Subtotal</span><span>${fmtMoney(subtotal)}</span></div>
        <div class="total-row"><span>GST</span><span>${fmtMoney(gstTotal)}</span></div>
        <div class="total-row grand"><span>Grand Total</span><span>${fmtMoney(grand)}</span></div>
      </div>
    </div>
    <div class="footer">
      <div class="sign-box"><div class="sign-line">Prepared By</div></div>
      <div class="sign-box"><div class="sign-line">Approved By</div></div>
      <div class="sign-box"><div class="sign-line">Supplier Acknowledgement</div></div>
    </div>`
}

const buildJWOPrintHTML = async (jwo: JWO, barcodeHtml = '', imageMap: Record<string, string> = {}) => {
  const logoSrc = await brandLogoDataUrl()
  const total = jwo.lines.reduce((s, l) => s + (l.output_qty * l.rate), 0)
  return `
    ${brandPrintHeaderHtml({
      logoSrc,
      department: 'Production Department',
      docTitle: 'JOB WORK ORDER',
      docNumber: jwo.jwo_number,
      barcodeHtml,
    })}
    <div class="info-grid">
      <div class="info-box">
        <div class="info-label">Processor</div>
        <div class="info-value">${jwo.processor_name}</div>
      </div>
      <div class="info-box">
        <div class="info-label">JWO Date</div>
        <div class="info-value">${jwo.jwo_date || today()}</div>
        <div class="info-label" style="margin-top:8px">Expected Return</div>
        <div class="info-value">${jwo.expected_return_date || '—'}</div>
      </div>
      <div class="info-box">
        <div class="info-label">SO Reference</div>
        <div class="info-value">${jwo.so_reference || '—'}</div>
        <div class="info-label" style="margin-top:8px">PR Reference</div>
        <div class="info-value">${jwo.pr_reference || '—'}</div>
      </div>
      <div class="info-box">
        <div class="info-label">Issued By</div>
        <div class="info-value">${jwo.issued_by || '—'}</div>
        <div class="info-label" style="margin-top:8px">Status</div>
        <div class="info-value"><span class="badge">${jwo.status}</span></div>
      </div>
    </div>
    <table>
      <thead><tr>
        <th>#</th><th>Input Material</th><th>Output Material</th><th>Process</th>
        <th class="right">Output Qty</th><th>Unit</th><th class="right">Rate (₹)</th><th class="right">Amount (₹)</th>
      </tr></thead>
      <tbody>
        ${jwo.lines.map((l, i) => `<tr>
          <td>${i + 1}</td>
          <td>${printThumbHtml(imageMap[l.input_material], 36)}<strong>${l.input_material}</strong></td>
          <td>${printThumbHtml(imageMap[l.output_material], 36)}${l.output_material}</td>
          <td>${l.process_type}</td>
          <td class="right">${l.output_qty}</td>
          <td>${l.unit || 'PCS'}</td>
          <td class="right">${fmt(l.rate)}</td>
          <td class="right"><strong>${fmt(l.output_qty * l.rate)}</strong></td>
        </tr>`).join('')}
      </tbody>
    </table>
    <div style="display:flex;justify-content:flex-end">
      <div class="totals">
        <div class="total-row grand"><span>Total Job Work Value</span><span>${fmt(total)}</span></div>
      </div>
    </div>
    <div style="background:#fef9c3;border:1px solid #fde047;border-radius:6px;padding:10px;margin-bottom:16px;font-size:11px;color:#713f12">
      <strong>Terms & Conditions:</strong> Material issued on challan. Return within agreed date. Quality must meet specifications. Defective work will not be accepted.
    </div>
    <div class="footer">
      <div class="sign-box"><div class="sign-line">Stores In-charge</div></div>
      <div class="sign-box"><div class="sign-line">Authorized By</div></div>
      <div class="sign-box"><div class="sign-line">Processor Acknowledgement</div></div>
    </div>`
}

const buildGRNPrintHTML = async (grn: GRN, barcodeHtml = '') => {
  const logoSrc = await brandLogoDataUrl()
  return `
    ${brandPrintHeaderHtml({
      logoSrc,
      department: 'Stores Department',
      docTitle: 'GOODS RECEIPT NOTE',
      docNumber: grn.grn_number,
      barcodeHtml,
    })}
    <div class="info-grid">
      <div class="info-box">
        <div class="info-label">Party Name</div>
        <div class="info-value">${grn.party_name}</div>
        <div class="info-label" style="margin-top:8px">GRN Type</div>
        <div class="info-value">${grn.grn_type}</div>
      </div>
      <div class="info-box">
        <div class="info-label">GRN Date</div>
        <div class="info-value">${grn.grn_date || today()}</div>
        <div class="info-label" style="margin-top:8px">Reference</div>
        <div class="info-value">${grn.reference_number || '—'}</div>
      </div>
      <div class="info-box">
        <div class="info-label">Challan No</div>
        <div class="info-value">${grn.challan_no || '—'}</div>
      </div>
      <div class="info-box">
        <div class="info-label">Status</div>
        <div class="info-value"><span class="badge">${grn.status}</span></div>
      </div>
    </div>
    <table>
      <thead><tr>
        <th>#</th><th>Material Code</th><th>Description</th>
        <th class="right">Received</th><th class="right">Accepted</th>
        <th class="right">Rejected</th><th>Unit</th><th class="right">Rate</th>
        <th class="right">Amount</th><th>QC Status</th>
      </tr></thead>
      <tbody>
        ${grn.lines.map((l, i) => `<tr>
          <td>${i + 1}</td>
          <td><strong>${l.material_code}</strong></td>
          <td>${l.material_name || '—'}</td>
          <td class="right">${l.received_qty}</td>
          <td class="right" style="color:#166534;font-weight:600">${l.accepted_qty}</td>
          <td class="right" style="color:#991b1b;font-weight:600">${l.rejected_qty}</td>
          <td>${l.unit || 'PCS'}</td>
          <td class="right">${fmt(l.rate)}</td>
          <td class="right"><strong>${fmt(l.amount)}</strong></td>
          <td><span class="status-chip ${l.qc_status === 'Pass' ? 'qc-pass' : l.qc_status === 'Fail' ? 'qc-fail' : 'qc-pending'}">${l.qc_status}</span></td>
        </tr>`).join('')}
      </tbody>
    </table>
    <div style="display:flex;justify-content:flex-end">
      <div class="totals">
        <div class="total-row grand"><span>Total Value</span><span>${fmt(grn.total_value)}</span></div>
      </div>
    </div>
    <div class="footer">
      <div class="sign-box"><div class="sign-line">Received By</div></div>
      <div class="sign-box"><div class="sign-line">QC Checked By</div></div>
      <div class="sign-box"><div class="sign-line">Store Manager</div></div>
    </div>`
}

const buildMINPrintHTML = async (min: any, barcodeHtml = '') => {
  const logoSrc = await brandLogoDataUrl()
  return `
    ${brandPrintHeaderHtml({
      logoSrc,
      department: 'Stores Department',
      docTitle: 'MATERIAL ISSUE NOTE / DELIVERY CHALLAN',
      docNumber: min.min_number,
      barcodeHtml,
    })}
    <div class="info-grid">
      <div class="info-box">
        <div class="info-label">From Location</div><div class="info-value">${min.from_location || 'Grey Warehouse'}</div>
        <div class="info-label" style="margin-top:8px">To Location</div><div class="info-value">${min.to_location || '—'}</div>
      </div>
      <div class="info-box">
        <div class="info-label">To Vendor / Processor</div><div class="info-value">${min.to_vendor || '—'}</div>
        <div class="info-label" style="margin-top:8px">Issue Date</div><div class="info-value">${min.min_date || today()}</div>
      </div>
      <div class="info-box">
        <div class="info-label">JWO Reference</div><div class="info-value">${min.jwo_reference || '—'}</div>
        <div class="info-label" style="margin-top:8px">SO Reference</div><div class="info-value">${min.so_reference || '—'}</div>
      </div>
      <div class="info-box">
        <div class="info-label">Issued By</div><div class="info-value">${min.issued_by || '—'}</div>
        <div class="info-label" style="margin-top:8px">Status</div><div class="info-value"><span class="badge">${min.status}</span></div>
      </div>
    </div>
    <table>
      <thead><tr><th>#</th><th>Material Code</th><th>Description</th><th>For (Finished Item)</th><th>Type</th>
        <th class="right">BOM/Unit</th><th class="right">Issue Qty</th><th>Unit</th></tr></thead>
      <tbody>${(min.lines || []).map((l: any, i: number) => `<tr>
        <td>${i + 1}</td><td><strong>${l.material_code}</strong></td><td>${l.material_name || '—'}</td>
        <td>${l.output_material_name || l.output_material || '—'}<br/><span style="font-size:10px;color:#64748b">${l.output_qty ?? ''} planned</span></td>
        <td>${l.material_type || 'GF'}</td><td class="right">${l.bom_qty_per_unit ?? '—'}</td>
        <td class="right"><strong>${l.issue_qty}</strong></td><td>${l.unit || 'MTR'}</td></tr>`).join('')}</tbody>
    </table>
    <div style="background:#fef9c3;border:1px solid #fde047;border-radius:6px;padding:10px;margin-bottom:16px;font-size:11px;color:#713f12">
      <strong>Note:</strong> Material issued against JWO. Gate pass required for material moving out of factory premises.
    </div>
    <div class="footer">
      <div class="sign-box"><div class="sign-line">Issued By (Stores)</div></div>
      <div class="sign-box"><div class="sign-line">Received By (Processor)</div></div>
      <div class="sign-box"><div class="sign-line">Authorized By</div></div>
    </div>`
}

const r3 = (n: number) => Math.round(n * 1000) / 1000
const apiDetail = (e: unknown, fallback: string) =>
  (e as { response?: { data?: { detail?: string } } })?.response?.data?.detail || fallback

function useVarianceReasons() {
  const { data = [] } = useQuery<string[]>({
    queryKey: ['variance-reasons'],
    queryFn: () => api.get('/purchase/variance-reasons').then(r => r.data),
    staleTime: 3_600_000,
  })
  return data
}

function useMinTolerance() {
  const { data } = useQuery<{ tolerance_pct: number }>({
    queryKey: ['min-tolerance'],
    queryFn: () => api.get('/purchase/min-tolerance').then(r => r.data),
    staleTime: 3_600_000,
  })
  return data?.tolerance_pct ?? 10
}

function minLineBasis(ln: MINLine) {
  const bomIssue = Number(ln.bom_issue_qty ?? ln.issue_qty ?? 0)
  const origOut = Number(ln.original_output_qty ?? ln.output_qty ?? 0)
  const expected = Number(ln.expected_output_qty ?? ln.output_qty ?? 0)
  return { bomIssue, origOut, expected }
}

function IssueQtyEditor({
  note,
  line,
  onDone,
}: {
  note: IssueNote
  line: MINLine
  onDone: () => void
}) {
  const reasons = useVarianceReasons()
  const confirmed = note.status === 'Confirmed'
  const { bomIssue, origOut } = minLineBasis(line)
  const [qty, setQty] = useState(String(line.issue_qty))
  const [advance, setAdvance] = useState(String(line.advance_qty || 0))
  const [reason, setReason] = useState(line.variance_reason || '')
  const [remarks, setRemarks] = useState(line.variance_remarks || '')
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const n = Number(qty) || 0
  const adv = Math.min(Math.max(Number(advance) || 0, 0), n)
  const forJob = r3(n - adv)
  const canReverse = bomIssue > 0 && origOut > 0 && Boolean(line.output_material)
  const expected = canReverse ? r3((forJob * origOut) / bomIssue) : null
  const vsBom = r3(n - bomIssue)
  const vsBomPct = bomIssue ? r3((vsBom / bomIssue) * 100) : 0
  const delta = r3(n - Number(line.issue_qty || 0))
  const advanceDelta = r3(adv - Number(line.advance_qty || 0))
  const needReason = confirmed || Math.abs(vsBom) > 0.0005
  const tolerancePct = useMinTolerance()
  const overTolerance = !confirmed && Math.abs(vsBom) > 0.0005
    && (bomIssue > 0 ? Math.abs(vsBomPct) > tolerancePct : n > 0)

  const save = async () => {
    if (n <= 0 && !confirmed) { setErr('Issue qty must be greater than zero'); return }
    if (adv - n > 0.0005) { setErr('Advance grey cannot be more than the physical issue'); return }
    if (Math.abs(delta) <= 0.0005 && Math.abs(advanceDelta) <= 0.0005) { setErr('Issue qty is unchanged'); return }
    if (needReason && !reason) { setErr('Select a reason'); return }
    if (reason === 'Other' && !remarks.trim()) { setErr('Remarks are required for Other'); return }
    if (confirmed && Math.abs(delta) > 0.0005 && !window.confirm(
      `Post-issue correction: ${delta > 0 ? `issue ${delta} more` : `return ${-delta}`} ${line.unit || 'MTR'} of ${line.material_code}. ` +
      'Item Master stock will be corrected and the change audited. Continue?',
    )) return
    setBusy(true)
    setErr('')
    try {
      await api.post(`/purchase/min/${note.id}/lines/${line.id}/${confirmed ? 'correct' : 'revise'}`, {
        issue_qty: n, advance_qty: adv, reason: needReason ? reason : '', remarks: needReason ? remarks : '',
      })
      onDone()
    } catch (e) {
      setErr(apiDetail(e, 'Could not update issue qty'))
    }
    setBusy(false)
  }

  return (
    <div className={`rounded-lg border p-2 space-y-2 ${confirmed ? 'border-amber-300 bg-amber-50' : 'border-sky-300 bg-white'}`}>
      <p className="text-[11px] font-semibold text-gray-700">
        {confirmed ? 'Issue Qty Correction (authorized — posts stock correction)' : 'Adjust Grey Issue Qty (before confirmation)'}
      </p>
      <p className="text-[11px] text-gray-500">
        Physical issue is what leaves the warehouse. Advance grey stays with the processor for a later job and does not increase this job&apos;s printed output. Leave advance at 0 when the extra metres are for extra printing on this job.
      </p>
      <div className="flex flex-wrap items-end gap-3 text-xs">
        <label className="text-gray-600">Physical issue qty
          <input type="number" min={0} step="0.001" value={qty} onChange={e => setQty(e.target.value)}
            className="block w-28 border border-gray-300 rounded px-1.5 py-1 text-right font-mono mt-0.5" />
        </label>
        <label className="text-gray-600">Of which advance grey
          <input type="number" min={0} step="0.001" value={advance} onChange={e => setAdvance(e.target.value)}
            className="block w-28 border border-gray-300 rounded px-1.5 py-1 text-right font-mono mt-0.5" />
        </label>
        <div>
          <span className="text-gray-500 block">For this job</span>
          <b className="font-mono">{forJob}</b>
        </div>
        <div>
          <span className="text-gray-500 block">BOM requirement</span>
          <b className="font-mono">{bomIssue}</b>
        </div>
        <div>
          <span className="text-gray-500 block">vs BOM</span>
          <b className={`font-mono ${vsBom > 0 ? 'text-orange-700' : vsBom < 0 ? 'text-blue-700' : ''}`}>
            {vsBom > 0 ? '+' : ''}{vsBom} ({vsBomPct > 0 ? '+' : ''}{vsBomPct}%)
          </b>
        </div>
        {expected != null && (
          <div>
            <span className="text-gray-500 block">Expected printed output</span>
            <b className="font-mono">{expected}</b>
            <span className="text-gray-500"> (planned {origOut})</span>
          </div>
        )}
        {needReason && (
          <label className="text-gray-600">Reason *
            <select value={reason} onChange={e => setReason(e.target.value)}
              className="block border border-gray-300 rounded px-1.5 py-1 mt-0.5">
              <option value="">Select…</option>
              {reasons.map(r => <option key={r} value={r}>{r}</option>)}
            </select>
          </label>
        )}
        {needReason && (
          <label className="text-gray-600 flex-1 min-w-[160px]">Remarks{reason === 'Other' ? ' *' : ''}
            <input value={remarks} onChange={e => setRemarks(e.target.value)} placeholder="e.g. bundle of 500 m"
              className="block w-full border border-gray-300 rounded px-1.5 py-1 mt-0.5" />
          </label>
        )}
      </div>
      {overTolerance && (
        <p className="text-[11px] text-amber-800 bg-amber-50 border border-amber-200 rounded px-2 py-1">
          Outside the ±{tolerancePct}% BOM tolerance — the MIN will go to <b>Pending Approval</b> and a Manager / Admin
          must approve it before it can be confirmed.
        </p>
      )}
      <div className="flex items-center gap-2">
        <button type="button" onClick={save} disabled={busy}
          className={`text-xs px-3 py-1 rounded text-white disabled:opacity-50 ${confirmed ? 'bg-amber-600 hover:bg-amber-700' : 'bg-sky-700 hover:bg-sky-800'}`}>
          {busy ? 'Saving…' : confirmed ? 'Post correction' : 'Save revised qty'}
        </button>
        {!confirmed && Math.abs(Number(line.issue_qty) - bomIssue) > 0.0005 && (
          <button type="button" onClick={() => { setQty(String(bomIssue)); setReason(''); setRemarks('') }}
            className="text-xs px-2 py-1 rounded border border-gray-300 bg-white">Reset to BOM</button>
        )}
        <button type="button" onClick={onDone} className="text-xs px-2 py-1 rounded border border-gray-300 bg-white">Close</button>
        {err && <span className="text-xs text-red-600">{err}</span>}
      </div>
    </div>
  )
}

function MinAdjustmentHistory({ minId }: { minId: number }) {
  const { data = [] } = useQuery<any[]>({
    queryKey: ['min-adjustments', minId],
    queryFn: () => api.get(`/purchase/min/${minId}/adjustments`).then(r => r.data),
  })
  if (!data.length) return null
  return (
    <details className="text-xs">
      <summary className="cursor-pointer text-sky-800 font-medium">Issue qty change history ({data.length})</summary>
      <table className="w-full mt-1">
        <thead>
          <tr className="text-gray-500 border-b border-sky-200">
            <th className="text-left py-1">When</th><th className="text-left py-1">Stage</th>
            <th className="text-left py-1">Material</th><th className="text-right py-1">Issue qty</th>
            <th className="text-right py-1">Expected output</th><th className="text-left py-1 pl-2">Reason</th>
            <th className="text-left py-1">Stock</th><th className="text-left py-1">By</th>
          </tr>
        </thead>
        <tbody>
          {data.map(a => (
            <tr key={a.id} className="border-t border-sky-100">
              <td className="py-1 whitespace-nowrap">{a.created_at}</td>
              <td className="py-1">{a.phase === 'POST_ISSUE' ? 'Correction after issue' : 'Before issue'}</td>
              <td className="py-1 font-mono">{a.material_code}</td>
              <td className="py-1 text-right font-mono">{a.old_issue_qty} → {a.new_issue_qty}</td>
              <td className="py-1 text-right font-mono">{a.old_output_qty} → {a.new_output_qty}</td>
              <td className="py-1 pl-2">{a.reason || '—'}{a.remarks ? ` · ${a.remarks}` : ''}</td>
              <td className="py-1">{a.stock_posted ? `${a.delta_qty > 0 ? 'OUT' : 'IN'} ${Math.abs(a.delta_qty)}` : '—'}</td>
              <td className="py-1">{a.user_name || '—'}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </details>
  )
}

function PrintingVarianceReport() {
  const reasons = useVarianceReasons()
  const [from, setFrom] = useState('')
  const [to, setTo] = useState('')
  const [processor, setProcessor] = useState('')
  const [reason, setReason] = useState('')
  const [onlyVariance, setOnlyVariance] = useState(true)
  const params = { from_date: from, to_date: to, processor, reason, only_variance: onlyVariance }
  const { data, isLoading } = useQuery<any>({
    queryKey: ['printing-variance', params],
    queryFn: () => api.get('/purchase/reports/printing-variance', { params }).then(r => r.data),
  })
  const rows: any[] = data?.rows || []
  const s = data?.summary || {}
  const sign = (n: number | null | undefined) => (n == null ? '—' : `${n > 0 ? '+' : ''}${n}`)
  const pct = (n: number | null | undefined) => (n == null ? '' : ` (${n > 0 ? '+' : ''}${n}%)`)
  const tone = (n: number) => (n > 0.0005 ? 'text-orange-700' : n < -0.0005 ? 'text-blue-700' : 'text-gray-500')

  const exportCsv = () => {
    const cols: [string, string][] = [
      ['jwo_number', 'JWO'], ['jwo_date', 'JWO Date'], ['processor_name', 'Processor'], ['so_reference', 'SO'],
      ['min_number', 'MIN'], ['min_status', 'MIN Status'], ['grey_code', 'Grey / Material'], ['printed_code', 'Printed Fabric'],
      ['mrp_requirement_qty', 'MRP Requirement'], ['original_planned_output', 'Original Planned Output'],
      ['bom_grey_requirement', 'BOM Grey Requirement'], ['revised_grey_issue', 'Revised Grey Issue'],
      ['revised_expected_output', 'Revised Expected Output'], ['actual_received_qty', 'Actual Received'],
      ['excess_grey_qty', 'Excess Grey Qty'], ['excess_grey_pct', 'Excess Grey %'],
      ['excess_output_qty', 'Additional Output Qty'], ['excess_output_pct', 'Additional Output %'],
      ['output_vs_mrp_qty', 'Output vs MRP Qty'], ['output_vs_mrp_pct', 'Output vs MRP %'],
      ['received_vs_original_qty', 'Received vs Original'], ['reason', 'Reason'], ['remarks', 'Remarks'], ['revised_by', 'Revised By'],
    ]
    const esc = (v: unknown) => `"${String(v ?? '').replace(/"/g, '""')}"`
    const csv = [cols.map(c => esc(c[1])).join(','), ...rows.map(r => cols.map(c => esc(r[c[0]])).join(','))].join('\n')
    const a = document.createElement('a')
    a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }))
    a.download = `printing-variance-${new Date().toISOString().slice(0, 10)}.csv`
    a.click()
  }

  return (
    <div className="space-y-4">
      <div className="bg-white rounded-xl border border-gray-200 p-4 space-y-3">
        <div>
          <h3 className="font-semibold text-[#002B5B]">Printing JWO — Grey issue vs MRP requirement</h3>
          <p className="text-xs text-gray-500">Original MRP requirement and BOM plan vs revised grey issue, expected output and actual receipt — with reasons for excess / shortage.</p>
        </div>
        <div className="flex flex-wrap items-end gap-3 text-xs">
          <label>From<input type="date" value={from} onChange={e => setFrom(e.target.value)} className="block border rounded px-2 py-1 mt-0.5" /></label>
          <label>To<input type="date" value={to} onChange={e => setTo(e.target.value)} className="block border rounded px-2 py-1 mt-0.5" /></label>
          <label>Processor<input value={processor} onChange={e => setProcessor(e.target.value)} placeholder="Any" className="block border rounded px-2 py-1 mt-0.5" /></label>
          <label>Reason
            <select value={reason} onChange={e => setReason(e.target.value)} className="block border rounded px-2 py-1 mt-0.5">
              <option value="">All</option>
              {reasons.map(r => <option key={r} value={r}>{r}</option>)}
            </select>
          </label>
          <label className="flex items-center gap-1.5 pb-1">
            <input type="checkbox" checked={onlyVariance} onChange={e => setOnlyVariance(e.target.checked)} /> Only lines with variance
          </label>
          <button type="button" onClick={exportCsv} disabled={!rows.length}
            className="ml-auto px-3 py-1.5 rounded border border-[#002B5B] text-[#002B5B] disabled:opacity-40">Export CSV</button>
        </div>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
        {[
          ['MRP requirement (printed)', s.mrp_requirement, s.mrp_requirement ? `output vs MRP ${sign(s.output_vs_mrp_qty)}${pct(s.output_vs_mrp_pct)}` : ''],
          ['BOM grey requirement', s.bom_grey, ''],
          ['Grey issued (revised)', s.issued_grey, `${sign(s.excess_grey_qty)}${pct(s.excess_grey_pct)}`],
          ['Original planned output', s.original_output, ''],
          ['Expected output (revised)', s.expected_output, `${sign(s.excess_output_qty)}${pct(s.excess_output_pct)}`],
        ].map(([label, val, sub]) => (
          <div key={label as string} className="bg-white rounded-xl border border-gray-200 p-3">
            <p className="text-[11px] uppercase text-gray-400 font-semibold">{label}</p>
            <p className="text-lg font-bold text-[#002B5B]">{val ?? 0}</p>
            {sub && <p className="text-xs text-orange-700">{sub}</p>}
          </div>
        ))}
      </div>
      <p className="text-xs text-gray-500">
        Actual received: <b>{s.received ?? 0}</b> · Lines: {s.lines ?? 0} · With variance: {s.lines_with_variance ?? 0}
      </p>

      {(data?.by_reason || []).length > 0 && (
        <div className="bg-white rounded-xl border border-gray-200 p-3">
          <p className="text-xs font-semibold text-gray-600 mb-2">Excess by reason</p>
          <table className="w-full text-xs">
            <thead><tr className="text-gray-400 border-b"><th className="text-left py-1">Reason</th><th className="text-right py-1">Lines</th><th className="text-right py-1">Extra grey</th><th className="text-right py-1">Additional output</th></tr></thead>
            <tbody>
              {data.by_reason.map((b: any) => (
                <tr key={b.reason} className="border-t border-gray-50">
                  <td className="py-1 font-medium">{b.reason}</td><td className="py-1 text-right">{b.lines}</td>
                  <td className={`py-1 text-right ${tone(b.excess_grey_qty)}`}>{sign(b.excess_grey_qty)}</td>
                  <td className={`py-1 text-right ${tone(b.excess_output_qty)}`}>{sign(b.excess_output_qty)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="bg-white rounded-xl border border-gray-200 overflow-x-auto">
        {isLoading ? <p className="p-4 text-sm text-gray-400">Loading…</p> : rows.length === 0 ? (
          <p className="p-4 text-sm text-gray-400">No printing JWO lines{onlyVariance ? ' with variance' : ''} for these filters.</p>
        ) : (
          <table className="w-full text-xs">
            <thead className="bg-gray-50">
              <tr className="text-gray-500">
                {['JWO / MIN', 'Processor · SO', 'Grey → Printed', 'MRP Req.', 'Orig. Planned Output', 'BOM Grey Req.', 'Revised Grey Issue', 'Extra Grey', 'Revised Exp. Output', 'Additional Output', 'Output vs MRP', 'Actual Received', 'Reason'].map(h => (
                  <th key={h} className="text-left px-2 py-2 whitespace-nowrap">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, i) => (
                <tr key={i} className="border-t border-gray-100 align-top">
                  <td className="px-2 py-1.5 whitespace-nowrap"><b>{r.jwo_number}</b><span className="block text-gray-500">{r.min_number} · {r.min_status}</span><span className="block text-gray-400">{r.jwo_date}</span></td>
                  <td className="px-2 py-1.5">{r.processor_name || '—'}<span className="block text-gray-500">{r.so_reference || '—'}</span></td>
                  <td className="px-2 py-1.5 font-mono">{r.grey_code}<span className="block text-gray-500">→ {r.printed_code}</span></td>
                  <td className="px-2 py-1.5 text-right">{r.mrp_requirement_qty ?? '—'}</td>
                  <td className="px-2 py-1.5 text-right">{r.original_planned_output}</td>
                  <td className="px-2 py-1.5 text-right">{r.bom_grey_requirement}</td>
                  <td className="px-2 py-1.5 text-right font-semibold">{r.revised_grey_issue}</td>
                  <td className={`px-2 py-1.5 text-right whitespace-nowrap ${tone(r.excess_grey_qty)}`}>{sign(r.excess_grey_qty)}{pct(r.excess_grey_pct)}</td>
                  <td className="px-2 py-1.5 text-right font-semibold">{r.revised_expected_output}</td>
                  <td className={`px-2 py-1.5 text-right whitespace-nowrap ${tone(r.excess_output_qty)}`}>{sign(r.excess_output_qty)}{pct(r.excess_output_pct)}</td>
                  <td className={`px-2 py-1.5 text-right whitespace-nowrap ${tone(r.output_vs_mrp_qty ?? 0)}`}>{sign(r.output_vs_mrp_qty)}{pct(r.output_vs_mrp_pct)}</td>
                  <td className="px-2 py-1.5 text-right">{r.actual_received_qty}<span className={`block text-[10px] ${tone(r.received_vs_original_qty)}`}>{sign(r.received_vs_original_qty)} vs plan</span></td>
                  <td className="px-2 py-1.5">{r.reason || '—'}{r.remarks && <span className="block text-gray-500">{r.remarks}</span>}{r.revised_by && <span className="block text-gray-400">by {r.revised_by}</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  )
}

function JWOMinPanel({ jwoId, jwoNumber }: { jwoId: number; jwoNumber: string }) {
  const qc = useQueryClient()
  const [editingLine, setEditingLine] = useState<number | null>(null)
  const { data: note, isLoading, refetch } = useQuery<IssueNote | null>({
    queryKey: ['jwo-issue-note', jwoId],
    queryFn: async () => {
      try {
        const { data } = await api.get<IssueNote>(`/purchase/jwo/${jwoId}/issue-note`)
        return data
      } catch {
        return null
      }
    },
  })
  const regen = useMutation({
    mutationFn: () => api.post(`/purchase/jwo/${jwoId}/issue-note/regenerate`),
    onSuccess: () => {
      void refetch()
      qc.invalidateQueries({ queryKey: ['mins'] })
    },
    onError: (e: unknown) => {
      const msg = (e as { response?: { data?: { detail?: string } } })?.response?.data?.detail
      alert(msg || 'Could not regenerate issue note')
    },
  })
  const authUser = useAuth(s => s.user)
  const canApprove = mayAccessErpAdmin(authUser)
  const tolerancePct = useMinTolerance()
  const approveMut = useMutation({
    mutationFn: () => api.post(`/purchase/min/${note?.id}/approve`),
    onSuccess: () => {
      void refetch()
      qc.invalidateQueries({ queryKey: ['mins'] })
    },
    onError: (e: unknown) => alert(apiDetail(e, 'Could not approve issue note')),
  })
  const statusMut = useMutation({
    mutationFn: (status: string) => api.patch(`/purchase/min/${note?.id}/status`, { status }),
    onSuccess: () => {
      void refetch()
      qc.invalidateQueries({ queryKey: ['mins'] })
      qc.invalidateQueries({ queryKey: ['jwo-issue-note', jwoId] })
    },
    onError: (e: unknown) => {
      // Confirm on over-tolerance sets Pending Approval then returns 400 — refresh so Approve appears.
      void refetch()
      qc.invalidateQueries({ queryKey: ['mins'] })
      qc.invalidateQueries({ queryKey: ['jwo-issue-note', jwoId] })
      const msg = (e as { response?: { data?: { detail?: string } } })?.response?.data?.detail
      alert(msg || 'Could not update issue note')
    },
  })

  if (isLoading) return <p className="text-xs text-gray-400 py-2">Loading material issue note…</p>
  if (!note) {
    return (
      <div className="mt-3 rounded-lg border border-dashed border-gray-300 bg-gray-50 p-3">
        <p className="text-xs text-gray-500">No material issue note linked to {jwoNumber}.</p>
        <button
          type="button"
          onClick={() => regen.mutate()}
          disabled={regen.isPending}
          className="mt-2 text-xs px-2 py-1 rounded border border-sky-300 text-sky-800 hover:bg-sky-50 disabled:opacity-50"
        >
          {regen.isPending ? '…' : 'Generate from BOM'}
        </button>
      </div>
    )
  }

  return (
    <div className="mt-3 rounded-lg border border-sky-200 bg-sky-50/80 p-3 space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs font-semibold text-sky-900">
          📋 Material Issue Note — <span className="font-mono">{note.min_number}</span>
          <span className={`ml-2 text-xs px-2 py-0.5 rounded-full font-medium ${statusColor(note.status)}`}>{note.status}</span>
          <span className="font-normal text-sky-700 ml-2">JWO {note.jwo_reference || jwoNumber} · {note.jwo_date || note.min_date}</span>
        </p>
        <div className="flex gap-2 flex-wrap">
          {note.status === 'Draft' && (
            <>
              <button
                type="button"
                onClick={() => {
                  if (!window.confirm('Confirm material issue? Stock will be deducted from Item Master.')) return
                  statusMut.mutate('Confirmed')
                }}
                disabled={statusMut.isPending || !note.lines.length}
                className="text-xs px-2 py-1 rounded bg-green-600 text-white hover:bg-green-700 disabled:opacity-50"
              >
                {statusMut.isPending ? '…' : '✓ Confirm Issue'}
              </button>
              <button
                type="button"
                onClick={() => statusMut.mutate('Cancelled')}
                disabled={statusMut.isPending}
                className="text-xs px-2 py-1 rounded border border-red-200 text-red-700 bg-white hover:bg-red-50 disabled:opacity-50"
              >
                Cancel
              </button>
            </>
          )}
          {note.status === 'Pending Approval' && (
            <>
              {canApprove && (
                <button
                  type="button"
                  onClick={() => approveMut.mutate()}
                  disabled={approveMut.isPending}
                  className="text-xs px-2 py-1 rounded bg-amber-600 text-white hover:bg-amber-700 disabled:opacity-50"
                >
                  {approveMut.isPending ? '…' : '✔ Approve over-tolerance issue'}
                </button>
              )}
              <button
                type="button"
                onClick={() => statusMut.mutate('Cancelled')}
                disabled={statusMut.isPending}
                className="text-xs px-2 py-1 rounded border border-red-200 text-red-700 bg-white hover:bg-red-50 disabled:opacity-50"
              >
                Cancel
              </button>
            </>
          )}
          {note.status === 'Cancelled' && (
            <>
              <button
                type="button"
                onClick={() => {
                  if (!window.confirm('Restore this cancelled MIN to Draft so you can adjust / confirm again?')) return
                  statusMut.mutate('Draft')
                }}
                disabled={statusMut.isPending}
                className="text-xs px-2 py-1 rounded bg-[#002B5B] text-white hover:bg-[#003d7a] disabled:opacity-50"
              >
                {statusMut.isPending ? '…' : '↩ Restore to Draft'}
              </button>
              <button
                type="button"
                onClick={() => regen.mutate()}
                disabled={regen.isPending}
                className="text-xs px-2 py-1 border border-sky-300 rounded bg-white text-sky-800 hover:bg-sky-100 disabled:opacity-50"
              >
                {regen.isPending ? '…' : '↻ Generate fresh MIN from BOM'}
              </button>
            </>
          )}
          <button
            type="button"
            onClick={() => void printWithBarcode('MIN', note.min_number, bc => buildMINPrintHTML(note, bc), `MIN - ${note.min_number}`)}
            className="text-xs px-2 py-1 border border-gray-200 rounded bg-white hover:bg-gray-50"
          >
            🖨️ Print MIN
          </button>
          {note.status !== 'Cancelled' && (
            <button
              type="button"
              onClick={() => regen.mutate()}
              disabled={regen.isPending || note.status === 'Confirmed'}
              className="text-xs px-2 py-1 border border-sky-300 rounded bg-white text-sky-800 hover:bg-sky-100 disabled:opacity-50"
            >
              {regen.isPending ? '…' : '↻ Refresh from BOM'}
            </button>
          )}
        </div>
      </div>
      {note.status === 'Draft' && (
        <p className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded px-2 py-1">
          Draft — stock is <strong>not</strong> deducted until you click <strong>Confirm Issue</strong>.
          {note.approved_by
            ? ` Over-tolerance qty approved by ${note.approved_by}${note.approved_at ? ` at ${note.approved_at}` : ''}.`
            : ''}
        </p>
      )}
      {note.status === 'Pending Approval' && (
        <p className="text-xs text-orange-800 bg-orange-50 border border-orange-200 rounded px-2 py-1">
          <strong>Pending Approval</strong> — issue qty is outside the ±{tolerancePct}% BOM tolerance.
          Approver role: <strong>Manager / Admin / Sir</strong>.
          {canApprove
            ? ' Use Approve above, then Confirm Issue.'
            : ' Ask a Manager / Admin / Sir to open this JWO and approve — then Confirm Issue.'}
        </p>
      )}
      {note.status === 'Cancelled' && (
        <p className="text-xs text-red-800 bg-red-50 border border-red-200 rounded px-2 py-1">
          <strong>Cancelled</strong> — no stock was posted. Restore to Draft to keep the same issue qty, or generate a fresh MIN from BOM. You do not need a new Job Work Order.
        </p>
      )}
      {note.lines.length === 0 ? (
        <p className="text-xs text-amber-800">No BOM materials — check Item Master BOM for the output item.</p>
      ) : (
        <table className="w-full text-xs">
          <thead>
            <tr className="text-sky-800 uppercase border-b border-sky-200">
              <th className="text-left py-1">Material to issue</th>
              <th className="text-left py-1">For (finished item)</th>
              <th className="text-right py-1">BOM/unit</th>
              <th className="text-right py-1">BOM req.</th>
              <th className="text-right py-1">Issue qty</th>
              <th className="text-right py-1">Advance</th>
              <th className="text-right py-1">Variance</th>
              <th className="text-right py-1">Expected output</th>
              <th className="text-right py-1">Unit</th>
              <th className="py-1"></th>
            </tr>
          </thead>
          <tbody>
            {note.lines.map(ln => {
              const { bomIssue, origOut, expected } = minLineBasis(ln)
              const diff = r3(Number(ln.issue_qty || 0) - bomIssue)
              const pct = bomIssue ? r3((diff / bomIssue) * 100) : 0
              const open = editingLine === ln.id
              return (
                <Fragment key={ln.id ?? `${ln.material_code}-${ln.output_material}`}>
                  <tr className="border-t border-sky-100">
                    <td className="py-1.5">
                      <span className="font-medium">{ln.material_code}</span>
                      {ln.material_name && ln.material_name !== ln.material_code && (
                        <span className="text-gray-500 block">{ln.material_name}</span>
                      )}
                    </td>
                    <td className="py-1.5">
                      <span className="font-medium">{ln.output_material_name || ln.output_material || '—'}</span>
                      {origOut > 0 && <span className="text-gray-500 block">{origOut} planned</span>}
                    </td>
                    <td className="py-1.5 text-right">{ln.bom_qty_per_unit ?? '—'}</td>
                    <td className="py-1.5 text-right text-gray-600">{bomIssue}</td>
                    <td className="py-1.5 text-right font-semibold">{ln.issue_qty}</td>
                    <td className="py-1.5 text-right">{Number(ln.advance_qty || 0) > 0.0005 ? ln.advance_qty : '—'}</td>
                    <td className={`py-1.5 text-right ${diff > 0 ? 'text-orange-700' : diff < 0 ? 'text-blue-700' : 'text-gray-400'}`}>
                      {Math.abs(diff) > 0.0005 ? (
                        <>
                          {diff > 0 ? '+' : ''}{diff} ({pct > 0 ? '+' : ''}{pct}%)
                          {ln.variance_reason && <span className="block text-[10px] text-gray-600">{ln.variance_reason}</span>}
                        </>
                      ) : '—'}
                    </td>
                    <td className="py-1.5 text-right">
                      {expected > 0 ? expected : '—'}
                      {Math.abs(expected - origOut) > 0.0005 && origOut > 0 && (
                        <span className="block text-[10px] text-gray-500">was {origOut}</span>
                      )}
                    </td>
                    <td className="py-1.5 text-right">{ln.unit || 'MTR'}</td>
                    <td className="py-1.5 text-right">
                      {ln.id != null && note.status !== 'Cancelled' && (
                        <button type="button" onClick={() => setEditingLine(open ? null : ln.id!)}
                          className={`text-[11px] px-2 py-0.5 rounded border ${note.status === 'Confirmed' ? 'border-amber-300 text-amber-800' : 'border-sky-300 text-sky-800'} bg-white`}>
                          {note.status === 'Confirmed' ? 'Correct' : 'Adjust'}
                        </button>
                      )}
                    </td>
                  </tr>
                  {open && (
                    <tr>
                      <td colSpan={10} className="py-1">
                        <IssueQtyEditor note={note} line={ln} onDone={() => {
                          setEditingLine(null)
                          void refetch()
                          qc.invalidateQueries({ queryKey: ['jwos'] })
                          qc.invalidateQueries({ queryKey: ['mins'] })
                          qc.invalidateQueries({ queryKey: ['min-adjustments', note.id] })
                          qc.invalidateQueries({ queryKey: ['printing-variance'] })
                        }} />
                      </td>
                    </tr>
                  )}
                </Fragment>
              )
            })}
          </tbody>
        </table>
      )}
      {note.status === 'Confirmed' && (
        <p className="text-[11px] text-gray-600">
          Issue confirmed — quantities are locked. Use <b>Correct</b> (Admin / Manager) to post a stock correction with reason.
        </p>
      )}
      <MinAdjustmentHistory minId={note.id} />
    </div>
  )
}

const buildGatePasePrintHTML = async (gp: any) => {
  const logoSrc = await brandLogoDataUrl()
  return `
    ${brandPrintHeaderHtml({
      logoSrc,
      department: 'Security / Store Department',
      docTitle: 'GATE PASS',
      docNumber: gp.gp_number,
    })}
    <div class="info-grid">
      <div class="info-box">
        <div class="info-label">From</div><div class="info-value">${gp.from_location || 'Factory'}</div>
        <div class="info-label" style="margin-top:8px">To</div><div class="info-value">${gp.to_location || '—'}</div>
      </div>
      <div class="info-box">
        <div class="info-label">Party / Processor</div><div class="info-value">${gp.party_name || '—'}</div>
        <div class="info-label" style="margin-top:8px">Purpose</div><div class="info-value">${gp.purpose || 'Job Work'}</div>
      </div>
      <div class="info-box">
        <div class="info-label">Vehicle No</div><div class="info-value">${gp.vehicle_no || '—'}</div>
        <div class="info-label" style="margin-top:8px">Driver</div><div class="info-value">${gp.driver_name || '—'}</div>
      </div>
      <div class="info-box">
        <div class="info-label">MIN Reference</div><div class="info-value">${gp.min_reference || '—'}</div>
        <div class="info-label" style="margin-top:8px">JWO Reference</div><div class="info-value">${gp.jwo_reference || '—'}</div>
      </div>
    </div>
    <table>
      <thead><tr><th>#</th><th>Material Code</th><th>Description</th>
        <th class="right">Qty</th><th>Unit</th><th>Remarks</th></tr></thead>
      <tbody>${(gp.lines || []).map((l: any, i: number) => `<tr>
        <td>${i + 1}</td><td><strong>${l.material_code}</strong></td><td>${l.material_name || '—'}</td>
        <td class="right">${l.qty}</td><td>${l.unit || 'MTR'}</td><td>${l.remarks || '—'}</td></tr>`).join('')}</tbody>
    </table>
    <div style="background:#fef9c3;border:1px solid #fde047;border-radius:6px;padding:10px;margin-bottom:16px;font-size:11px;color:#713f12">
      <strong>Instructions:</strong> Material must be returned within stipulated time. This gate pass is valid for one trip only. Security must verify quantity before allowing material out.
    </div>
    <div class="footer">
      <div class="sign-box"><div class="sign-line">Issued By (Store)</div></div>
      <div class="sign-box"><div class="sign-line">Security Check</div></div>
      <div class="sign-box"><div class="sign-line">Received By (Party)</div></div>
    </div>`
}
void buildGatePasePrintHTML

export default function Purchase() {
  const qc = useQueryClient()
  const authUser = useAuth(s => s.user)
  const canApprove = mayAccessErpAdmin(authUser)
  const [tab, setTab] = useState<Tab>('dashboard')
  useTrackTab(tab)
  const [expanded, setExpanded] = useState<number | null>(null)
  const [expandedMin, setExpandedMin] = useState<number | null>(null)
  const [filterStatus, setFilterStatus] = useState('')
  const [prSubTab, setPRSubTab] = useState<PRSubTab>('list')

  // Supplier form
  const [showSupForm, setShowSupForm] = useState(false)
  const [supForm, setSupForm] = useState({ supplier_name: '', supplier_type: 'Others', contact_person: '', email: '', phone: '', address: '', gst_number: '', payment_terms: 'Net 30' })

  // Processor form
  const [showProcForm, setShowProcForm] = useState(false)
  const [procForm, setProcForm] = useState({ processor_name: '', processor_type: 'Others', contact_person: '', email: '', phone: '', address: '' })

  // PR manual form
  const [prForm, setPRForm] = useState({ requested_by: '', department: 'Production', priority: 'Normal', so_reference: '', required_by_date: '', notes: '' })
  const [prLines, setPRLines] = useState<{ material_code: string; material_name: string; material_type: string; required_qty: number; unit: string }[]>([])

  // From MRP
  const [mrpSO, setMrpSO] = useState('')
  const [mrpLinesData, setMrpLinesData] = useState<MRPLinesResult | null>(null)
  const [mrpLoadingLines, setMrpLoadingLines] = useState(false)
  const [selectedPurchaseItems, setSelectedPurchaseItems] = useState<Set<string>>(new Set())
  const [selectedSFGItems, setSelectedSFGItems] = useState<Set<string>>(new Set())
  const [mrpReqDate, setMrpReqDate] = useState('')
  const [generatingPRs, setGeneratingPRs] = useState(false)
  const [generatedPRs, setGeneratedPRs] = useState<string[]>([])

  // Create PO from PR
  const [showCreatePO, setShowCreatePO] = useState<number | null>(null)
  const [poFromPRLines, setPoFromPRLines] = useState<Record<string, POFromPRLine>>({})
  const [poFromPRMeta, setPoFromPRMeta] = useState({ delivery_date: '', payment_terms: 'Immediate' })
  const [createdPOs, setCreatedPOs] = useState<string[]>([])

  // Edit Draft PO
  const [editingPO, setEditingPO] = useState<number | null>(null)
  const [editPOForm, setEditPOForm] = useState({
    supplier_id: undefined as number | undefined,
    supplier_name: '',
    delivery_date: '',
    payment_terms: '',
    so_reference: '',
    remarks: '',
    ...defaultBillTo(),
    ship_to_name: '',
    ship_to_address: '',
    ship_to_contact: '',
    ship_to_phone: '',
    ship_to_gst: '',
  })
  const [editPOLines, setEditPOLines] = useState<{ material_code: string; material_name: string; material_type: string; po_qty: number; unit: string; rate: number; gst_pct: number }[]>([])

  // ── NEW: Edit Draft JWO ────────────────────────────────────────────────────
  const [editingJWO, setEditingJWO] = useState<number | null>(null)
  const [editJWOForm, setEditJWOForm] = useState({ processor_id: undefined as number | undefined, processor_name: '', expected_return_date: '', pr_reference: '', so_reference: '', issued_by: '', remarks: '' })
  const [editJWOLines, setEditJWOLines] = useState<{
    input_material: string; input_qty: number; output_material: string; output_qty: number; process_type: string; rate: number
    original_input_qty?: number | null; original_output_qty?: number | null; loaded_input_qty?: number; loaded_output_qty?: number
    variance_reason?: string; variance_remarks?: string
  }[]>([])
  const varianceReasons = useVarianceReasons()

  // ── GRN Auto-fill / GIN Scanner state ────────────────────────────────────
  const [grnAutoRef, setGrnAutoRef] = useState('')
  const [grnAutoLoading, setGrnAutoLoading] = useState(false)
  const [grnAutoError, setGrnAutoError] = useState('')
  const [ginDropdownOpen, setGinDropdownOpen] = useState(false)
  const [showCameraScanner, setShowCameraScanner] = useState(false)
  const [scanError, setScanError] = useState('')
  const [scanStatus, setScanStatus] = useState('')
  const videoRef = useRef<HTMLVideoElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const detectingRef = useRef(false)
  const ginInputRef = useRef<HTMLInputElement>(null)
  const [auditSO, setAuditSO] = useState('')
  const [auditData, setAuditData] = useState<{ so_number: string; materials: unknown[] } | null>(null)
  const [auditLoading, setAuditLoading] = useState(false)

  // PO / JWO / GRN forms
  const [showPOForm, setShowPOForm] = useState(false)
  const [poForm, setPOForm] = useState({
    supplier_id: undefined as number | undefined,
    supplier_name: '',
    delivery_date: '',
    payment_terms: '',
    delivery_location: '',
    pr_reference: '',
    so_reference: '',
    remarks: '',
    ...defaultBillTo(),
    ship_to_name: '',
    ship_to_address: '',
    ship_to_contact: '',
    ship_to_phone: '',
    ship_to_gst: '',
  })
  const [poLines, setPOLines] = useState<{ material_code: string; material_name: string; material_type: string; po_qty: number; unit: string; rate: number; gst_pct: number }[]>([])
  const [showJWOForm, setShowJWOForm] = useState(false)
  const [jwoForm, setJWOForm] = useState({ processor_id: undefined as number | undefined, processor_name: '', expected_return_date: '', pr_reference: '', so_reference: '', issued_by: '', remarks: '' })
  const [jwoLines, setJWOLines] = useState<{ input_material: string; input_qty: number; output_material: string; output_qty: number; process_type: string; rate: number }[]>([])
  const [showGRNForm, setShowGRNForm] = useState(false)
  const [grnForm, setGRNForm] = useState({ grn_type: 'PO Receipt', reference_number: '', party_name: '', challan_no: '', invoice_no: '', vehicle_no: '', transporter: '', warehouse: '', remarks: '' })
  const [grnLines, setGRNLines] = useState<{ material_code: string; material_name: string; po_qty?: number; received_qty: number; accepted_qty: number; rejected_qty: number; unit: string; rate: number; qc_status: string }[]>([])
  const [grnBalance, setGrnBalance] = useState<Record<string, number | string | null>[]>([])
  const [grnTolerance, setGrnTolerance] = useState(10)
  const [excessReason, setExcessReason] = useState('')
  // MIN form
  const [showMINForm, setShowMINForm] = useState(false)
  const [minForm, setMINForm] = useState({ jwo_reference: '', so_reference: '', from_location: 'Grey Warehouse', to_location: '', to_vendor: '', issued_by: '', remarks: '' })
  const [minLines, setMINLines] = useState<{ material_code: string; material_name: string; material_type: string; issue_qty: number; unit: string; rate: number }[]>([])
  // Gate Pass form
  const [showGPForm, setShowGPForm] = useState(false)
  const [gpForm, setGPForm] = useState({ min_reference: '', jwo_reference: '', from_location: 'Factory', to_location: '', party_name: '', vehicle_no: '', driver_name: '', material_desc: '', purpose: 'Job Work', remarks: '' })
  const [gpLines, setGPLines] = useState<{ material_code: string; material_name: string; qty: number; unit: string }[]>([])

  const { data: stats } = useQuery<Stats>({ queryKey: ['purchase-stats'], queryFn: () => api.get('/purchase/stats').then(r => r.data) })
  const { data: suppliers = [] } = useQuery<Supplier[]>({ queryKey: ['suppliers'], queryFn: () => api.get('/purchase/suppliers').then(r => r.data), enabled: tab === 'suppliers' || tab === 'po' || tab === 'dashboard' || tab === 'pr' })
  const { data: processors = [] } = useQuery<Processor[]>({ queryKey: ['processors'], queryFn: () => api.get('/purchase/processors').then(r => r.data), enabled: tab === 'processors' || tab === 'jwo' || tab === 'pr' })
  const { data: prs = [] } = useQuery<PR[]>({ queryKey: ['prs', filterStatus], queryFn: () => api.get('/purchase/pr' + (filterStatus ? `?status=${filterStatus}` : '')).then(r => r.data), enabled: tab === 'pr' })
  const { data: pos = [] } = useQuery<PO[]>({ queryKey: ['pos', filterStatus], queryFn: () => api.get('/purchase/po' + (filterStatus ? `?status=${filterStatus}` : '')).then(r => r.data), enabled: tab === 'po' || tab === 'grn' })
  const { data: jwos = [] } = useQuery<JWO[]>({ queryKey: ['jwos', filterStatus], queryFn: () => api.get('/purchase/jwo' + (filterStatus ? `?status=${filterStatus}` : '')).then(r => r.data), enabled: tab === 'jwo' || tab === 'grn' })
  const { data: grns = [] } = useQuery<GRN[]>({ queryKey: ['grns', filterStatus], queryFn: () => api.get('/purchase/grn' + (filterStatus ? `?status=${filterStatus}` : '')).then(r => r.data), enabled: tab === 'grn' })
  const { data: mins = [] } = useQuery<any[]>({ queryKey: ['mins'], queryFn: () => api.get('/purchase/min').then(r => r.data), enabled: tab === 'min' })
  const { data: gatePasses = [] } = useQuery<any[]>({ queryKey: ['gate-passes'], queryFn: () => api.get('/purchase/gate-pass').then(r => r.data), enabled: tab === 'gate-pass' })

  const invalidate = () => qc.invalidateQueries({ queryKey: ['purchase-stats'] })
  const createSupMut = useMutation({ mutationFn: (b: object) => api.post('/purchase/suppliers', b), onSuccess: () => { qc.invalidateQueries({ queryKey: ['suppliers'] }); invalidate(); setShowSupForm(false) } })
  const createProcMut = useMutation({ mutationFn: (b: object) => api.post('/purchase/processors', b), onSuccess: () => { qc.invalidateQueries({ queryKey: ['processors'] }); setShowProcForm(false) } })
  const createPRMut = useMutation({ mutationFn: (b: object) => api.post('/purchase/pr', b), onSuccess: () => { qc.invalidateQueries({ queryKey: ['prs'] }); invalidate(); setPRSubTab('list'); setPRLines([]) } })
  const approvePRMut = useMutation({ mutationFn: ({ id, approver }: { id: number; approver: string }) => api.post(`/purchase/pr/${id}/approve`, { approver }), onSuccess: () => qc.invalidateQueries({ queryKey: ['prs'] }) })
  const rejectPRMut = useMutation({ mutationFn: (id: number) => api.post(`/purchase/pr/${id}/reject`, { remarks: '' }), onSuccess: () => qc.invalidateQueries({ queryKey: ['prs'] }) })
  const createPOMut = useMutation({ mutationFn: (b: object) => api.post('/purchase/po', b), onSuccess: () => { qc.invalidateQueries({ queryKey: ['pos'] }); invalidate(); setShowPOForm(false); setPOLines([]) } })
  const updatePOStatusMut = useMutation({ mutationFn: ({ id, status }: { id: number; status: string }) => api.patch(`/purchase/po/${id}/status`, { status }), onSuccess: () => qc.invalidateQueries({ queryKey: ['pos'] }) })
  const createJWOMut = useMutation({
    mutationFn: (b: object) => api.post<{ jwo_number: string; issue_note?: IssueNote }>('/purchase/jwo', b),
    onSuccess: res => {
      qc.invalidateQueries({ queryKey: ['jwos'] })
      qc.invalidateQueries({ queryKey: ['mins'] })
      invalidate()
      setShowJWOForm(false)
      setJWOLines([])
      const inNum = res.data?.issue_note?.min_number
      if (inNum) {
        alert(`Job work order created. Material issue note ${inNum} generated from BOM.`)
      }
    },
  })
  const updateJWOStatusMut = useMutation({ mutationFn: ({ id, status }: { id: number; status: string }) => api.patch(`/purchase/jwo/${id}/status`, { status }), onSuccess: () => qc.invalidateQueries({ queryKey: ['jwos'] }) })
  const [cancelJwoId, setCancelJwoId] = useState<number | null>(null)
  const [cancelReason, setCancelReason] = useState('')
  const [materialReturned, setMaterialReturned] = useState(false)
  const [reverseReceipts, setReverseReceipts] = useState(false)
  const cancelDuplicateMut = useMutation({
    mutationFn: (id: number) => api.post(`/purchase/jwo/${id}/cancel-duplicate`, {
      reason: cancelReason, material_returned: materialReturned, reverse_receipts: reverseReceipts,
    }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['jwos'] })
      qc.invalidateQueries({ queryKey: ['mins'] })
      qc.invalidateQueries({ queryKey: ['grns'] })
      setCancelJwoId(null)
      setCancelReason('')
      setMaterialReturned(false)
      setReverseReceipts(false)
    },
    onError: (e: { response?: { data?: { detail?: string } } }) => window.alert(e?.response?.data?.detail || 'Could not cancel this Job Order.'),
  })

  // ── NEW: Update JWO mutation ───────────────────────────────────────────────
  const updateJWOMut = useMutation({
    mutationFn: ({ id, data }: { id: number; data: object }) => api.patch(`/purchase/jwo/${id}`, data),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['jwos'] })
      qc.invalidateQueries({ queryKey: ['mins'] })
      qc.invalidateQueries({ queryKey: ['jwo-issue-note'] })
      qc.invalidateQueries({ queryKey: ['printing-variance'] })
      setEditingJWO(null)
    },
    onError: (e: unknown) => alert(apiDetail(e, 'Could not update JWO')),
  })

  const createGRNMut = useMutation({ mutationFn: (b: object) => api.post('/purchase/grn', b), onSuccess: () => { qc.invalidateQueries({ queryKey: ['grns'] }); invalidate(); setShowGRNForm(false); setGRNLines([]) } })
  const verifyGRNMut = useMutation({ mutationFn: ({ id, status }: { id: number; status: string }) => api.patch(`/purchase/grn/${id}/verify`, { status }), onSuccess: () => qc.invalidateQueries({ queryKey: ['grns'] }) })
  const updatePOMut = useMutation({
    mutationFn: ({ id, data }: { id: number; data: object }) => api.patch(`/purchase/po/${id}`, data),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ['pos'] }); setEditingPO(null) },
    onError: (e: any) => alert(e?.response?.data?.detail || 'Could not update PO'),
  })
  const createMINMut = useMutation({ mutationFn: (b: object) => api.post('/purchase/min', b), onSuccess: () => { qc.invalidateQueries({ queryKey: ['mins'] }); setShowMINForm(false); setMINLines([]) } })
  const confirmMINMut = useMutation({
    mutationFn: ({ id, status }: { id: number; status: string }) => api.patch(`/purchase/min/${id}/status`, { status }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['mins'] })
      qc.invalidateQueries({ queryKey: ['jwo-issue-note'] })
      invalidate()
    },
    onError: (e: unknown) => {
      const msg = (e as { response?: { data?: { detail?: string } } })?.response?.data?.detail
      alert(msg || 'Could not update issue note')
    },
  })
  const createGPMut = useMutation({ mutationFn: (b: object) => api.post('/purchase/gate-pass', b), onSuccess: () => { qc.invalidateQueries({ queryKey: ['gate-passes'] }); setShowGPForm(false); setGPLines([]) } })
  // Gate-pass UI is wired through dedicated buttons added later — keep state hooks live.
  void showGPForm; void gpForm; void setGPForm; void gpLines; void gatePasses; void createGPMut

  const TABS: [Tab, string][] = [
    ['dashboard', '📊 Dashboard'],
    ['suppliers', '🏢 Suppliers'],
    ['processors', '🏭 Processors'],
    ['pr', '📝 Requisitions'],
    ['po', '🛒 Purchase Orders'],
    ['jwo', '⚙️ Job Work Orders'],
    ['grn', '📦 GRN'],
    ['min', '📋 Issue Notes'],
    ['gate-pass', '🚪 Gate Pass'],
    ['audit', '🔗 Document Audit'],
    ['variance', '📐 Printing Variance'],
  ]

  // ── From MRP helpers ──────────────────────────────────────────────────────
  const loadMRPLines = async () => {
    if (!mrpSO.trim()) return
    setMrpLoadingLines(true); setMrpLinesData(null); setGeneratedPRs([])
    try {
      const res = await api.get(`/production/mrp/lines-for-so?so_number=${encodeURIComponent(mrpSO.trim())}`)
      const d: MRPLinesResult = res.data
      setMrpLinesData(d)
      setSelectedPurchaseItems(new Set(
        d.purchase_items.filter(i => (i.net_req ?? i.remaining_qty ?? 0) > 0).map(i => i.material_code),
      ))
      setSelectedSFGItems(new Set(
        d.sfg_items.filter(i => (i.net_req ?? i.remaining_qty ?? 0) > 0).map(i => i.material_code),
      ))
    } catch {
      setMrpLinesData({ so_number: mrpSO, purchase_items: [], sfg_items: [], error: 'Failed to load material planning lines.' })
    }
    setMrpLoadingLines(false)
  }

  const generatePRsFromMRP = async () => {
    if (!mrpLinesData) return
    setGeneratingPRs(true); setGeneratedPRs([])
    const created: string[] = []
    try {
      const toLine = (i: MRPLineItem) => ({
        material_code: i.material_code,
        material_name: i.material_name,
        material_type: i.material_type,
        required_qty: (i.remaining_qty != null && i.remaining_qty > 0) ? i.remaining_qty : (i.net_req || i.required_qty),
        unit: i.unit,
      })
      const purchaseLines = mrpLinesData.purchase_items.filter(i => selectedPurchaseItems.has(i.material_code)).map(toLine)
      const jwLines = mrpLinesData.sfg_items.filter(i => selectedSFGItems.has(i.material_code)).map(toLine)
      if (purchaseLines.length > 0) {
        const r = await api.post('/purchase/pr', { pr_type: 'Purchase', source: 'MRP', so_reference: mrpSO, required_by_date: mrpReqDate, department: 'Production', priority: 'Normal', lines: purchaseLines })
        created.push(r.data.pr_number)
      }
      if (jwLines.length > 0) {
        const r = await api.post('/purchase/pr', { pr_type: 'Job Work', source: 'MRP', so_reference: mrpSO, required_by_date: mrpReqDate, department: 'Production', priority: 'Normal', lines: jwLines })
        created.push(r.data.pr_number)
      }
      setGeneratedPRs(created)
      qc.invalidateQueries({ queryKey: ['prs'] }); invalidate()
    } catch (err: unknown) {
      alert(apiDetail(err, 'Could not generate the requisition. Existing orders or open requisitions may already cover this requirement.'))
    }
    setGeneratingPRs(false)
  }

  // ── Create PO from PR helpers ──────────────────────────────────────────────
  const openCreatePO = (pr: PR) => {
    const init: Record<string, POFromPRLine> = {}
    pr.lines.forEach(l => {
      const pending = l.required_qty - (l.po_qty || 0)
      if (pending > 0) init[`${pr.id}-${l.material_code}`] = {
        supplier_name: '', processor_name: '',
        qty: pending, rate: 0, gst_pct: 12,
        order_type: l.material_type === 'SFG' ? 'JWO' : 'PO',
      }
    })
    setPoFromPRLines(init)
    setPoFromPRMeta({ delivery_date: '', payment_terms: 'Immediate' })
    setCreatedPOs([])
    setShowCreatePO(pr.id)
  }

  const updatePOLine = (prId: number, matCode: string, field: keyof POFromPRLine, value: string | number) => {
    const key = `${prId}-${matCode}`
    setPoFromPRLines(prev => ({ ...prev, [key]: { ...prev[key], [field]: value } }))
  }

  /**
   * Resolve the BOM input (grey fabric / RM) that the processor will receive
   * for an SFG output. Returns the SFG code itself as a safe fallback so we
   * never block JWO creation when the Item Master / BOM is missing; the
   * backend ``_patch_jwo_line_with_bom`` will fix legacy rows on insert.
   */
  const resolveJWOInputForSFG = async (
    outputMaterial: string,
    outputQty: number,
    outputUnit: string,
  ): Promise<{ input_material: string; input_qty: number; input_unit: string }> => {
    try {
      const r = await api.get(`/production/bom-inputs/${encodeURIComponent(outputMaterial)}`, { params: { qty: outputQty } })
      const inputs = (r.data?.inputs ?? []) as { material_code: string; material_type?: string; adj_qty?: number; bom_qty?: number; unit?: string }[]
      const issuable = inputs.filter(i => {
        const mt = String(i.material_type || '').toUpperCase()
        return i.material_code && mt !== 'SVC' && mt !== 'SERVICE' && mt !== 'PROCESS'
      })
      const grey = issuable.find(i => /^(GF|GREY|GREIGE)/.test(String(i.material_type || '').toUpperCase()))
      const pick = grey || issuable[0]
      if (!pick) return { input_material: outputMaterial, input_qty: outputQty, input_unit: outputUnit }
      const qty = Number(pick.adj_qty ?? (pick.bom_qty ?? 0) * outputQty)
      return {
        input_material: pick.material_code,
        input_qty: Number.isFinite(qty) && qty > 0 ? qty : outputQty,
        input_unit: pick.unit || outputUnit,
      }
    } catch {
      return { input_material: outputMaterial, input_qty: outputQty, input_unit: outputUnit }
    }
  }

  const submitPOFromPR = async (pr: PR) => {
    const pendingLines = pr.lines.filter(l => (l.required_qty - (l.po_qty || 0)) > 0)
    const poLinesList: object[] = []
    const jwoByProcessor: Record<string, { processor_id?: number; processor_name: string; lines: object[] }> = {}

    for (const l of pendingLines) {
      const key = `${pr.id}-${l.material_code}`
      const ld = poFromPRLines[key] || { order_type: 'PO', supplier_name: '', qty: 0, rate: 0, gst_pct: 12 }
      const orderType = ld.order_type || (l.material_type === 'SFG' ? 'JWO' : 'PO')

      if (orderType === 'JWO') {
        if (!ld.processor_id && !ld.processor_name) continue
        const procKey = `${ld.processor_id}-${ld.processor_name}`
        if (!jwoByProcessor[procKey]) jwoByProcessor[procKey] = { processor_id: ld.processor_id, processor_name: ld.processor_name || '', lines: [] }
        // Issue grey fabric (BOM input) → receive printed/processed SFG back.
        const input = await resolveJWOInputForSFG(l.material_code, ld.qty, l.unit)
        jwoByProcessor[procKey].lines.push({
          input_material: input.input_material,
          input_qty: input.input_qty,
          input_unit: input.input_unit,
          output_material: l.material_code,
          output_qty: ld.qty,
          output_unit: l.unit,
          process_type: 'Processing',
          rate: ld.rate,
          amount: ld.qty * ld.rate,
        })
      } else {
        if (!ld.supplier_id && !ld.supplier_name) continue
        const sup = suppliers.find(s => s.id === ld.supplier_id)
        poLinesList.push({ material_code: l.material_code, material_name: l.material_name, material_type: l.material_type, unit: l.unit, qty: ld.qty, rate: ld.rate, gst_pct: ld.gst_pct, supplier_id: ld.supplier_id, supplier_name: ld.supplier_name || sup?.supplier_name || '' })
      }
    }
    if (poLinesList.length === 0 && Object.keys(jwoByProcessor).length === 0) { alert('Please assign at least one supplier or processor.'); return }
    try {
      const created: string[] = []
      if (poLinesList.length > 0) {
        const r = await api.post('/purchase/po/from-pr', { pr_id: pr.id, ...poFromPRMeta, lines: poLinesList })
        created.push(...(r.data.po_numbers || []))
      }
      for (const { processor_id, processor_name, lines } of Object.values(jwoByProcessor)) {
        const r = await api.post('/purchase/jwo', { processor_id, processor_name, pr_reference: pr.pr_number, so_reference: pr.so_reference, expected_return_date: poFromPRMeta.delivery_date, lines })
        created.push(r.data.jwo_number)
        const jwoUpdates = (lines as { output_material: string; output_qty: number }[]).map(ln => ({ material_code: ln.output_material, qty: ln.output_qty }))
        await api.post(`/purchase/pr/${pr.id}/mark-ordered`, { updates: jwoUpdates })
      }
      setCreatedPOs(created)
      qc.invalidateQueries({ queryKey: ['prs'] }); qc.invalidateQueries({ queryKey: ['pos'] }); qc.invalidateQueries({ queryKey: ['jwos'] }); invalidate()
    } catch (err: unknown) {
      const detail = (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail
      alert(detail ? `Failed to create orders: ${detail}` : 'Failed to create orders.')
    }
  }

  // ── GIN: close camera and clean up stream ────────────────────────────────
  const closeCamera = useCallback(() => {
    detectingRef.current = false
    streamRef.current?.getTracks().forEach(t => t.stop())
    streamRef.current = null
    setShowCameraScanner(false)
    setScanError('')
    setScanStatus('')
  }, [])

  // ── GIN: start camera scanner ────────────────────────────────────────────
  const openCameraScanner = useCallback(async () => {
    setScanError('')
    setScanStatus('Opening camera…')
    setShowCameraScanner(true)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } }
      })
      streamRef.current = stream
      setScanStatus('Point camera at barcode / QR code')
      // attach stream to video element once modal is rendered
      const attach = () => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream
          videoRef.current.play().catch(() => {})
          startDetecting()
        } else {
          setTimeout(attach, 80)
        }
      }
      attach()
    } catch (err: unknown) {
      const msg = (err as Error)?.message || ''
      if (msg.includes('Permission') || msg.includes('NotAllowed')) {
        setScanError('Camera permission denied. Please allow camera access in your browser and try again.')
      } else if (msg.includes('NotFound') || msg.includes('Devices')) {
        setScanError('No camera found on this device.')
      } else {
        setScanError(`Cannot open camera: ${msg || 'unknown error'}`)
      }
      setScanStatus('')
    }
  }, [])  // eslint-disable-line react-hooks/exhaustive-deps

  const startDetecting = useCallback(() => {
    detectingRef.current = true
    const hasBarcodeDetector = 'BarcodeDetector' in window
    if (!hasBarcodeDetector) {
      setScanStatus('Barcode scanning not supported in this browser — type manually below')
      return
    }
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const detector = new (window as any).BarcodeDetector({
      formats: ['qr_code', 'code_128', 'code_39', 'ean_13', 'ean_8', 'data_matrix', 'pdf417'],
    })
    const tick = async () => {
      if (!detectingRef.current || !videoRef.current) return
      try {
        const codes = await detector.detect(videoRef.current)
        if (codes.length > 0) {
          const value: string = codes[0].rawValue
          closeCamera()
          setGrnAutoRef(value)
          autoFillGRNFromRefValue(value)
          return
        }
      } catch { /* keep scanning */ }
      if (detectingRef.current) requestAnimationFrame(tick)
    }
    requestAnimationFrame(tick)
  }, [closeCamera])  // eslint-disable-line react-hooks/exhaustive-deps

  // cleanup camera on unmount
  useEffect(() => () => { closeCamera() }, [closeCamera])

  // ── GIN: dropdown suggestions ─────────────────────────────────────────────
  const ginSuggestions = (() => {
    const q = grnAutoRef.trim().toUpperCase()
    if (q.length < 2) return []
    const poMatches = pos
      .filter(p => p.po_number?.toUpperCase().includes(q))
      .slice(0, 5)
      .map(p => ({ label: `${p.po_number} — ${p.supplier_name || ''}`, value: p.po_number }))
    const jwoMatches = jwos
      .filter(j => j.jwo_number?.toUpperCase().includes(q))
      .slice(0, 5)
      .map(j => ({ label: `${j.jwo_number} — ${j.processor_name || ''}`, value: j.jwo_number }))
    return [...poMatches, ...jwoMatches].slice(0, 8)
  })()

  // ── GRN Auto-fill from PO/JWO (value passed in) ──────────────────────────
  const autoFillGRNFromRefValue = async (ref: string) => {
    if (!ref) return
    setGrnAutoLoading(true); setGrnAutoError('')
    try {
      const isPO = ref.toUpperCase().startsWith('PO')
      const isJWO = ref.toUpperCase().startsWith('JWO')
      if (!isPO && !isJWO) { setGrnAutoError('Enter a valid PO or JWO number (e.g. PO-0001 or JWO-0001)'); setGrnAutoLoading(false); return }

      const endpoint = isPO ? `/purchase/po?search=${encodeURIComponent(ref)}` : `/purchase/jwo?search=${encodeURIComponent(ref)}`
      const res = await api.get(endpoint)
      const list = res.data as (PO | JWO)[]
      const doc = list.find((d: PO | JWO) => ('po_number' in d ? d.po_number : d.jwo_number) === ref)

      if (!doc) { setGrnAutoError(`Document ${ref} not found.`); setGrnAutoLoading(false); return }

      if (isPO) {
        const po = doc as PO
        setGRNForm(f => ({ ...f, grn_type: 'PO Receipt', reference_number: po.po_number, party_name: po.supplier_name }))
        let lines = po.lines.map(l => ({
          material_code: l.material_code, material_name: l.material_name,
          po_qty: l.po_qty,
          received_qty: l.po_qty, accepted_qty: l.po_qty, rejected_qty: 0,
          unit: l.unit || 'PCS', rate: l.rate, qc_status: 'Pending'
        }))
        try {
          const bal = await api.get(`/purchase/po/${encodeURIComponent(po.po_number)}/receive-balance`)
          setGrnBalance(bal.data?.lines || [])
          if (bal.data?.tolerance_pct != null) setGrnTolerance(Number(bal.data.tolerance_pct))
          if (bal.data?.grn_blocked) {
            setGrnAutoError(`PO ${po.po_number} is ${bal.data.status} — GRN blocked`)
            setGrnAutoLoading(false); return
          }
          const byCode = Object.fromEntries((bal.data.lines || []).map((bl: { material_code: string; balance_qty: number }) => [bl.material_code, bl.balance_qty]))
          lines = po.lines.map(l => {
            const accept = byCode[l.material_code] != null ? Math.max(0, byCode[l.material_code]) : l.po_qty
            return { material_code: l.material_code, material_name: l.material_name, po_qty: l.po_qty, received_qty: accept, accepted_qty: accept, rejected_qty: 0, unit: l.unit || 'PCS', rate: l.rate, qc_status: 'Pending' }
          })
        } catch { /* use full PO qty fallback */ }
        setGRNLines(lines)
      } else {
        const jwo = doc as JWO
        setGRNForm(f => ({ ...f, grn_type: 'JWO Receipt', reference_number: jwo.jwo_number, party_name: jwo.processor_name }))
        let jLines = jwo.lines.map(l => ({
          material_code: l.output_material, material_name: l.output_material,
          po_qty: l.output_qty, received_qty: l.output_qty, accepted_qty: l.output_qty, rejected_qty: 0,
          unit: l.output_unit || 'MTR', rate: l.rate, qc_status: 'Pending'
        }))
        try {
          const bal = await api.get(`/purchase/jwo/${encodeURIComponent(jwo.jwo_number)}/receive-balance`)
          setGrnBalance(bal.data?.lines || [])
          if (bal.data?.grn_blocked) {
            setGrnAutoError(`JWO ${jwo.jwo_number} is ${bal.data.status} — GRN blocked`)
            setGrnAutoLoading(false); return
          }
          const byCode = Object.fromEntries((bal.data.lines || []).map((bl: { material_code: string; balance_qty: number }) => [bl.material_code, bl.balance_qty]))
          jLines = jwo.lines.map(l => {
            const accept = byCode[l.output_material] != null ? Math.max(0, byCode[l.output_material]) : l.output_qty
            return { material_code: l.output_material, material_name: l.output_material, po_qty: l.output_qty, received_qty: accept, accepted_qty: accept, rejected_qty: 0, unit: l.output_unit || 'MTR', rate: l.rate, qc_status: 'Pending' }
          })
        } catch { /* fallback */ }
        setGRNLines(jLines)
      }
      setShowGRNForm(true)
    } catch { setGrnAutoError('Failed to fetch document. Check the reference number.') }
    setGrnAutoLoading(false)
  }

  const autoFillGRNFromRef = () => autoFillGRNFromRefValue(grnAutoRef.trim())

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-bold text-gray-800">Purchase Module</h1>
        <p className="text-sm text-gray-500">Suppliers, PR, PO, JWO, GRN management</p>
      </div>

      <div className="flex flex-wrap gap-1 bg-gray-100 p-1 rounded-lg w-fit">
        {TABS.map(([key, label]) => (
          <button key={key} onClick={() => { setTab(key); setFilterStatus(''); setExpanded(null) }}
            className={`px-3 py-1.5 rounded-md text-xs font-medium transition-colors ${tab === key ? 'bg-white text-[#002B5B] shadow-sm' : 'text-gray-500 hover:text-gray-700'}`}>
            {label}
          </button>
        ))}
      </div>

      {/* Dashboard */}
      {tab === 'dashboard' && stats && (
        <div className="space-y-4">
          <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4">
            {[
              { label: 'Open PRs', value: stats.open_prs, color: 'text-yellow-600' },
              { label: 'Open POs', value: stats.open_pos, color: 'text-blue-600' },
              { label: 'Open JWOs', value: stats.open_jwos, color: 'text-purple-600' },
              { label: 'Pending GRNs', value: stats.pending_grns, color: 'text-orange-600' },
              { label: 'Suppliers', value: stats.total_suppliers, color: 'text-green-600' },
              { label: 'Processors', value: stats.total_processors, color: 'text-gray-700' },
            ].map(({ label, value, color }) => (
              <div key={label} className="bg-white rounded-xl p-4 border border-gray-100 shadow-sm">
                <p className={`text-2xl font-bold ${color}`}>{value}</p>
                <p className="text-xs text-gray-500 mt-1 font-semibold">{label}</p>
              </div>
            ))}
          </div>
          <div className="flex flex-wrap gap-3">
            {([['pr', '+ New PR'], ['po', '+ New PO'], ['jwo', '+ JWO'], ['grn', '+ GRN']] as [Tab, string][]).map(([t, label]) => (
              <button key={t} onClick={() => setTab(t)}
                className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium hover:bg-blue-800">
                {label}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Suppliers */}
      {tab === 'suppliers' && (
        <div className="space-y-4">
          <div className="flex justify-between">
            <p className="text-sm text-gray-500">{suppliers.length} active suppliers</p>
            <button onClick={() => setShowSupForm(true)} className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium hover:bg-blue-800">+ Add Supplier</button>
          </div>
          {showSupForm && (
            <div className="bg-white rounded-xl border p-4 space-y-3">
              <h3 className="font-semibold text-gray-700">New Supplier</h3>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                {[['supplier_name','Name *'],['contact_person','Contact'],['email','Email'],['phone','Phone'],['gst_number','GST'],['address','Address'],['payment_terms','Payment Terms']].map(([k,l]) => (
                  <div key={k}><label className="text-xs text-gray-500">{l}</label>
                    <input value={(supForm as Record<string,string>)[k]} onChange={e => setSupForm(f => ({ ...f, [k]: e.target.value }))}
                      className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1" /></div>
                ))}
                <div><label className="text-xs text-gray-500">Type</label>
                  <select value={supForm.supplier_type} onChange={e => setSupForm(f => ({ ...f, supplier_type: e.target.value }))}
                    className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1">
                    {SUP_TYPES.map(t => <option key={t}>{t}</option>)}
                  </select>
                </div>
              </div>
              <div className="flex gap-2">
                <button onClick={() => createSupMut.mutate(supForm)} disabled={createSupMut.isPending || !supForm.supplier_name}
                  className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium disabled:opacity-50">
                  {createSupMut.isPending ? 'Saving…' : 'Save'}
                </button>
                <button onClick={() => setShowSupForm(false)} className="px-4 py-2 border border-gray-200 rounded-lg text-sm text-gray-600">Cancel</button>
              </div>
            </div>
          )}
          <div className="bg-white rounded-xl border border-gray-100 overflow-hidden">
            <table className="w-full text-sm">
              <thead className="bg-gray-50 text-gray-400 text-xs uppercase">
                <tr>{['Code','Name','Type','Contact','Phone','Payment Terms'].map(h => <th key={h} className="text-left px-4 py-2">{h}</th>)}</tr>
              </thead>
              <tbody>
                {suppliers.map(s => (
                  <tr key={s.id} className="border-t border-gray-50 hover:bg-gray-50">
                    <td className="px-4 py-2 font-medium text-gray-700">{s.supplier_code}</td>
                    <td className="px-4 py-2 text-gray-700">{s.supplier_name}</td>
                    <td className="px-4 py-2 text-gray-500">{s.supplier_type}</td>
                    <td className="px-4 py-2 text-gray-500">{s.contact_person}</td>
                    <td className="px-4 py-2 text-gray-500">{s.phone}</td>
                    <td className="px-4 py-2 text-gray-500">{s.payment_terms}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {suppliers.length === 0 && <p className="text-center text-gray-400 py-6 text-sm">No suppliers yet</p>}
          </div>
        </div>
      )}

      {/* Processors */}
      {tab === 'processors' && (
        <div className="space-y-4">
          <div className="flex justify-between">
            <p className="text-sm text-gray-500">{processors.length} processors</p>
            <button onClick={() => setShowProcForm(true)} className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium hover:bg-blue-800">+ Add Processor</button>
          </div>
          {showProcForm && (
            <div className="bg-white rounded-xl border p-4 space-y-3">
              <h3 className="font-semibold text-gray-700">New Processor</h3>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                {[['processor_name','Name *'],['contact_person','Contact'],['phone','Phone'],['address','Address']].map(([k,l]) => (
                  <div key={k}><label className="text-xs text-gray-500">{l}</label>
                    <input value={(procForm as Record<string,string>)[k]} onChange={e => setProcForm(f => ({ ...f, [k]: e.target.value }))}
                      className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1" /></div>
                ))}
                <div><label className="text-xs text-gray-500">Type</label>
                  <select value={procForm.processor_type} onChange={e => setProcForm(f => ({ ...f, processor_type: e.target.value }))}
                    className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1">
                    {PROC_TYPES.map(t => <option key={t}>{t}</option>)}
                  </select>
                </div>
              </div>
              <div className="flex gap-2">
                <button onClick={() => createProcMut.mutate(procForm)} disabled={createProcMut.isPending || !procForm.processor_name}
                  className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium disabled:opacity-50">Save</button>
                <button onClick={() => setShowProcForm(false)} className="px-4 py-2 border rounded-lg text-sm text-gray-600">Cancel</button>
              </div>
            </div>
          )}
          <div className="bg-white rounded-xl border border-gray-100 overflow-hidden">
            <table className="w-full text-sm">
              <thead className="bg-gray-50 text-gray-400 text-xs uppercase">
                <tr>{['Code','Name','Type','Contact','Phone'].map(h => <th key={h} className="text-left px-4 py-2">{h}</th>)}</tr>
              </thead>
              <tbody>
                {processors.map(p => (
                  <tr key={p.id} className="border-t border-gray-50 hover:bg-gray-50">
                    <td className="px-4 py-2 font-medium text-gray-700">{p.processor_code}</td>
                    <td className="px-4 py-2 text-gray-700">{p.processor_name}</td>
                    <td className="px-4 py-2 text-gray-500">{p.processor_type}</td>
                    <td className="px-4 py-2 text-gray-500">{p.contact_person}</td>
                    <td className="px-4 py-2 text-gray-500">{p.phone}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {processors.length === 0 && <p className="text-center text-gray-400 py-6 text-sm">No processors yet</p>}
          </div>
        </div>
      )}

      {/* ── Purchase Requisitions ──────────────────────────────────────────── */}
      {tab === 'pr' && (
        <div className="space-y-4">
          <div className="flex items-center justify-between flex-wrap gap-2">
            <div className="flex gap-1 bg-gray-100 p-1 rounded-lg">
              {([['list', 'PR List'], ['new', '+ Create PR'], ['from-mrp', 'From Material Planning']] as [PRSubTab, string][]).map(([st, lbl]) => (
                <button key={st} onClick={() => { setPRSubTab(st); setGeneratedPRs([]) }}
                  className={`px-3 py-1.5 rounded-md text-xs font-medium transition-colors ${prSubTab === st ? 'bg-white text-[#002B5B] shadow-sm' : 'text-gray-500 hover:text-gray-700'}`}>
                  {lbl}
                </button>
              ))}
            </div>
            {prSubTab === 'list' && (
              <select value={filterStatus} onChange={e => setFilterStatus(e.target.value)} className="border border-gray-200 rounded-lg px-3 py-1.5 text-sm">
                <option value="">All Statuses</option>
                {['Pending Approval','Approved','Rejected','Partial PO','PO Created','Closed'].map(s => <option key={s}>{s}</option>)}
              </select>
            )}
          </div>

          {/* PR List */}
          {prSubTab === 'list' && (
            <div className="space-y-2">
              {prs.map(pr => {
                const totalPending = pr.lines.reduce((s, l) => s + Math.max(0, l.required_qty - (l.po_qty || 0)), 0)
                const isExpanded = expanded === pr.id
                return (
                  <div key={pr.id} className="bg-white rounded-xl border shadow-sm overflow-hidden">
                    <div className="flex items-start justify-between p-4 cursor-pointer" onClick={() => { setExpanded(isExpanded ? null : pr.id); if (isExpanded) setShowCreatePO(null) }}>
                      <div>
                        <div className="flex items-center gap-2 flex-wrap">
                          <p className="font-semibold text-sm text-gray-800">{pr.pr_number}</p>
                          <span className={`text-xs px-2 py-0.5 rounded-full font-medium ${pr.pr_type === 'Job Work' ? 'bg-purple-100 text-purple-700' : 'bg-blue-100 text-blue-700'}`}>
                            {pr.pr_type === 'Job Work' ? '✏️ Job Work' : '🛒 Purchase'}
                          </span>
                          {pr.source === 'MRP' && <span className="text-xs px-2 py-0.5 rounded-full bg-orange-100 text-orange-700 font-medium">From Material Planning</span>}
                        </div>
                        <p className="text-xs text-gray-500 mt-0.5">SO: {pr.so_reference || '—'} · {pr.lines.length} items · Pending: {Math.round(totalPending)}</p>
                      </div>
                      <div className="flex items-center gap-2 ml-2">
                        <span className={`text-xs px-2 py-0.5 rounded-full font-medium ${statusColor(pr.status)}`}>{pr.status}</span>
                        {['Pending Approval', 'Draft'].includes(pr.status) && (
                          <>
                            <button onClick={e => { e.stopPropagation(); approvePRMut.mutate({ id: pr.id, approver: 'Admin' }) }}
                              className="text-xs px-2 py-1 bg-green-600 text-white rounded font-medium hover:bg-green-700">✓ Approve</button>
                            <button onClick={e => { e.stopPropagation(); rejectPRMut.mutate(pr.id) }}
                              className="text-xs px-2 py-1 bg-red-500 text-white rounded font-medium hover:bg-red-600">✗ Reject</button>
                          </>
                        )}
                        <span className="text-gray-400 text-xs">{isExpanded ? '▲' : '▼'}</span>
                      </div>
                    </div>
                    {isExpanded && (
                      <div className="border-t px-4 pb-4 space-y-4">
                        <div className="grid grid-cols-3 gap-4 mt-3">
                          <div><p className="text-xs text-gray-400 uppercase font-semibold mb-1">PR Info</p>
                            <p className="text-xs text-gray-700">Date: {pr.pr_date}</p>
                            <p className="text-xs text-gray-700">Req By: {pr.required_by_date || pr.lines[0]?.required_by_date || '—'}</p>
                          </div>
                          <div><p className="text-xs text-gray-400 uppercase font-semibold mb-1">Source</p>
                            <p className="text-xs text-gray-700">SO: {pr.so_reference || '—'}</p>
                            <p className="text-xs text-gray-700">From: {pr.source === 'MRP' ? 'Material Planning' : (pr.source || 'Manual')}</p>
                          </div>
                          <div><p className="text-xs text-gray-400 uppercase font-semibold mb-1">Status</p>
                            <span className={`text-xs px-2 py-0.5 rounded-full font-medium ${statusColor(pr.status)}`}>{pr.status}</span>
                          </div>
                        </div>
                        <div>
                          <p className="text-sm font-semibold text-gray-600 mb-2">PR Lines — Pending Qty:</p>
                          <table className="w-full text-xs">
                            <thead><tr className="text-gray-400 uppercase text-left border-b">
                              <th className="pb-1">Material</th><th className="pb-1">Type</th>
                              <th className="pb-1 text-right">Required Qty</th><th className="pb-1 text-right">Converted</th>
                              <th className="pb-1 text-right">Pending</th><th className="pb-1">Status</th><th className="pb-1">Linked PO / JO</th><th className="pb-1 text-right">Unit</th>
                            </tr></thead>
                            <tbody>
                              {pr.lines.map(l => {
                                const pending = l.pending_qty ?? Math.max(0, l.required_qty - (l.po_qty || 0))
                                const linked = (l.linked_docs || []).filter(d => d.status !== 'Cancelled').map(d => `${d.doc_number} (${d.qty})`).join(', ')
                                return (
                                  <tr key={l.id} className="border-t border-gray-50">
                                    <td className="py-1.5 font-medium text-gray-800">{l.material_name || l.material_code}</td>
                                    <td className="py-1.5 text-gray-500">{l.material_type}</td>
                                    <td className="py-1.5 text-right">{l.required_qty}</td>
                                    <td className="py-1.5 text-right text-blue-600">{l.converted_qty ?? l.po_qty ?? 0}</td>
                                    <td className={`py-1.5 text-right font-semibold ${pending > 0 ? 'text-red-500' : 'text-green-600'}`}>{pending}</td>
                                    <td className="py-1.5 text-gray-600">{l.line_status || (pending > 0 ? 'Open' : 'Fully Converted')}</td>
                                    <td className="py-1.5 text-gray-600">{linked || '—'}</td>
                                    <td className="py-1.5 text-right text-gray-500">{l.unit}</td>
                                  </tr>
                                )
                              })}
                            </tbody>
                          </table>
                        </div>
                        {['Approved', 'Partial PO', 'PO Created', 'Partially Converted', 'Fully Converted'].includes(pr.status) && totalPending > 0 && (
                          <div className="border-t pt-4">
                            {showCreatePO !== pr.id ? (
                              <button onClick={() => openCreatePO(pr)}
                                className="flex items-center gap-2 px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium hover:bg-blue-800">
                                {pr.pr_type === 'Job Work' ? '⚙️ Create Job Work Order from this PR' : '🛒 Create Order from this PR'}
                              </button>
                            ) : (
                              <div className="space-y-4">
                                <div className="flex items-center justify-between">
                                  <h3 className="font-semibold text-gray-800">🛒 Create Purchase Order from this PR</h3>
                                  <button onClick={() => setShowCreatePO(null)} className="text-gray-400 hover:text-gray-600 text-sm">✕ Close</button>
                                </div>
                                <p className="text-xs text-blue-700 bg-blue-50 px-3 py-2 rounded-lg">
                                  For each item assign a supplier (PO) or processor (JWO). SFG items default to JWO. Same supplier lines merge into one PO automatically.
                                </p>
                                <div className="grid grid-cols-2 gap-3">
                                  <div><label className="text-xs text-gray-500">Default Delivery / Return Date</label>
                                    <input type="date" value={poFromPRMeta.delivery_date} onChange={e => setPoFromPRMeta(m => ({ ...m, delivery_date: e.target.value }))}
                                      className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1" /></div>
                                  <div><label className="text-xs text-gray-500">Payment Terms (PO)</label>
                                    <select value={poFromPRMeta.payment_terms} onChange={e => setPoFromPRMeta(m => ({ ...m, payment_terms: e.target.value }))}
                                      className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1">
                                      {PAYMENT_TERMS.map(t => <option key={t}>{t}</option>)}
                                    </select>
                                  </div>
                                </div>
                                {pr.lines.filter(l => (l.required_qty - (l.po_qty || 0)) > 0).map(l => {
                                  const key = `${pr.id}-${l.material_code}`
                                  const defaultType = l.material_type === 'SFG' ? 'JWO' : 'PO'
                                  const ld = poFromPRLines[key] || { order_type: defaultType, supplier_name: '', processor_name: '', qty: l.required_qty - (l.po_qty || 0), rate: 0, gst_pct: 12 }
                                  const isJWO = (ld.order_type || defaultType) === 'JWO'
                                  return (
                                    <div key={l.id} className="border border-gray-200 rounded-lg p-3 space-y-2">
                                      <div className="flex items-start justify-between gap-2">
                                        <div>
                                          <p className="font-medium text-sm text-gray-800">{l.material_name || l.material_code}</p>
                                          <p className="text-xs text-gray-400">{l.material_type} | Pending: {l.required_qty - (l.po_qty || 0)} {l.unit}</p>
                                        </div>
                                        <div className="flex gap-0.5 bg-gray-100 p-0.5 rounded-lg shrink-0">
                                          {(['PO', 'JWO'] as const).map(type => (
                                            <button key={type}
                                              onClick={() => setPoFromPRLines(prev => ({ ...prev, [key]: { ...(prev[key] || ld), order_type: type, supplier_id: undefined, supplier_name: '', processor_id: undefined, processor_name: '' } }))}
                                              className={`px-2.5 py-0.5 rounded text-xs font-medium transition-colors ${(ld.order_type || defaultType) === type ? 'bg-white text-[#002B5B] shadow-sm' : 'text-gray-500 hover:text-gray-700'}`}>
                                              {type === 'PO' ? '🛒 PO' : '⚙️ JWO'}
                                            </button>
                                          ))}
                                        </div>
                                      </div>
                                      <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
                                        <div>
                                          <label className="text-xs text-gray-400">{isJWO ? 'Processor' : 'Supplier'}</label>
                                          {isJWO ? (
                                            <select value={ld.processor_id || ''}
                                              onChange={e => { const p = processors.find(x => x.id === +e.target.value); setPoFromPRLines(prev => ({ ...prev, [key]: { ...(prev[key] || ld), processor_id: +e.target.value || undefined, processor_name: p?.processor_name || '' } })) }}
                                              className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-0.5">
                                              <option value="">Select processor</option>
                                              {processors.map(p => <option key={p.id} value={p.id}>{p.processor_name}</option>)}
                                            </select>
                                          ) : (
                                            <select value={ld.supplier_id || ''}
                                              onChange={e => { const s = suppliers.find(x => x.id === +e.target.value); setPoFromPRLines(prev => ({ ...prev, [key]: { ...(prev[key] || ld), supplier_id: +e.target.value || undefined, supplier_name: s?.supplier_name || '' } })) }}
                                              className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-0.5">
                                              <option value="">Select supplier</option>
                                              {suppliers.map(s => <option key={s.id} value={s.id}>{s.supplier_name}</option>)}
                                            </select>
                                          )}
                                        </div>
                                        <div><label className="text-xs text-gray-400">Qty</label>
                                          <div className="flex items-center gap-1 mt-0.5">
                                            <button onClick={() => updatePOLine(pr.id, l.material_code, 'qty', Math.max(0, ld.qty - 1))} className="w-7 h-7 border rounded text-sm hover:bg-gray-100">−</button>
                                            <input type="number" value={ld.qty} onChange={e => updatePOLine(pr.id, l.material_code, 'qty', +e.target.value)} className="flex-1 border border-gray-200 rounded px-2 py-1 text-sm text-center min-w-0" />
                                            <button onClick={() => updatePOLine(pr.id, l.material_code, 'qty', ld.qty + 1)} className="w-7 h-7 border rounded text-sm hover:bg-gray-100">+</button>
                                          </div>
                                        </div>
                                        <div><label className="text-xs text-gray-400">Rate (₹)</label>
                                          <div className="flex items-center gap-1 mt-0.5">
                                            <button onClick={() => updatePOLine(pr.id, l.material_code, 'rate', Math.max(0, ld.rate - 1))} className="w-7 h-7 border rounded text-sm hover:bg-gray-100">−</button>
                                            <input type="number" value={ld.rate} onChange={e => updatePOLine(pr.id, l.material_code, 'rate', +e.target.value)} className="flex-1 border border-gray-200 rounded px-2 py-1 text-sm text-center min-w-0" />
                                            <button onClick={() => updatePOLine(pr.id, l.material_code, 'rate', ld.rate + 1)} className="w-7 h-7 border rounded text-sm hover:bg-gray-100">+</button>
                                          </div>
                                        </div>
                                        <div><label className="text-xs text-gray-400">{isJWO ? 'Process Rate' : 'GST%'}</label>
                                          {isJWO ? <p className="text-xs text-gray-400 mt-1.5">N/A for JWO</p> : (
                                            <select value={ld.gst_pct} onChange={e => updatePOLine(pr.id, l.material_code, 'gst_pct', +e.target.value)}
                                              className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-0.5">
                                              {GST_RATES.map(g => <option key={g} value={g}>{g}%</option>)}
                                            </select>
                                          )}
                                        </div>
                                      </div>
                                    </div>
                                  )
                                })}
                                {createdPOs.length > 0 ? (
                                  <div className="bg-green-50 border border-green-200 rounded-lg p-3">
                                    <p className="text-sm font-semibold text-green-700">POs Created Successfully!</p>
                                    <p className="text-xs text-green-600 mt-1">{createdPOs.join(', ')}</p>
                                  </div>
                                ) : (
                                  <button onClick={() => submitPOFromPR(pr)} className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium hover:bg-blue-800">Create PO from PR</button>
                                )}
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )
              })}
              {prs.length === 0 && <p className="text-center text-gray-400 py-8 text-sm">No purchase requisitions found.</p>}
            </div>
          )}

          {/* Create PR manually */}
          {prSubTab === 'new' && (
            <div className="bg-white rounded-xl border p-4 space-y-3">
              <h3 className="font-semibold text-gray-700">New Purchase Requisition</h3>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                {[['requested_by','Requested By'],['so_reference','SO Reference'],['notes','Notes']].map(([k,l]) => (
                  <div key={k}><label className="text-xs text-gray-500">{l}</label>
                    <input value={(prForm as Record<string,string>)[k]} onChange={e => setPRForm(f => ({ ...f, [k]: e.target.value }))}
                      className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1" /></div>
                ))}
                <div><label className="text-xs text-gray-500">Required By Date</label>
                  <input type="date" value={prForm.required_by_date} onChange={e => setPRForm(f => ({ ...f, required_by_date: e.target.value }))}
                    className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1" /></div>
                <div><label className="text-xs text-gray-500">Department</label>
                  <select value={prForm.department} onChange={e => setPRForm(f => ({ ...f, department: e.target.value }))}
                    className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1">
                    {DEPTS.map(d => <option key={d}>{d}</option>)}
                  </select>
                </div>
              </div>
              <div>
                <div className="flex justify-between mb-2"><p className="text-sm font-medium text-gray-600">Material Lines</p>
                  <button onClick={() => setPRLines(l => [...l, { material_code: '', material_name: '', material_type: 'RM', required_qty: 0, unit: 'PCS' }])}
                    className="text-xs text-blue-600 hover:underline">+ Add Line</button></div>
                {prLines.map((ln, i) => (
                  <div key={i} className="grid grid-cols-6 gap-2 mb-2">
                    <input placeholder="Material Code" value={ln.material_code} onChange={e => setPRLines(l => l.map((x, j) => j === i ? { ...x, material_code: e.target.value } : x))} className="border border-gray-200 rounded px-2 py-1.5 text-sm col-span-1" />
                    <input placeholder="Material Name" value={ln.material_name} onChange={e => setPRLines(l => l.map((x, j) => j === i ? { ...x, material_name: e.target.value } : x))} className="border border-gray-200 rounded px-2 py-1.5 text-sm col-span-2" />
                    <select value={ln.material_type} onChange={e => setPRLines(l => l.map((x, j) => j === i ? { ...x, material_type: e.target.value } : x))} className="border border-gray-200 rounded px-2 py-1.5 text-sm">
                      {MAT_TYPES.map(t => <option key={t} value={t}>{MAT_TYPE_LABELS[t] || t}</option>)}
                    </select>
                    <input type="number" placeholder="Qty" value={ln.required_qty} onChange={e => setPRLines(l => l.map((x, j) => j === i ? { ...x, required_qty: +e.target.value } : x))} className="border border-gray-200 rounded px-2 py-1.5 text-sm" />
                    <button onClick={() => setPRLines(l => l.filter((_, j) => j !== i))} className="text-red-400 text-sm">✕</button>
                  </div>
                ))}
              </div>
              <div className="flex gap-2">
                <button onClick={() => createPRMut.mutate({ ...prForm, source: 'Manual', pr_type: 'Purchase', lines: prLines })} disabled={createPRMut.isPending}
                  className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium disabled:opacity-50">
                  {createPRMut.isPending ? 'Saving…' : 'Create PR'}
                </button>
                <button onClick={() => setPRSubTab('list')} className="px-4 py-2 border rounded-lg text-sm text-gray-600">Cancel</button>
              </div>
            </div>
          )}

          {/* From material planning */}
          {prSubTab === 'from-mrp' && (
            <div className="space-y-4">
              <div className="bg-white rounded-xl border p-4 space-y-4">
                <h3 className="font-semibold text-gray-700">Generate PR from Material Planning</h3>
                <div className="grid grid-cols-3 gap-3 items-end">
                  <div><label className="text-xs text-gray-500">SO Reference</label>
                    <input value={mrpSO} onChange={e => setMrpSO(e.target.value)} placeholder="SO-0001"
                      onKeyDown={e => e.key === 'Enter' && loadMRPLines()} className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1" /></div>
                  <div><label className="text-xs text-gray-500">Required By Date</label>
                    <input type="date" value={mrpReqDate} onChange={e => setMrpReqDate(e.target.value)} className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1" /></div>
                  <button onClick={loadMRPLines} disabled={!mrpSO.trim() || mrpLoadingLines}
                    className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium hover:bg-blue-800 disabled:opacity-50">
                    {mrpLoadingLines ? 'Loading…' : 'Load planning lines'}
                  </button>
                </div>
                {mrpLinesData?.error && <p className="text-sm text-red-600 bg-red-50 px-3 py-2 rounded-lg">{mrpLinesData.error}</p>}
                {mrpLinesData?.warning && <p className="text-sm text-yellow-700 bg-yellow-50 px-3 py-2 rounded-lg">{mrpLinesData.warning}</p>}
                {mrpLinesData && !mrpLinesData.error && (
                  <div className="space-y-5">
                    {mrpLinesData.purchase_items.length > 0 && (
                      <div>
                        <h4 className="font-semibold text-gray-700 mb-2 flex items-center gap-2">🛒 Purchase PR — Raw Materials &amp; Accessories
                          <span className="text-xs text-gray-400 font-normal">{mrpLinesData.purchase_items.filter(i => selectedPurchaseItems.has(i.material_code)).length} selected</span>
                        </h4>
                        <div className="bg-white border border-gray-100 rounded-lg overflow-hidden">
                          <table className="w-full text-sm">
                            <thead className="bg-gray-50 text-gray-400 text-xs uppercase">
                              <tr>
                                <th className="px-3 py-2 text-left w-8">
                                  <input type="checkbox" checked={mrpLinesData.purchase_items.every(i => selectedPurchaseItems.has(i.material_code))}
                                    onChange={e => setSelectedPurchaseItems(e.target.checked ? new Set(mrpLinesData.purchase_items.map(i => i.material_code)) : new Set())} />
                                </th>
                                <th className="px-3 py-2 text-left">Code</th><th className="px-3 py-2 text-left">Name</th>
                                <th className="px-3 py-2 text-left">Type</th><th className="px-3 py-2 text-right">Total Req</th><th className="px-3 py-2 text-right">Available</th><th className="px-3 py-2 text-right">Net Req</th><th className="px-3 py-2 text-right">Committed</th><th className="px-3 py-2 text-right">Remaining</th><th className="px-3 py-2 text-right">Unit</th>
                              </tr>
                            </thead>
                            <tbody>
                              {mrpLinesData.purchase_items.map(item => (
                                <tr key={item.material_code} className="border-t border-gray-50 hover:bg-gray-50">
                                  <td className="px-3 py-2">
                                    <input type="checkbox" checked={selectedPurchaseItems.has(item.material_code)} disabled={(item.remaining_qty ?? 1) <= 0}
                                      onChange={e => setSelectedPurchaseItems(prev => { const n = new Set(prev); e.target.checked ? n.add(item.material_code) : n.delete(item.material_code); return n })} />
                                  </td>
                                  <td className="px-3 py-2 font-medium text-gray-800">{item.material_code}</td>
                                  <td className="px-3 py-2 text-gray-600">{item.material_name}</td>
                                  <td className="px-3 py-2"><span className="text-xs bg-gray-100 text-gray-600 px-1.5 py-0.5 rounded">{item.material_type}</span></td>
                                  <td className="px-3 py-2 text-right text-gray-700">{item.total_req ?? item.required_qty}</td>
                                  <td className="px-3 py-2 text-right text-green-700">{item.available ?? 0}</td>
                                  <td className="px-3 py-2 text-right font-semibold text-red-700">{item.net_req}</td>
                                  <td className="px-3 py-2 text-right text-amber-700">{(item.po_committed_qty ?? 0) + (item.jo_committed_qty ?? 0)}</td>
                                  <td className="px-3 py-2 text-right font-semibold text-green-700">{item.remaining_qty ?? item.net_req}</td>
                                  <td className="px-3 py-2 text-right text-gray-500">{item.unit}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}
                    {mrpLinesData.sfg_items.length > 0 && (
                      <div>
                        <h4 className="font-semibold text-gray-700 mb-1 flex items-center gap-2">✏️ Job Work PR — Semi-Finished Goods
                          <span className="text-xs text-gray-400 font-normal">{selectedSFGItems.size} selected</span>
                        </h4>
                        <p className="text-xs text-gray-500 mb-2">These SFG items will go into a Job Work PR. Uncheck to exclude.</p>
                        <div className="bg-white border border-gray-100 rounded-lg overflow-hidden">
                          <table className="w-full text-sm">
                            <thead className="bg-gray-50 text-gray-400 text-xs uppercase">
                              <tr>
                                <th className="px-3 py-2 text-left w-8">
                                  <input type="checkbox" checked={mrpLinesData.sfg_items.every(i => selectedSFGItems.has(i.material_code))}
                                    onChange={e => setSelectedSFGItems(e.target.checked ? new Set(mrpLinesData.sfg_items.map(i => i.material_code)) : new Set())} />
                                </th>
                                <th className="px-3 py-2 text-left">Code</th><th className="px-3 py-2 text-left">Name</th>
                                <th className="px-3 py-2 text-right">Qty</th><th className="px-3 py-2 text-right">Unit</th><th className="px-3 py-2 text-left">BOM Inputs</th>
                              </tr>
                            </thead>
                            <tbody>
                              {mrpLinesData.sfg_items.map(item => (
                                <tr key={item.material_code} className="border-t border-gray-50 hover:bg-gray-50">
                                  <td className="px-3 py-2">
                                    <input type="checkbox" checked={selectedSFGItems.has(item.material_code)}
                                      onChange={e => setSelectedSFGItems(prev => { const n = new Set(prev); e.target.checked ? n.add(item.material_code) : n.delete(item.material_code); return n })} />
                                  </td>
                                  <td className="px-3 py-2 font-medium text-gray-800">{item.material_code}</td>
                                  <td className="px-3 py-2 text-gray-600">{item.material_name}</td>
                                  <td className="px-3 py-2 text-right font-semibold text-gray-800">{item.net_req ?? item.remaining_qty ?? item.required_qty}</td>
                                  <td className="px-3 py-2 text-right text-gray-500">{item.unit}</td>
                                  <td className="px-3 py-2 text-xs text-blue-600">{(item.inputs || []).map(inp => `${inp.material_code} (${inp.quantity} ${inp.unit})`).join(', ') || '—'}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}
                    {generatedPRs.length > 0 ? (
                      <div className="bg-green-50 border border-green-200 rounded-lg p-3">
                        <p className="text-sm font-semibold text-green-700">PRs Generated Successfully!</p>
                        <p className="text-xs text-green-600 mt-1">{generatedPRs.join(', ')}</p>
                        <button onClick={() => { setPRSubTab('list'); setMrpLinesData(null) }} className="mt-2 text-xs text-green-700 underline hover:no-underline">View PR List →</button>
                      </div>
                    ) : (
                      <button onClick={generatePRsFromMRP} disabled={generatingPRs || (mrpLinesData.purchase_items.length === 0 && mrpLinesData.sfg_items.length === 0)}
                        className="px-5 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium hover:bg-blue-800 disabled:opacity-50">
                        {generatingPRs ? 'Generating PRs…' : 'Generate PRs'}
                      </button>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* ── Purchase Orders ─────────────────────────────────────────────────── */}
      {tab === 'po' && (
        <div className="space-y-4">
          <div className="flex justify-between items-center gap-3 flex-wrap">
            <select value={filterStatus} onChange={e => setFilterStatus(e.target.value)} className="border border-gray-200 rounded-lg px-3 py-1.5 text-sm">
              <option value="">All</option>
              {['Draft','Sent to Supplier','Confirmed','Partial Received','Received','Closed','Cancelled'].map(s => <option key={s}>{s}</option>)}
            </select>
            <div className="flex items-center gap-2">
              <button
                onClick={async () => {
                  try {
                    const { data } = await api.post('/purchase/po/sync-grey-trackers')
                    qc.invalidateQueries({ queryKey: ['grey'] })
                    alert(`Synced ${data?.pos_scanned ?? 0} POs · ${data?.trackers_created ?? 0} new grey tracker rows.`)
                  } catch (e) {
                    alert('Sync failed: ' + (e as Error).message)
                  }
                }}
                title="Scan all POs and create missing Grey Tracker rows for grey-fabric lines"
                className="px-3 py-2 border border-gray-300 text-gray-700 rounded-lg text-sm font-medium hover:bg-gray-50">
                🧵 Sync grey trackers
              </button>
              <button onClick={() => setShowPOForm(true)} className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium hover:bg-blue-800">+ New PO</button>
            </div>
          </div>
          {showPOForm && (
            <div className="bg-white rounded-xl border p-4 space-y-3">
              <h3 className="font-semibold text-gray-700">New Purchase Order</h3>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                <div><label className="text-xs text-gray-500">Supplier</label>
                  <select value={poForm.supplier_id ?? ''} onChange={e => { const s = suppliers.find(x => x.id === +e.target.value); setPOForm(f => ({ ...f, supplier_id: +e.target.value || undefined, supplier_name: s?.supplier_name || '' })) }}
                    className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1">
                    <option value="">Select supplier</option>
                    {suppliers.map(s => <option key={s.id} value={s.id}>{s.supplier_name}</option>)}
                  </select>
                </div>
                {[['delivery_date','Delivery Date'],['payment_terms','Payment Terms'],['delivery_location','Delivery Location'],['pr_reference','PR Reference'],['so_reference','SO Reference'],['remarks','Remarks']].map(([k,l]) => (
                  <div key={k}><label className="text-xs text-gray-500">{l}</label>
                    <input type={k === 'delivery_date' ? 'date' : 'text'} value={(poForm as Record<string,unknown>)[k] as string}
                      onChange={e => setPOForm(f => ({ ...f, [k]: e.target.value }))} className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1" /></div>
                ))}
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 border-t pt-3">
                <div className="space-y-2">
                  <p className="text-xs font-semibold text-gray-600 uppercase">Bill To</p>
                  <input placeholder="Company name" value={poForm.bill_to_name} onChange={e => setPOForm(f => ({ ...f, bill_to_name: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm" />
                  <textarea placeholder="Billing address" value={poForm.bill_to_address} onChange={e => setPOForm(f => ({ ...f, bill_to_address: e.target.value }))} rows={3} className="w-full border rounded px-2 py-1.5 text-sm" />
                  <input placeholder="GSTIN" value={poForm.bill_to_gst} onChange={e => setPOForm(f => ({ ...f, bill_to_gst: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm" />
                </div>
                <div className="space-y-2">
                  <p className="text-xs font-semibold text-gray-600 uppercase">Ship To</p>
                  <input placeholder="Warehouse / Printer / Job worker" value={poForm.ship_to_name} onChange={e => setPOForm(f => ({ ...f, ship_to_name: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm" />
                  <textarea placeholder="Delivery address" value={poForm.ship_to_address} onChange={e => setPOForm(f => ({ ...f, ship_to_address: e.target.value }))} rows={3} className="w-full border rounded px-2 py-1.5 text-sm" />
                  <div className="grid grid-cols-2 gap-2">
                    <input placeholder="Contact person" value={poForm.ship_to_contact} onChange={e => setPOForm(f => ({ ...f, ship_to_contact: e.target.value }))} className="border rounded px-2 py-1.5 text-sm" />
                    <input placeholder="Mobile" value={poForm.ship_to_phone} onChange={e => setPOForm(f => ({ ...f, ship_to_phone: e.target.value }))} className="border rounded px-2 py-1.5 text-sm" />
                  </div>
                  <input placeholder="Ship-to GSTIN (if applicable)" value={poForm.ship_to_gst} onChange={e => setPOForm(f => ({ ...f, ship_to_gst: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm" />
                </div>
              </div>
              <div>
                <div className="flex justify-between mb-2"><p className="text-sm font-medium text-gray-600">PO Lines</p>
                  <button onClick={() => setPOLines(l => [...l, { material_code: '', material_name: '', material_type: 'RM', po_qty: 0, unit: 'PCS', rate: 0, gst_pct: 0 }])}
                    className="text-xs text-blue-600 hover:underline">+ Add Line</button></div>
                {poLines.map((ln, i) => (
                  <div key={i} className="grid grid-cols-7 gap-2 mb-2 text-sm">
                    <input placeholder="Code" value={ln.material_code} onChange={e => setPOLines(l => l.map((x, j) => j === i ? { ...x, material_code: e.target.value } : x))} className="border rounded px-2 py-1.5" />
                    <input placeholder="Name" value={ln.material_name} onChange={e => setPOLines(l => l.map((x, j) => j === i ? { ...x, material_name: e.target.value } : x))} className="border rounded px-2 py-1.5 col-span-2" />
                    <input type="number" step="0.01" placeholder="Qty" value={ln.po_qty} onChange={e => setPOLines(l => l.map((x, j) => j === i ? { ...x, po_qty: +e.target.value } : x))} className="border rounded px-2 py-1.5" />
                    <input type="number" step="0.01" placeholder="Rate ₹" value={ln.rate} onChange={e => setPOLines(l => l.map((x, j) => j === i ? { ...x, rate: +e.target.value } : x))} className="border rounded px-2 py-1.5" />
                    <span className="py-1.5 text-right text-gray-600 font-medium">{fmtMoney(ln.po_qty * ln.rate)}</span>
                    <button onClick={() => setPOLines(l => l.filter((_, j) => j !== i))} className="text-red-400 text-sm">✕</button>
                  </div>
                ))}
                {poLines.length > 0 && <p className="text-sm font-semibold text-right text-gray-700 mt-2">Total: {fmtMoney(poLines.reduce((s, l) => s + l.po_qty * l.rate, 0))}</p>}
              </div>
              <div className="flex gap-2">
                <button onClick={() => createPOMut.mutate({ ...poForm, lines: poLines.map(l => ({ ...l, amount: l.po_qty * l.rate })) })} disabled={createPOMut.isPending}
                  className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium disabled:opacity-50">
                  {createPOMut.isPending ? 'Saving…' : 'Create PO'}
                </button>
                <button onClick={() => setShowPOForm(false)} className="px-4 py-2 border rounded-lg text-sm text-gray-600">Cancel</button>
              </div>
            </div>
          )}
          <div className="space-y-2">
            {pos.map(po => (
              <div key={po.id} className="bg-white rounded-xl border shadow-sm overflow-hidden">
                <div className="flex items-center justify-between p-4 cursor-pointer" onClick={() => setExpanded(expanded === po.id ? null : po.id)}>
                  <div>
                    <p className="font-semibold text-sm text-gray-800">{po.po_number}</p>
                    <p className="text-xs text-gray-500">{po.supplier_name} · SO: {po.so_reference || '—'} · Delivery: {po.delivery_date || '—'}</p>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="text-sm font-semibold text-gray-700">{fmt(po.total)}</span>
                    <span className={`text-xs px-2 py-0.5 rounded-full font-medium ${statusColor(po.status)}`}>{po.status}</span>
                    {/* ── Print button for PO ── */}
                    <button onClick={e => { e.stopPropagation(); void printWithBarcode('PO', po.po_number, async bc => {
                      const map = await fetchItemImageDataUrlMap(po.lines.map(l => l.material_code))
                      return buildPOPrintHTML(po, bc, map)
                    }, `PO - ${po.po_number}`) }}
                      className="text-xs px-2 py-1 border border-gray-200 rounded text-gray-500 hover:bg-gray-50 flex items-center gap-1" title="Print PO">
                      🖨️ Print
                    </button>
                    <select value={po.status} onClick={e => e.stopPropagation()} onChange={e => updatePOStatusMut.mutate({ id: po.id, status: e.target.value })}
                      className="border border-gray-200 rounded px-2 py-1 text-xs">
                      {['Draft','Sent to Supplier','Confirmed','Partial Received','Received','Closed','Cancelled'].map(s => <option key={s}>{s}</option>)}
                    </select>
                    <span className="text-gray-400 text-xs">{expanded === po.id ? '▲' : '▼'}</span>
                  </div>
                </div>
                {expanded === po.id && (
                  <div className="border-t px-4 pb-4 space-y-3 mt-0">
                    {editingPO === po.id ? (
                      <div className="space-y-3 pt-3">
                        <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
                          <div><label className="text-xs text-gray-500">Supplier</label>
                            <select value={editPOForm.supplier_id ?? ''} onChange={e => { const s = suppliers.find(x => x.id === +e.target.value); setEditPOForm(f => ({ ...f, supplier_id: +e.target.value || undefined, supplier_name: s?.supplier_name || '' })) }}
                              className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1">
                              <option value="">Select supplier</option>
                              {suppliers.map(s => <option key={s.id} value={s.id}>{s.supplier_name}</option>)}
                            </select>
                          </div>
                          <div><label className="text-xs text-gray-500">Delivery Date</label>
                            <input type="date" value={editPOForm.delivery_date} onChange={e => setEditPOForm(f => ({ ...f, delivery_date: e.target.value }))} className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1" /></div>
                          <div><label className="text-xs text-gray-500">Payment Terms</label>
                            <select value={editPOForm.payment_terms} onChange={e => setEditPOForm(f => ({ ...f, payment_terms: e.target.value }))} className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1">
                              <option value="">—</option>{PAYMENT_TERMS.map(t => <option key={t}>{t}</option>)}
                            </select>
                          </div>
                          <div><label className="text-xs text-gray-500">SO Reference</label>
                            <input value={editPOForm.so_reference} onChange={e => setEditPOForm(f => ({ ...f, so_reference: e.target.value }))} className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1" /></div>
                          <div className="col-span-2"><label className="text-xs text-gray-500">Remarks</label>
                            <input value={editPOForm.remarks} onChange={e => setEditPOForm(f => ({ ...f, remarks: e.target.value }))} className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1" /></div>
                        </div>
                        <div>
                          <div className="flex justify-between mb-2">
                            <p className="text-xs font-semibold text-gray-600">PO Lines</p>
                            <button onClick={() => setEditPOLines(l => [...l, { material_code: '', material_name: '', material_type: 'RM', po_qty: 0, unit: 'PCS', rate: 0, gst_pct: 0 }])} className="text-xs text-blue-600 hover:underline">+ Add Line</button>
                          </div>
                          <table className="w-full text-xs">
                            <thead><tr className="text-gray-400 uppercase border-b">
                              <th className="text-left pb-1">Code</th><th className="text-left pb-1">Name</th><th className="text-left pb-1">Type</th>
                              <th className="text-right pb-1">Qty</th><th className="text-right pb-1">Rate ₹</th><th className="text-right pb-1">GST%</th>
                              <th className="text-right pb-1">Amount</th><th className="pb-1"></th>
                            </tr></thead>
                            <tbody>
                              {editPOLines.map((ln, i) => (
                                <tr key={i} className="border-t border-gray-50">
                                  <td className="py-1"><input value={ln.material_code} onChange={e => setEditPOLines(l => l.map((x, j) => j === i ? { ...x, material_code: e.target.value } : x))} className="w-full border rounded px-1.5 py-1" /></td>
                                  <td className="py-1"><input value={ln.material_name} onChange={e => setEditPOLines(l => l.map((x, j) => j === i ? { ...x, material_name: e.target.value } : x))} className="w-full border rounded px-1.5 py-1" /></td>
                                  <td className="py-1"><select value={ln.material_type} onChange={e => setEditPOLines(l => l.map((x, j) => j === i ? { ...x, material_type: e.target.value } : x))} className="w-full border rounded px-1.5 py-1">{MAT_TYPES.map(t => <option key={t} value={t}>{MAT_TYPE_LABELS[t] || t}</option>)}</select></td>
                                  <td className="py-1"><input type="number" step="0.01" value={ln.po_qty} onChange={e => setEditPOLines(l => l.map((x, j) => j === i ? { ...x, po_qty: +e.target.value } : x))} className="w-16 border rounded px-1.5 py-1 text-right" /></td>
                                  <td className="py-1"><input type="number" step="0.01" value={ln.rate} onChange={e => setEditPOLines(l => l.map((x, j) => j === i ? { ...x, rate: +e.target.value } : x))} className="w-20 border rounded px-1.5 py-1 text-right" /></td>
                                  <td className="py-1"><select value={ln.gst_pct} onChange={e => setEditPOLines(l => l.map((x, j) => j === i ? { ...x, gst_pct: +e.target.value } : x))} className="w-full border rounded px-1.5 py-1">{GST_RATES.map(g => <option key={g} value={g}>{g}%</option>)}</select></td>
                                  <td className="py-1 text-right font-medium pr-1">{fmt(ln.po_qty * ln.rate)}</td>
                                  <td className="py-1"><button onClick={() => setEditPOLines(l => l.filter((_, j) => j !== i))} className="text-red-400 px-1">✕</button></td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                          {editPOLines.length > 0 && <p className="text-xs font-semibold text-right text-gray-700 mt-1 pr-6">Total: {fmt(editPOLines.reduce((s, l) => s + l.po_qty * l.rate, 0))}</p>}
                        </div>
                        <div className="flex gap-2 pt-1">
                          <button onClick={() => updatePOMut.mutate({ id: po.id, data: { ...editPOForm, lines: editPOLines } })} disabled={updatePOMut.isPending}
                            className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium disabled:opacity-50">
                            {updatePOMut.isPending ? 'Saving…' : 'Save Changes'}
                          </button>
                          <button onClick={() => setEditingPO(null)} className="px-4 py-2 border border-gray-200 rounded-lg text-sm text-gray-600">Cancel</button>
                        </div>
                      </div>
                    ) : (
                      <div className="space-y-2 pt-3">
                        {po.status === 'Draft' && !po.accounts_verified && (
                          <div className="flex justify-end">
                            <button onClick={() => { const sup = suppliers.find(s => s.supplier_name === po.supplier_name); setEditingPO(po.id); setEditPOForm({ supplier_id: sup?.id, supplier_name: po.supplier_name, delivery_date: po.delivery_date || '', payment_terms: po.payment_terms || '', so_reference: po.so_reference || '', remarks: '', bill_to_name: po.bill_to_name || YASH_GALLERY.name, bill_to_address: po.bill_to_address || YASH_GALLERY.address, bill_to_gst: po.bill_to_gst || '', ship_to_name: po.ship_to_name || '', ship_to_address: po.ship_to_address || '', ship_to_contact: po.ship_to_contact || '', ship_to_phone: po.ship_to_phone || '', ship_to_gst: po.ship_to_gst || '' }); setEditPOLines(po.lines.map(l => ({ material_code: l.material_code, material_name: l.material_name, material_type: l.material_type || 'RM', po_qty: l.po_qty, unit: l.unit, rate: l.rate, gst_pct: l.gst_pct }))) }}
                              className="text-xs px-3 py-1 border border-gray-300 rounded-lg text-gray-600 hover:bg-gray-50">✏️ Edit</button>
                          </div>
                        )}
                        {po.accounts_verified && (
                          <p className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded px-2 py-1">
                            Accounts-Verified — locked. Unverify in Document Audit before editing.
                          </p>
                        )}
                        <table className="w-full text-xs">
                          <thead><tr className="text-gray-400 uppercase border-b"><th className="text-left pb-1">Code</th><th className="text-left pb-1">Name</th><th className="text-right pb-1">Qty</th><th className="text-right pb-1">Rate</th><th className="text-right pb-1">Amount</th></tr></thead>
                          <tbody>{po.lines.map(l => (
                            <tr key={l.id} className="border-t border-gray-50">
                              <td className="py-1.5 font-medium">{l.material_code}</td><td className="py-1.5">{l.material_name}</td>
                              <td className="py-1.5 text-right">{l.po_qty}</td><td className="py-1.5 text-right">{fmt(l.rate)}</td>
                              <td className="py-1.5 text-right font-medium">{fmt(l.amount)}</td>
                            </tr>
                          ))}</tbody>
                        </table>
                      </div>
                    )}
                  </div>
                )}
              </div>
            ))}
            {pos.length === 0 && <p className="text-center text-gray-400 py-8 text-sm">No purchase orders found.</p>}
          </div>
        </div>
      )}

      {/* ── Job Work Orders ──────────────────────────────────────────────────── */}
      {tab === 'jwo' && (
        <div className="space-y-4">
          <div className="flex justify-between items-center">
            <select value={filterStatus} onChange={e => setFilterStatus(e.target.value)} className="border border-gray-200 rounded-lg px-3 py-1.5 text-sm">
              <option value="">All</option>
              {['Issue Pending','Partially Issued','Issued to Processor','Partially Received','Completed','Closed','Cancelled'].map(s => <option key={s}>{s}</option>)}
            </select>
            <button onClick={() => setShowJWOForm(true)} className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium hover:bg-blue-800">+ New JWO</button>
          </div>

          {showJWOForm && (
            <div className="bg-white rounded-xl border p-4 space-y-3">
              <h3 className="font-semibold text-gray-700">New Job Work Order</h3>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                <div><label className="text-xs text-gray-500">Processor</label>
                  <select value={jwoForm.processor_id ?? ''} onChange={e => { const p = processors.find(x => x.id === +e.target.value); setJWOForm(f => ({ ...f, processor_id: +e.target.value, processor_name: p?.processor_name || '' })) }}
                    className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1">
                    <option value="">Select processor</option>
                    {processors.map(p => <option key={p.id} value={p.id}>{p.processor_name}</option>)}
                  </select>
                </div>
                {[['expected_return_date','Return Date','date'],['so_reference','SO Reference','text'],['issued_by','Issued By','text']].map(([k,l,t]) => (
                  <div key={k}><label className="text-xs text-gray-500">{l}</label>
                    <input type={t} value={(jwoForm as Record<string,unknown>)[k] as string}
                      onChange={e => setJWOForm(f => ({ ...f, [k]: e.target.value }))} className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1" /></div>
                ))}
              </div>
              <div>
                <div className="flex justify-between mb-2"><p className="text-sm font-medium text-gray-600">Process Lines</p>
                  <button onClick={() => setJWOLines(l => [...l, { input_material: '', input_qty: 0, output_material: '', output_qty: 0, process_type: 'Printing', rate: 0 }])}
                    className="text-xs text-blue-600 hover:underline">+ Add Line</button></div>
                {jwoLines.map((ln, i) => (
                  <div key={i} className="grid grid-cols-6 gap-2 mb-2 text-sm">
                    <input placeholder="Input Material" value={ln.input_material} onChange={e => setJWOLines(l => l.map((x, j) => j === i ? { ...x, input_material: e.target.value } : x))} className="border rounded px-2 py-1.5" />
                    <input type="number" placeholder="Input Qty" value={ln.input_qty} onChange={e => setJWOLines(l => l.map((x, j) => j === i ? { ...x, input_qty: +e.target.value } : x))} className="border rounded px-2 py-1.5" />
                    <input placeholder="Output Material" value={ln.output_material} onChange={e => setJWOLines(l => l.map((x, j) => j === i ? { ...x, output_material: e.target.value } : x))} className="border rounded px-2 py-1.5" />
                    <input type="number" placeholder="Output Qty" value={ln.output_qty} onChange={e => setJWOLines(l => l.map((x, j) => j === i ? { ...x, output_qty: +e.target.value } : x))} className="border rounded px-2 py-1.5" />
                    <select value={ln.process_type} onChange={e => setJWOLines(l => l.map((x, j) => j === i ? { ...x, process_type: e.target.value } : x))} className="border rounded px-2 py-1.5">
                      {PROC_TYPES2.map(t => <option key={t}>{t}</option>)}
                    </select>
                    <button onClick={() => setJWOLines(l => l.filter((_, j) => j !== i))} className="text-red-400">✕</button>
                  </div>
                ))}
              </div>
              <div className="flex gap-2">
                <button onClick={() => createJWOMut.mutate({ ...jwoForm, lines: jwoLines })} disabled={createJWOMut.isPending}
                  className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium disabled:opacity-50">
                  {createJWOMut.isPending ? 'Saving…' : 'Create JWO'}
                </button>
                <button onClick={() => setShowJWOForm(false)} className="px-4 py-2 border rounded-lg text-sm text-gray-600">Cancel</button>
              </div>
            </div>
          )}

          <div className="space-y-2">
            {jwos.map(jwo => (
              <div key={jwo.id} className="bg-white rounded-xl border shadow-sm overflow-hidden">
                <div className="flex items-center justify-between p-4 cursor-pointer" onClick={() => { setExpanded(expanded === jwo.id ? null : jwo.id); if (expanded === jwo.id) setEditingJWO(null) }}>
                  <div>
                    <p className="font-semibold text-sm text-gray-800">{jwo.jwo_number}</p>
                    <p className="text-xs text-gray-500">{jwo.processor_name} · Return: {jwo.expected_return_date || '—'} · SO: {jwo.so_reference || '—'}</p>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="text-sm font-semibold text-gray-700">{fmt(jwo.total)}</span>
                    <span className={`text-xs px-2 py-0.5 rounded-full font-medium ${statusColor(jwo.status === 'Draft' ? 'Issue Pending' : jwo.status)}`}>{jwo.status === 'Draft' ? 'Issue Pending' : jwo.status}</span>
                    {jwo.expected_return_date && jwo.expected_return_date < new Date().toISOString().slice(0, 10) && !['Completed', 'Cancelled', 'Closed'].includes(jwo.status) && (
                      <span className="text-xs px-2 py-0.5 rounded-full font-medium bg-amber-100 text-amber-800">Delayed</span>
                    )}
                    {/* ── Print button for JWO ── */}
                    <button onClick={e => { e.stopPropagation(); void printWithBarcode('JWO', jwo.jwo_number, async bc => {
                      const codes = jwo.lines.flatMap(l => [l.input_material, l.output_material])
                      const map = await fetchItemImageDataUrlMap(codes)
                      return buildJWOPrintHTML(jwo, bc, map)
                    }, `JWO - ${jwo.jwo_number}`) }}
                      className="text-xs px-2 py-1 border border-gray-200 rounded text-gray-500 hover:bg-gray-50 flex items-center gap-1" title="Print JWO">
                      🖨️ Print
                    </button>
                    <select value={jwo.status} onClick={e => e.stopPropagation()} onChange={e => updateJWOStatusMut.mutate({ id: jwo.id, status: e.target.value })}
                      className="border border-gray-200 rounded px-2 py-1 text-xs">
                      {['Draft','Issue Pending','Partially Issued','Issued to Processor','Partially Received','Completed','Closed','Cancelled'].map(s => <option key={s}>{s}</option>)}
                    </select>
                    <span className="text-gray-400 text-xs">{expanded === jwo.id ? '▲' : '▼'}</span>
                  </div>
                </div>

                {/* ── NEW: JWO Expanded view with Edit ── */}
                {expanded === jwo.id && (
                  <div className="border-t px-4 pb-4 space-y-3">
                    {canApprove && jwo.status !== 'Cancelled' && (
                      <div className="pt-3 text-xs space-y-2">
                        {cancelJwoId === jwo.id ? (
                          <div className="border rounded-lg p-2 space-y-2 bg-amber-50">
                            <p className="font-medium text-amber-900">Cancel this Job Order and reverse its material issue</p>
                            <input value={cancelReason} onChange={e => setCancelReason(e.target.value)} placeholder="Cancellation reason" className="w-full border rounded px-2 py-1" />
                            <label className="flex items-center gap-2"><input type="checkbox" checked={materialReturned} onChange={e => setMaterialReturned(e.target.checked)} /> Grey fabric was not physically issued, or it has been returned to stock</label>
                            <label className="flex items-center gap-2"><input type="checkbox" checked={reverseReceipts} onChange={e => setReverseReceipts(e.target.checked)} /> Reverse any GRN already posted against this Job Order</label>
                            <div className="flex gap-2">
                              <button type="button" disabled={!cancelReason.trim() || cancelDuplicateMut.isPending} onClick={() => cancelDuplicateMut.mutate(jwo.id)} className="px-2 py-1 rounded bg-red-600 text-white">Cancel and restore stock</button>
                              <button type="button" onClick={() => setCancelJwoId(null)} className="px-2 py-1 border rounded">Close</button>
                            </div>
                          </div>
                        ) : (
                          <button type="button" onClick={() => setCancelJwoId(jwo.id)} className="text-red-600 hover:underline">Cancel duplicate Job Order</button>
                        )}
                      </div>
                    )}
                    {editingJWO === jwo.id ? (
                      /* ── JWO Edit form ── */
                      <div className="space-y-3 pt-3">
                        <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
                          <div><label className="text-xs text-gray-500">Processor</label>
                            <select value={editJWOForm.processor_id ?? ''} onChange={e => { const p = processors.find(x => x.id === +e.target.value); setEditJWOForm(f => ({ ...f, processor_id: +e.target.value || undefined, processor_name: p?.processor_name || '' })) }}
                              className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1">
                              <option value="">Select processor</option>
                              {processors.map(p => <option key={p.id} value={p.id}>{p.processor_name}</option>)}
                            </select>
                          </div>
                          <div><label className="text-xs text-gray-500">Expected Return Date</label>
                            <input type="date" value={editJWOForm.expected_return_date} onChange={e => setEditJWOForm(f => ({ ...f, expected_return_date: e.target.value }))} className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1" /></div>
                          <div><label className="text-xs text-gray-500">SO Reference</label>
                            <input value={editJWOForm.so_reference} onChange={e => setEditJWOForm(f => ({ ...f, so_reference: e.target.value }))} className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1" /></div>
                          <div><label className="text-xs text-gray-500">PR Reference</label>
                            <input value={editJWOForm.pr_reference} onChange={e => setEditJWOForm(f => ({ ...f, pr_reference: e.target.value }))} className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1" /></div>
                          <div><label className="text-xs text-gray-500">Issued By</label>
                            <input value={editJWOForm.issued_by} onChange={e => setEditJWOForm(f => ({ ...f, issued_by: e.target.value }))} className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1" /></div>
                          <div><label className="text-xs text-gray-500">Remarks</label>
                            <input value={editJWOForm.remarks} onChange={e => setEditJWOForm(f => ({ ...f, remarks: e.target.value }))} className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1" /></div>
                        </div>
                        <div>
                          <div className="flex justify-between mb-2">
                            <p className="text-xs font-semibold text-gray-600">Process Lines</p>
                            <button onClick={() => setEditJWOLines(l => [...l, { input_material: '', input_qty: 0, output_material: '', output_qty: 0, process_type: 'Printing', rate: 0 }])} className="text-xs text-blue-600 hover:underline">+ Add Line</button>
                          </div>
                          <table className="w-full text-xs">
                            <thead><tr className="text-gray-400 uppercase border-b">
                              <th className="text-left pb-1">Input Material</th><th className="text-right pb-1">Input Qty</th>
                              <th className="text-left pb-1">Output Material</th><th className="text-right pb-1">Output Qty</th>
                              <th className="text-left pb-1">Process</th><th className="text-right pb-1">Rate ₹</th>
                              <th className="text-right pb-1">Amount</th><th className="pb-1"></th>
                            </tr></thead>
                            <tbody>
                              {editJWOLines.map((ln, i) => (
                                <tr key={i} className="border-t border-gray-50">
                                  <td className="py-1"><input value={ln.input_material} onChange={e => setEditJWOLines(l => l.map((x, j) => j === i ? { ...x, input_material: e.target.value } : x))} className="w-full border rounded px-1.5 py-1" placeholder="Input" /></td>
                                  <td className="py-1 align-top">
                                    <input type="number" value={ln.input_qty} onChange={e => setEditJWOLines(l => l.map((x, j) => j === i ? { ...x, input_qty: +e.target.value } : x))} className="w-20 border rounded px-1.5 py-1 text-right" />
                                    {(() => {
                                      const oIn = Number(ln.original_input_qty || 0)
                                      const oOut = Number(ln.original_output_qty || 0)
                                      const inputChanged = ln.loaded_input_qty != null && Math.abs(ln.input_qty - ln.loaded_input_qty) > 0.0005
                                      const outputSame = ln.loaded_output_qty == null || Math.abs(ln.output_qty - ln.loaded_output_qty) <= 0.0005
                                      if (!oIn || !oOut || !outputSame || (!inputChanged && Math.abs(ln.input_qty - oIn) <= 0.0005)) return null
                                      const exp = r3((ln.input_qty * oOut) / oIn)
                                      const diff = r3(ln.input_qty - oIn)
                                      return (
                                        <div className="mt-1 text-[10px] text-gray-600 space-y-1 min-w-[150px]">
                                          <div>BOM {oIn} → {diff > 0 ? '+' : ''}{diff} · expected output <b>{exp}</b></div>
                                          {Math.abs(diff) > 0.0005 && (
                                            <>
                                              <select value={ln.variance_reason || ''} onChange={e => setEditJWOLines(l => l.map((x, j) => j === i ? { ...x, variance_reason: e.target.value } : x))}
                                                className="w-full border rounded px-1 py-0.5">
                                                <option value="">Reason…</option>
                                                {varianceReasons.map(r => <option key={r} value={r}>{r}</option>)}
                                              </select>
                                              <input value={ln.variance_remarks || ''} placeholder="Remarks" onChange={e => setEditJWOLines(l => l.map((x, j) => j === i ? { ...x, variance_remarks: e.target.value } : x))}
                                                className="w-full border rounded px-1 py-0.5" />
                                            </>
                                          )}
                                        </div>
                                      )
                                    })()}
                                  </td>
                                  <td className="py-1"><input value={ln.output_material} onChange={e => setEditJWOLines(l => l.map((x, j) => j === i ? { ...x, output_material: e.target.value } : x))} className="w-full border rounded px-1.5 py-1" placeholder="Output" /></td>
                                  <td className="py-1"><input type="number" value={ln.output_qty} onChange={e => setEditJWOLines(l => l.map((x, j) => j === i ? { ...x, output_qty: +e.target.value } : x))} className="w-16 border rounded px-1.5 py-1 text-right" /></td>
                                  <td className="py-1"><select value={ln.process_type} onChange={e => setEditJWOLines(l => l.map((x, j) => j === i ? { ...x, process_type: e.target.value } : x))} className="w-full border rounded px-1.5 py-1">{PROC_TYPES2.map(t => <option key={t}>{t}</option>)}</select></td>
                                  <td className="py-1"><input type="number" value={ln.rate} onChange={e => setEditJWOLines(l => l.map((x, j) => j === i ? { ...x, rate: +e.target.value } : x))} className="w-20 border rounded px-1.5 py-1 text-right" /></td>
                                  <td className="py-1 text-right font-medium pr-1">{fmt(ln.output_qty * ln.rate)}</td>
                                  <td className="py-1"><button onClick={() => setEditJWOLines(l => l.filter((_, j) => j !== i))} className="text-red-400 px-1">✕</button></td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                          {editJWOLines.length > 0 && <p className="text-xs font-semibold text-right text-gray-700 mt-1 pr-6">Total: {fmt(editJWOLines.reduce((s, l) => s + l.output_qty * l.rate, 0))}</p>}
                        </div>
                        <div className="flex gap-2 pt-1">
                          <button onClick={() => updateJWOMut.mutate({ id: jwo.id, data: { ...editJWOForm, lines: editJWOLines } })} disabled={updateJWOMut.isPending}
                            className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium disabled:opacity-50">
                            {updateJWOMut.isPending ? 'Saving…' : 'Save Changes'}
                          </button>
                          <button onClick={() => setEditingJWO(null)} className="px-4 py-2 border border-gray-200 rounded-lg text-sm text-gray-600">Cancel</button>
                        </div>
                      </div>
                    ) : (
                      /* ── JWO Read-only view ── */
                      <div className="space-y-2 pt-3">
                        {jwo.status === 'Draft' && (
                          <div className="flex justify-end">
                            <button onClick={() => {
                              const proc = processors.find(p => p.id === jwo.processor_id || p.processor_name === jwo.processor_name)
                              setEditingJWO(jwo.id)
                              setEditJWOForm({
                                processor_id: proc?.id, processor_name: jwo.processor_name,
                                expected_return_date: jwo.expected_return_date || '',
                                pr_reference: jwo.pr_reference || '', so_reference: jwo.so_reference || '',
                                issued_by: jwo.issued_by || '', remarks: jwo.remarks || ''
                              })
                              setEditJWOLines(jwo.lines.map(l => ({
                                input_material: l.input_material, input_qty: l.input_qty || 0,
                                output_material: l.output_material, output_qty: l.output_qty,
                                process_type: l.process_type, rate: l.rate,
                                original_input_qty: l.original_input_qty ?? l.input_qty ?? 0,
                                original_output_qty: l.original_output_qty ?? l.output_qty,
                                loaded_input_qty: l.input_qty || 0, loaded_output_qty: l.output_qty,
                                variance_reason: l.variance_reason || '', variance_remarks: l.variance_remarks || '',
                              })))
                            }} className="text-xs px-3 py-1 border border-gray-300 rounded-lg text-gray-600 hover:bg-gray-50">✏️ Edit</button>
                          </div>
                        )}
                        <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-xs mb-2">
                          {[['SO', jwo.so_reference], ['PR Ref', jwo.pr_reference], ['Issued By', jwo.issued_by], ['Return Date', jwo.expected_return_date]].map(([label, val]) => (
                            <div key={label}><span className="text-gray-400 uppercase text-xs font-semibold">{label}</span><p className="text-gray-700 mt-0.5">{val || '—'}</p></div>
                          ))}
                        </div>
                        <table className="w-full text-xs">
                          <thead><tr className="text-gray-400 uppercase border-b">
                            <th className="text-left pb-1">Input Material</th><th className="text-right pb-1">Input Qty</th>
                            <th className="text-left pb-1 pl-3">Output Material</th>
                            <th className="text-left pb-1">Process</th><th className="text-right pb-1">Output Qty</th>
                            <th className="text-right pb-1">Rate</th><th className="text-right pb-1">Amount</th>
                          </tr></thead>
                          <tbody>{jwo.lines.map(l => {
                            const oIn = l.original_input_qty
                            const oOut = l.original_output_qty
                            const inRev = oIn != null && Math.abs(Number(l.input_qty || 0) - oIn) > 0.0005
                            const outRev = oOut != null && Math.abs(l.output_qty - oOut) > 0.0005
                            return (
                            <tr key={l.id} className="border-t border-gray-50">
                              <td className="py-1.5 font-medium">{l.input_material}</td>
                              <td className="py-1.5 text-right">
                                {l.input_qty ?? '—'}
                                {inRev && <span className="block text-[10px] text-orange-700">BOM {oIn}{l.variance_reason ? ` · ${l.variance_reason}` : ''}</span>}
                              </td>
                              <td className="py-1.5 pl-3">{l.output_material}</td>
                              <td className="py-1.5 text-gray-500">{l.process_type}</td>
                              <td className="py-1.5 text-right">
                                {l.output_qty}
                                {outRev && <span className="block text-[10px] text-gray-500">planned {oOut}</span>}
                              </td>
                              <td className="py-1.5 text-right">{fmt(l.rate)}</td>
                              <td className="py-1.5 text-right font-medium">{fmt(l.output_qty * l.rate)}</td>
                            </tr>
                            )
                          })}</tbody>
                        </table>
                        <JWOMinPanel jwoId={jwo.id} jwoNumber={jwo.jwo_number} />
                      </div>
                    )}
                  </div>
                )}
              </div>
            ))}
            {jwos.length === 0 && <p className="text-center text-gray-400 py-8 text-sm">No job work orders found.</p>}
          </div>
        </div>
      )}

      {/* ── GRN ──────────────────────────────────────────────────────────────── */}
      {tab === 'grn' && (
        <div className="space-y-4">
          <div className="flex justify-between items-center flex-wrap gap-2">
            <select value={filterStatus} onChange={e => setFilterStatus(e.target.value)} className="border border-gray-200 rounded-lg px-3 py-1.5 text-sm">
              <option value="">All</option>
              {['Draft','Pending Approval','Approved','Verified','Posted'].map(s => <option key={s}>{s}</option>)}
            </select>
            {canApprove && (
              <label className="text-xs text-gray-600 flex items-center gap-1">
                PO excess tolerance %
                <input type="number" min={10} max={15} step={1} value={grnTolerance}
                  onChange={e => setGrnTolerance(Number(e.target.value))}
                  onBlur={() => { void api.put('/purchase/settings/po-excess-tolerance', { tolerance_pct: grnTolerance }).catch((err: unknown) => alert(apiDetail(err, 'Tolerance must be between 10 and 15'))) }}
                  className="border rounded px-2 py-1 w-16" />
              </label>
            )}
            <div className="flex items-center gap-2">
              {/* ── Gate Inward (GIN) scanner + autocomplete widget ── */}
              <div className="relative flex items-center gap-2 bg-blue-50 border border-blue-200 rounded-lg px-3 py-1.5">
                <span className="text-xs text-blue-700 font-medium whitespace-nowrap">⚡ Gate Inward:</span>
                <div className="relative">
                  <input
                    ref={ginInputRef}
                    value={grnAutoRef}
                    onChange={e => { setGrnAutoRef(e.target.value); setGinDropdownOpen(true); setGrnAutoError('') }}
                    onKeyDown={e => { if (e.key === 'Enter') { setGinDropdownOpen(false); autoFillGRNFromRef() } if (e.key === 'Escape') setGinDropdownOpen(false) }}
                    onFocus={() => grnAutoRef.length >= 2 && setGinDropdownOpen(true)}
                    onBlur={() => setTimeout(() => setGinDropdownOpen(false), 150)}
                    placeholder="PO-0001 or JWO-0001"
                    className="border border-blue-200 rounded px-2 py-1 text-xs w-44 bg-white"
                  />
                  {ginDropdownOpen && ginSuggestions.length > 0 && (
                    <div className="absolute left-0 top-full mt-1 w-72 bg-white border border-gray-200 rounded-lg shadow-lg z-50 overflow-hidden">
                      {ginSuggestions.map(s => (
                        <button
                          key={s.value}
                          onMouseDown={e => { e.preventDefault(); setGrnAutoRef(s.value); setGinDropdownOpen(false); autoFillGRNFromRefValue(s.value) }}
                          className="w-full text-left px-3 py-2 text-xs hover:bg-blue-50 border-b border-gray-50 last:border-0"
                        >
                          <span className="font-medium text-blue-700">{s.value}</span>
                          <span className="text-gray-400 ml-1 truncate">{s.label.split('—')[1]?.trim()}</span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>
                <button
                  onClick={openCameraScanner}
                  title="Scan barcode / QR code with camera"
                  className="px-2 py-1 bg-white border border-blue-300 text-blue-700 rounded text-xs font-medium hover:bg-blue-100 whitespace-nowrap flex items-center gap-1"
                >
                  📷 Scan
                </button>
                <button onClick={() => { setGinDropdownOpen(false); autoFillGRNFromRef() }} disabled={grnAutoLoading || !grnAutoRef.trim()}
                  className="px-2 py-1 bg-blue-600 text-white rounded text-xs font-medium hover:bg-blue-700 disabled:opacity-50 whitespace-nowrap">
                  {grnAutoLoading ? '…' : 'Load'}
                </button>
              </div>
              <button onClick={() => { setShowGRNForm(true); setGRNLines([]); setGRNForm({ grn_type: 'PO Receipt', reference_number: '', party_name: '', challan_no: '', invoice_no: '', vehicle_no: '', transporter: '', warehouse: '', remarks: '' }) }}
                className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium hover:bg-blue-800">+ New GRN</button>
            </div>
          </div>

          {/* ── Camera Scanner Modal ── */}
          {showCameraScanner && (
            <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70" onClick={e => { if (e.target === e.currentTarget) closeCamera() }}>
              <div className="bg-white rounded-2xl shadow-2xl w-full max-w-sm mx-4 overflow-hidden">
                <div className="flex items-center justify-between px-4 py-3 border-b bg-[#002B5B]">
                  <h3 className="text-white font-semibold text-sm">📷 Scan PO / JWO Barcode</h3>
                  <button onClick={closeCamera} className="text-white/80 hover:text-white text-lg leading-none">✕</button>
                </div>
                <div className="p-4 space-y-3">
                  <div className="relative bg-black rounded-xl overflow-hidden" style={{ aspectRatio: '4/3' }}>
                    <video ref={videoRef} className="w-full h-full object-cover" playsInline muted />
                    {/* viewfinder overlay */}
                    <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
                      <div className="w-48 h-32 border-2 border-white/70 rounded-lg relative">
                        <div className="absolute top-0 left-0 w-6 h-6 border-t-4 border-l-4 border-blue-400 rounded-tl" />
                        <div className="absolute top-0 right-0 w-6 h-6 border-t-4 border-r-4 border-blue-400 rounded-tr" />
                        <div className="absolute bottom-0 left-0 w-6 h-6 border-b-4 border-l-4 border-blue-400 rounded-bl" />
                        <div className="absolute bottom-0 right-0 w-6 h-6 border-b-4 border-r-4 border-blue-400 rounded-br" />
                        <div className="absolute left-0 right-0 h-0.5 bg-red-400/70 top-1/2 animate-pulse" />
                      </div>
                    </div>
                  </div>
                  {scanStatus && !scanError && <p className="text-xs text-center text-gray-500">{scanStatus}</p>}
                  {scanError && <p className="text-xs text-center text-red-600 bg-red-50 px-3 py-2 rounded-lg">⚠️ {scanError}</p>}
                  <div className="border-t pt-3">
                    <p className="text-xs text-gray-400 mb-2 text-center">Or type manually:</p>
                    <div className="flex gap-2">
                      <input
                        value={grnAutoRef}
                        onChange={e => setGrnAutoRef(e.target.value)}
                        onKeyDown={e => { if (e.key === 'Enter') { closeCamera(); autoFillGRNFromRef() } }}
                        placeholder="PO-0001 or JWO-0001"
                        className="flex-1 border border-gray-200 rounded-lg px-3 py-2 text-sm"
                        autoFocus
                      />
                      <button
                        onClick={() => { closeCamera(); autoFillGRNFromRef() }}
                        disabled={!grnAutoRef.trim()}
                        className="px-3 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium disabled:opacity-50"
                      >Load</button>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}

          {grnAutoError && <p className="text-sm text-red-600 bg-red-50 px-3 py-2 rounded-lg">⚠️ {grnAutoError}</p>}

          {showGRNForm && (
            <div className="bg-white rounded-xl border p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="font-semibold text-gray-700">New GRN</h3>
                {grnLines.length > 0 && grnForm.reference_number && (
                  <span className="text-xs bg-blue-50 text-blue-700 px-2 py-1 rounded-full font-medium">⚡ Auto-filled from {grnForm.reference_number}</span>
                )}
              </div>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                <div><label className="text-xs text-gray-500">GRN Type</label>
                  <select value={grnForm.grn_type} onChange={e => setGRNForm(f => ({ ...f, grn_type: e.target.value }))}
                    className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1">
                    {GRN_TYPES.map(t => <option key={t}>{t}</option>)}
                  </select>
                </div>
                {[['reference_number','PO/JWO #'],['party_name','Party Name'],['challan_no','Challan No'],['invoice_no','Invoice No'],['vehicle_no','Vehicle No'],['transporter','Transporter'],['warehouse','Warehouse']].map(([k,l]) => (
                  <div key={k}><label className="text-xs text-gray-500">{l}</label>
                    <input value={(grnForm as Record<string,string>)[k]} onChange={e => setGRNForm(f => ({ ...f, [k]: e.target.value }))}
                      className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1" /></div>
                ))}
              </div>
              <div>
                <div className="flex justify-between mb-2"><p className="text-sm font-medium text-gray-600">Material Lines</p>
                  <button onClick={() => setGRNLines(l => [...l, { material_code: '', material_name: '', po_qty: 0, received_qty: 0, accepted_qty: 0, rejected_qty: 0, unit: 'PCS', rate: 0, qc_status: 'Pending' }])}
                    className="text-xs text-blue-600 hover:underline">+ Add Line</button></div>
                <table className="w-full text-xs mb-2">
                  <thead>
                    <tr className="text-gray-500 uppercase border-b bg-gray-50">
                      <th className="text-left py-2 px-2">Code</th>
                      <th className="text-left py-2 px-2">Name</th>
                      <th className="text-right py-2 px-2">Order Qty</th>
                      <th className="text-right py-2 px-2">Received Qty</th>
                      <th className="text-right py-2 px-2">Pass Qty</th>
                      <th className="text-right py-2 px-2">Reject Qty</th>
                      <th className="text-right py-2 px-2">Rate ₹</th>
                      <th className="text-left py-2 px-2">QC</th>
                      <th className="py-2 px-2"></th>
                    </tr>
                  </thead>
                  <tbody>
                {grnLines.map((ln, i) => (
                  <tr key={i} className="border-t border-gray-100">
                    <td className="py-1 px-1"><input placeholder="Code" value={ln.material_code} onChange={e => setGRNLines(l => l.map((x, j) => j === i ? { ...x, material_code: e.target.value } : x))} className="border rounded px-2 py-1.5 w-full" /></td>
                    <td className="py-1 px-1"><input placeholder="Name" value={ln.material_name} onChange={e => setGRNLines(l => l.map((x, j) => j === i ? { ...x, material_name: e.target.value } : x))} className="border rounded px-2 py-1.5 w-full" /></td>
                    <td className="py-1 px-1"><input type="number" step="0.01" title="Order Qty" value={ln.po_qty ?? 0} onChange={e => setGRNLines(l => l.map((x, j) => j === i ? { ...x, po_qty: +e.target.value } : x))} className="border rounded px-2 py-1.5 w-20 text-right" /></td>
                    <td className="py-1 px-1"><input type="number" step="0.01" title="Received Qty" value={ln.received_qty}
                      onChange={e => setGRNLines(l => l.map((x, j) => j === i ? { ...x, received_qty: +e.target.value, accepted_qty: +e.target.value } : x))} className="border rounded px-2 py-1.5 w-20 text-right" /></td>
                    <td className="py-1 px-1"><input type="number" step="0.01" title="Pass Qty" value={ln.accepted_qty} onChange={e => setGRNLines(l => l.map((x, j) => j === i ? { ...x, accepted_qty: +e.target.value } : x))} className="border rounded px-2 py-1.5 w-20 text-right" /></td>
                    <td className="py-1 px-1"><input type="number" step="0.01" title="Reject Qty" value={ln.rejected_qty} onChange={e => setGRNLines(l => l.map((x, j) => j === i ? { ...x, rejected_qty: +e.target.value } : x))} className="border rounded px-2 py-1.5 w-20 text-right" /></td>
                    <td className="py-1 px-1"><input type="number" step="0.01" value={ln.rate} onChange={e => setGRNLines(l => l.map((x, j) => j === i ? { ...x, rate: +e.target.value } : x))} className="border rounded px-2 py-1.5 w-20 text-right" /></td>
                    <td className="py-1 px-1">
                    <select value={ln.qc_status} onChange={e => setGRNLines(l => l.map((x, j) => j === i ? { ...x, qc_status: e.target.value } : x))} className="border rounded px-2 py-1.5">
                      {['Pending','Pass','Fail'].map(s => <option key={s}>{s}</option>)}
                    </select>
                    </td>
                    <td className="py-1 px-1"><button type="button" onClick={() => setGRNLines(l => l.filter((_, j) => j !== i))} className="text-red-400">✕</button></td>
                  </tr>
                ))}
                  </tbody>
                </table>
              </div>
              <div className="flex gap-2">
                {grnForm.grn_type === 'JWO Receipt' && grnBalance.length > 0 && (
                  <div className="text-xs bg-slate-50 border rounded-lg p-3 space-y-1">
                    {grnBalance.map(bl => {
                      const code = String(bl.material_code || '')
                      const incoming = grnLines.find(l => l.material_code === code)?.accepted_qty || 0
                      const already = Number(bl.actual_received_qty || 0)
                      const actual = already + incoming
                      const expected = Number(bl.expected_output_qty || 0)
                      const issued = Number(bl.grey_issued_qty || 0)
                      const shrink = issued > 0 ? ((issued - actual) / issued) * 100 : null
                      return (
                        <p key={code}>
                          {code}: Expected output {expected} · Actual received {actual} · Excess/Short {(actual - expected).toFixed(3)}
                          {issued > 0 ? ` · Grey issued ${issued} · Actual shrinkage ${shrink?.toFixed(2)}%` : ''}
                        </p>
                      )
                    })}
                    <p className="text-gray-500">A higher printed quantity from lower shrinkage can be received. The job order and the confirmed grey issue stay unchanged.</p>
                  </div>
                )}
                {grnForm.grn_type === 'PO Receipt' && grnBalance.length > 0 && (
                  <div className="text-xs bg-slate-50 border rounded-lg p-3 space-y-1">
                    {grnBalance.map(bl => {
                      const code = String(bl.material_code || '')
                      const incoming = grnLines.find(l => l.material_code === code)?.accepted_qty || 0
                      const ordered = Number(bl.ordered_qty || bl.po_qty || 0)
                      const actual = Number(bl.actual_received_qty || 0) + incoming
                      const excess = Math.max(0, actual - ordered)
                      const pct = ordered > 0 ? (excess / ordered) * 100 : 0
                      return (
                        <p key={code}>
                          {code}: Ordered {ordered} · Actual received {actual} · Excess {excess.toFixed(3)} ({pct.toFixed(2)}%) · Tolerance {grnTolerance}%
                        </p>
                      )
                    })}
                    {grnBalance.some(bl => {
                      const code = String(bl.material_code || '')
                      const incoming = grnLines.find(l => l.material_code === code)?.accepted_qty || 0
                      const ordered = Number(bl.ordered_qty || 0)
                      const actual = Number(bl.actual_received_qty || 0) + incoming
                      return ordered > 0 && actual > ordered * (1 + grnTolerance / 100) + 1e-6
                    }) && (
                      <label className="block text-amber-800">
                        Excess is beyond {grnTolerance}%. Stock stays unchanged until approval and confirmation.
                        <input value={excessReason} onChange={e => setExcessReason(e.target.value)} placeholder="Reason for excess" className="mt-1 w-full border rounded px-2 py-1.5" />
                      </label>
                    )}
                  </div>
                )}
                <button onClick={() => createGRNMut.mutate({ ...grnForm, excess_reason: excessReason, lines: grnLines.map(l => ({ ...l, amount: l.accepted_qty * l.rate })) })}
                  disabled={createGRNMut.isPending} className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium disabled:opacity-50">
                  {createGRNMut.isPending ? 'Saving…' : 'Create GRN'}
                </button>
                <button onClick={() => { setShowGRNForm(false); setGRNLines([]); setGrnAutoRef(''); setGrnAutoError('') }} className="px-4 py-2 border rounded-lg text-sm text-gray-600">Cancel</button>
              </div>
            </div>
          )}

          <div className="space-y-2">
            {grns.map(grn => (
              <div key={grn.id} className="bg-white rounded-xl border shadow-sm overflow-hidden">
                <div className="flex items-center justify-between p-4 cursor-pointer" onClick={() => setExpanded(expanded === grn.id ? null : grn.id)}>
                  <div>
                    <p className="font-semibold text-sm text-gray-800">{grn.grn_number} <span className="text-xs font-normal text-gray-400">({grn.grn_type})</span></p>
                    <p className="text-xs text-gray-500">{grn.party_name} · {grn.grn_date}</p>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="text-sm font-semibold text-gray-700">{fmt(grn.total_value)}</span>
                    <span className={`text-xs px-2 py-0.5 rounded-full font-medium ${statusColor(grn.status)}`}>{grn.status}</span>
                    {/* ── Print button for GRN ── */}
                    <button onClick={e => { e.stopPropagation(); void printWithBarcode('GRN', grn.grn_number, bc => buildGRNPrintHTML(grn, bc), `GRN - ${grn.grn_number}`) }}
                      className="text-xs px-2 py-1 border border-gray-200 rounded text-gray-500 hover:bg-gray-50 flex items-center gap-1" title="Print GRN">
                      🖨️ Print
                    </button>
                    {grn.status === 'Draft' && (
                      <button onClick={e => { e.stopPropagation(); verifyGRNMut.mutate({ id: grn.id, status: 'Verified' }) }}
                        className="text-xs px-2 py-0.5 bg-green-50 text-green-700 rounded hover:bg-green-100">Verify</button>
                    )}
                    {grn.status === 'Pending Approval' && canApprove && (
                      <button onClick={e => { e.stopPropagation(); api.post(`/purchase/grn/${grn.id}/approve-excess`).then(() => qc.invalidateQueries({ queryKey: ['grns'] })).catch((err: unknown) => alert(apiDetail(err, 'Could not approve'))) }}
                        className="text-xs px-2 py-0.5 bg-amber-50 text-amber-800 rounded">Approve excess</button>
                    )}
                    {grn.status === 'Approved' && (
                      <button onClick={e => { e.stopPropagation(); api.post(`/purchase/grn/${grn.id}/confirm-excess`).then(() => { qc.invalidateQueries({ queryKey: ['grns'] }); invalidate() }).catch((err: unknown) => alert(apiDetail(err, 'Could not confirm'))) }}
                        className="text-xs px-2 py-0.5 bg-green-50 text-green-700 rounded">Confirm receipt</button>
                    )}
                    {!['Cancelled', 'Rejected'].includes(grn.status) && (
                      <button onClick={e => {
                        e.stopPropagation()
                        if (confirm(`Cancel ${grn.grn_number}? Stock will be reversed if already posted.`)) {
                          verifyGRNMut.mutate({ id: grn.id, status: 'Cancelled' })
                        }
                      }}
                        className="text-xs px-2 py-0.5 bg-red-50 text-red-700 rounded hover:bg-red-100">Cancel</button>
                    )}
                    <span className="text-gray-400 text-xs">{expanded === grn.id ? '▲' : '▼'}</span>
                  </div>
                </div>
                {expanded === grn.id && (
                  <div className="border-t px-4 pb-3">
                    <table className="w-full text-xs mt-3">
                      <thead><tr className="text-gray-400 uppercase"><th className="text-left">Code</th><th className="text-left">Name</th><th className="text-right">Order Qty</th><th className="text-right">Received</th><th className="text-right">Pass Qty</th><th className="text-right">Reject Qty</th><th className="text-right">QC</th></tr></thead>
                      <tbody>{grn.lines.map(l => (
                        <tr key={l.id} className="border-t border-gray-50">
                          <td className="py-1.5 font-medium">{l.material_code}</td>
                          <td className="py-1.5 text-gray-600">{l.material_name || '—'}</td>
                          <td className="py-1.5 text-right text-gray-500">{l.po_qty ?? '—'}</td>
                          <td className="py-1.5 text-right">{l.received_qty}</td>
                          <td className="py-1.5 text-right text-green-600">{l.accepted_qty}</td>
                          <td className="py-1.5 text-right text-red-500">{l.rejected_qty}</td>
                          <td className="py-1.5 text-right"><span className={`px-1.5 py-0.5 rounded text-xs ${l.qc_status === 'Pass' ? 'bg-green-100 text-green-700' : l.qc_status === 'Fail' ? 'bg-red-100 text-red-600' : 'bg-yellow-100 text-yellow-600'}`}>{l.qc_status}</span></td>
                        </tr>
                      ))}</tbody>
                    </table>
                  </div>
                )}
              </div>
            ))}
            {grns.length === 0 && <p className="text-center text-gray-400 py-8 text-sm">No GRNs found.</p>}
          </div>
        </div>
      )}

      {/* ── Material Issue Notes ── */}
      {tab === 'min' && (
        <div className="space-y-4">
          <div className="flex justify-between items-center">
            <p className="text-sm text-gray-500">
              Material Issue Notes — auto-created from Job Work Orders (BOM quantities). Linked to each JWO.
            </p>
            <button onClick={() => setShowMINForm(true)} className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium hover:bg-blue-800">+ New MIN</button>
          </div>
          {showMINForm && (
            <div className="bg-white rounded-xl border p-4 space-y-3">
              <h3 className="font-semibold text-gray-700">New Material Issue Note</h3>
              <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
                {[['jwo_reference','JWO Reference'],['so_reference','SO Reference'],['from_location','From Location'],['to_location','To Location'],['to_vendor','To Vendor/Processor'],['issued_by','Issued By'],['remarks','Remarks']].map(([k,l]) => (
                  <div key={k}><label className="text-xs text-gray-500">{l}</label>
                    <input value={(minForm as any)[k]} onChange={e => setMINForm(f => ({ ...f, [k]: e.target.value }))} className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm mt-1" /></div>
                ))}
              </div>
              <div>
                <div className="flex justify-between mb-2"><p className="text-sm font-medium text-gray-600">Material Lines</p>
                  <button onClick={() => setMINLines(l => [...l, { material_code: '', material_name: '', material_type: 'GF', issue_qty: 0, unit: 'MTR', rate: 0 }])} className="text-xs text-blue-600 hover:underline">+ Add Line</button></div>
                {minLines.map((ln, i) => (
                  <div key={i} className="grid grid-cols-6 gap-2 mb-2 text-sm">
                    <input placeholder="Material Code" value={ln.material_code} onChange={e => setMINLines(l => l.map((x,j) => j===i ? {...x, material_code: e.target.value} : x))} className="border rounded px-2 py-1.5" />
                    <input placeholder="Material Name" value={ln.material_name} onChange={e => setMINLines(l => l.map((x,j) => j===i ? {...x, material_name: e.target.value} : x))} className="border rounded px-2 py-1.5" />
                    <input type="number" placeholder="Issue Qty" value={ln.issue_qty} onChange={e => setMINLines(l => l.map((x,j) => j===i ? {...x, issue_qty: +e.target.value} : x))} className="border rounded px-2 py-1.5" />
                    <input placeholder="Unit" value={ln.unit} onChange={e => setMINLines(l => l.map((x,j) => j===i ? {...x, unit: e.target.value} : x))} className="border rounded px-2 py-1.5" />
                    <input type="number" placeholder="Rate ₹" value={ln.rate} onChange={e => setMINLines(l => l.map((x,j) => j===i ? {...x, rate: +e.target.value} : x))} className="border rounded px-2 py-1.5" />
                    <button onClick={() => setMINLines(l => l.filter((_,j) => j!==i))} className="text-red-400">✕</button>
                  </div>
                ))}
              </div>
              <div className="flex gap-2">
                <button onClick={() => createMINMut.mutate({ ...minForm, lines: minLines })} disabled={createMINMut.isPending} className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium disabled:opacity-50">{createMINMut.isPending ? 'Saving…' : 'Create MIN'}</button>
                <button onClick={() => setShowMINForm(false)} className="px-4 py-2 border rounded-lg text-sm text-gray-600">Cancel</button>
              </div>
            </div>
          )}
          <div className="space-y-2">
            {(mins as IssueNote[]).map(min => {
              const open = expandedMin === min.id
              return (
              <div key={min.id} className="bg-white rounded-xl border shadow-sm overflow-hidden">
                <button
                  type="button"
                  className="w-full flex items-center justify-between p-4 text-left hover:bg-gray-50"
                  onClick={() => setExpandedMin(open ? null : min.id)}
                >
                  <div>
                    <p className="font-semibold text-sm text-gray-800">{min.min_number}</p>
                    <p className="text-xs text-gray-500">
                      JWO: {min.jwo_reference || '—'} · JWO date: {min.jwo_date || '—'} · To: {min.to_vendor || min.to_location || '—'} · {min.min_date}
                    </p>
                    <p className="text-xs text-gray-400">{min.lines?.length || 0} material line(s) · SO: {min.so_reference || '—'}</p>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <span className={`text-xs px-2 py-0.5 rounded-full font-medium ${statusColor(min.status)}`}>{min.status}</span>
                    {min.status === 'Draft' && (
                      <>
                        <button
                          type="button"
                          onClick={e => {
                            e.stopPropagation()
                            if (!window.confirm('Confirm material issue? Stock will be deducted from Item Master.')) return
                            confirmMINMut.mutate({ id: min.id, status: 'Confirmed' })
                          }}
                          disabled={confirmMINMut.isPending}
                          className="text-xs px-2 py-1 rounded bg-green-600 text-white hover:bg-green-700 disabled:opacity-50"
                        >
                          Confirm
                        </button>
                        <button
                          type="button"
                          onClick={e => { e.stopPropagation(); confirmMINMut.mutate({ id: min.id, status: 'Cancelled' }) }}
                          disabled={confirmMINMut.isPending}
                          className="text-xs px-2 py-1 rounded border border-red-200 text-red-700 hover:bg-red-50 disabled:opacity-50"
                        >
                          Cancel
                        </button>
                      </>
                    )}
                    <button
                      type="button"
                      onClick={e => { e.stopPropagation(); void printWithBarcode('MIN', min.min_number, bc => buildMINPrintHTML(min, bc), `MIN - ${min.min_number}`) }}
                      className="text-xs px-2 py-1 border border-gray-200 rounded text-gray-500 hover:bg-gray-50"
                    >
                      🖨️ Print
                    </button>
                    <span className="text-gray-400 text-xs">{open ? '▲' : '▼'}</span>
                  </div>
                </button>
                {open && min.lines && min.lines.length > 0 && (
                  <div className="border-t px-4 pb-4">
                    <table className="w-full text-xs mt-2">
                      <thead>
                        <tr className="text-gray-400 uppercase border-b">
                          <th className="text-left py-1">Material to issue</th>
                          <th className="text-left py-1">For (finished item)</th>
                          <th className="text-right py-1">BOM/unit</th>
                          <th className="text-right py-1">Issue qty</th>
                          <th className="text-right py-1">Unit</th>
                        </tr>
                      </thead>
                      <tbody>
                        {min.lines.map(ln => (
                          <tr key={ln.id ?? `${ln.material_code}-${ln.output_material}`} className="border-t border-gray-50">
                            <td className="py-1.5 font-medium">{ln.material_code}</td>
                            <td className="py-1.5">
                              {ln.output_material_name || ln.output_material || '—'}
                              {ln.output_qty != null && ln.output_qty > 0 && (
                                <span className="text-gray-500 block">{ln.output_qty} planned</span>
                              )}
                            </td>
                            <td className="py-1.5 text-right">{ln.bom_qty_per_unit ?? '—'}</td>
                            <td className="py-1.5 text-right font-semibold">{ln.issue_qty}</td>
                            <td className="py-1.5 text-right">{ln.unit || 'MTR'}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )})}
            {mins.length === 0 && <p className="text-center text-gray-400 py-8 text-sm">No material issue notes found.</p>}
          </div>
        </div>
      )}

      {tab === 'variance' && <PrintingVarianceReport />}

      {tab === 'audit' && (
        <div className="bg-white rounded-xl border p-4 space-y-4 max-w-4xl">
          <h3 className="font-semibold text-gray-800">Document chain audit</h3>
          <p className="text-xs text-gray-500">Trace material planning commitments → PO / JWO → GRN → grey fabric ledger for one sales order.</p>
          <div className="flex flex-wrap gap-2 items-end">
            <div>
              <label className="text-xs text-gray-500">SO number</label>
              <input className="block border rounded px-2 py-1.5 text-sm mt-0.5 w-48" value={auditSO}
                onChange={e => setAuditSO(e.target.value)} placeholder="SO-0001" />
            </div>
            <button
              disabled={!auditSO.trim() || auditLoading}
              onClick={async () => {
                setAuditLoading(true)
                try {
                  const res = await api.get(`/purchase/audit/document-chain?so_number=${encodeURIComponent(auditSO.trim())}`)
                  setAuditData(res.data)
                } catch {
                  setAuditData(null)
                  alert('Failed to load audit chain')
                }
                setAuditLoading(false)
              }}
              className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm disabled:opacity-50"
            >
              {auditLoading ? 'Loading…' : 'Load'}
            </button>
          </div>
          {(auditData?.materials as {
            material_code: string
            mrp_qty: number
            po_committed_qty: number
            jo_committed_qty: number
            remaining_qty: number
            pos: { po_number: string; status: string }[]
            grns: { grn_number: string; accepted_qty: number; status: string }[]
            job_orders: { jo_number: string }[]
            grey_trackers: { tracker_key: string; status: string }[]
            grey_ledger: { entry_date: string; transaction_type: string; qty: number; from_location: string; to_location: string }[]
          }[] | undefined)?.map((m) => (
            <div key={m.material_code} className="border rounded-lg p-3 text-sm">
              <p className="font-mono font-bold text-[#002B5B]">{m.material_code}</p>
              <p className="text-xs text-gray-500 mb-2">
                Planned {m.mrp_qty} · PO {m.po_committed_qty} · JO fabric {m.jo_committed_qty} · Remaining {m.remaining_qty}
              </p>
              <ul className="text-xs text-gray-600 space-y-0.5">
                <li><b>POs:</b> {(m.pos || []).map(p => `${p.po_number} (${p.status})`).join(', ') || '—'}</li>
                <li><b>GRNs:</b> {(m.grns || []).map(g => `${g.grn_number}: ${g.accepted_qty} [${g.status}]`).join(', ') || '—'}</li>
                <li><b>Job orders:</b> {(m.job_orders || []).map(j => j.jo_number).join(', ') || '—'}</li>
                <li><b>Grey trackers:</b> {(m.grey_trackers || []).map(t => `${t.tracker_key} (${t.status})`).join(', ') || '—'}</li>
              </ul>
              {(m.grey_ledger || []).length > 0 && (
                <table className="w-full text-xs mt-2 border-t">
                  <thead><tr className="text-gray-400"><th className="text-left py-1">Date</th><th>Type</th><th className="text-right">Qty</th><th>Route</th></tr></thead>
                  <tbody>
                    {m.grey_ledger.map((l, i) => (
                      <tr key={i} className="border-t border-gray-50">
                        <td className="py-1">{l.entry_date}</td>
                        <td>{l.transaction_type}</td>
                        <td className="text-right">{l.qty}</td>
                        <td>{l.from_location} → {l.to_location}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          ))}
          {auditData && auditData.materials?.length === 0 && (
            <p className="text-sm text-gray-400">No linked documents for this SO.</p>
          )}
        </div>
      )}
    </div>
  )
}
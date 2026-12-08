import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import api from '../api/client'

type Row = Record<string, unknown>

const SECTIONS: { id: string; label: string }[] = [
  { id: 'qc', label: 'QC rejections' },
  { id: 'rejected_inhouse', label: 'Rejected stock in house' },
  { id: 'pending_dispatch', label: 'Pending dispatch' },
  { id: 'reprocess', label: 'Reprocessing jobs' },
  { id: 'with_vendor', label: 'With vendor' },
  { id: 'returns', label: 'Fabric returns' },
  { id: 'debit_notes', label: 'Debit notes' },
  { id: 'aging', label: 'Aging' },
  { id: 'vendor_summary', label: 'Vendor rejection %' },
  { id: 'history', label: 'History' },
]

function n(v: unknown) {
  const x = Number(v || 0)
  return x.toLocaleString('en-IN', { maximumFractionDigits: 2 })
}

function errOf(e: unknown) {
  const msg = (e as { response?: { data?: { detail?: string } } })?.response?.data?.detail
  window.alert(msg || 'Could not save')
}

export default function FabricRejectionDesk() {
  const qc = useQueryClient()
  const [section, setSection] = useState('qc')
  const [from, setFrom] = useState('')
  const [to, setTo] = useState('')
  const [pcode, setPcode] = useState('')
  const [vendor, setVendor] = useState('')
  const [grn, setGrn] = useState('')
  const [jwo, setJwo] = useState('')
  const [pick, setPick] = useState<Row | null>(null)
  const [qty, setQty] = useState('')
  const [expected, setExpected] = useState('')
  const [greyQty, setGreyQty] = useState('')
  const [greyRate, setGreyRate] = useState('')
  const [process, setProcess] = useState('')
  const [transport, setTransport] = useState('')
  const [other, setOther] = useState('')
  const [remarks, setRemarks] = useState('')

  const report = useQuery({
    queryKey: ['fabric-rejections', from, to, pcode, vendor, grn, jwo],
    queryFn: () => api.get('/fabric-warehouse/ops/rejections', {
      params: { from_date: from, to_date: to, pcode, vendor, grn, jwo },
    }).then(r => r.data),
  })

  const refresh = () => qc.invalidateQueries({ queryKey: ['fabric-rejections'] })
  const post = useMutation({
    mutationFn: ({ url, body }: { url: string; body?: object }) => api.post(url, body || {}),
    onSuccess: () => { refresh(); window.alert('Saved') },
    onError: errOf,
  })

  const data = report.data || {}
  const rows = (data[section] || []) as Row[]
  const columns = rows[0] ? Object.keys(rows[0]).filter(k => typeof rows[0][k] !== 'object').slice(0, 12) : []

  const exportXlsx = async () => {
    const res = await api.get('/fabric-warehouse/ops/export', {
      params: {
        report: 'rejections', format: 'xlsx', view: section,
        from_date: from, to_date: to, pcode, processor: vendor, grey_code: grn, so_number: jwo,
      },
      responseType: 'blob',
    })
    const url = URL.createObjectURL(res.data as Blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `fabric_rejections_${section}.xlsx`
    a.click()
    URL.revokeObjectURL(url)
  }

  const qcId = Number(pick?.qc_id || pick?.id || 0)
  const docNo = String(pick?.rp_number || pick?.return_no || pick?.debit_no || '')
  const q = Number(qty || 0)

  return (
    <div className="space-y-3">
      <p className="text-xs text-gray-500">
        A QC rejection stays in the warehouse. Stock leaves Item Master only when a reprocessing or return dispatch is confirmed.
        Record the QC itself from Grey Fabric → Printed Fabric → QC Check.
      </p>
      <div className="flex flex-wrap gap-2 text-xs">
        <input type="date" value={from} onChange={e => setFrom(e.target.value)} className="border rounded px-2 py-1" />
        <input type="date" value={to} onChange={e => setTo(e.target.value)} className="border rounded px-2 py-1" />
        <input value={pcode} onChange={e => setPcode(e.target.value)} placeholder="P-Code" className="border rounded px-2 py-1 w-36" />
        <input value={vendor} onChange={e => setVendor(e.target.value)} placeholder="Vendor" className="border rounded px-2 py-1 w-32" />
        <input value={grn} onChange={e => setGrn(e.target.value)} placeholder="GRN" className="border rounded px-2 py-1 w-28" />
        <input value={jwo} onChange={e => setJwo(e.target.value)} placeholder="Job order" className="border rounded px-2 py-1 w-28" />
        <button type="button" onClick={exportXlsx} className="border rounded px-3 py-1 bg-white">Excel</button>
      </div>
      <div className="flex flex-wrap gap-1">
        {SECTIONS.map(s => (
          <button key={s.id} type="button" onClick={() => { setSection(s.id); setPick(null) }}
            className={`text-xs px-2 py-1 rounded border ${section === s.id ? 'bg-[#002B5B] text-white' : 'bg-white'}`}>
            {s.label}
          </button>
        ))}
      </div>

      {pick && (
        <div className="rounded-xl border bg-amber-50 p-3 text-xs space-y-2">
          <div className="font-medium text-[#002B5B]">
            Selected {String(pick.fabric_code || '')} · QC {qcId || '—'} · {docNo || 'no document yet'}
          </div>
          <div className="flex flex-wrap gap-2 items-end">
            <label>Qty<input type="number" value={qty} onChange={e => setQty(e.target.value)} className="block border rounded px-2 py-1 w-24" /></label>
            <label>Expected<input type="date" value={expected} onChange={e => setExpected(e.target.value)} className="block border rounded px-2 py-1" /></label>
            <label>Remarks<input value={remarks} onChange={e => setRemarks(e.target.value)} className="block border rounded px-2 py-1 w-40" /></label>
          </div>
          <div className="flex flex-wrap gap-2">
            <button type="button" className="px-2 py-1 rounded bg-white border" disabled={post.isPending}
              onClick={() => post.mutate({ url: '/fabric-warehouse/ops/rejections/reprocess', body: { qc_id: qcId, qty: q, expected_date: expected, vendor: String(pick.vendor || '') } })}>
              Create reprocessing job
            </button>
            <button type="button" className="px-2 py-1 rounded bg-white border" disabled={post.isPending}
              onClick={() => post.mutate({ url: '/fabric-warehouse/ops/rejections/reprocess/dispatch', body: { doc_no: String(pick.rp_number || ''), qty: q } })}>
              Confirm reprocess dispatch
            </button>
            <button type="button" className="px-2 py-1 rounded bg-white border" disabled={post.isPending}
              onClick={() => post.mutate({ url: '/fabric-warehouse/ops/rejections/reprocess/receive', body: { doc_no: String(pick.rp_number || ''), qty: q } })}>
              Receive back to Unchecked
            </button>
            <button type="button" className="px-2 py-1 rounded bg-white border" disabled={post.isPending}
              onClick={() => post.mutate({ url: '/fabric-warehouse/ops/rejections/return', body: { qc_id: qcId, qty: q, remarks } })}>
              Create vendor return
            </button>
            <button type="button" className="px-2 py-1 rounded bg-white border" disabled={post.isPending}
              onClick={() => post.mutate({ url: '/fabric-warehouse/ops/rejections/return/dispatch', body: { doc_no: String(pick.return_no || ''), qty: q } })}>
              Confirm return dispatch
            </button>
            {docNo && (
              <button type="button" className="px-2 py-1 rounded bg-white border"
                onClick={() => window.open(`/api/fabric-warehouse/ops/rejections/challan/${encodeURIComponent(docNo.startsWith('CH-') ? docNo.slice(3) : docNo)}`, '_blank')}>
                Print challan
              </button>
            )}
          </div>
          <div className="flex flex-wrap gap-2 items-end pt-1">
            <label>Grey m<input type="number" value={greyQty} onChange={e => setGreyQty(e.target.value)} className="block border rounded px-2 py-1 w-20" /></label>
            <label>Grey rate<input type="number" value={greyRate} onChange={e => setGreyRate(e.target.value)} className="block border rounded px-2 py-1 w-20" /></label>
            <label>Process<input type="number" value={process} onChange={e => setProcess(e.target.value)} className="block border rounded px-2 py-1 w-20" /></label>
            <label>Transport<input type="number" value={transport} onChange={e => setTransport(e.target.value)} className="block border rounded px-2 py-1 w-20" /></label>
            <label>Other<input type="number" value={other} onChange={e => setOther(e.target.value)} className="block border rounded px-2 py-1 w-20" /></label>
            <button type="button" className="px-2 py-1 rounded bg-white border" disabled={post.isPending}
              onClick={() => post.mutate({
                url: '/fabric-warehouse/ops/rejections/debit',
                body: {
                  qc_id: qcId || null, vendor: String(pick.vendor || ''), fabric_code: String(pick.fabric_code || ''),
                  jwo_ref: String(pick.jwo_ref || pick.original_jwo || ''), grn_ref: String(pick.grn_ref || ''),
                  rejected_qty: q, grey_qty: Number(greyQty || 0), grey_rate: Number(greyRate || 0),
                  process_charges: Number(process || 0), transport_charges: Number(transport || 0),
                  other_charges: Number(other || 0), remarks,
                },
              })}>
              Raise debit note
            </button>
            {Boolean(pick.debit_no) && (
              <>
                <button type="button" className="px-2 py-1 rounded bg-white border" disabled={post.isPending}
                  onClick={() => post.mutate({ url: `/fabric-warehouse/ops/rejections/debit/${String(pick.debit_no)}/approve` })}>
                  Approve
                </button>
                <button type="button" className="px-2 py-1 rounded bg-white border"
                  onClick={() => window.open(`/api/fabric-warehouse/ops/rejections/debit/${String(pick.debit_no)}/print`, '_blank')}>
                  Print debit note
                </button>
              </>
            )}
          </div>
        </div>
      )}

      <div className="rounded-xl border bg-white overflow-x-auto">
        {report.isLoading && <div className="p-4 text-sm text-gray-500">Loading…</div>}
        {!report.isLoading && !rows.length && <div className="p-4 text-sm text-gray-500">Nothing to show for these filters.</div>}
        {!!rows.length && (
          <table className="w-full text-xs">
            <thead className="bg-gray-50 text-gray-600">
              <tr>{columns.map(c => <th key={c} className="px-2 py-2 text-left font-medium">{c.replace(/_/g, ' ')}</th>)}</tr>
            </thead>
            <tbody>
              {rows.map((r, i) => (
                <tr key={i} className="border-t hover:bg-blue-50 cursor-pointer" onClick={() => setPick(r)}>
                  {columns.map(c => (
                    <td key={c} className="px-2 py-1.5 whitespace-nowrap">
                      {typeof r[c] === 'number' ? n(r[c]) : String(r[c] ?? '')}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
      {section === 'qc' && pick && (
        <div className="rounded-xl border bg-white p-3 text-xs text-gray-600">
          History for this QC is on the History tab. Filter is not applied automatically — the selected document number is {docNo || 'not created yet'}.
        </div>
      )}
    </div>
  )
}

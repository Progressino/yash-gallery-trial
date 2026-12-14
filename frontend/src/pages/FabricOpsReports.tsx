import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import api from '../api/client'
import FabricRejectionDesk from './FabricRejectionDesk'

type Tab = 'summary' | 'checking' | 'aging' | 'printing' | 'grey' | 'processors' | 'rejections'

const TABS: { id: Tab; label: string }[] = [
  { id: 'summary', label: 'Overview' },
  { id: 'checking', label: 'Checking' },
  { id: 'aging', label: 'Aging' },
  { id: 'printing', label: 'Printing Job Orders' },
  { id: 'grey', label: 'Grey Issue Pending' },
  { id: 'processors', label: 'Processors' },
  { id: 'rejections', label: 'Rejections' },
]

function n(v: unknown) {
  const x = Number(v || 0)
  return x.toLocaleString('en-IN', { maximumFractionDigits: 2 })
}

function Table({ columns, rows, onCell }: {
  columns: { key: string; label: string; num?: boolean; drill?: boolean }[]
  rows: Record<string, unknown>[]
  onCell?: (row: Record<string, unknown>, key: string) => void
}) {
  if (!rows.length) return <div className="p-4 text-sm text-gray-500">Nothing to show for these filters.</div>
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-xs">
        <thead className="bg-gray-50 text-gray-600">
          <tr>
            {columns.map(c => (
              <th key={c.key} className={`px-2 py-2 font-medium ${c.num ? 'text-right' : 'text-left'}`}>{c.label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className="border-t">
              {columns.map(c => (
                <td key={c.key} className={`px-2 py-1.5 ${c.num ? 'text-right tabular-nums' : ''}`}>
                  {c.drill && onCell ? (
                    <button type="button" className="text-blue-700 underline" onClick={() => onCell(r, c.key)}>
                      {c.num ? n(r[c.key]) : String(r[c.key] ?? '')}
                    </button>
                  ) : c.num ? n(r[c.key]) : String(r[c.key] ?? '')}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default function FabricOpsReports() {
  const [tab, setTab] = useState<Tab>('summary')
  const [from, setFrom] = useState('')
  const [to, setTo] = useState('')
  const [pcode, setPcode] = useState('')
  const [grey, setGrey] = useState('')
  const [processor, setProcessor] = useState('')
  const [so, setSo] = useState('')
  const [status, setStatus] = useState('')
  const [joCreated, setJoCreated] = useState('')
  const [availability, setAvailability] = useState('')
  const [pendingKind, setPendingKind] = useState('')
  const [stage, setStage] = useState('unchecked')
  const [checkView, setCheckView] = useState('date')
  const [greyView, setGreyView] = useState<'summary' | 'detail'>('summary')
  const [drill, setDrill] = useState<Record<string, unknown>[] | null>(null)
  const [drillTitle, setDrillTitle] = useState('')
  const [exporting, setExporting] = useState(false)

  const summary = useQuery({
    queryKey: ['fw-ops-summary'],
    queryFn: async () => (await api.get('/fabric-warehouse/ops/summary')).data,
    enabled: tab === 'summary',
  })
  const checking = useQuery({
    queryKey: ['fw-ops-check', from, to, pcode, checkView],
    queryFn: async () => (await api.get('/fabric-warehouse/ops/checking', {
      params: { from_date: from, to_date: to, pcode, view: checkView },
    })).data,
    enabled: tab === 'checking',
  })
  const aging = useQuery({
    queryKey: ['fw-ops-aging', stage, pcode],
    queryFn: async () => (await api.get('/fabric-warehouse/ops/aging', { params: { stage, pcode } })).data,
    enabled: tab === 'aging',
  })
  const printing = useQuery({
    queryKey: ['fw-ops-jo', from, to, processor, grey, pcode, status],
    queryFn: async () => (await api.get('/fabric-warehouse/ops/printing-jo', {
      params: { from_date: from, to_date: to, processor, grey_code: grey, pcode, status },
    })).data,
    enabled: tab === 'printing',
  })
  const greyIssue = useQuery({
    queryKey: ['fw-ops-grey', from, to, so, grey, pcode, processor, joCreated, availability, pendingKind],
    queryFn: async () => (await api.get('/fabric-warehouse/ops/grey-issue', {
      params: {
        from_date: from, to_date: to, so_number: so, grey_code: grey, pcode, processor,
        jo_created: joCreated, availability, pending_kind: pendingKind, view: 'detail',
      },
    })).data,
    enabled: tab === 'grey',
  })
  const processors = useQuery({
    queryKey: ['fw-ops-proc', processor, grey, pcode],
    queryFn: async () => (await api.get('/fabric-warehouse/ops/processors', {
      params: { processor, grey_code: grey, pcode },
    })).data,
    enabled: tab === 'processors',
  })

  const exportReport = async () => {
    const report = tab === 'checking' ? 'checking'
      : tab === 'aging' ? 'aging'
        : tab === 'printing' ? 'printing'
          : tab === 'grey' ? 'grey-issue'
            : tab === 'processors' ? 'processors' : ''
    if (!report) return
    setExporting(true)
    try {
      const res = await api.get('/fabric-warehouse/ops/export', {
        params: {
          report, format: 'xlsx', from_date: from, to_date: to, pcode, processor,
          grey_code: grey, status, so_number: so, jo_created: joCreated,
          availability, pending_kind: pendingKind, stage, view: tab === 'grey' ? greyView : checkView,
        },
        responseType: 'blob',
      })
      const url = URL.createObjectURL(res.data as Blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `fabric_${report}.xlsx`
      a.click()
      URL.revokeObjectURL(url)
    } catch {
      window.alert('Export failed. Please try again.')
    } finally {
      setExporting(false)
    }
  }

  const s = summary.data || {}

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-1">
        {TABS.map(t => (
          <button key={t.id} type="button" onClick={() => { setTab(t.id); setDrill(null) }}
            className={`text-xs px-3 py-1.5 rounded-lg border ${tab === t.id ? 'bg-[#002B5B] text-white' : 'bg-white'}`}>
            {t.label}
          </button>
        ))}
        {tab !== 'summary' && tab !== 'rejections' && (
          <button type="button" disabled={exporting} onClick={exportReport}
            className="text-xs ml-auto border rounded-lg px-3 py-1.5 bg-white disabled:opacity-50">
            {exporting ? 'Exporting…' : 'Excel'}
          </button>
        )}
      </div>

      {tab !== 'summary' && tab !== 'rejections' && (
        <div className="flex flex-wrap gap-2 text-xs">
          <input type="date" value={from} onChange={e => setFrom(e.target.value)} className="border rounded px-2 py-1" />
          <input type="date" value={to} onChange={e => setTo(e.target.value)} className="border rounded px-2 py-1" />
          <input value={pcode} onChange={e => setPcode(e.target.value)} placeholder="P-Code" className="border rounded px-2 py-1 w-36" />
          {(tab === 'printing' || tab === 'grey' || tab === 'processors') && (
            <input value={grey} onChange={e => setGrey(e.target.value)} placeholder="Grey code" className="border rounded px-2 py-1 w-36" />
          )}
          {(tab === 'printing' || tab === 'grey' || tab === 'processors') && (
            <input value={processor} onChange={e => setProcessor(e.target.value)} placeholder="Processor" className="border rounded px-2 py-1 w-36" />
          )}
          {tab === 'grey' && (
            <>
              <input value={so} onChange={e => setSo(e.target.value)} placeholder="Sales Order" className="border rounded px-2 py-1 w-32" />
              <select value={joCreated} onChange={e => setJoCreated(e.target.value)} className="border rounded px-2 py-1">
                <option value="">Job Order: any</option>
                <option value="yes">Created</option>
                <option value="no">Not created</option>
              </select>
              <select value={availability} onChange={e => setAvailability(e.target.value)} className="border rounded px-2 py-1">
                <option value="">Availability: any</option>
                <option value="Fully">Fully available</option>
                <option value="Partially">Partially available</option>
                <option value="Not">Not available</option>
              </select>
              <select value={pendingKind} onChange={e => setPendingKind(e.target.value)} className="border rounded px-2 py-1">
                <option value="">All pending</option>
                <option value="available">Against available stock</option>
                <option value="shortage">Due to material shortage</option>
              </select>
            </>
          )}
          {tab === 'printing' && (
            <select value={status} onChange={e => setStatus(e.target.value)} className="border rounded px-2 py-1">
              <option value="">Status: any</option>
              <option>Issue Pending</option>
              <option>Partially Issued</option>
              <option>Issued to Processor</option>
              <option>Partially Received</option>
              <option>Completed</option>
              <option>Delayed</option>
            </select>
          )}
        </div>
      )}

      {tab === 'summary' && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
          {[
            ['Unchecked now', s.unchecked_qty],
            ['Checked now', s.checked_qty],
            ['Grey issue pending', s.grey_issue_pending],
            ['Issuable today', s.immediately_issuable],
            ['Purchase still required', s.purchase_requirement],
            ['Advance grey with processors', s.processor_advance_qty],
            ['Open printing jobs', s.open_job_orders],
            ['Delayed printing jobs', s.delayed_job_orders],
          ].map(([label, val]) => (
            <div key={String(label)} className="rounded-lg border bg-white px-3 py-2">
              <div className="text-[10px] uppercase text-gray-500">{label}</div>
              <div className="text-lg font-semibold tabular-nums text-[#002B5B]">{n(val)}</div>
            </div>
          ))}
        </div>
      )}

      {tab === 'checking' && (
        <div className="rounded-xl border bg-white">
          <div className="flex gap-2 p-2 text-xs">
            <button type="button" className={checkView === 'date' ? 'font-semibold' : ''} onClick={() => setCheckView('date')}>By date</button>
            <button type="button" className={checkView === 'pcode' ? 'font-semibold' : ''} onClick={() => setCheckView('pcode')}>By P-Code</button>
            <span className="text-gray-500 ml-auto">
              Passed {n(checking.data?.totals?.passed_qty)} · Rejected {n(checking.data?.totals?.rejected_qty)}
            </span>
          </div>
          <Table
            columns={checkView === 'date'
              ? [
                { key: 'date', label: 'Date', drill: true },
                { key: 'checked_qty', label: 'Checked', num: true, drill: true },
                { key: 'passed_qty', label: 'Passed', num: true },
                { key: 'rejected_qty', label: 'Rejected', num: true },
                { key: 'fabrics', label: 'Lines', num: true },
              ]
              : [
                { key: 'fabric_code', label: 'Fabric', drill: true },
                { key: 'checked_qty', label: 'Checked', num: true, drill: true },
                { key: 'passed_qty', label: 'Passed', num: true },
                { key: 'rejected_qty', label: 'Rejected', num: true },
              ]}
            rows={checking.data?.rows || []}
            onCell={(row) => {
              const lines = (checking.data?.lines || []) as Record<string, unknown>[]
              const hit = checkView === 'date'
                ? lines.filter(l => l.date === row.date)
                : lines.filter(l => l.fabric_code === row.fabric_code)
              setDrillTitle(String(row.date || row.fabric_code))
              setDrill(hit)
            }}
          />
          <div className="border-t px-3 py-2 text-[11px] text-gray-500">
            Current stock — checked {n((checking.data?.live || []).reduce((a: number, r: { checked_qty: number }) => a + r.checked_qty, 0))} ·
            unchecked {n((checking.data?.live || []).reduce((a: number, r: { unchecked_qty: number }) => a + r.unchecked_qty, 0))}
          </div>
        </div>
      )}

      {tab === 'aging' && (
        <div className="rounded-xl border bg-white">
          <div className="flex gap-2 p-2 text-xs">
            {['unchecked', 'checked', 'ready'].map(s => (
              <button key={s} type="button" className={stage === s ? 'font-semibold' : ''} onClick={() => { setStage(s); setDrill(null) }}>
                {s === 'ready' ? 'Ready to cut' : s[0].toUpperCase() + s.slice(1)}
              </button>
            ))}
            <span className="ml-auto text-gray-500">Total {n(aging.data?.total_qty)}</span>
          </div>
          <Table
            columns={[
              { key: 'bucket', label: 'Age' },
              { key: 'qty', label: 'Quantity', num: true, drill: true },
              { key: 'fabrics', label: 'Lines', num: true },
            ]}
            rows={aging.data?.buckets || []}
            onCell={(row) => {
              const lines = ((aging.data?.lines || []) as Record<string, unknown>[]).filter(l => l.bucket === row.bucket)
              setDrillTitle(`${stage} · ${row.bucket}`)
              setDrill(lines)
            }}
          />
        </div>
      )}

      {tab === 'printing' && (
        <div className="rounded-xl border bg-white">
          <div className="px-3 py-2 text-[11px] text-gray-500 flex flex-wrap gap-3">
            <span>Jobs {n(printing.data?.totals?.job_orders)}</span>
            <span>Issue Pending {n(printing.data?.totals?.issue_pending)}</span>
            <span>Partially Issued {n(printing.data?.totals?.partially_issued)}</span>
            <span>Issued to Processor {n(printing.data?.totals?.under_processing)}</span>
            <span>Delayed {n(printing.data?.totals?.delayed)}</span>
            <span>Pending days and overdue days are separate columns.</span>
          </div>
          <Table
            columns={[
              { key: 'jwo_number', label: 'Job Order', drill: true },
              { key: 'jwo_date', label: 'Created' },
              { key: 'processor_name', label: 'Processor' },
              { key: 'grey_code', label: 'Grey' },
              { key: 'pcode', label: 'P-Code' },
              { key: 'bom_grey', label: 'BOM grey (MTR)', num: true },
              { key: 'grey_issued', label: 'Grey issued (MTR)', num: true },
              { key: 'grey_for_job', label: 'For this job (MTR)', num: true },
              { key: 'extra_printing', label: 'Extra printing (MTR)', num: true },
              { key: 'advance_grey', label: 'Advance grey (MTR)', num: true },
              { key: 'output_qty', label: 'Expected print (MTR)', num: true },
              { key: 'printed_received', label: 'Printed received', num: true },
              { key: 'printed_pending', label: 'Printed pending', num: true },
              { key: 'issue_date', label: 'Issue date' },
              { key: 'expected_return_date', label: 'Expected' },
              { key: 'pending_days', label: 'Pending days', num: true },
              { key: 'overdue_days', label: 'Overdue days', num: true },
              { key: 'display_status', label: 'Status' },
            ]}
            rows={printing.data?.rows || []}
            onCell={(row) => {
              const lines = ((printing.data?.rows || []) as Record<string, unknown>[]).filter(l => l.jwo_number === row.jwo_number)
              setDrillTitle(String(row.jwo_number))
              setDrill(lines)
            }}
          />
        </div>
      )}

      {tab === 'grey' && (
        <div className="rounded-xl border bg-white">
          <p className="px-3 py-2 text-[11px] text-gray-500">{greyIssue.data?.note}</p>
          <div className="flex gap-2 px-3 pb-2 text-xs">
            <button type="button" className={greyView === 'summary' ? 'font-semibold' : ''} onClick={() => setGreyView('summary')}>Grey code</button>
            <button type="button" className={greyView === 'detail' ? 'font-semibold' : ''} onClick={() => setGreyView('detail')}>Sales Order / P-Code</button>
          </div>
          {greyView === 'summary' ? (
            <Table
              columns={[
                { key: 'grey_code', label: 'Grey', drill: true },
                { key: 'grey_issue_pending', label: 'Issue pending', num: true, drill: true },
                { key: 'inhouse_available', label: 'In-house', num: true },
                { key: 'immediately_issuable', label: 'Issuable now', num: true },
                { key: 'balance_shortage', label: 'Balance pending', num: true },
                { key: 'processor_advance_qty', label: 'Advance grey', num: true },
                { key: 'purchase_requirement', label: 'Purchase', num: true },
              ]}
              rows={greyIssue.data?.summary || []}
              onCell={(row) => {
                const lines = ((greyIssue.data?.rows || []) as Record<string, unknown>[]).filter(l => l.grey_code === row.grey_code)
                setDrillTitle(String(row.grey_code))
                setDrill(lines)
                setGreyView('detail')
              }}
            />
          ) : (
            <Table
              columns={[
                { key: 'so_number', label: 'SO' },
                { key: 'so_date', label: 'SO date' },
                { key: 'pcode', label: 'P-Code' },
                { key: 'grey_code', label: 'Grey' },
                { key: 'printed_required', label: 'Printed req', num: true },
                { key: 'printed_allocated', label: 'Allocated', num: true },
                { key: 'printed_balance', label: 'Printed bal', num: true },
                { key: 'grey_required', label: 'Grey req', num: true },
                { key: 'pr_numbers', label: 'Requisition' },
                { key: 'jwo_numbers', label: 'Job Order no.' },
                { key: 'jo_created', label: 'Job Order' },
                { key: 'grey_issued', label: 'Issued', num: true },
                { key: 'grey_issue_pending', label: 'Pending issue', num: true },
                { key: 'immediately_issuable', label: 'Issuable', num: true },
                { key: 'balance_shortage', label: 'Shortage', num: true },
                { key: 'availability', label: 'Availability' },
                { key: 'pending_days', label: 'Pending days', num: true },
              ]}
              rows={greyIssue.data?.rows || []}
            />
          )}
        </div>
      )}

      {tab === 'rejections' && <FabricRejectionDesk />}

      {tab === 'processors' && (
        <div className="rounded-xl border bg-white">
          <p className="px-3 py-2 text-[11px] text-gray-500">{processors.data?.note}</p>
          <Table
            columns={[
              { key: 'processor_name', label: 'Processor', drill: true },
              { key: 'bom_grey', label: 'BOM grey (MTR)', num: true },
              { key: 'grey_issued', label: 'Grey issued (MTR)', num: true },
              { key: 'allocated_to_jobs', label: 'On current jobs (MTR)', num: true },
              { key: 'extra_printing', label: 'Extra printing (MTR)', num: true },
              { key: 'advance_grey', label: 'Advance grey (MTR)', num: true },
              { key: 'under_processing', label: 'Under process (printed)', num: true },
              { key: 'printed_received', label: 'Received (printed)', num: true },
              { key: 'printed_pending', label: 'Pending receive (printed)', num: true },
              { key: 'open_orders', label: 'Open', num: true },
              { key: 'delayed_orders', label: 'Delayed', num: true },
              { key: 'days_with_processor', label: 'Days', num: true },
            ]}
            rows={processors.data?.rows || []}
            onCell={(row) => {
              const lines = ((processors.data?.lines || []) as Record<string, unknown>[]).filter(l => l.processor_name === row.processor_name)
              setDrillTitle(String(row.processor_name))
              setDrill(lines)
            }}
          />
        </div>
      )}

      {drill && (
        <div className="rounded-xl border bg-white">
          <div className="flex items-center justify-between px-3 py-2 border-b">
            <span className="text-sm font-medium text-[#002B5B]">Detail · {drillTitle}</span>
            <button type="button" className="text-xs" onClick={() => setDrill(null)}>Close</button>
          </div>
          <Table
            columns={(drill[0] ? Object.keys(drill[0]) : []).filter(k => k !== 'processor_advance').slice(0, 18).map(k => ({
              key: k,
              label: k.replace(/_/g, ' '),
              num: typeof drill[0]?.[k] === 'number',
            }))}
            rows={drill}
          />
        </div>
      )}
    </div>
  )
}

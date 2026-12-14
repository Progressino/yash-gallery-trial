import { useEffect, useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import api from '../api/client'
import { useAuth } from '../store/auth'
import SkuImageButton from '../components/SkuImageButton'

type Tab = 'tags' | 'scan' | 'verify' | 'allot' | 'warehouse'

type Group = {
  finishing_jo: string
  source_jo: string
  so_number: string
  sku: string
  size: string
  job_qty: number
  previously_received: number
  scanned: number
  pending: number
}

type Session = {
  id: number
  session_no: string
  status: string
  scanned_by: string
  verified_by: string
  confirmed_by: string
  scanned_qty: number
  groups: Group[]
  lines: { piece_code: string; sku: string; size: string; jo_number: string }[]
  events: { action: string; piece_code: string; user_name: string; detail: string; created_at: string }[]
}

const errText = (e: unknown) => {
  const detail = (e as { response?: { data?: { detail?: string } } })?.response?.data?.detail
  return detail || 'Request failed'
}

export default function PieceTracking() {
  const user = useAuth(s => s.user?.username || '')
  const [tab, setTab] = useState<Tab>('tags')
  const [jo, setJo] = useState('')
  const [scanCode, setScanCode] = useState('')
  const [msg, setMsg] = useState('')
  const [err, setErr] = useState('')
  const scanRef = useRef<HTMLInputElement>(null)
  const qc = useQueryClient()

  const barcodes = useQuery({
    queryKey: ['piece-tags', jo],
    queryFn: async () => (await api.get('/piece-tracking/barcodes', { params: { jo_number: jo } })).data as { piece_code: string; sku: string; size: string; so_number: string; status: string }[],
    enabled: tab === 'tags' && jo.trim().length > 3,
  })
  const openSession = useQuery({
    queryKey: ['piece-session', user],
    queryFn: async () => (await api.get('/piece-tracking/session', { params: { user_name: user } })).data as Session | null,
    enabled: tab === 'scan' && !!user,
  })
  const pendingDocs = useQuery({
    queryKey: ['piece-pending-docs'],
    queryFn: async () => (await api.get('/piece-tracking/sessions', { params: { status: 'Pending Verification' } })).data as Session[],
    enabled: tab === 'verify',
  })
  const verifiedDocs = useQuery({
    queryKey: ['piece-verified-docs'],
    queryFn: async () => (await api.get('/piece-tracking/sessions', { params: { status: 'Verified' } })).data as Session[],
    enabled: tab === 'verify',
  })
  const allotRows = useQuery({
    queryKey: ['piece-allot'],
    queryFn: async () => (await api.get('/piece-tracking/allot/pending')).data as { session_id: number; session_no: string; sku: string; size: string; qty: number }[],
    enabled: tab === 'allot',
  })
  const whDocs = useQuery({
    queryKey: ['piece-wh'],
    queryFn: async () => (await api.get('/piece-tracking/warehouse')).data as {
      doc_no: string; warehouse: string; status: string
      lines: { sku: string; size: string; allotted: number; received: number; pending: number }[]
    }[],
    enabled: tab === 'warehouse',
  })

  useEffect(() => {
    if (tab === 'scan') scanRef.current?.focus()
  }, [tab, openSession.data])

  const flash = (ok: string) => { setErr(''); setMsg(ok) }
  const fail = (e: unknown) => { setMsg(''); setErr(errText(e)) }

  const generate = useMutation({
    mutationFn: async () => (await api.post('/piece-tracking/barcodes/generate', { jo_number: jo.trim(), user_name: user })).data,
    onSuccess: (d: { created: number }) => { flash(`Created ${d.created} piece barcode${d.created === 1 ? '' : 's'}`); qc.invalidateQueries({ queryKey: ['piece-tags', jo] }) },
    onError: fail,
  })
  const scan = useMutation({
    mutationFn: async (code: string) => (await api.post('/piece-tracking/scan', { code, user_name: user })).data,
    onSuccess: () => { setScanCode(''); flash('Scanned'); qc.invalidateQueries({ queryKey: ['piece-session', user] }); scanRef.current?.focus() },
    onError: e => { fail(e); setScanCode(''); scanRef.current?.focus() },
  })
  const sessionAct = useMutation({
    mutationFn: async (p: { url: string; body: object }) => (await api.post(p.url, p.body)).data,
    onSuccess: () => {
      flash('Saved')
      qc.invalidateQueries({ queryKey: ['piece-session'] })
      qc.invalidateQueries({ queryKey: ['piece-pending-docs'] })
      qc.invalidateQueries({ queryKey: ['piece-verified-docs'] })
      qc.invalidateQueries({ queryKey: ['piece-allot'] })
    },
    onError: fail,
  })

  const sess = openSession.data

  return (
    <div className="p-4 space-y-3 max-w-5xl">
      <div>
        <h1 className="text-lg font-semibold text-[#002B5B]">Finishing, barcodes and warehouse</h1>
        <p className="text-xs text-gray-500">Signed in as {user || '—'}. Each barcode is one garment and stays with that piece through finishing and the warehouse.</p>
      </div>
      <div className="flex flex-wrap gap-1">
        {([
          ['tags', 'Piece tags'],
          ['scan', 'Finishing scan'],
          ['verify', 'Verify & confirm'],
          ['allot', 'Warehouse allotment'],
          ['warehouse', 'Warehouse receiving'],
        ] as [Tab, string][]).map(([id, label]) => (
          <button key={id} type="button" onClick={() => { setTab(id); setErr(''); setMsg('') }}
            className={`text-xs px-3 py-1.5 rounded-lg border ${tab === id ? 'bg-[#002B5B] text-white' : 'bg-white'}`}>{label}</button>
        ))}
      </div>
      {msg && <p className="text-xs text-green-700">{msg}</p>}
      {err && <p className="text-xs text-red-700">{err}</p>}

      {tab === 'tags' && (
        <div className="bg-white border rounded-xl p-3 space-y-2">
          <p className="text-xs text-gray-500">Generate one barcode per planned piece on the Job Order, then print the tags. The barcode carries the Sales Order, Job Order, SKU and size.</p>
          <div className="flex gap-2">
            <input value={jo} onChange={e => setJo(e.target.value)} placeholder="Job Order number" className="border rounded px-2 py-1 text-sm" />
            <button type="button" disabled={generate.isPending} onClick={() => generate.mutate()} className="text-sm px-3 py-1 rounded bg-[#002B5B] text-white">Generate</button>
            <button type="button" disabled={!jo.trim()} onClick={() => window.open(`/api/piece-tracking/barcodes/print?jo_number=${encodeURIComponent(jo.trim())}`, '_blank')} className="text-sm px-3 py-1 rounded border">Print tags</button>
          </div>
          <ul className="text-xs space-y-1">
            {(barcodes.data || []).slice(0, 30).map(p => (
              <li key={p.piece_code} className="flex items-center gap-2">
                <span className="font-mono">{p.piece_code}</span>
                <span>{p.sku} {p.size}</span>
                <span className="text-gray-400">{p.status}</span>
                <SkuImageButton code={p.sku} />
              </li>
            ))}
            {(barcodes.data || []).length > 30 && <li className="text-gray-400">Showing 30 of {barcodes.data?.length}. Print tags for the full set.</li>}
          </ul>
        </div>
      )}

      {tab === 'scan' && (
        <div className="bg-white border rounded-xl p-3 space-y-2">
          <p className="text-xs text-gray-500">Scan each garment. Do not pick a Job Order — the barcode identifies it. Several Job Orders can be scanned in this same session. Each scan is saved immediately, so the count is still here if scanning stops.</p>
          <input
            ref={scanRef}
            value={scanCode}
            onChange={e => setScanCode(e.target.value)}
            onKeyDown={e => { if (e.key === 'Enter' && scanCode.trim()) scan.mutate(scanCode.trim()) }}
            placeholder="Scan piece barcode and press Enter"
            className="border rounded px-2 py-2 text-sm w-full"
          />
          {sess && (
            <>
              <p className="text-xs">Document <b>{sess.session_no}</b> · counted by {sess.scanned_by} · {sess.scanned_qty} pieces · {sess.status}</p>
              <table className="w-full text-xs">
                <thead><tr className="text-left text-gray-500">
                  <th>Finishing JO</th><th>SKU</th><th>Job qty</th><th>Already received</th><th>This scan</th><th>Still pending</th>
                </tr></thead>
                <tbody>
                  {sess.groups.map(g => (
                    <tr key={`${g.finishing_jo}-${g.sku}`}>
                      <td>{g.finishing_jo || g.source_jo}</td>
                      <td className="flex items-center gap-1">{g.sku} {g.size}<SkuImageButton code={g.sku} /></td>
                      <td>{g.job_qty}</td><td>{g.previously_received}</td><td>{g.scanned}</td><td>{g.pending}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <div className="flex gap-2">
                <button type="button" className="text-xs border rounded px-2 py-1" onClick={() => {
                  const code = window.prompt('Piece barcode to remove')
                  const reason = code ? window.prompt('Reason for the correction') : ''
                  if (code && reason) sessionAct.mutate({ url: '/piece-tracking/session/remove', body: { session_id: sess.id, piece_code: code, user_name: user, reason } })
                }}>Remove a piece</button>
                <button type="button" className="text-xs px-2 py-1 rounded bg-[#002B5B] text-white" onClick={() => sessionAct.mutate({ url: '/piece-tracking/session/submit', body: { session_id: sess.id, user_name: user } })}>Submit for verification</button>
                <button type="button" className="text-xs border rounded px-2 py-1" onClick={() => window.open(`/api/piece-tracking/sessions/${sess.id}/invoice`, '_blank')}>Digital invoice</button>
              </div>
            </>
          )}
        </div>
      )}

      {tab === 'verify' && (
        <div className="space-y-2">
          <p className="text-xs text-gray-500">The count stays pending until a different person verifies it and then confirms. Only confirmation posts the receiving on the Finishing Job Orders. Finished-goods stock does not change here.</p>
          {[...(pendingDocs.data || []), ...(verifiedDocs.data || [])].map(doc => (
            <div key={doc.id} className="bg-white border rounded-xl p-3 text-xs space-y-1">
              <p><b>{doc.session_no}</b> · {doc.status} · counted by {doc.scanned_by} · {doc.scanned_qty} pcs</p>
              {doc.groups.map(g => (
                <p key={`${g.finishing_jo}-${g.sku}`} className="flex items-center gap-1">
                  {g.finishing_jo} · {g.so_number} · {g.sku} {g.size} · scanned {g.scanned}
                  <SkuImageButton code={g.sku} />
                </p>
              ))}
              <div className="flex gap-2">
                {doc.status === 'Pending Verification' && (
                  <button type="button" className="border rounded px-2 py-1" onClick={() => sessionAct.mutate({ url: '/piece-tracking/session/verify', body: { session_id: doc.id, user_name: user } })}>Verify</button>
                )}
                {doc.status === 'Verified' && (
                  <button type="button" className="px-2 py-1 rounded bg-[#002B5B] text-white" onClick={() => sessionAct.mutate({ url: '/piece-tracking/session/confirm', body: { session_id: doc.id, user_name: user } })}>Confirm receiving</button>
                )}
                <button type="button" className="border rounded px-2 py-1" onClick={() => window.open(`/api/piece-tracking/sessions/${doc.id}/invoice`, '_blank')}>Invoice</button>
              </div>
            </div>
          ))}
          {(pendingDocs.data || []).length + (verifiedDocs.data || []).length === 0 && <p className="text-xs text-gray-400">Nothing is waiting.</p>}
        </div>
      )}

      {tab === 'allot' && <AllotPanel rows={allotRows.data || []} user={user} onDone={() => { flash('Allotment sent to the warehouses'); qc.invalidateQueries({ queryKey: ['piece-allot'] }) }} onError={fail} />}

      {tab === 'warehouse' && (
        <div className="space-y-2">
          <p className="text-xs text-gray-500">Finished-goods stock increases only for the quantity this warehouse confirms. A short quantity stays pending until it is received or sent back for allotment.</p>
          {(whDocs.data || []).filter(d => d.status !== 'Confirmed').map(doc => (
            <WarehouseCard key={doc.doc_no} doc={doc} user={user} onDone={() => { flash(`Updated ${doc.doc_no}`); qc.invalidateQueries({ queryKey: ['piece-wh'] }) }} onError={fail} />
          ))}
          {(whDocs.data || []).filter(d => d.status !== 'Confirmed').length === 0 && <p className="text-xs text-gray-400">No pending warehouse receiving.</p>}
        </div>
      )}
    </div>
  )
}

function AllotPanel({ rows, user, onDone, onError }: {
  rows: { session_id: number; session_no: string; sku: string; size: string; qty: number }[]
  user: string
  onDone: () => void
  onError: (e: unknown) => void
}) {
  const [vdn, setVdn] = useState<Record<string, number>>({})
  const [tat, setTat] = useState<Record<string, number>>({})
  const [hint, setHint] = useState('')
  const key = (r: { session_id: number; sku: string; size: string }) => `${r.session_id}|${r.sku}|${r.size}`
  const save = useMutation({
    mutationFn: async (sessionId: number) => {
      const mine = rows.filter(r => r.session_id === sessionId)
      const splits = mine.flatMap(r => {
        const k = key(r)
        return [
          { sku: r.sku, size: r.size, warehouse: 'VDN', qty: Number(vdn[k] || 0) },
          { sku: r.sku, size: r.size, warehouse: 'Tatiawas', qty: Number(tat[k] || 0) },
        ].filter(s => s.qty > 0)
      })
      return (await api.post('/piece-tracking/allot', { session_id: sessionId, user_name: user, splits })).data
    },
    onSuccess: onDone,
    onError,
  })
  const sessions = [...new Set(rows.map(r => r.session_id))]
  if (!rows.length) return <p className="text-xs text-gray-400">No finished pieces are waiting for a warehouse.</p>
  return (
    <div className="space-y-3">
      <p className="text-xs text-gray-500">Split each SKU between VDN and Tatiawas. The suggestion is not posted until you send the allotment. A new style with no sales in 90 days is suggested entirely for VDN.</p>
      {hint && <p className="text-xs text-gray-600">{hint}</p>}
      {sessions.map(id => {
        const mine = rows.filter(r => r.session_id === id)
        return (
          <div key={id} className="bg-white border rounded-xl p-3 text-xs space-y-2">
            <p className="font-semibold">{mine[0].session_no}</p>
            {mine.map(r => {
              const k = key(r)
              return (
                <div key={k} className="flex flex-wrap items-center gap-2">
                  <span className="w-40">{r.sku} {r.size} · {r.qty} pcs</span>
                  <SkuImageButton code={r.sku} />
                  <label>VDN <input type="number" className="border rounded w-16 px-1" value={vdn[k] ?? ''} onChange={e => setVdn(s => ({ ...s, [k]: Number(e.target.value) }))} /></label>
                  <label>Tatiawas <input type="number" className="border rounded w-16 px-1" value={tat[k] ?? ''} onChange={e => setTat(s => ({ ...s, [k]: Number(e.target.value) }))} /></label>
                  <button type="button" className="border rounded px-2 py-1" onClick={async () => {
                    try {
                      const { data } = await api.get('/piece-tracking/allot/suggest', { params: { sku: r.sku, qty: r.qty } })
                      setVdn(s => ({ ...s, [k]: data.suggested.VDN }))
                      setTat(s => ({ ...s, [k]: data.suggested.Tatiawas }))
                      setHint(data.reason)
                    } catch (e) { onError(e) }
                  }}>Suggest</button>
                </div>
              )
            })}
            <button type="button" disabled={save.isPending} onClick={() => save.mutate(id)} className="px-2 py-1 rounded bg-[#002B5B] text-white">Send to warehouses</button>
          </div>
        )
      })}
    </div>
  )
}

function WarehouseCard({ doc, user, onDone, onError }: {
  doc: { doc_no: string; warehouse: string; status: string; lines: { sku: string; size: string; allotted: number; received: number; pending: number }[] }
  user: string
  onDone: () => void
  onError: (e: unknown) => void
}) {
  const [qty, setQty] = useState<Record<string, number>>({})
  const receive = useMutation({
    mutationFn: async (short: boolean) => (await api.post('/piece-tracking/warehouse/receive', {
      doc_no: doc.doc_no,
      user_name: user,
      short_close: short,
      lines: doc.lines.map(l => ({ sku: l.sku, size: l.size, qty: Number(qty[`${l.sku}|${l.size}`] ?? l.pending) })),
    })).data,
    onSuccess: onDone,
    onError,
  })
  return (
    <div className="bg-white border rounded-xl p-3 text-xs space-y-2">
      <p><b>{doc.doc_no}</b> · {doc.warehouse} · {doc.status}</p>
      {doc.lines.map(l => (
        <div key={`${l.sku}|${l.size}`} className="flex flex-wrap items-center gap-2">
          <span className="w-44">{l.sku} {l.size}</span>
          <SkuImageButton code={l.sku} />
          <span>Allotted {l.allotted} · received {l.received} · pending {l.pending}</span>
          <input type="number" className="border rounded w-16 px-1" placeholder={String(l.pending)}
            value={qty[`${l.sku}|${l.size}`] ?? ''}
            onChange={e => setQty(s => ({ ...s, [`${l.sku}|${l.size}`]: Number(e.target.value) }))} />
        </div>
      ))}
      <div className="flex gap-2">
        <button type="button" className="px-2 py-1 rounded bg-[#002B5B] text-white" onClick={() => receive.mutate(false)}>Confirm received</button>
        <button type="button" className="border rounded px-2 py-1" onClick={() => receive.mutate(true)}>Confirm and return the balance</button>
      </div>
    </div>
  )
}

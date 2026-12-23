import { useCallback, useEffect, useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import api from '../api/client'
import { useAuth } from '../store/auth'
import SkuImageButton from '../components/SkuImageButton'

type Tab = 'tags' | 'scan' | 'verify' | 'allot' | 'warehouse' | 'inventory'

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

type PieceLine = { piece_code: string; sku: string; size: string; jo_number: string }

type Session = {
  id: number
  session_no: string
  status: string
  scanned_by: string
  verified_by: string
  confirmed_by: string
  scanned_qty: number
  groups: Group[]
  lines?: PieceLine[]
  events?: { action: string; piece_code: string; user_name: string; detail: string; created_at: string }[]
  last_piece?: PieceLine
}

type AllotBoard = {
  sessions: {
    session_id: number
    session_no: string
    remaining: number
    allotted: { VDN: number; Tatiawas: number }
    lines: { session_id: number; session_no: string; sku: string; size: string; qty: number }[]
  }[]
  totals: { remaining: number; allotted: { VDN: number; Tatiawas: number } }
}

type Inventory = {
  warehouses: Record<string, { sku: string; size: string; qty: number }[]>
  combined: { sku: string; size: string; qty: number; VDN: number; Tatiawas: number }[]
  totals: { VDN: number; Tatiawas: number; combined: number }
}

const errText = (e: unknown) => {
  const detail = (e as { response?: { data?: { detail?: string } } })?.response?.data?.detail
  return detail || 'Request failed'
}

function beep(ok: boolean) {
  try {
    const ctx = new AudioContext()
    const osc = ctx.createOscillator()
    const gain = ctx.createGain()
    osc.type = 'sine'
    osc.frequency.value = ok ? 920 : 180
    gain.gain.value = 0.08
    osc.connect(gain)
    gain.connect(ctx.destination)
    osc.start()
    osc.stop(ctx.currentTime + (ok ? 0.09 : 0.28))
    osc.onended = () => { void ctx.close() }
  } catch {
    /* speakers may be blocked until the first tap */
  }
}

export default function PieceTracking() {
  const user = useAuth(s => s.user?.username || '')
  const [tab, setTab] = useState<Tab>('tags')
  const [jo, setJo] = useState('')
  const [scanCode, setScanCode] = useState('')
  const [msg, setMsg] = useState('')
  const [err, setErr] = useState('')
  const [tone, setTone] = useState<'ok' | 'bad' | ''>('')
  const [removeCode, setRemoveCode] = useState('')
  const [removeReason, setRemoveReason] = useState('')
  const [showCamera, setShowCamera] = useState(false)
  const [cameraError, setCameraError] = useState('')
  const scanRef = useRef<HTMLInputElement>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const detectingRef = useRef(false)
  const wedgeRef = useRef({ buf: '', last: 0, timer: 0 })
  const busyRef = useRef(false)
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
  const allotBoard = useQuery({
    queryKey: ['piece-allot'],
    queryFn: async () => (await api.get('/piece-tracking/allot/board')).data as AllotBoard,
    enabled: tab === 'allot',
  })
  const whDocs = useQuery({
    queryKey: ['piece-wh'],
    queryFn: async () => (await api.get('/piece-tracking/warehouse', { params: { status: 'Open' } })).data as {
      doc_no: string; warehouse: string; status: string
      lines: { sku: string; size: string; allotted: number; received: number; pending: number }[]
    }[],
    enabled: tab === 'warehouse',
  })
  const inventory = useQuery({
    queryKey: ['piece-inventory'],
    queryFn: async () => (await api.get('/piece-tracking/inventory')).data as Inventory,
    enabled: tab === 'inventory',
  })

  const flash = (ok: string) => { setErr(''); setMsg(ok); setTone('ok') }
  const fail = (e: unknown) => { setMsg(''); setErr(errText(e)); setTone('bad'); beep(false) }

  const generate = useMutation({
    mutationFn: async () => (await api.post('/piece-tracking/barcodes/generate', { jo_number: jo.trim(), user_name: user })).data,
    onSuccess: (d: { created: number }) => { flash(`Created ${d.created} piece barcode${d.created === 1 ? '' : 's'}`); qc.invalidateQueries({ queryKey: ['piece-tags', jo] }) },
    onError: fail,
  })
  const scan = useMutation({
    mutationFn: async (code: string) => (await api.post('/piece-tracking/scan', { code, user_name: user })).data as Session,
    onSuccess: (data) => {
      setScanCode('')
      const piece = data.last_piece
      flash(piece ? `Scanned ${piece.piece_code} · ${piece.sku} ${piece.size}` : 'Scanned')
      beep(true)
      qc.setQueryData(['piece-session', user], (prev: Session | null | undefined) => ({
        ...(prev || data),
        ...data,
        lines: piece
          ? [...(prev?.lines || []).filter(l => l.piece_code !== piece.piece_code), piece]
          : (prev?.lines || []),
        events: prev?.events,
      }))
      scanRef.current?.focus()
    },
    onError: e => { fail(e); setScanCode(''); scanRef.current?.focus() },
    onSettled: () => { busyRef.current = false },
  })
  const submitScan = useCallback((raw: string) => {
    const code = raw.trim()
    if (!code || busyRef.current || !user) return
    busyRef.current = true
    scan.mutate(code)
  }, [scan, user])
  const sessionAct = useMutation({
    mutationFn: async (p: { url: string; body: object }) => (await api.post(p.url, p.body)).data,
    onSuccess: () => {
      flash('Saved')
      setRemoveCode('')
      setRemoveReason('')
      qc.invalidateQueries({ queryKey: ['piece-session'] })
      qc.invalidateQueries({ queryKey: ['piece-pending-docs'] })
      qc.invalidateQueries({ queryKey: ['piece-verified-docs'] })
      qc.invalidateQueries({ queryKey: ['piece-allot'] })
    },
    onError: fail,
  })

  const closeCamera = useCallback(() => {
    detectingRef.current = false
    streamRef.current?.getTracks().forEach(t => t.stop())
    streamRef.current = null
    setShowCamera(false)
  }, [])

  const startDetecting = useCallback(() => {
    detectingRef.current = true
    const tick = async () => {
      if (!detectingRef.current || !videoRef.current) return
      try {
        let value = ''
        if ('BarcodeDetector' in window) {
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          const detector = new (window as any).BarcodeDetector({
            formats: ['qr_code', 'code_128', 'code_39', 'ean_13', 'ean_8'],
          })
          const codes = await detector.detect(videoRef.current)
          if (codes.length > 0) value = String(codes[0].rawValue || '')
        } else {
          const { BrowserMultiFormatReader } = await import('@zxing/browser')
          const reader = new BrowserMultiFormatReader()
          const result = await reader.decodeOnceFromVideoElement(videoRef.current)
          value = result.getText()
        }
        if (value) {
          closeCamera()
          submitScan(value)
          return
        }
      } catch {
        /* keep scanning */
      }
      if (detectingRef.current) window.setTimeout(tick, 180)
    }
    void tick()
  }, [closeCamera, submitScan])

  const openCamera = useCallback(async () => {
    setCameraError('')
    setShowCamera(true)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } },
      })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play()
      }
      startDetecting()
    } catch {
      setCameraError('Camera could not be opened. Allow camera access, or type the barcode.')
    }
  }, [startDetecting])

  useEffect(() => {
    if (tab === 'scan') scanRef.current?.focus()
    return () => { if (tab === 'scan') closeCamera() }
  }, [tab, closeCamera])

  useEffect(() => {
    if (tab !== 'scan') return
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      const typingManual = target === scanRef.current
      const now = Date.now()
      const wedge = wedgeRef.current
      if (e.key === 'Enter') {
        const code = (typingManual ? (scanRef.current?.value || '') : wedge.buf).trim()
        if (code) {
          e.preventDefault()
          wedge.buf = ''
          submitScan(code)
        }
        return
      }
      if (e.key.length !== 1 || e.ctrlKey || e.metaKey || e.altKey) return
      const gap = now - wedge.last
      wedge.last = now
      if (gap > 70) wedge.buf = ''
      wedge.buf += e.key
      window.clearTimeout(wedge.timer)
      if (!typingManual && wedge.buf.length >= 6 && gap < 45) {
        wedge.timer = window.setTimeout(() => {
          const code = wedgeRef.current.buf.trim()
          wedgeRef.current.buf = ''
          if (code) submitScan(code)
        }, 80)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [tab, submitScan])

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
          ['inventory', 'Finished goods'],
        ] as [Tab, string][]).map(([id, label]) => (
          <button key={id} type="button" onClick={() => { setTab(id); setErr(''); setMsg(''); setTone('') }}
            className={`text-xs px-3 py-1.5 rounded-lg border ${tab === id ? 'bg-[#002B5B] text-white' : 'bg-white'}`}>{label}</button>
        ))}
      </div>
      {(msg || err) && (
        <p className={`text-sm font-medium rounded-lg px-3 py-2 ${tone === 'bad' || err ? 'bg-red-50 text-red-800' : 'bg-green-50 text-green-800'}`}>
          {err || msg}
        </p>
      )}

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
          <p className="text-xs text-gray-500">Scan with the phone camera or a USB / Bluetooth scanner. The piece is identified as soon as the barcode is read. Manual entry stays available if a tag cannot be read.</p>
          <div className="flex flex-wrap gap-2">
            <button type="button" onClick={() => void openCamera()} className="text-sm px-3 py-2 rounded bg-[#002B5B] text-white">Scan Barcode</button>
            <input
              ref={scanRef}
              value={scanCode}
              onChange={e => setScanCode(e.target.value)}
              placeholder="Or type the barcode"
              className="border rounded px-2 py-2 text-sm flex-1 min-w-[180px]"
            />
            <button type="button" disabled={!scanCode.trim() || scan.isPending} onClick={() => submitScan(scanCode)} className="text-sm px-3 py-2 rounded border">Add</button>
          </div>
          {showCamera && (
            <div className="border rounded-lg p-2 space-y-2">
              <video ref={videoRef} className="w-full max-h-64 bg-black rounded" muted playsInline />
              {cameraError && <p className="text-xs text-red-700">{cameraError}</p>}
              <button type="button" className="text-xs border rounded px-2 py-1" onClick={closeCamera}>Close camera</button>
            </div>
          )}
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
              <div className="border rounded-lg p-2 space-y-2">
                <p className="text-xs font-medium text-gray-600">Correct this count before verification</p>
                <div className="flex flex-wrap gap-2">
                  <input value={removeCode} onChange={e => setRemoveCode(e.target.value)} placeholder="Piece barcode to remove" className="border rounded px-2 py-1 text-xs" />
                  <input value={removeReason} onChange={e => setRemoveReason(e.target.value)} placeholder="Reason" className="border rounded px-2 py-1 text-xs flex-1" />
                  <button type="button" className="text-xs border rounded px-2 py-1" disabled={!removeCode.trim() || !removeReason.trim()} onClick={() => sessionAct.mutate({ url: '/piece-tracking/session/remove', body: { session_id: sess.id, piece_code: removeCode, user_name: user, reason: removeReason } })}>Remove piece</button>
                </div>
                <p className="text-xs text-gray-500">To add a missed piece, scan it again. Removed pieces stay in the history with the reason, name and time.</p>
                <ul className="text-xs max-h-32 overflow-auto space-y-0.5">
                  {(sess.lines || []).slice(-40).map(l => (
                    <li key={l.piece_code} className="font-mono">{l.piece_code} · {l.sku} {l.size}</li>
                  ))}
                </ul>
                {(sess.events || []).filter(ev => ev.action === 'removed' || ev.action === 'returned').length > 0 && (
                  <ul className="text-xs text-gray-500 space-y-0.5">
                    {(sess.events || []).filter(ev => ev.action === 'removed' || ev.action === 'returned').map((ev, i) => (
                      <li key={`${ev.created_at}-${i}`}>{ev.created_at} IST · {ev.user_name} · {ev.action} {ev.piece_code} · {ev.detail}</li>
                    ))}
                  </ul>
                )}
              </div>
              <div className="flex gap-2">
                <button type="button" className="text-xs px-2 py-1 rounded bg-[#002B5B] text-white" onClick={() => sessionAct.mutate({ url: '/piece-tracking/session/submit', body: { session_id: sess.id, user_name: user } })}>Submit for verification</button>
                <button type="button" className="text-xs border rounded px-2 py-1" onClick={() => window.open(`/api/piece-tracking/sessions/${sess.id}/invoice`, '_blank')}>Digital invoice</button>
              </div>
            </>
          )}
        </div>
      )}

      {tab === 'verify' && (
        <div className="space-y-2">
          <p className="text-xs text-gray-500">Check the SKU and size totals, then verify and confirm the whole document. Individual line verification is not required. If the physical count differs, return the document for correction.</p>
          {[...(pendingDocs.data || []), ...(verifiedDocs.data || [])].map(doc => (
            <VerifyCard key={doc.id} doc={doc} user={user} onAct={(url, body) => sessionAct.mutate({ url, body })} />
          ))}
          {(pendingDocs.data || []).length + (verifiedDocs.data || []).length === 0 && <p className="text-xs text-gray-400">Nothing is waiting.</p>}
        </div>
      )}

      {tab === 'allot' && <AllotPanel board={allotBoard.data} user={user} onDone={() => { flash('Allotment sent to the warehouses'); qc.invalidateQueries({ queryKey: ['piece-allot'] }) }} onError={fail} />}

      {tab === 'warehouse' && (
        <div className="space-y-2">
          <p className="text-xs text-gray-500">Warehouse receiving is a physical quantity check and approval. Barcode scanning is not required here. Finished-goods stock increases only for the quantity this warehouse confirms.</p>
          {(whDocs.data || []).map(doc => (
            <WarehouseCard key={doc.doc_no} doc={doc} user={user} onDone={() => { flash(`Updated ${doc.doc_no}`); qc.invalidateQueries({ queryKey: ['piece-wh'] }); qc.invalidateQueries({ queryKey: ['piece-inventory'] }) }} onError={fail} />
          ))}
          {(whDocs.data || []).length === 0 && <p className="text-xs text-gray-400">No pending warehouse receiving.</p>}
        </div>
      )}

      {tab === 'inventory' && <InventoryPanel data={inventory.data} />}
    </div>
  )
}

function VerifyCard({ doc, user, onAct }: {
  doc: Session
  user: string
  onAct: (url: string, body: object) => void
}) {
  const [reason, setReason] = useState('')
  return (
    <div className="bg-white border rounded-xl p-3 text-xs space-y-1">
      <p><b>{doc.session_no}</b> · {doc.status} · counted by {doc.scanned_by} · {doc.scanned_qty} pcs</p>
      {doc.groups.map(g => (
        <p key={`${g.finishing_jo}-${g.sku}`} className="flex items-center gap-1">
          {g.finishing_jo} · {g.so_number} · {g.sku} {g.size} · scanned {g.scanned}
          <SkuImageButton code={g.sku} />
        </p>
      ))}
      <div className="flex flex-wrap gap-2 items-center">
        {doc.status === 'Pending Verification' && (
          <button type="button" className="border rounded px-2 py-1" onClick={() => onAct('/piece-tracking/session/verify', { session_id: doc.id, user_name: user })}>Verify document</button>
        )}
        {doc.status === 'Verified' && (
          <button type="button" className="px-2 py-1 rounded bg-[#002B5B] text-white" onClick={() => onAct('/piece-tracking/session/confirm', { session_id: doc.id, user_name: user })}>Confirm receiving</button>
        )}
        <input value={reason} onChange={e => setReason(e.target.value)} placeholder="Reason to return" className="border rounded px-2 py-1" />
        <button type="button" className="border rounded px-2 py-1" disabled={!reason.trim()} onClick={() => onAct('/piece-tracking/session/return', { session_id: doc.id, user_name: user, reason })}>Return for correction</button>
        <button type="button" className="border rounded px-2 py-1" onClick={() => window.open(`/api/piece-tracking/sessions/${doc.id}/invoice`, '_blank')}>Invoice</button>
      </div>
    </div>
  )
}

function AllotPanel({ board, user, onDone, onError }: {
  board?: AllotBoard
  user: string
  onDone: () => void
  onError: (e: unknown) => void
}) {
  const [vdn, setVdn] = useState<Record<string, number>>({})
  const [tat, setTat] = useState<Record<string, number>>({})
  const [hint, setHint] = useState('')
  const rows = board?.sessions.flatMap(s => s.lines) || []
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
  if (!board || board.sessions.length === 0) return <p className="text-xs text-gray-400">No finished pieces are waiting for a warehouse.</p>
  return (
    <div className="space-y-3">
      <p className="text-xs text-gray-500">Split each SKU between VDN and Tatiawas. Automatic allotment suggestions will be added later. Until then, enter the quantities and send the allotment.</p>
      <p className="text-xs">
        Remaining unallotted <b>{board.totals.remaining}</b> pcs
        · VDN allotted <b>{board.totals.allotted.VDN}</b>
        · Tatiawas allotted <b>{board.totals.allotted.Tatiawas}</b>
      </p>
      {hint && <p className="text-xs text-gray-600">{hint}</p>}
      {board.sessions.map(sess => (
        <div key={sess.session_id} className="bg-white border rounded-xl p-3 text-xs space-y-2">
          <p className="font-semibold">{sess.session_no} · remaining {sess.remaining} · VDN {sess.allotted.VDN} · Tatiawas {sess.allotted.Tatiawas}</p>
          {sess.lines.map(r => {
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
          <button type="button" disabled={save.isPending} onClick={() => save.mutate(sess.session_id)} className="px-2 py-1 rounded bg-[#002B5B] text-white">Send to warehouses</button>
        </div>
      ))}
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

function InventoryPanel({ data }: { data?: Inventory }) {
  const [view, setView] = useState<'VDN' | 'Tatiawas' | 'combined'>('combined')
  if (!data) return <p className="text-xs text-gray-400">Loading finished goods…</p>
  const rows = view === 'combined' ? data.combined : data.warehouses[view] || []
  return (
    <div className="bg-white border rounded-xl p-3 space-y-2">
      <p className="text-xs text-gray-500">Finished goods appear here after the warehouse confirms receiving. Choose VDN, Tatiawas, or both warehouses together.</p>
      <div className="flex gap-1">
        {(['VDN', 'Tatiawas', 'combined'] as const).map(id => (
          <button key={id} type="button" onClick={() => setView(id)} className={`text-xs px-2 py-1 rounded border ${view === id ? 'bg-[#002B5B] text-white' : ''}`}>
            {id === 'combined' ? 'Both warehouses' : id}
          </button>
        ))}
      </div>
      <p className="text-xs">VDN {data.totals.VDN} pcs · Tatiawas {data.totals.Tatiawas} pcs · Combined {data.totals.combined} pcs</p>
      <table className="w-full text-xs">
        <thead><tr className="text-left text-gray-500"><th>SKU</th><th>Size</th><th>Qty</th>{view === 'combined' && <><th>VDN</th><th>Tatiawas</th></>}</tr></thead>
        <tbody>
          {rows.map(r => (
            <tr key={`${r.sku}-${r.size}`} className="border-t">
              <td className="py-1">{r.sku}</td>
              <td>{r.size || '—'}</td>
              <td>{r.qty}</td>
              {view === 'combined' && <><td>{(r as { VDN?: number }).VDN || 0}</td><td>{(r as { Tatiawas?: number }).Tatiawas || 0}</td></>}
            </tr>
          ))}
        </tbody>
      </table>
      {rows.length === 0 && <p className="text-xs text-gray-400">No finished goods have been confirmed in this view yet.</p>}
    </div>
  )
}

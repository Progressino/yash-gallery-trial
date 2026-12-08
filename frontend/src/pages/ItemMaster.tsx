import { useEffect, useMemo, useRef, useState, useCallback } from 'react'
import { useQuery, useMutation, useQueryClient, keepPreviousData } from '@tanstack/react-query'
import api from '../api/client'
import { useTrackTab } from '../lib/usageTracker'
import { mayAccessErpAdmin, useAuth } from '../store/auth'
import SetBomPanel, { parentStyleKeyFromSku } from '../components/SetBomPanel'
import { itemImageUrl } from '../lib/itemImage'

// ── Types ─────────────────────────────────────────────────────────────────────
interface ItemType    { id: number; name: string; code: string }
interface SizeGroup   { id: number; name: string; sizes: string[] }
interface RoutingStep { id: number; name: string; description: string; sort_order: number }
interface Merchant    { id: number; merchant_code: string; merchant_name: string }
interface ItemStats {
  total_items: number; total_boms: number; certified_boms: number
  by_type: { name: string; code: string; cnt: number }[]
}
interface AllBOM {
  id: number; item_id: number; item_code: string; item_name: string
  bom_name: string; applies_to: string; line_count: number
  is_certified: number; lines_total: number; grand_total: number
  cmt_cost: number; other_cost: number; created_at: string
}
interface Buyer       { id: number; buyer_code: string; buyer_name: string }
interface PackagingLine {
  id: number; item_id: number; buyer_id: number; packaging_item_id: number
  pkg_item_code: string; pkg_item_name: string; pkg_item_type: string
  quantity: number; unit: string; remarks: string
}

interface Item {
  id: number; item_code: string; item_name: string
  item_type_id: number; item_type_name: string; item_type_code: string
  hsn_code: string; season: string; merchant_code: string
  selling_price: number; purchase_price: number
  parent_id: number | null; size_label: string; launch_date: string
  uom: string; variant_count: number; created_at: string
  alias: string; gst_applicability: string; type_of_supply: string; gst_rate: number
  procurement_type?: string
  has_image?: boolean
  image_url?: string
  image_updated_at?: string
}
interface ItemDetail extends Item {
  variants: { id: number; item_code: string; size_label: string }[]
  routing:  { id: number; name: string; sort_order: number }[]
}
interface BOMHeader {
  id: number; item_id: number; bom_name: string; applies_to: string
  is_default: number; line_count: number; created_at: string
  is_certified: number; certified_by: string; certified_at: string
}
interface BOMLine {
  id: number; bom_id: number; component_item_id: number | null
  component_name: string; component_type: string
  quantity: number; unit: string; rate: number
  process_id: number | null; process_name: string | null
  shrinkage_pct: number; wastage_pct: number; remarks: string
}
interface BOMDetail extends BOMHeader { lines: BOMLine[]; cmt_cost: number; other_cost: number }

// ── Constants ─────────────────────────────────────────────────────────────────
const COMPONENT_TYPES = ['FG', 'SFG', 'RM', 'GF', 'ACC', 'PKG', 'FUEL', 'SVC', 'CMT']
const UNITS = ['PCS', 'MTR', 'KG', 'LTR', 'SET', 'PAIR', 'BOX', 'ROLL']
const fmt  = (n: number) => '₹' + Math.round(n).toLocaleString('en-IN')
const fmtN = (n: number, d = 2) => +n.toFixed(d)

// ── BOM cost helpers ──────────────────────────────────────────────────────────
function netQty(l: BOMLine) { return l.quantity * (1 + l.shrinkage_pct / 100) * (1 + l.wastage_pct / 100) }
function lineAmt(l: BOMLine) { return netQty(l) * l.rate }

// ── Blank form states ─────────────────────────────────────────────────────────
const UOM_OPTIONS = ['PCS', 'MTR', 'KG', 'LTR', 'SET', 'PAIR', 'BOX', 'ROLL']
const PROCUREMENT_TYPES = ['', 'Purchase', 'Make', 'Subcontract']
// 7k+ items with all sizes; render in pages so the table stays responsive.
const ITEM_RENDER_STEP = 300

const blankItem = () => ({
  item_code: '', item_name: '', item_type_id: 1,
  hsn_code: '', season: '', merchant_code: '',
  selling_price: '', purchase_price: '', launch_date: '',
  uom: 'PCS',
  alias: '', gst_applicability: 'Applicable', type_of_supply: 'Goods', gst_rate: '',
  procurement_type: '' as string,
  sizes: [] as string[], custom_size: '',
  routing_step_ids: [] as number[], size_group_id: '',
})
const blankBOMLine = () => ({
  component_name: '', component_type: 'RM', quantity: '1', unit: 'PCS',
  rate: '0', component_item_id: null as number | null,
  process_id: '', shrinkage_pct: '0', wastage_pct: '0', remarks: '',
})

// ── Main Component ────────────────────────────────────────────────────────────
export default function ItemMaster() {
  const qc = useQueryClient()
  const authUser = useAuth(s => s.user)
  const canAdjustStock = mayAccessErpAdmin(authUser)
  const [stockItem, setStockItem] = useState<{ id: number; code: string; name: string } | null>(null)
  const [activeTab, setActiveTab] = useState<'dashboard' | 'items' | 'bom' | 'sets' | 'routing' | 'import' | 'merchants' | 'packaging'>('items')
  useTrackTab(activeTab)

  // ── Meta query ────────────────────────────────────────────────────────────
  const { data: meta } = useQuery({
    queryKey: ['item-meta'],
    queryFn: async () => {
      const { data } = await api.get('/items/meta')
      return data as { item_types: ItemType[]; size_groups: SizeGroup[]; routing_steps: RoutingStep[]; merchants: Merchant[]; buyers: Buyer[] }
    },
    staleTime: 5 * 60 * 1000,
  })
  const itemTypes    = meta?.item_types    ?? []
  const sizeGroups   = meta?.size_groups   ?? []
  const routingSteps = meta?.routing_steps ?? []
  const merchants    = meta?.merchants     ?? []
  const buyers       = meta?.buyers        ?? []

  const { data: stats } = useQuery<ItemStats>({
    queryKey: ['item-stats'],
    queryFn: async () => { const { data } = await api.get('/items/stats'); return data },
    staleTime: 30 * 1000,
  })

  const { data: allBoms = [] } = useQuery<AllBOM[]>({
    queryKey: ['item-all-boms'],
    queryFn: async () => { const { data } = await api.get('/items/boms/all'); return data },
    staleTime: 30 * 1000,
    enabled: activeTab === 'bom',
  })

  // ══════════════════════════════════════════════════════════════════════════════
  // TAB 1 — ITEMS
  // ══════════════════════════════════════════════════════════════════════════════
  const [typeFilter,   setTypeFilter]   = useState<string>('')
  const [seasonFilter, setSeasonFilter] = useState<string>('')
  const [searchQ,      setSearchQ]      = useState('')
  const [parentOnly,   setParentOnly]   = useState(true)
  const [expandedId,   setExpandedId]   = useState<number | null>(null)
  const [showNewItem,  setShowNewItem]  = useState(false)
  const [codeMode,     setCodeMode]     = useState<'manual' | 'auto'>('manual')
  const [newItem,      setNewItem]      = useState(blankItem)
  const [newItemErr,   setNewItemErr]   = useState('')
  const [sizePreview,  setSizePreview]  = useState<string[]>([])
  // Edit item
  const [showEditItem, setShowEditItem] = useState(false)
  const [editItem,     setEditItem]     = useState<null | {
    id: number; item_code: string; item_name: string; item_type_id: number
    hsn_code: string; season: string; merchant_code: string
    selling_price: string; purchase_price: string; launch_date: string; uom: string
    procurement_type: string; routing_step_ids: number[]
    existing_sizes: string[]; add_sizes: string[]; edit_custom_size: string
  }>(null)
  const [editItemErr,  setEditItemErr]  = useState('')

  const [debouncedSearchQ, setDebouncedSearchQ] = useState('')
  useEffect(() => {
    const t = setTimeout(() => setDebouncedSearchQ(searchQ.trim()), 250)
    return () => clearTimeout(t)
  }, [searchQ])
  const [itemShowLimit, setItemShowLimit] = useState(ITEM_RENDER_STEP)
  useEffect(() => { setItemShowLimit(ITEM_RENDER_STEP) }, [typeFilter, seasonFilter, debouncedSearchQ, parentOnly])

  const { data: fetchedItems = [], isLoading: loadItems, isFetching: fetchingItems } = useQuery<Item[]>({
    queryKey: ['items', typeFilter, debouncedSearchQ, parentOnly],
    queryFn:  async () => {
      const p = new URLSearchParams()
      if (typeFilter)       p.set('type_id', typeFilter)
      if (debouncedSearchQ) p.set('search', debouncedSearchQ)
      if (parentOnly)       p.set('parent_only', 'true')
      // Item Master grid includes deactivated codes for audit; pickers use /items/search (active only).
      p.set('include_inactive', 'true')
      const { data } = await api.get(`/items?${p}`)
      return data
    },
    staleTime: 60 * 1000,
    placeholderData: keepPreviousData,
  })
  const items = useMemo(
    () => (seasonFilter ? fetchedItems.filter(i => i.season === seasonFilter) : fetchedItems),
    [fetchedItems, seasonFilter],
  )

  const { data: expandedDetail } = useQuery<ItemDetail>({
    queryKey: ['item-detail', expandedId],
    queryFn:  async () => { const { data } = await api.get(`/items/${expandedId}`); return data },
    enabled:  expandedId !== null,
    staleTime: 30 * 1000,
  })

  // BOMs for expanded item (Items tab)
  const { data: expandedBoms = [] } = useQuery<BOMHeader[]>({
    queryKey: ['item-boms-expand', expandedId],
    queryFn:  async () => { const { data } = await api.get(`/items/${expandedId}/boms`); return data },
    enabled:  expandedId !== null,
    staleTime: 30 * 1000,
  })

  const createItemMut = useMutation({
    mutationFn: (body: object) => api.post('/items', body),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['items'] })
      setShowNewItem(false); setNewItem(blankItem()); setSizePreview([]); setNewItemErr('')
    },
    onError: (e: any) => {
      const detail = e?.response?.data?.detail
      if (typeof detail === 'string') setNewItemErr(detail)
      else if (Array.isArray(detail)) {
        setNewItemErr(detail.map((d: any) => d?.msg || JSON.stringify(d)).join('; ') || 'Failed to create item.')
      } else setNewItemErr('Failed to create item.')
    },
  })

  const deleteItemMut = useMutation({
    mutationFn: (id: number) => api.delete(`/items/${id}`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['items'] }),
    onError: (e: any) => {
      const msg = e?.response?.data?.detail || e?.message || 'Delete failed'
      alert(typeof msg === 'string' ? msg : 'Delete failed — item has existing references. Use Deactivate for duplicates.')
    },
  })
  const deactivateItemMut = useMutation({
    mutationFn: ({ id, reason }: { id: number; reason: string }) =>
      api.post(`/items/${id}/deactivate`, { reason }),
    onSuccess: (res) => {
      qc.invalidateQueries({ queryKey: ['items'] })
      alert(`Deactivated. New code: ${res?.data?.item_code || '(updated)'}`)
    },
    onError: (e: any) => alert(e?.response?.data?.detail || 'Deactivate failed'),
  })

  const updateItemMut = useMutation({
    mutationFn: ({ id, body }: { id: number; body: object }) => api.put(`/items/${id}`, body),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['items'] })
      qc.invalidateQueries({ queryKey: ['item-detail'] })
      setShowEditItem(false); setEditItem(null); setEditItemErr('')
    },
    onError: (e: any) => setEditItemErr(e?.response?.data?.detail ?? 'Update failed.'),
  })

  function applyPreviewSizes(groupId: string) {
    const grp = sizeGroups.find(g => g.id === +groupId)
    const sizes = grp ? [...grp.sizes] : []
    setNewItem(p => ({ ...p, sizes, size_group_id: groupId }))
    setSizePreview(sizes)
  }

  function addCustomSize() {
    const s = newItem.custom_size.trim().toUpperCase()
    if (s && !newItem.sizes.includes(s)) {
      const next = [...newItem.sizes, s]
      setNewItem(p => ({ ...p, sizes: next, custom_size: '' }))
      setSizePreview(next)
    }
  }

  function toggleSize(sz: string) {
    const next = newItem.sizes.includes(sz)
      ? newItem.sizes.filter(s => s !== sz)
      : [...newItem.sizes, sz]
    setNewItem(p => ({ ...p, sizes: next }))
    setSizePreview(next)
  }

  // Ordered routing helpers
  function toggleRoutingStep(stepId: number) {
    setNewItem(p => ({
      ...p,
      routing_step_ids: p.routing_step_ids.includes(stepId)
        ? p.routing_step_ids.filter(x => x !== stepId)
        : [...p.routing_step_ids, stepId],
    }))
  }
  async function openEditItem(item: Item) {
    try {
      const { data } = await api.get(`/items/${item.id}`)
      const routingIds = [...(data.routing || [])]
        .sort((a: { sort_order: number }, b: { sort_order: number }) => a.sort_order - b.sort_order)
        .map((r: { id: number }) => r.id)
      setEditItem({
        id: item.id,
        item_code: item.item_code,
        item_name: item.item_name,
        item_type_id: item.item_type_id,
        hsn_code: item.hsn_code,
        season: item.season,
        merchant_code: item.merchant_code,
        selling_price: String(item.selling_price),
        purchase_price: String(item.purchase_price),
        launch_date: item.launch_date,
        uom: item.uom || 'PCS',
        procurement_type: item.procurement_type ?? '',
        routing_step_ids: routingIds,
        existing_sizes: (data.variants || []).map((v: { size_label: string }) => v.size_label).filter(Boolean),
        add_sizes: [],
        edit_custom_size: '',
      })
      setShowEditItem(true)
      setEditItemErr('')
    } catch {
      setEditItemErr('Could not load item details.')
    }
  }

  function toggleEditRoutingStep(stepId: number) {
    setEditItem(p => p ? {
      ...p,
      routing_step_ids: p.routing_step_ids.includes(stepId)
        ? p.routing_step_ids.filter(x => x !== stepId)
        : [...p.routing_step_ids, stepId],
    } : p)
  }

  function moveEditRoutingStep(idx: number, dir: -1 | 1) {
    setEditItem(p => {
      if (!p) return p
      const arr = [...p.routing_step_ids]
      const j = idx + dir
      if (j < 0 || j >= arr.length) return p
      ;[arr[idx], arr[j]] = [arr[j], arr[idx]]
      return { ...p, routing_step_ids: arr }
    })
  }

  function moveRoutingStep(idx: number, dir: -1 | 1) {
    setNewItem(p => {
      const arr = [...p.routing_step_ids]
      const target = idx + dir
      if (target < 0 || target >= arr.length) return p
      ;[arr[idx], arr[target]] = [arr[target], arr[idx]]
      return { ...p, routing_step_ids: arr }
    })
  }

  function handleCreateItem() {
    if (!newItem.item_code.trim() || !newItem.item_name.trim()) {
      setNewItemErr('Item Code and Item Name are required.'); return
    }
    if (!newItem.uom) {
      setNewItemErr('UOM is required.'); return
    }
    createItemMut.mutate({
      item_code:         newItem.item_code.trim(),
      item_name:         newItem.item_name.trim(),
      item_type_id:      newItem.item_type_id,
      hsn_code:          newItem.hsn_code,
      season:            newItem.season,
      merchant_code:     newItem.merchant_code,
      selling_price:     parseFloat(String(newItem.selling_price)) || 0,
      purchase_price:    parseFloat(String(newItem.purchase_price)) || 0,
      launch_date:       newItem.launch_date,
      uom:               newItem.uom,
      alias:             newItem.alias,
      gst_applicability: newItem.gst_applicability,
      type_of_supply:    newItem.type_of_supply,
      gst_rate:          parseFloat(String(newItem.gst_rate)) || 0,
      procurement_type:  newItem.procurement_type || '',
      sizes:             newItem.sizes,
      routing_step_ids:  newItem.routing_step_ids,
    })
  }

  // ══════════════════════════════════════════════════════════════════════════════
  // TAB 2 — BOM BUILDER
  // ══════════════════════════════════════════════════════════════════════════════
  const [bomSubTab,     setBomSubTab]     = useState<'builder' | 'list'>('builder')
  const [bomItemSearch, setBomItemSearch] = useState('')
  const [setItemSearch, setSetItemSearch] = useState('')
  const [setItemCode, setSetItemCode] = useState('')
  const [setItemName, setSetItemName] = useState('')
  const [bomItemId,     setBomItemId]     = useState<number | null>(null)
  const [bomItemName,   setBomItemName]   = useState('')
  const [selectedBomId, setSelectedBomId] = useState<number | null>(null)
  const [showNewBOM,    setShowNewBOM]    = useState(false)
  const [newBOMName,    setNewBOMName]    = useState('')
  const [newBOMApply,   setNewBOMApply]   = useState('all')
  // Some scaffolding wired through later helpers — keep the setters reachable so
  // strict ``noUnusedLocals`` doesn't choke this file in CI.
  void newBOMName
  void setNewBOMApply
  const [showCopyBOM,   setShowCopyBOM]   = useState(false)
  const [copyTargetSearch, setCopyTargetSearch] = useState('')
  const [copyTargetId,  setCopyTargetId]  = useState<number | null>(null)
  // Process costs + CMT
  const [bomCmtCost,    setBomCmtCost]    = useState<string>('0')
  const [bomOtherCost,  setBomOtherCost]  = useState<string>('0')
  const [showAddSvc,    setShowAddSvc]    = useState(false)
  const [newSvcLine,    setNewSvcLine]    = useState({ process_id: '', name: '', quantity: '1', unit: 'PCS', rate: '0', remarks: '' })
  const [copyTargetName,setCopyTargetName]= useState('')
  const [copyName,      setCopyName]      = useState('')
  const [newLine,       setNewLine]       = useState(blankBOMLine)
  const [showAddLine,   setShowAddLine]   = useState(false)
  // Component item search within BOM line form
  const [compSearch,    setCompSearch]    = useState('')
  const [certifyErr,    setCertifyErr]    = useState('')

  const { data: bomSearchResults = [] } = useQuery<Item[]>({
    queryKey: ['item-search', bomItemSearch],
    queryFn:  async () => {
      const { data } = await api.get(`/items/search?q=${encodeURIComponent(bomItemSearch)}`)
      return data
    },
    enabled:  bomItemSearch.length >= 2,
    staleTime: 30 * 1000,
  })

  const { data: compSearchResults = [] } = useQuery<Item[]>({
    queryKey: ['item-search', compSearch],
    queryFn:  async () => {
      const { data } = await api.get(`/items/search?q=${encodeURIComponent(compSearch)}`)
      return data
    },
    enabled:  compSearch.length >= 2,
    staleTime: 30 * 1000,
  })

  const { data: setSearchResults = [] } = useQuery<Item[]>({
    queryKey: ['item-search-sets', setItemSearch],
    queryFn: async () => {
      const { data } = await api.get(`/items/search?q=${encodeURIComponent(setItemSearch)}`)
      return data
    },
    enabled: activeTab === 'sets' && setItemSearch.length >= 2,
    staleTime: 30 * 1000,
  })

  const { data: copyTargetResults = [] } = useQuery<Item[]>({
    queryKey: ['item-search', copyTargetSearch],
    queryFn:  async () => {
      const { data } = await api.get(`/items/search?q=${encodeURIComponent(copyTargetSearch)}`)
      return data
    },
    enabled:  copyTargetSearch.length >= 2,
    staleTime: 30 * 1000,
  })

  const { data: boms = [] } = useQuery<BOMHeader[]>({
    queryKey: ['boms', bomItemId],
    queryFn:  async () => { const { data } = await api.get(`/items/${bomItemId}/boms`); return data },
    enabled:  bomItemId !== null,
    staleTime: 30 * 1000,
  })

  const { data: bomItemDetail } = useQuery<ItemDetail>({
    queryKey: ['item-detail', bomItemId],
    queryFn:  async () => { const { data } = await api.get(`/items/${bomItemId}`); return data },
    enabled:  bomItemId !== null,
    staleTime: 60 * 1000,
  })

  const { data: bomDetail } = useQuery<BOMDetail>({
    queryKey: ['bom-detail', selectedBomId],
    queryFn:  async () => {
      const { data } = await api.get(`/items/${bomItemId}/boms/${selectedBomId}`)
      return data
    },
    enabled:  selectedBomId !== null && bomItemId !== null,
    staleTime: 30 * 1000,
  })

  const createBOMMut = useMutation({
    mutationFn: (body: object) => api.post(`/items/${bomItemId}/boms`, body),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['boms', bomItemId] })
      qc.invalidateQueries({ queryKey: ['item-boms-expand', bomItemId] })
      setShowNewBOM(false); setNewBOMName('')
    },
  })

  const deleteBOMMut = useMutation({
    mutationFn: (bomId: number) => api.delete(`/items/${bomItemId}/boms/${bomId}`),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['boms', bomItemId] })
      qc.invalidateQueries({ queryKey: ['item-boms-expand', bomItemId] })
      setSelectedBomId(null)
    },
    onError: (e: any) => setCertifyErr(e?.response?.data?.detail ?? 'Delete failed.'),
  })

  const certifyBOMMut = useMutation({
    mutationFn: (bomId: number) => api.post(`/items/${bomItemId}/boms/${bomId}/certify`),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['bom-detail', selectedBomId] })
      qc.invalidateQueries({ queryKey: ['boms', bomItemId] })
      setCertifyErr('')
    },
    onError: (e: any) => setCertifyErr(e?.response?.data?.detail ?? 'Certify failed.'),
  })

  const uncertifyBOMMut = useMutation({
    mutationFn: (bomId: number) => api.delete(`/items/${bomItemId}/boms/${bomId}/certify`),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['bom-detail', selectedBomId] })
      qc.invalidateQueries({ queryKey: ['boms', bomItemId] })
      setCertifyErr('')
    },
    onError: (e: any) => setCertifyErr(e?.response?.data?.detail ?? 'Uncertify failed.'),
  })

  const addLineMut = useMutation({
    mutationFn: (body: object) => api.post(`/items/${bomItemId}/boms/${selectedBomId}/lines`, body),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['bom-detail', selectedBomId] })
      qc.invalidateQueries({ queryKey: ['boms', bomItemId] })
      qc.invalidateQueries({ queryKey: ['item-boms-expand', bomItemId] })
      setNewLine(blankBOMLine()); setShowAddLine(false); setCompSearch('')
    },
    onError: (e: any) => setCertifyErr(e?.response?.data?.detail ?? 'Add failed.'),
  })

  const deleteLineMut = useMutation({
    mutationFn: ({ bomId, lineId }: { bomId: number; lineId: number }) =>
      api.delete(`/items/${bomItemId}/boms/${bomId}/lines/${lineId}`),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['bom-detail', selectedBomId] })
      qc.invalidateQueries({ queryKey: ['boms', bomItemId] })
    },
    onError: (e: any) => setCertifyErr(e?.response?.data?.detail ?? 'Delete failed.'),
  })

  const copyBOMMut = useMutation({
    mutationFn: (body: object) => api.post(`/items/${bomItemId}/boms/${selectedBomId}/copy`, body),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['boms'] })
      qc.invalidateQueries({ queryKey: ['item-boms-expand'] })
      setShowCopyBOM(false); setCopyTargetSearch(''); setCopyTargetId(null); setCopyTargetName('')
    },
  })

  // Sync CMT/Other costs when BOM detail loads
  const prevBomDetailId = useRef<number | null>(null)
  if (bomDetail && bomDetail.id !== prevBomDetailId.current) {
    prevBomDetailId.current = bomDetail.id
    setBomCmtCost(String(bomDetail.cmt_cost ?? 0))
    setBomOtherCost(String(bomDetail.other_cost ?? 0))
  }

  const updateBomCostsMut = useMutation({
    mutationFn: (body: { cmt_cost: number; other_cost: number }) =>
      api.put(`/items/${bomItemId}/boms/${selectedBomId}`, body),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['bom-detail', selectedBomId] }),
  })

  const updateLineMut = useMutation({
    mutationFn: ({ lineId, body }: { lineId: number; body: object }) =>
      api.put(`/items/${bomItemId}/boms/${selectedBomId}/lines/${lineId}`, body),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['bom-detail', selectedBomId] })
      qc.invalidateQueries({ queryKey: ['boms', bomItemId] })
    },
    onError: (e: any) => setCertifyErr(e?.response?.data?.detail ?? 'Could not save process line.'),
  })

  const matLines = useMemo(() => (bomDetail?.lines ?? []).filter(l => l.component_type !== 'SVC'), [bomDetail])
  const [svcLines, setSvcLines] = useState<any[]>([])

  useEffect(() => {
    setSvcLines((bomDetail?.lines ?? []).filter((l: any) => l.component_type === 'SVC'))
  }, [bomDetail])

  const materialCost = useMemo(
    () => matLines.reduce((s, l) => s + lineAmt(l), 0),
    [matLines],
  )
  const processCost = useMemo(
    () => svcLines.reduce((s, l) => s + lineAmt(l), 0),
    [svcLines],
  )
  // Material + Process must include live process edits (svcLines), not only last-saved bomDetail.
  const totalCost = materialCost + processCost
  const grandTotal = useMemo(
    () => totalCost + (parseFloat(bomCmtCost) || 0) + (parseFloat(bomOtherCost) || 0),
    [totalCost, bomCmtCost, bomOtherCost],
  )

  const costByType = useMemo(() => {
    const acc: Record<string, number> = {}
    for (const l of matLines) {
      acc[l.component_type] = (acc[l.component_type] ?? 0) + lineAmt(l)
    }
    if (svcLines.length > 0) {
      acc.SVC = processCost
    }
    return acc
  }, [matLines, svcLines, processCost])

  const persistSvcLine = (line: any) => {
    if (!selectedBomId || !line?.id || bomDetail?.is_certified) return
    updateLineMut.mutate({
      lineId: line.id,
      body: { quantity: Number(line.quantity) || 0, rate: Number(line.rate) || 0 },
    })
  }

  function handleAddLine() {
    if (!newLine.component_item_id) {
      setCertifyErr('Select a component from Item Master search.')
      return
    }
    setCertifyErr('')
    addLineMut.mutate({
      component_name:    newLine.component_name,
      component_type:    newLine.component_type,
      quantity:          parseFloat(newLine.quantity) || 1,
      unit:              newLine.unit,
      rate:              parseFloat(newLine.rate) || 0,
      component_item_id: newLine.component_item_id,
      process_id:        newLine.process_id ? +newLine.process_id : null,
      shrinkage_pct:     parseFloat(newLine.shrinkage_pct) || 0,
      wastage_pct:       parseFloat(newLine.wastage_pct) || 0,
      remarks:           newLine.remarks,
    })
  }

  // ══════════════════════════════════════════════════════════════════════════════
  // TAB 3 — ROUTING MASTER
  // ══════════════════════════════════════════════════════════════════════════════
  const [newRoute, setNewRoute] = useState({ name: '', description: '', sort_order: '' })

  const createRouteMut = useMutation({
    mutationFn: (body: object) => api.post('/items/routing', body),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ['item-meta'] }); setNewRoute({ name: '', description: '', sort_order: '' }) },
  })

  const deleteRouteMut = useMutation({
    mutationFn: (id: number) => api.delete(`/items/routing/${id}`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['item-meta'] }),
  })

  // ══════════════════════════════════════════════════════════════════════════════
  // TAB 4 — IMPORT
  // ══════════════════════════════════════════════════════════════════════════════
  const importRef = useRef<HTMLInputElement>(null)
  const [importFile,    setImportFile]    = useState<File | null>(null)
  const [importPreview, setImportPreview] = useState<any[] | null>(null)
  const [importTotal,   setImportTotal]   = useState(0)
  const [importMsg,     setImportMsg]     = useState('')
  const [importing,     setImporting]     = useState(false)
  const [bulkImgMsg,    setBulkImgMsg]    = useState('')
  const [bulkImgBusy,   setBulkImgBusy]   = useState(false)
  const [bulkImgResult, setBulkImgResult] = useState<null | {
    matched_count: number; unmatched_count: number; error_count: number
    unmatched: string[]; errors: string[]; matched: { file: string; item_code: string; bytes: number }[]
  }>(null)
  const bulkImgRef = useRef<HTMLInputElement>(null)
  const openingImportRef = useRef<HTMLInputElement>(null)
  const [openingPreview, setOpeningPreview] = useState<any | null>(null)
  const [openingMsg, setOpeningMsg] = useState('')
  const [openingBusy, setOpeningBusy] = useState(false)
  const [editImgBusy, setEditImgBusy] = useState(false)
  const [editImgBust, setEditImgBust] = useState(0)
  const editImgRef = useRef<HTMLInputElement>(null)

  async function handleImportPreview(file: File) {
    setImportPreview(null); setImportMsg('')
    const fd = new FormData(); fd.append('file', file)
    try {
      const { data } = await api.post('/items/import/preview', fd, { headers: { 'Content-Type': 'multipart/form-data' } })
      setImportPreview(data.rows); setImportTotal(data.total)
    } catch (e: any) {
      setImportMsg('✗ ' + (e?.response?.data?.detail ?? 'Parse failed.'))
    }
  }

  async function handleImportConfirm() {
    if (!importFile) return
    setImporting(true); setImportMsg('')
    const fd = new FormData(); fd.append('file', importFile)
    try {
      const { data } = await api.post('/items/import/confirm', fd, { headers: { 'Content-Type': 'multipart/form-data' } })
      const routingNote = data.routing_set ? ` Routing set on ${data.routing_set} items.` : ''
      setImportMsg(`✓ Created ${data.created} items. Skipped ${data.skipped} duplicates.${routingNote}${data.errors.length ? ' Errors: ' + data.errors.slice(0, 3).join('; ') : ''}`)
      qc.invalidateQueries({ queryKey: ['items'] })
      qc.invalidateQueries({ queryKey: ['item-meta'] })
      setImportPreview(null); setImportFile(null)
    } catch (e: any) {
      setImportMsg('✗ ' + (e?.response?.data?.detail ?? 'Import failed.'))
    } finally { setImporting(false) }
  }

  async function handleOpeningPreview(file: File) {
    if (!canAdjustStock) { setOpeningMsg('✗ Admin access required.'); return }
    setOpeningBusy(true); setOpeningMsg(''); setOpeningPreview(null)
    try {
      const fd = new FormData(); fd.append('file', file)
      const { data } = await api.post('/items/stock/opening-import/preview', fd, {
        headers: { 'Content-Type': 'multipart/form-data' },
      })
      setOpeningPreview(data)
      setOpeningMsg(`Preview: ${data.actions} to adjust, ${data.conflicts} reservation conflict(s), ${data.total} row(s).`)
    } catch (e: any) {
      setOpeningMsg('✗ ' + (e?.response?.data?.detail ?? 'Preview failed.'))
    } finally { setOpeningBusy(false) }
  }

  async function handleOpeningApply() {
    if (!canAdjustStock || !openingImportRef.current?.files?.[0]) return
    setOpeningBusy(true); setOpeningMsg('')
    try {
      const fd = new FormData(); fd.append('file', openingImportRef.current.files[0])
      const { data } = await api.post('/items/stock/opening-import', fd, {
        headers: { 'Content-Type': 'multipart/form-data' },
        params: { skip_conflicts: true },
      })
      setOpeningMsg(`✓ Applied ${data.applied_count}. Skipped ${data.skipped_count}. Errors ${data.error_count}.`)
      setOpeningPreview(null)
      if (openingImportRef.current) openingImportRef.current.value = ''
      qc.invalidateQueries({ queryKey: ['items'] })
      qc.invalidateQueries({ queryKey: ['fw-dash'] })
      qc.invalidateQueries({ queryKey: ['fw-stock'] })
    } catch (e: any) {
      setOpeningMsg('✗ ' + (e?.response?.data?.detail ?? 'Import failed.'))
    } finally { setOpeningBusy(false) }
  }

  async function handleBulkImageZip(file: File) {
    setBulkImgBusy(true); setBulkImgMsg(''); setBulkImgResult(null)
    try {
      const fd = new FormData()
      fd.append('file', file)
      const { data } = await api.post('/items/images/bulk', fd, { headers: { 'Content-Type': 'multipart/form-data' } })
      setBulkImgResult(data)
      setBulkImgMsg(`✓ Mapped ${data.matched_count} image(s). Unmatched: ${data.unmatched_count}. Errors: ${data.error_count}.`)
      qc.invalidateQueries({ queryKey: ['items'] })
      qc.invalidateQueries({ queryKey: ['item-detail'] })
    } catch (e: any) {
      setBulkImgMsg('✗ ' + (e?.response?.data?.detail ?? 'Bulk image upload failed.'))
    } finally {
      setBulkImgBusy(false)
    }
  }

  async function uploadEditItemImage(file: File) {
    if (!editItem) return
    setEditImgBusy(true); setEditItemErr('')
    try {
      const fd = new FormData()
      fd.append('file', file)
      await api.post(`/items/${editItem.id}/image`, fd, { headers: { 'Content-Type': 'multipart/form-data' } })
      setEditImgBust(Date.now())
      qc.invalidateQueries({ queryKey: ['items'] })
      qc.invalidateQueries({ queryKey: ['item-detail'] })
    } catch (e: any) {
      setEditItemErr(e?.response?.data?.detail ?? 'Image upload failed.')
    } finally {
      setEditImgBusy(false)
    }
  }

  async function removeEditItemImage() {
    if (!editItem) return
    if (!confirm('Remove product image for this item?')) return
    setEditImgBusy(true); setEditItemErr('')
    try {
      await api.delete(`/items/${editItem.id}/image`)
      setEditImgBust(Date.now())
      qc.invalidateQueries({ queryKey: ['items'] })
      qc.invalidateQueries({ queryKey: ['item-detail'] })
    } catch (e: any) {
      setEditItemErr(e?.response?.data?.detail ?? 'Could not remove image.')
    } finally {
      setEditImgBusy(false)
    }
  }

  // ══════════════════════════════════════════════════════════════════════════════
  // TAB 5 — MERCHANTS
  // ══════════════════════════════════════════════════════════════════════════════
  const [newMerchant, setNewMerchant] = useState({ merchant_code: '', merchant_name: '' })
  const [merchantErr, setMerchantErr] = useState('')

  const createMerchantMut = useMutation({
    mutationFn: (body: object) => api.post('/items/merchants', body),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['item-meta'] })
      setNewMerchant({ merchant_code: '', merchant_name: '' }); setMerchantErr('')
    },
    onError: (e: any) => setMerchantErr(e?.response?.data?.detail ?? 'Failed to create merchant.'),
  })

  const deleteMerchantMut = useMutation({
    mutationFn: (id: number) => api.delete(`/items/merchants/${id}`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['item-meta'] }),
  })

  // ══════════════════════════════════════════════════════════════════════════════
  // TAB 6 — BUYER PACKAGING
  // ══════════════════════════════════════════════════════════════════════════════
  const [newBuyer,       setNewBuyer]       = useState({ buyer_code: '', buyer_name: '' })
  const [buyerErr,       setBuyerErr]       = useState('')
  // Packaging configurator state
  const [pkgItemSearch,  setPkgItemSearch]  = useState('')
  const [pkgItemId,      setPkgItemId]      = useState<number | null>(null)
  const [pkgItemName,    setPkgItemName]    = useState('')
  const [pkgBuyerId,     setPkgBuyerId]     = useState<number | null>(null)
  const [pkgCompSearch,  setPkgCompSearch]  = useState('')
  const [showPkgForm,    setShowPkgForm]    = useState(false)
  const [newPkgLine,     setNewPkgLine]     = useState({ packaging_item_id: null as number | null, pkg_label: '', quantity: '1', unit: 'PCS', remarks: '' })
  const [pkgErr,         setPkgErr]         = useState('')

  const { data: pkgItemSearchResults = [] } = useQuery<Item[]>({
    queryKey: ['item-search', pkgItemSearch],
    queryFn:  async () => { const { data } = await api.get(`/items/search?q=${encodeURIComponent(pkgItemSearch)}`); return data },
    enabled:  pkgItemSearch.length >= 2,
    staleTime: 30 * 1000,
  })

  const { data: pkgCompSearchResults = [] } = useQuery<Item[]>({
    queryKey: ['item-search', pkgCompSearch],
    queryFn:  async () => { const { data } = await api.get(`/items/search?q=${encodeURIComponent(pkgCompSearch)}`); return data },
    enabled:  pkgCompSearch.length >= 2,
    staleTime: 30 * 1000,
  })

  const { data: packagingLines = [] } = useQuery<PackagingLine[]>({
    queryKey: ['item-packaging', pkgItemId, pkgBuyerId],
    queryFn:  async () => {
      if (pkgBuyerId) {
        const { data } = await api.get(`/items/${pkgItemId}/packaging/${pkgBuyerId}`)
        return data
      }
      const { data } = await api.get(`/items/${pkgItemId}/packaging`)
      return data
    },
    enabled:  pkgItemId !== null,
    staleTime: 30 * 1000,
  })

  const createBuyerMut = useMutation({
    mutationFn: (body: object) => api.post('/items/buyers', body),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ['item-meta'] }); setNewBuyer({ buyer_code: '', buyer_name: '' }); setBuyerErr('') },
    onError: (e: any) => setBuyerErr(e?.response?.data?.detail ?? 'Failed.'),
  })

  const deleteBuyerMut = useMutation({
    mutationFn: (id: number) => api.delete(`/items/buyers/${id}`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['item-meta'] }),
  })

  const addPkgLineMut = useMutation({
    mutationFn: (body: object) => api.post(`/items/${pkgItemId}/packaging/${pkgBuyerId}/lines`, body),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['item-packaging', pkgItemId, pkgBuyerId] })
      setNewPkgLine({ packaging_item_id: null, pkg_label: '', quantity: '1', unit: 'PCS', remarks: '' })
      setPkgCompSearch(''); setShowPkgForm(false); setPkgErr('')
    },
    onError: (e: any) => setPkgErr(e?.response?.data?.detail ?? 'Add failed.'),
  })

  const deletePkgLineMut = useMutation({
    mutationFn: ({ buyerId, lineId }: { buyerId: number; lineId: number }) =>
      api.delete(`/items/${pkgItemId}/packaging/${buyerId}/lines/${lineId}`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['item-packaging', pkgItemId, pkgBuyerId] }),
  })

  // ── Render ────────────────────────────────────────────────────────────────────
  const TABS = [
    ['dashboard', '📊 Dashboard'],
    ['items',     '📦 Items'],
    ['bom',       '🧩 BOM Builder'],
    ['sets',      '👔 Set Components'],
    ['routing',   '⚙️ Routing'],
    ['import',    '📥 Import'],
    ['merchants', '🏪 Merchants'],
    ['packaging', '🛍️ Buyer Packaging'],
  ] as const

  return (
    <div className="max-w-7xl mx-auto space-y-4">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">Item Master & BOM</h1>
          <p className="text-sm text-gray-500 mt-0.5">Manage finished goods, raw materials, and bill of materials</p>
        </div>
      </div>

      {/* Tabs */}
      <div className="bg-white rounded-2xl border border-gray-200 shadow-sm overflow-hidden">
        <div className="flex border-b border-gray-200 gap-1 px-2 pt-2 overflow-x-auto">
          {TABS.map(([id, label]) => (
            <button key={id} onClick={() => setActiveTab(id)}
              className={`px-4 py-2.5 text-sm font-medium transition-colors rounded-t-lg whitespace-nowrap ${
                activeTab === id
                  ? 'border-b-2 border-[#002B5B] text-[#002B5B] bg-blue-50'
                  : 'text-gray-500 hover:text-gray-700 hover:bg-gray-50'
              }`}>
              {label}
            </button>
          ))}
        </div>

        <div className="p-5">

          {/* ================================================================
              TAB 0 — DASHBOARD
              ================================================================ */}
          {activeTab === 'dashboard' && (
            <div className="space-y-6">
              {/* KPI cards */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                {[
                  { label: 'Total Items',    value: stats?.total_items    ?? '—', color: 'bg-[#002B5B]' },
                  { label: 'Finished Goods', value: stats?.by_type?.find(t => t.code === 'FG')?.cnt ?? '—', color: 'bg-emerald-700' },
                  { label: 'BOMs Created',   value: stats?.total_boms     ?? '—', color: 'bg-amber-700' },
                  { label: 'Certified BOMs', value: stats?.certified_boms ?? '—', color: 'bg-blue-700' },
                ].map(kpi => (
                  <div key={kpi.label} className={`${kpi.color} rounded-2xl p-5 text-white`}>
                    <div className="text-3xl font-extrabold">{kpi.value}</div>
                    <div className="text-xs uppercase tracking-widest opacity-70 mt-1">{kpi.label}</div>
                  </div>
                ))}
              </div>

              {/* Items by type */}
              {stats && stats.by_type.length > 0 && (
                <div className="bg-gray-50 border border-gray-200 rounded-2xl p-5">
                  <h3 className="text-sm font-semibold text-gray-700 mb-4 uppercase tracking-wide">Items by Category</h3>
                  <div className="space-y-2">
                    {stats.by_type.filter(t => t.cnt > 0).map(t => (
                      <div key={t.code} className="flex items-center gap-3">
                        <span className="w-36 text-xs font-medium text-gray-600 truncate">{t.name}</span>
                        <div className="flex-1 bg-gray-200 rounded-full h-2 overflow-hidden">
                          <div
                            className="h-2 rounded-full bg-[#002B5B] transition-all"
                            style={{ width: `${Math.round((t.cnt / Math.max(stats.total_items, 1)) * 100)}%` }}
                          />
                        </div>
                        <span className="text-xs font-semibold text-gray-700 w-6 text-right">{t.cnt}</span>
                      </div>
                    ))}
                    {stats.by_type.filter(t => t.cnt > 0).length === 0 && (
                      <p className="text-sm text-gray-400 text-center py-4">No items yet. Create your first item in the Items tab.</p>
                    )}
                  </div>
                </div>
              )}

              {/* Quick action buttons */}
              <div className="flex flex-wrap gap-3">
                <button onClick={() => setActiveTab('items')}
                  className="bg-[#002B5B] text-white text-sm px-5 py-2.5 rounded-xl hover:bg-[#003d80] transition-colors font-medium">
                  + New Item
                </button>
                <button onClick={() => setActiveTab('bom')}
                  className="bg-white border border-gray-200 text-gray-700 text-sm px-5 py-2.5 rounded-xl hover:bg-gray-50 transition-colors font-medium">
                  🧩 BOM Builder
                </button>
                <button onClick={() => setActiveTab('import')}
                  className="bg-white border border-gray-200 text-gray-700 text-sm px-5 py-2.5 rounded-xl hover:bg-gray-50 transition-colors font-medium">
                  📥 Bulk Import
                </button>
              </div>
            </div>
          )}

          {/* ================================================================
              TAB 1 — ITEMS
              ================================================================ */}
          {activeTab === 'items' && (
            <div className="space-y-4">
              {/* Controls row */}
              <div className="flex flex-wrap gap-3 items-center justify-between">
                <div className="flex gap-2 flex-wrap">
                  <input
                    type="text" placeholder="Search items…" value={searchQ}
                    onChange={e => setSearchQ(e.target.value)}
                    className="border border-gray-200 rounded-lg px-3 py-2 text-sm w-48 focus:outline-none focus:ring-2 focus:ring-[#002B5B]"
                  />
                  {fetchingItems && !loadItems && (
                    <span className="self-center text-xs text-gray-400">Searching…</span>
                  )}
                  <select value={typeFilter} onChange={e => setTypeFilter(e.target.value)}
                    className="border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]">
                    <option value="">All Types</option>
                    {itemTypes.map(t => <option key={t.id} value={t.id}>{t.name}</option>)}
                  </select>
                  <input type="text" placeholder="Season…" value={seasonFilter}
                    onChange={e => setSeasonFilter(e.target.value)}
                    className="border border-gray-200 rounded-lg px-3 py-2 text-sm w-28 focus:outline-none focus:ring-2 focus:ring-[#002B5B]"
                  />
                  <label className="flex items-center gap-1.5 text-sm text-gray-600 cursor-pointer">
                    <input type="checkbox" checked={parentOnly} onChange={e => setParentOnly(e.target.checked)} className="rounded" />
                    Parents only
                  </label>
                </div>
                <button onClick={() => { setShowNewItem(true); setCodeMode('manual'); setNewItem(blankItem()) }}
                  className="bg-[#002B5B] text-white text-sm px-4 py-2 rounded-lg hover:bg-[#003d80] transition-colors font-medium">
                  + New Item
                </button>
              </div>

              {/* Items table */}
              {loadItems ? (
                <div className="text-center py-10 text-gray-400">Loading…</div>
              ) : items.length === 0 ? (
                <div className="text-center py-14 text-gray-400">
                  <div className="text-4xl mb-2">📦</div>
                  <p>No items yet. Create your first item or import from Excel.</p>
                </div>
              ) : (
                <div className="overflow-x-auto rounded-xl border border-gray-200">
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="bg-gray-50 border-b border-gray-200">
                        <th className="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide">Img</th>
                        <th className="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide">Item Code</th>
                        <th className="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide">Name</th>
                        <th className="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide">Type</th>
                        <th className="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide">HSN</th>
                        <th className="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide">Season</th>
                        <th className="px-4 py-3 text-right text-xs font-semibold text-gray-500 uppercase tracking-wide">Sizes</th>
                        <th className="px-4 py-3 text-right text-xs font-semibold text-gray-500 uppercase tracking-wide">Selling ₹</th>
                        <th className="px-4 py-3 text-right text-xs font-semibold text-gray-500 uppercase tracking-wide">Cost ₹</th>
                        <th className="px-4 py-3 text-center text-xs font-semibold text-gray-500 uppercase tracking-wide">Actions</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-gray-100">
                      {items.slice(0, itemShowLimit).map(item => (
                        <>
                          <tr
                            className="hover:bg-gray-50 cursor-pointer transition-colors"
                            onClick={() => setExpandedId(expandedId === item.id ? null : item.id)}>
                            <td className="px-4 py-2">
                              {item.has_image ? (
                                <img
                                  src={itemImageUrl(item.item_code, item.image_updated_at)}
                                  alt=""
                                  className="w-9 h-9 object-cover rounded border border-gray-200 bg-white"
                                  loading="lazy"
                                />
                              ) : (
                                <div className="w-9 h-9 rounded border border-dashed border-gray-200 bg-gray-50" title="No image" />
                              )}
                            </td>
                            <td className="px-4 py-3 font-mono font-medium text-[#002B5B]">{item.item_code}</td>
                            <td className="px-4 py-3 font-medium text-gray-900">{item.item_name}</td>
                            <td className="px-4 py-3">
                              <span className="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium bg-blue-50 text-blue-700">
                                {item.item_type_code}
                              </span>
                            </td>
                            <td className="px-4 py-3 text-gray-500">{item.hsn_code || '—'}</td>
                            <td className="px-4 py-3 text-gray-500">{item.season || '—'}</td>
                            <td className="px-4 py-3 text-right">
                              {item.variant_count > 0
                                ? <span className="text-blue-600 text-xs font-medium">{item.variant_count} sizes</span>
                                : <span className="text-gray-400 text-xs">—</span>}
                            </td>
                            <td className="px-4 py-3 text-right text-gray-700">{item.selling_price > 0 ? fmt(item.selling_price) : '—'}</td>
                            <td className="px-4 py-3 text-right text-gray-700">{item.purchase_price > 0 ? fmt(item.purchase_price) : '—'}</td>
                            <td className="px-4 py-3 text-center">
                              <div className="flex items-center justify-center gap-1">
                                 <button onClick={e=>{e.stopPropagation();setStockItem({id:item.id,code:item.item_code,name:item.item_name})}} className="text-purple-500 hover:text-purple-700 text-xs px-2 py-1 rounded hover:bg-purple-50">📊 Stock</button>
                                <button
                                  onClick={e => { e.stopPropagation(); openEditItem(item) }}
                                  className="text-blue-500 hover:text-blue-700 text-xs px-2 py-1 rounded hover:bg-blue-50 transition-colors">
                                  Edit
                                </button>
                                <button
                                  onClick={e => {
                                    e.stopPropagation()
                                    if (!confirm(`Delete ${item.item_code}? This fails if the item has BOM, stock history, or warehouse references.`)) return
                                    deleteItemMut.mutate(item.id)
                                  }}
                                  className="text-red-400 hover:text-red-600 text-xs px-2 py-1 rounded hover:bg-red-50 transition-colors">
                                  Delete
                                </button>
                                <button
                                  onClick={e => {
                                    e.stopPropagation()
                                    const reason = window.prompt('Deactivate reason (keeps history; hides from normal pickers):', 'Duplicate fabric code') || ''
                                    if (!reason.trim()) return
                                    if (!confirm(`Deactivate ${item.item_code}? Code will be renamed with -INACTIVE- suffix.`)) return
                                    deactivateItemMut.mutate({ id: item.id, reason: reason.trim() })
                                  }}
                                  className="text-amber-600 hover:text-amber-800 text-xs px-2 py-1 rounded hover:bg-amber-50 transition-colors">
                                  Deactivate
                                </button>
                              </div>
                            </td>
                          </tr>
                          {expandedId === item.id && expandedDetail && expandedDetail.id === item.id && (
                            <tr key={`exp-${item.id}`} className="bg-blue-50/40">
                              <td colSpan={10} className="px-6 py-3">
                                <div className="flex flex-wrap gap-5 text-xs text-gray-600">
                                  {expandedDetail.variants.length > 0 && (
                                    <div>
                                      <span className="font-semibold text-gray-700 block mb-1">Size Variants</span>
                                      <div className="flex flex-wrap gap-1">
                                        {expandedDetail.variants.map(v => (
                                          <span key={v.id} className="bg-white border border-gray-200 rounded px-2 py-0.5 font-mono">{v.size_label}</span>
                                        ))}
                                      </div>
                                    </div>
                                  )}
                                  {expandedDetail.routing.length > 0 && (
                                    <div>
                                      <span className="font-semibold text-gray-700 block mb-1">Routing</span>
                                      <div className="flex flex-wrap gap-1">
                                        {expandedDetail.routing.map((r, i) => (
                                          <span key={r.id} className="bg-white border border-gray-200 rounded px-2 py-0.5">
                                            {i + 1}. {r.name}
                                          </span>
                                        ))}
                                      </div>
                                    </div>
                                  )}
                                  {expandedDetail.merchant_code && (
                                    <div>
                                      <span className="font-semibold text-gray-700 block mb-1">Merchant</span>
                                      <span className="bg-white border border-gray-200 rounded px-2 py-0.5">{expandedDetail.merchant_code}</span>
                                    </div>
                                  )}
                                  {expandedBoms.length > 0 && (
                                    <div>
                                      <span className="font-semibold text-gray-700 block mb-1">BOMs</span>
                                      <div className="flex flex-wrap gap-1">
                                        {expandedBoms.map(b => (
                                          <button
                                            key={b.id}
                                            onClick={() => { setActiveTab('bom'); setBomItemId(item.id); setBomItemName(item.item_code + ' — ' + item.item_name); setSelectedBomId(b.id) }}
                                            className="bg-white border border-blue-200 rounded px-2 py-0.5 text-blue-700 hover:bg-blue-50 transition-colors flex items-center gap-1">
                                            {b.is_certified ? '🔒' : '📋'} {b.bom_name}
                                            <span className="text-gray-400">({b.line_count} lines)</span>
                                            {b.applies_to !== 'all' && <span className="text-gray-400 text-[10px]">· {b.applies_to}</span>}
                                          </button>
                                        ))}
                                      </div>
                                    </div>
                                  )}
                                </div>
                              </td>
                            </tr>
                          )}
                        </>
                      ))}
                    </tbody>
                  </table>
                  {items.length > itemShowLimit && (
                    <div className="flex justify-center py-3 border-t border-gray-100">
                      <button
                        type="button"
                        onClick={() => setItemShowLimit(n => n + ITEM_RENDER_STEP)}
                        className="px-4 py-2 text-sm border rounded-lg text-[#002B5B] hover:bg-slate-50"
                      >
                        Show more ({itemShowLimit} of {items.length} shown — search to narrow)
                      </button>
                    </div>
                  )}
                </div>
              )}

              {/* New Item Slide-over */}
              {showNewItem && (
                <div className="fixed inset-0 bg-black/40 z-50 flex justify-end" onClick={() => setShowNewItem(false)}>
                  <div className="bg-white w-full max-w-lg h-full overflow-y-auto shadow-xl p-6 space-y-5" onClick={e => e.stopPropagation()}>
                    <div className="flex items-center justify-between">
                      <h2 className="text-lg font-bold text-gray-900">New Item</h2>
                      <button onClick={() => setShowNewItem(false)} className="text-gray-400 hover:text-gray-600 text-xl">✕</button>
                    </div>

                    {/* Auto-generate code toggle */}
                    <div className="flex items-center gap-3 bg-gray-50 border border-gray-200 rounded-xl px-4 py-2.5">
                      <span className="text-xs font-medium text-gray-600 uppercase tracking-wide">Item Code</span>
                      <div className="flex gap-1 ml-auto">
                        {(['manual', 'auto'] as const).map(m => (
                          <button key={m} type="button"
                            onClick={() => {
                              setCodeMode(m)
                              if (m === 'auto') setNewItem(p => ({ ...p, item_code: 'YG-' + Math.random().toString(36).slice(2, 8).toUpperCase() }))
                            }}
                            className={`px-3 py-1 rounded text-xs font-medium transition-colors ${codeMode === m ? 'bg-[#002B5B] text-white' : 'bg-white text-gray-600 border border-gray-200 hover:border-[#002B5B]'}`}>
                            {m === 'manual' ? 'Manual' : 'Auto Generate'}
                          </button>
                        ))}
                      </div>
                    </div>

                    {/* Basic fields */}
                    <div className="grid grid-cols-2 gap-3">
                      {[
                        ['item_code',      'Item Code *',    'text'],
                        ['item_name',      'Item Name *',    'text'],
                        ['hsn_code',       'HSN Code',       'text'],
                        ['season',         'Season',         'text'],
                        ['launch_date',    'Launch Date',    'date'],
                        ['selling_price',  'Selling Price ₹','number'],
                        ['purchase_price', 'Cost Price ₹',  'number'],
                      ].map(([key, label, type]) => (
                        <div key={key} className="space-y-1">
                          <label className="text-xs font-medium text-gray-600 uppercase tracking-wide">{label}</label>
                          <input type={type} value={(newItem as any)[key]}
                            readOnly={key === 'item_code' && codeMode === 'auto'}
                            onChange={e => setNewItem(p => ({ ...p, [key]: e.target.value }))}
                            className={`w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B] ${key === 'item_code' && codeMode === 'auto' ? 'bg-gray-50 text-gray-500 font-mono' : ''}`} />
                        </div>
                      ))}
                      {/* Item Type */}
                      <div className="space-y-1">
                        <label className="text-xs font-medium text-gray-600 uppercase tracking-wide">Item Type *</label>
                        <select value={newItem.item_type_id}
                          onChange={e => {
                            const id = +e.target.value
                            const t = itemTypes.find(x => x.id === id)
                            setNewItem(p => ({
                              ...p,
                              item_type_id: id,
                              procurement_type: t?.code === 'GF' && !p.procurement_type ? 'Purchase' : p.procurement_type,
                            }))
                          }}
                          className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]">
                          {itemTypes.map(t => <option key={t.id} value={t.id}>{t.name}</option>)}
                        </select>
                      </div>
                      <div className="space-y-1">
                        <label className="text-xs font-medium text-gray-600 uppercase tracking-wide">Procurement type</label>
                        <select value={newItem.procurement_type}
                          onChange={e => setNewItem(p => ({ ...p, procurement_type: e.target.value }))}
                          className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]">
                          {PROCUREMENT_TYPES.map(p => <option key={p || '—'} value={p}>{p || '— Not set —'}</option>)}
                        </select>
                        <p className="text-[11px] text-gray-400">
                          <b>Purchase</b> = buy FG directly (MRP raises FG PO, no Cut/Stitch).
                          <b> Make</b> = manufacture via BOM (default for styles).
                          <b> Subcontract</b> = job-work path.
                          Same style can still be Made or Purchased per SO line via Sales → Sourcing override.
                        </p>
                      </div>
                      {/* Merchant dropdown */}
                      <div className="space-y-1">
                        <label className="text-xs font-medium text-gray-600 uppercase tracking-wide">Merchant</label>
                        <select value={newItem.merchant_code}
                          onChange={e => setNewItem(p => ({ ...p, merchant_code: e.target.value }))}
                          className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]">
                          <option value="">— None —</option>
                          {merchants.map(m => <option key={m.id} value={m.merchant_code}>{m.merchant_code} — {m.merchant_name}</option>)}
                        </select>
                        {merchants.length === 0 && (
                          <p className="text-[11px] text-gray-400">Add merchants in the Merchants tab first.</p>
                        )}
                      </div>
                      {/* UOM — mandatory */}
                      <div className="space-y-1">
                        <label className="text-xs font-medium text-gray-600 uppercase tracking-wide">UOM <span className="text-red-500">*</span></label>
                        <select value={newItem.uom}
                          onChange={e => setNewItem(p => ({ ...p, uom: e.target.value }))}
                          className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]">
                          {UOM_OPTIONS.map(u => <option key={u}>{u}</option>)}
                        </select>
                      </div>
                    </div>

                    {/* Size selection */}
                    <div className="space-y-2">
                      <label className="text-xs font-medium text-gray-600 uppercase tracking-wide">Size Variants</label>
                      <select value={newItem.size_group_id}
                        onChange={e => applyPreviewSizes(e.target.value)}
                        className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]">
                        <option value="">Pick a size group…</option>
                        {sizeGroups.map(g => <option key={g.id} value={g.id}>{g.name} ({g.sizes.join(', ')})</option>)}
                      </select>
                      <div className="flex flex-wrap gap-1 mt-1">
                        {(sizeGroups.find(g => g.id === +newItem.size_group_id)?.sizes ?? []).map(sz => (
                          <button key={sz} type="button"
                            onClick={() => toggleSize(sz)}
                            className={`px-2 py-0.5 rounded border text-xs font-medium transition-colors ${
                              newItem.sizes.includes(sz)
                                ? 'bg-[#002B5B] text-white border-[#002B5B]'
                                : 'bg-white text-gray-600 border-gray-200 hover:border-[#002B5B]'
                            }`}>{sz}</button>
                        ))}
                      </div>
                      <div className="flex gap-2">
                        <input type="text" placeholder="Custom size (e.g. 3XL)" value={newItem.custom_size}
                          onChange={e => setNewItem(p => ({ ...p, custom_size: e.target.value }))}
                          onKeyDown={e => e.key === 'Enter' && addCustomSize()}
                          className="flex-1 border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                        <button type="button" onClick={addCustomSize}
                          className="px-3 py-2 bg-gray-100 rounded-lg text-sm hover:bg-gray-200 transition-colors">Add</button>
                      </div>
                      {sizePreview.length > 0 && (
                        <div className="bg-gray-50 rounded-lg p-2 text-xs text-gray-600">
                          <span className="font-medium">Will create: </span>
                          {sizePreview.map(s => `${newItem.item_code}-${s}`).join(', ')}
                        </div>
                      )}
                    </div>

                    {/* GST / Statutory */}
                    <div className="space-y-2">
                      <label className="text-xs font-medium text-gray-600 uppercase tracking-wide">GST / Statutory</label>
                      <div className="grid grid-cols-2 gap-3 bg-gray-50 border border-gray-100 rounded-xl p-3">
                        <div className="space-y-1">
                          <label className="text-xs font-medium text-gray-500 uppercase tracking-wide">Alias</label>
                          <input type="text" value={newItem.alias}
                            onChange={e => setNewItem(p => ({ ...p, alias: e.target.value }))}
                            placeholder="Alternate name"
                            className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                        </div>
                        <div className="space-y-1">
                          <label className="text-xs font-medium text-gray-500 uppercase tracking-wide">GST Applicability</label>
                          <select value={newItem.gst_applicability}
                            onChange={e => setNewItem(p => ({ ...p, gst_applicability: e.target.value }))}
                            className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]">
                            <option>Applicable</option>
                            <option>Not Applicable</option>
                            <option>Exempted</option>
                          </select>
                        </div>
                        <div className="space-y-1">
                          <label className="text-xs font-medium text-gray-500 uppercase tracking-wide">Type of Supply</label>
                          <select value={newItem.type_of_supply}
                            onChange={e => setNewItem(p => ({ ...p, type_of_supply: e.target.value }))}
                            className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]">
                            <option>Goods</option>
                            <option>Services</option>
                          </select>
                        </div>
                        <div className="space-y-1">
                          <label className="text-xs font-medium text-gray-500 uppercase tracking-wide">Rate of Duty (GST %)</label>
                          <input type="number" min="0" max="28" step="0.1" value={newItem.gst_rate}
                            onChange={e => setNewItem(p => ({ ...p, gst_rate: e.target.value }))}
                            placeholder="0"
                            className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                        </div>
                      </div>
                    </div>

                    {/* Ordered Routing */}
                    <div className="space-y-2">
                      <label className="text-xs font-medium text-gray-600 uppercase tracking-wide">Production Routing (in order)</label>
                      {/* Available processes */}
                      <div className="flex flex-wrap gap-1">
                        {routingSteps
                          .filter(r => !newItem.routing_step_ids.includes(r.id))
                          .map(r => (
                            <button key={r.id} type="button" onClick={() => toggleRoutingStep(r.id)}
                              className="px-2 py-0.5 rounded border text-xs font-medium bg-white text-gray-600 border-gray-200 hover:border-[#002B5B] hover:text-[#002B5B] transition-colors">
                              + {r.name}
                            </button>
                          ))}
                      </div>
                      {/* Selected in order */}
                      {newItem.routing_step_ids.length > 0 && (
                        <div className="space-y-1 mt-1">
                          {newItem.routing_step_ids.map((stepId, idx) => {
                            const step = routingSteps.find(r => r.id === stepId)
                            return step ? (
                              <div key={stepId} className="flex items-center gap-2 bg-[#002B5B]/5 border border-[#002B5B]/20 rounded-lg px-3 py-1.5">
                                <span className="text-xs font-bold text-[#002B5B] w-4">{idx + 1}.</span>
                                <span className="text-xs font-medium text-gray-800 flex-1">{step.name}</span>
                                <div className="flex gap-1">
                                  <button type="button" onClick={() => moveRoutingStep(idx, -1)} disabled={idx === 0}
                                    className="text-gray-400 hover:text-gray-600 disabled:opacity-30 text-xs px-1">↑</button>
                                  <button type="button" onClick={() => moveRoutingStep(idx, 1)} disabled={idx === newItem.routing_step_ids.length - 1}
                                    className="text-gray-400 hover:text-gray-600 disabled:opacity-30 text-xs px-1">↓</button>
                                  <button type="button" onClick={() => toggleRoutingStep(stepId)}
                                    className="text-red-400 hover:text-red-600 text-xs px-1 ml-1">✕</button>
                                </div>
                              </div>
                            ) : null
                          })}
                        </div>
                      )}
                    </div>

                    {newItemErr && <p className="text-red-500 text-sm">{newItemErr}</p>}
                    <button onClick={handleCreateItem}
                      disabled={createItemMut.isPending}
                      className="w-full bg-[#002B5B] text-white py-3 rounded-xl font-medium hover:bg-[#003d80] disabled:opacity-50 transition-colors">
                      {createItemMut.isPending ? 'Creating…' : 'Create Item'}
                    </button>
                  </div>
                </div>
              )}

              {/* Edit Item Slide-over */}
              {showEditItem && editItem && (
                <div className="fixed inset-0 bg-black/40 z-50 flex justify-end" onClick={() => setShowEditItem(false)}>
                  <div className="bg-white w-full max-w-lg h-full overflow-y-auto shadow-xl p-6 space-y-5" onClick={e => e.stopPropagation()}>
                    <div className="flex items-center justify-between">
                      <div>
                        <h2 className="text-lg font-bold text-gray-900">Edit Item</h2>
                        <p className="text-xs font-mono text-[#002B5B]">{editItem.item_code}</p>
                      </div>
                      <button onClick={() => setShowEditItem(false)} className="text-gray-400 hover:text-gray-600 text-xl">✕</button>
                    </div>

                    <div className="rounded-xl border border-gray-200 bg-slate-50 p-3 flex flex-wrap items-center gap-3">
                      <img
                        key={editImgBust}
                        src={itemImageUrl(editItem.item_code, editImgBust || Date.now())}
                        alt=""
                        className="w-20 h-20 object-cover rounded-lg border border-gray-200 bg-white"
                        onError={e => { (e.target as HTMLImageElement).style.visibility = 'hidden' }}
                      />
                      <div className="space-y-1.5 min-w-0 flex-1">
                        <p className="text-xs font-semibold text-gray-700 uppercase tracking-wide">Product image</p>
                        <p className="text-[11px] text-gray-500">Auto-optimized to ≤100KB. Shown on JO / PO / JWO prints.</p>
                        <div className="flex flex-wrap gap-2">
                          <button type="button" disabled={editImgBusy}
                            onClick={() => editImgRef.current?.click()}
                            className="text-xs px-3 py-1.5 bg-[#002B5B] text-white rounded-lg disabled:opacity-50">
                            {editImgBusy ? 'Uploading…' : 'Upload / Replace'}
                          </button>
                          <button type="button" disabled={editImgBusy}
                            onClick={() => void removeEditItemImage()}
                            className="text-xs px-3 py-1.5 border border-red-200 text-red-600 rounded-lg disabled:opacity-50">
                            Remove
                          </button>
                        </div>
                        <input ref={editImgRef} type="file" accept="image/*" className="hidden"
                          onChange={e => {
                            const f = e.target.files?.[0]
                            if (f) void uploadEditItemImage(f)
                            e.target.value = ''
                          }} />
                      </div>
                    </div>

                    <div className="grid grid-cols-2 gap-3">
                      {([
                        ['item_name',      'Item Name *',    'text'],
                        ['hsn_code',       'HSN Code',       'text'],
                        ['season',         'Season',         'text'],
                        ['launch_date',    'Launch Date',    'date'],
                        ['selling_price',  'Selling Price ₹','number'],
                        ['purchase_price', 'Cost Price ₹',  'number'],
                      ] as [string, string, string][]).map(([key, label, type]) => (
                        <div key={key} className="space-y-1">
                          <label className="text-xs font-medium text-gray-600 uppercase tracking-wide">{label}</label>
                          <input type={type} value={(editItem as any)[key]}
                            onChange={e => setEditItem(p => p ? { ...p, [key]: e.target.value } : p)}
                            className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                        </div>
                      ))}
                      <div className="space-y-1">
                        <label className="text-xs font-medium text-gray-600 uppercase tracking-wide">Item Type *</label>
                        <select value={editItem.item_type_id}
                          onChange={e => setEditItem(p => p ? { ...p, item_type_id: +e.target.value } : p)}
                          className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]">
                          {itemTypes.map(t => <option key={t.id} value={t.id}>{t.name}</option>)}
                        </select>
                      </div>
                      <div className="space-y-1">
                        <label className="text-xs font-medium text-gray-600 uppercase tracking-wide">Merchant</label>
                        <select value={editItem.merchant_code}
                          onChange={e => setEditItem(p => p ? { ...p, merchant_code: e.target.value } : p)}
                          className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]">
                          <option value="">— None —</option>
                          {merchants.map(m => <option key={m.id} value={m.merchant_code}>{m.merchant_code} — {m.merchant_name}</option>)}
                        </select>
                      </div>
                      <div className="space-y-1">
                        <label className="text-xs font-medium text-gray-600 uppercase tracking-wide">UOM <span className="text-red-500">*</span></label>
                        <select value={editItem.uom}
                          onChange={e => setEditItem(p => p ? { ...p, uom: e.target.value } : p)}
                          className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]">
                          {UOM_OPTIONS.map(u => <option key={u}>{u}</option>)}
                        </select>
                      </div>
                      <div className="space-y-1 col-span-2">
                        <label className="text-xs font-medium text-gray-600 uppercase tracking-wide">Procurement type</label>
                        <select value={editItem.procurement_type}
                          onChange={e => setEditItem(p => p ? { ...p, procurement_type: e.target.value } : p)}
                          className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]">
                          {PROCUREMENT_TYPES.map(p => <option key={p || '—'} value={p}>{p || '— Not set —'}</option>)}
                        </select>
                      </div>
                    </div>

                    <div className="space-y-2">
                      <label className="text-xs font-medium text-gray-600 uppercase tracking-wide">Add New Sizes</label>
                      {editItem.existing_sizes.length > 0 && (
                        <div className="flex flex-wrap gap-1 mb-1">
                          {editItem.existing_sizes.map(sz => (
                            <span key={sz} className="px-2 py-0.5 rounded bg-[#002B5B]/10 border border-[#002B5B]/20 text-xs font-semibold text-[#002B5B]">{sz}</span>
                          ))}
                        </div>
                      )}
                      <div className="flex flex-wrap gap-1">
                        {sizeGroups.flatMap(g => g.sizes).filter((s, i, arr) => arr.indexOf(s) === i)
                          .filter(s => !editItem.existing_sizes.includes(s))
                          .map(sz => {
                            const selected = editItem.add_sizes.includes(sz)
                            return (
                              <button key={sz} type="button"
                                onClick={() => setEditItem(p => p ? { ...p, add_sizes: selected ? p.add_sizes.filter(x => x !== sz) : [...p.add_sizes, sz] } : p)}
                                className={`px-2 py-0.5 rounded border text-xs font-medium transition-colors ${selected ? 'bg-[#002B5B] text-white border-[#002B5B]' : 'bg-white text-gray-600 border-gray-200 hover:border-[#002B5B] hover:text-[#002B5B]'}`}>
                                {sz}
                              </button>
                            )
                          })}
                      </div>
                      <div className="flex gap-2 mt-1">
                        <input
                          type="text"
                          placeholder="Custom size (e.g. 5XL)"
                          value={editItem.edit_custom_size}
                          onChange={e => setEditItem(p => p ? { ...p, edit_custom_size: e.target.value.toUpperCase() } : p)}
                          onKeyDown={e => {
                            if (e.key === 'Enter') {
                              e.preventDefault()
                              const s = editItem.edit_custom_size.trim().toUpperCase()
                              if (s && !editItem.existing_sizes.includes(s) && !editItem.add_sizes.includes(s))
                                setEditItem(p => p ? { ...p, add_sizes: [...p.add_sizes, s], edit_custom_size: '' } : p)
                            }
                          }}
                          className="flex-1 border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                        <button type="button"
                          onClick={() => {
                            const s = editItem.edit_custom_size.trim().toUpperCase()
                            if (s && !editItem.existing_sizes.includes(s) && !editItem.add_sizes.includes(s))
                              setEditItem(p => p ? { ...p, add_sizes: [...p.add_sizes, s], edit_custom_size: '' } : p)
                          }}
                          className="px-3 py-2 rounded-lg bg-[#002B5B] text-white text-xs font-semibold hover:bg-[#003d7a]">
                          + Add
                        </button>
                      </div>
                      {editItem.add_sizes.length > 0 && (
                        <div className="flex flex-wrap gap-1 mt-1">
                          {editItem.add_sizes.map(sz => (
                            <span key={sz} className="flex items-center gap-1 px-2 py-0.5 rounded bg-green-50 border border-green-300 text-xs font-semibold text-green-700">
                              {sz}
                              <button type="button" onClick={() => setEditItem(p => p ? { ...p, add_sizes: p.add_sizes.filter(x => x !== sz) } : p)} className="text-green-500 hover:text-red-500 leading-none">✕</button>
                            </span>
                          ))}
                        </div>
                      )}
                    </div>

                    <div className="space-y-2">
                      <label className="text-xs font-medium text-gray-600 uppercase tracking-wide">Production Routing (in order)</label>
                      <div className="flex flex-wrap gap-1">
                        {routingSteps
                          .filter(r => !editItem.routing_step_ids.includes(r.id))
                          .map(r => (
                            <button key={r.id} type="button" onClick={() => toggleEditRoutingStep(r.id)}
                              className="px-2 py-0.5 rounded border text-xs font-medium bg-white text-gray-600 border-gray-200 hover:border-[#002B5B] hover:text-[#002B5B] transition-colors">
                              + {r.name}
                            </button>
                          ))}
                      </div>
                      {editItem.routing_step_ids.length > 0 ? (
                        <div className="space-y-1 mt-1">
                          {editItem.routing_step_ids.map((stepId, idx) => {
                            const step = routingSteps.find(r => r.id === stepId)
                            return step ? (
                              <div key={stepId} className="flex items-center gap-2 bg-[#002B5B]/5 border border-[#002B5B]/20 rounded-lg px-3 py-1.5">
                                <span className="text-xs font-bold text-[#002B5B] w-4">{idx + 1}.</span>
                                <span className="text-xs font-medium text-gray-800 flex-1">{step.name}</span>
                                <div className="flex gap-1">
                                  <button type="button" onClick={() => moveEditRoutingStep(idx, -1)} disabled={idx === 0}
                                    className="text-gray-400 hover:text-gray-600 disabled:opacity-30 text-xs px-1">↑</button>
                                  <button type="button" onClick={() => moveEditRoutingStep(idx, 1)} disabled={idx === editItem.routing_step_ids.length - 1}
                                    className="text-gray-400 hover:text-gray-600 disabled:opacity-30 text-xs px-1">↓</button>
                                  <button type="button" onClick={() => toggleEditRoutingStep(stepId)}
                                    className="text-red-400 hover:text-red-600 text-xs px-1 ml-1">✕</button>
                                </div>
                              </div>
                            ) : null
                          })}
                        </div>
                      ) : (
                        <p className="text-xs text-gray-400">No routing assigned — add processes above.</p>
                      )}
                    </div>

                    {editItemErr && <p className="text-red-500 text-sm">{editItemErr}</p>}
                    <button
                      onClick={() => updateItemMut.mutate({
                        id: editItem.id,
                        body: {
                          item_name:      editItem.item_name,
                          item_type_id:   editItem.item_type_id,
                          hsn_code:       editItem.hsn_code,
                          season:         editItem.season,
                          merchant_code:  editItem.merchant_code,
                          selling_price:  parseFloat(editItem.selling_price) || 0,
                          purchase_price: parseFloat(editItem.purchase_price) || 0,
                          launch_date:    editItem.launch_date,
                          uom:            editItem.uom,
                          procurement_type: editItem.procurement_type || '',
                          routing_step_ids: editItem.routing_step_ids,
                          add_sizes:      editItem.add_sizes.length > 0 ? editItem.add_sizes : undefined,
                        }
                      })}
                      disabled={updateItemMut.isPending}
                      className="w-full bg-[#002B5B] text-white py-3 rounded-xl font-medium hover:bg-[#003d80] disabled:opacity-50 transition-colors">
                      {updateItemMut.isPending ? 'Saving…' : 'Save Changes'}
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* ================================================================
              TAB 2 — BOM BUILDER
              ================================================================ */}
          {activeTab === 'bom' && (
            <div className="space-y-4">
              {/* BOM sub-tabs */}
              <div className="flex gap-1 border-b border-gray-200 pb-0">
                {([['builder', '🧩 BOM Builder'], ['list', '📋 All BOMs']] as const).map(([id, label]) => (
                  <button key={id} onClick={() => setBomSubTab(id)}
                    className={`px-4 py-2 text-sm font-medium rounded-t-lg transition-colors ${bomSubTab === id ? 'border-b-2 border-[#002B5B] text-[#002B5B] bg-blue-50' : 'text-gray-500 hover:text-gray-700'}`}>
                    {label}
                  </button>
                ))}
              </div>

            {bomSubTab === 'list' ? (
              /* ── ALL BOMs LIST ─────────────────────────────────────── */
              <div className="overflow-x-auto rounded-xl border border-gray-200">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="bg-gray-50 border-b border-gray-200">
                      {['Item Code', 'Item Name', 'BOM Name', 'Applies To', 'Lines', 'Mat Cost', 'CMT', 'Total', 'Status', ''].map(h => (
                        <th key={h} className="px-3 py-2.5 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide whitespace-nowrap">{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-gray-100">
                    {allBoms.length === 0 ? (
                      <tr><td colSpan={10} className="px-4 py-8 text-center text-gray-400 text-sm">No BOMs created yet.</td></tr>
                    ) : allBoms.map(b => (
                      <tr key={b.id} className="hover:bg-gray-50 transition-colors">
                        <td className="px-3 py-2 font-mono font-medium text-[#002B5B] text-xs">{b.item_code}</td>
                        <td className="px-3 py-2 text-gray-700 text-xs max-w-[160px] truncate">{b.item_name}</td>
                        <td className="px-3 py-2 font-medium text-gray-800 text-xs">{b.bom_name}</td>
                        <td className="px-3 py-2 text-xs text-gray-500">{b.applies_to === 'all' ? 'All sizes' : b.applies_to}</td>
                        <td className="px-3 py-2 text-xs text-gray-600">{b.line_count}</td>
                        <td className="px-3 py-2 text-xs tabular-nums">{fmt(b.lines_total)}</td>
                        <td className="px-3 py-2 text-xs tabular-nums text-amber-700">{(b.cmt_cost || b.other_cost) ? fmt((b.cmt_cost ?? 0) + (b.other_cost ?? 0)) : '—'}</td>
                        <td className="px-3 py-2 text-xs tabular-nums font-semibold text-[#002B5B]">{fmt(b.grand_total)}</td>
                        <td className="px-3 py-2">
                          {b.is_certified
                            ? <span className="text-xs bg-green-100 text-green-700 px-2 py-0.5 rounded-full font-medium">🔒 Certified</span>
                            : <span className="text-xs bg-yellow-50 text-yellow-700 px-2 py-0.5 rounded-full">Draft</span>}
                        </td>
                        <td className="px-3 py-2">
                          <button
                            onClick={() => { setBomSubTab('builder'); setBomItemId(b.item_id); setBomItemName(b.item_code + ' — ' + b.item_name); setSelectedBomId(b.id) }}
                            className="text-[#002B5B] hover:text-[#003d80] text-xs px-2 py-1 rounded hover:bg-blue-50 transition-colors">
                            Open
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
            <div className="flex gap-5 min-h-[500px]">
              {/* Left: Item selector */}
              <div className="w-64 flex-shrink-0 space-y-3">
                <div className="text-xs font-semibold text-gray-500 uppercase tracking-wide">Select Item</div>
                <input type="text" placeholder="Search item code / name…"
                  value={bomItemSearch} onChange={e => setBomItemSearch(e.target.value)}
                  className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                {bomItemSearch.length >= 2 && bomSearchResults.length > 0 && (
                  <div className="border border-gray-200 rounded-lg divide-y divide-gray-100 max-h-60 overflow-y-auto bg-white shadow-sm">
                    {bomSearchResults.map(it => (
                      <button key={it.id} onClick={() => {
                        setBomItemId(it.id); setBomItemName(it.item_code + ' — ' + it.item_name)
                        setBomItemSearch(''); setSelectedBomId(null); setCertifyErr('')
                      }}
                        className="w-full text-left px-3 py-2 hover:bg-blue-50 transition-colors">
                        <div className="text-xs font-mono font-medium text-[#002B5B]">{it.item_code}</div>
                        <div className="text-xs text-gray-500">{it.item_name}</div>
                      </button>
                    ))}
                  </div>
                )}
                {bomItemId && (
                  <div className="bg-blue-50 border border-blue-200 rounded-lg p-2 text-xs font-medium text-blue-800">
                    {bomItemName}
                  </div>
                )}
              </div>

              {/* Right: BOM panel */}
              <div className="flex-1 space-y-4">
                {!bomItemId ? (
                  <div className="flex items-center justify-center h-64 text-gray-400 text-sm">
                    Search and select an item to view/edit its BOM
                  </div>
                ) : (
                  <>
                    {/* BOM list */}
                    <div className="flex items-center gap-2 flex-wrap">
                      <span className="text-xs font-semibold text-gray-500 uppercase tracking-wide mr-1">BOMs:</span>
                      {boms.map(b => (
                        <button key={b.id} onClick={() => { setSelectedBomId(b.id); setCertifyErr('') }}
                          className={`px-3 py-1 rounded-full text-xs font-medium border transition-colors flex items-center gap-1 ${
                            selectedBomId === b.id
                              ? 'bg-[#002B5B] text-white border-[#002B5B]'
                              : 'bg-white text-gray-700 border-gray-200 hover:border-[#002B5B]'
                          }`}>
                          {b.is_certified ? '🔒' : ''}{b.bom_name}
                          {b.applies_to !== 'all' && <span className="ml-1 opacity-70">({b.applies_to})</span>}
                          <span className="ml-1 opacity-60">[{b.line_count}]</span>
                        </button>
                      ))}
                      <button onClick={() => setShowNewBOM(true)}
                        className="px-3 py-1 rounded-full text-xs font-medium border border-dashed border-gray-300 text-gray-500 hover:border-[#002B5B] hover:text-[#002B5B] transition-colors">
                        + Add BOM
                      </button>
                    </div>

                    {/* New BOM form */}
                    {showNewBOM && (
                      <div className="bg-gray-50 border border-gray-200 rounded-xl p-4 space-y-3">
                        <div className="flex gap-3 flex-wrap">
                          <div className="flex-1 space-y-1">
                            <label className="text-xs font-medium text-gray-600">BOM Name</label>
                            <input
  type="text"
  value={`BOM-${bomItemName?.split(' — ')[0] || 'ITEM'}-${Date.now()}`}
  readOnly
  className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm bg-gray-50 text-gray-500"
/>
                          </div>
                          <div className="w-48 space-y-1">
                            <label className="text-xs font-medium text-gray-600">BOM Name</label>
<input
  type="text"
  value={`BOM-${bomItemName?.split(' — ')[0] || 'ITEM'}-${Date.now()}`}
  readOnly
  className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm bg-gray-50 text-gray-500"
/>
                          </div>
                        </div>
                        <div className="flex gap-2">
                          <button
  onClick={() =>
    createBOMMut.mutate({
      bom_name: `BOM-${bomItemName?.split(' — ')[0] || 'ITEM'}-${Date.now()}`,
      applies_to: newBOMApply || 'all',
    })
  }
                            className="bg-[#002B5B] text-white text-xs px-4 py-2 rounded-lg hover:bg-[#003d80] transition-colors">
                            Create BOM
                          </button>
                          <button onClick={() => setShowNewBOM(false)}
                            className="text-gray-500 text-xs px-3 py-2 rounded-lg hover:bg-gray-100 transition-colors">
                            Cancel
                          </button>
                        </div>
                      </div>
                    )}

                    {/* BOM Detail */}
                    {selectedBomId && bomDetail && (
                      <div className="space-y-4">
                        {/* BOM header bar */}
                        <div className="flex items-center justify-between flex-wrap gap-2">
                          <div className="flex items-center gap-2 flex-wrap">
                            <span className="text-sm font-semibold text-gray-800">{bomDetail.bom_name}</span>
                            <span className="text-xs bg-gray-100 text-gray-600 px-2 py-0.5 rounded-full">
                              {bomDetail.applies_to === 'all' ? 'All sizes' : `Sizes: ${bomDetail.applies_to}`}
                            </span>
                            {bomDetail.is_certified ? (
                              <span className="text-xs bg-green-100 text-green-700 px-2 py-0.5 rounded-full font-medium flex items-center gap-1">
                                🔒 Certified {bomDetail.certified_by && `by ${bomDetail.certified_by}`}
                              </span>
                            ) : (
                              <span className="text-xs bg-yellow-50 text-yellow-700 px-2 py-0.5 rounded-full">Draft</span>
                            )}
                          </div>
                          <div className="flex gap-2 items-center">
                            {bomDetail.is_certified ? (
                              <button
                                onClick={() => { if (confirm('Remove certification? This will allow editing.')) uncertifyBOMMut.mutate(selectedBomId) }}
                                disabled={uncertifyBOMMut.isPending}
                                className="text-xs text-orange-600 hover:text-orange-800 px-2 py-1 rounded hover:bg-orange-50 transition-colors border border-orange-200">
                                🔓 Uncertify
                              </button>
                            ) : (
                              <button
                                onClick={() => { if (confirm('Certify this BOM? Regular users will not be able to edit it.')) certifyBOMMut.mutate(selectedBomId) }}
                                disabled={certifyBOMMut.isPending}
                                className="text-xs text-green-600 hover:text-green-800 px-2 py-1 rounded hover:bg-green-50 transition-colors border border-green-200">
                                ✓ Certify BOM
                              </button>
                            )}
                            <button onClick={() => setShowCopyBOM(true)}
                              className="text-xs text-blue-600 hover:text-blue-800 px-2 py-1 rounded hover:bg-blue-50 transition-colors">
                              Copy BOM
                            </button>
                            {!bomDetail.is_certified && (
                              <button onClick={() => { if (confirm('Delete this BOM?')) deleteBOMMut.mutate(selectedBomId) }}
                                className="text-xs text-red-500 hover:text-red-700 px-2 py-1 rounded hover:bg-red-50 transition-colors">
                                Delete BOM
                              </button>
                            )}
                          </div>
                        </div>

                        {certifyErr && (
                          <p className="text-xs text-red-600 bg-red-50 border border-red-200 rounded-lg px-3 py-2">{certifyErr}</p>
                        )}

                        {/* Copy BOM modal */}
                        {showCopyBOM && (
                          <div className="bg-gray-50 border border-gray-200 rounded-xl p-4 space-y-3">
                            <p className="text-sm font-medium text-gray-700">Copy BOM to another item</p>
                            <div className="space-y-2">
                              <input type="text" placeholder="Search target item…" value={copyTargetSearch}
                                onChange={e => { setCopyTargetSearch(e.target.value); setCopyTargetId(null) }}
                                className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                              {copyTargetSearch.length >= 2 && copyTargetResults.length > 0 && !copyTargetId && (
                                <div className="border border-gray-200 rounded-lg divide-y divide-gray-100 max-h-40 overflow-y-auto bg-white shadow-sm">
                                  {copyTargetResults.map(it => (
                                    <button key={it.id} onClick={() => { setCopyTargetId(it.id); setCopyTargetName(it.item_code + ' — ' + it.item_name); setCopyTargetSearch('') }}
                                      className="w-full text-left px-3 py-2 hover:bg-blue-50 text-xs transition-colors">
                                      <span className="font-mono font-medium text-[#002B5B]">{it.item_code}</span> — {it.item_name}
                                    </button>
                                  ))}
                                </div>
                              )}
                              {copyTargetId && <div className="text-xs text-blue-800 bg-blue-50 border border-blue-200 rounded px-2 py-1">{copyTargetName}</div>}
                              <input type="text" placeholder="New BOM name" value={copyName}
                                onChange={e => setCopyName(e.target.value)}
                                className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                            </div>
                            <div className="flex gap-2">
                              <button
                                onClick={() => copyTargetId && copyBOMMut.mutate({ target_item_id: copyTargetId, new_name: copyName || 'Copied BOM' })}
                                disabled={!copyTargetId}
                                className="bg-[#002B5B] text-white text-xs px-4 py-2 rounded-lg hover:bg-[#003d80] disabled:opacity-50 transition-colors">Copy</button>
                              <button onClick={() => setShowCopyBOM(false)}
                                className="text-gray-500 text-xs px-3 py-2 rounded-lg hover:bg-gray-100 transition-colors">Cancel</button>
                            </div>
                          </div>
                        )}

                        {/* Material / Component Lines table */}
                        <div>
                          <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide mb-2">🧵 Material / Component Lines</p>
                        </div>
                        <div className="overflow-x-auto rounded-xl border border-gray-200">
                          <table className="w-full text-xs">
                            <thead>
                              <tr className="bg-gray-50 border-b border-gray-200">
                                {['Component', 'Type', 'Qty', 'Unit', 'Rate ₹', 'Process', 'Shrink%', 'Waste%', 'Net Qty', 'Amount ₹', 'Remarks', ''].map(h => (
                                  <th key={h} className="px-3 py-2.5 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide whitespace-nowrap">{h}</th>
                                ))}
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-gray-100">
                              {matLines.map(l => (
                                <tr key={l.id} className="hover:bg-gray-50 transition-colors">
                                  <td className="px-3 py-2 font-medium text-gray-800">{l.component_name}</td>
                                  <td className="px-3 py-2">
                                    <span className="bg-gray-100 text-gray-600 px-1.5 py-0.5 rounded text-xs">{l.component_type}</span>
                                  </td>
                                  <td className="px-3 py-2 tabular-nums">{l.quantity}</td>
                                  <td className="px-3 py-2 text-gray-500">{l.unit}</td>
                                  <td className="px-3 py-2 tabular-nums">{l.rate.toLocaleString('en-IN')}</td>
                                  <td className="px-3 py-2 text-gray-500">{l.process_name || '—'}</td>
                                  <td className="px-3 py-2 tabular-nums text-orange-600">{l.shrinkage_pct > 0 ? l.shrinkage_pct + '%' : '—'}</td>
                                  <td className="px-3 py-2 tabular-nums text-orange-600">{l.wastage_pct > 0 ? l.wastage_pct + '%' : '—'}</td>
                                  <td className="px-3 py-2 tabular-nums text-gray-700">{fmtN(netQty(l))}</td>
                                  <td className="px-3 py-2 tabular-nums font-medium text-gray-900">{lineAmt(l).toLocaleString('en-IN', { maximumFractionDigits: 0 })}</td>
                                  <td className="px-3 py-2 text-gray-400 max-w-[120px] truncate">{l.remarks || '—'}</td>
                                  <td className="px-3 py-2">
                                    {!bomDetail.is_certified && (
                                      <button onClick={() => deleteLineMut.mutate({ bomId: selectedBomId, lineId: l.id })}
                                        className="text-red-400 hover:text-red-600 transition-colors">✕</button>
                                    )}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                          {matLines.length === 0 && (
                            <div className="text-center py-8 text-gray-400 text-sm">No material lines yet. Add components below.</div>
                          )}
                        </div>

                        {/* Add Line form — hidden when certified */}
                        {!bomDetail.is_certified && (
                          !showAddLine ? (
                            <button onClick={() => { setShowAddLine(true); setCertifyErr('') }}
                              className="text-sm text-[#002B5B] hover:text-[#003d80] font-medium border border-dashed border-[#002B5B]/30 rounded-lg px-4 py-2 hover:bg-blue-50 transition-colors w-full">
                              + Add Component
                            </button>
                          ) : (
                            <div className="bg-gray-50 border border-gray-200 rounded-xl p-4 space-y-3">
                              <p className="text-xs font-semibold text-gray-700 uppercase tracking-wide">Add Component (from Item Master)</p>

                              {/* Component item search */}
                              <div className="space-y-1">
                                <label className="text-xs text-gray-500">Component Item *</label>
                                {newLine.component_item_id ? (
                                  <div className="flex items-center gap-2 bg-blue-50 border border-blue-200 rounded-lg px-3 py-2">
                                    <span className="text-xs font-medium text-blue-800 flex-1">{newLine.component_name}</span>
                                    <button onClick={() => setNewLine(p => ({ ...p, component_item_id: null, component_name: '' }))}
                                      className="text-gray-400 hover:text-red-500 text-xs">✕</button>
                                  </div>
                                ) : (
                                  <div className="relative">
                                    <input type="text" placeholder="Type item code or name to search…" value={compSearch}
                                      onChange={e => setCompSearch(e.target.value)}
                                      className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                                    {compSearch.length >= 2 && compSearchResults.length > 0 && (
                                      <div className="absolute z-10 top-full mt-1 w-full border border-gray-200 rounded-lg divide-y divide-gray-100 max-h-48 overflow-y-auto bg-white shadow-lg">
                                        {compSearchResults.map(it => (
                                          <button key={it.id} onClick={() => {
                                            setNewLine(p => ({
                                              ...p,
                                              component_item_id: it.id,
                                              component_name: it.item_code + ' — ' + it.item_name,
                                              component_type: (it.item_type_code || 'RM').toUpperCase(),
                                            }))
                                            setCompSearch('')
                                          }}
                                            className="w-full text-left px-3 py-2 hover:bg-blue-50 transition-colors">
                                            <div className="text-xs font-mono font-medium text-[#002B5B]">{it.item_code}</div>
                                            <div className="text-xs text-gray-500">{it.item_name} · {it.item_type_code}</div>
                                          </button>
                                        ))}
                                      </div>
                                    )}
                                  </div>
                                )}
                              </div>

                              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                                <div className="space-y-1">
                                  <label className="text-xs text-gray-500">Type</label>
                                  <select value={newLine.component_type}
                                    onChange={e => setNewLine(p => ({ ...p, component_type: e.target.value }))}
                                    className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]">
                                    {COMPONENT_TYPES.map(t => <option key={t}>{t}</option>)}
                                  </select>
                                </div>
                                <div className="space-y-1">
                                  <label className="text-xs text-gray-500">Unit</label>
                                  <select value={newLine.unit}
                                    onChange={e => setNewLine(p => ({ ...p, unit: e.target.value }))}
                                    className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]">
                                    {UNITS.map(u => <option key={u}>{u}</option>)}
                                  </select>
                                </div>
                                {[
                                  ['quantity',      'Quantity',  'number'],
                                  ['rate',          'Rate ₹',    'number'],
                                  ['shrinkage_pct', 'Shrink %',  'number'],
                                  ['wastage_pct',   'Wastage %', 'number'],
                                ].map(([key, label, type]) => (
                                  <div key={key} className="space-y-1">
                                    <label className="text-xs text-gray-500">{label}</label>
                                    <input type={type} value={(newLine as any)[key]}
                                      onChange={e => setNewLine(p => ({ ...p, [key]: e.target.value }))}
                                      className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                                  </div>
                                ))}
                                <div className="space-y-1">
                                  <label className="text-xs text-gray-500">Process</label>
                                  <select value={newLine.process_id}
                                    onChange={e => setNewLine(p => ({ ...p, process_id: e.target.value }))}
                                    className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]">
                                    <option value="">— None —</option>
                                    {routingSteps.map(r => <option key={r.id} value={r.id}>{r.name}</option>)}
                                  </select>
                                </div>
                                <div className="col-span-2 space-y-1">
                                  <label className="text-xs text-gray-500">Remarks</label>
                                  <input type="text" value={newLine.remarks}
                                    onChange={e => setNewLine(p => ({ ...p, remarks: e.target.value }))}
                                    className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                                </div>
                              </div>
                              <div className="flex gap-2">
                                <button onClick={handleAddLine} disabled={addLineMut.isPending}
                                  className="bg-[#002B5B] text-white text-xs px-4 py-2 rounded-lg hover:bg-[#003d80] disabled:opacity-50 transition-colors">
                                  {addLineMut.isPending ? 'Adding…' : 'Add Component'}
                                </button>
                                <button onClick={() => { setShowAddLine(false); setNewLine(blankBOMLine()); setCompSearch(''); setCertifyErr('') }}
                                  className="text-gray-500 text-xs px-3 py-2 rounded-lg hover:bg-gray-100 transition-colors">Cancel</button>
                              </div>
                            </div>
                          )
                        )}

                        {/* ── Process Cost Lines ── */}
                        {!bomDetail.is_certified && (
                          <div className="space-y-3">
                            <div className="flex items-center justify-between">
                              <p className="text-xs font-semibold text-gray-700 uppercase tracking-wide">⚙️ Process Cost Lines</p>
                              <div className="flex gap-2">
                                {bomItemDetail?.routing && bomItemDetail.routing.length > 0 && svcLines.length === 0 && (
                                  <button
                                    onClick={() => {
                                      bomItemDetail.routing.forEach(r => {
                                        addLineMut.mutate({ component_name: r.name, component_type: 'SVC', quantity: 1, unit: 'PCS', rate: 0, process_id: r.id, shrinkage_pct: 0, wastage_pct: 0, remarks: '' })
                                      })
                                    }}
                                    className="text-xs text-blue-600 hover:text-blue-800 px-2 py-1 rounded hover:bg-blue-50 border border-blue-200 transition-colors">
                                    Auto-load from Routing
                                  </button>
                                )}
                                <button onClick={() => setShowAddSvc(v => !v)}
                                  className="text-xs text-[#002B5B] hover:text-[#003d80] px-2 py-1 rounded hover:bg-blue-50 border border-dashed border-[#002B5B]/30 transition-colors">
                                  {showAddSvc ? 'Cancel' : '+ Add Process'}
                                </button>
                              </div>
                            </div>

                            {svcLines.length > 0 && (
                              <div className="overflow-x-auto rounded-xl border border-gray-200">
                                <table className="w-full text-xs">
                                  <thead>
                                    <tr className="bg-gray-50 border-b border-gray-200">
                                      {['Process', 'Qty', 'Unit', 'Rate ₹', 'Amount ₹', 'Remarks', ''].map(h => (
                                        <th key={h} className="px-3 py-2 text-left font-semibold text-gray-500 uppercase tracking-wide">{h}</th>
                                      ))}
                                    </tr>
                                  </thead>
                                  <tbody className="divide-y divide-gray-100">
                                    {svcLines.map(l => (
                                      <tr key={l.id} className="hover:bg-gray-50">
                                        <td className="px-3 py-2 font-medium text-gray-800">{l.component_name}</td>
                                        <td className="px-3 py-2">
                                          <input
                                            type="number"
                                            value={l.quantity}
                                            disabled={!!bomDetail.is_certified}
                                            onChange={(e) => {
                                              const quantity = Number(e.target.value)
                                              setSvcLines(prev => prev.map(x =>
                                                x.id === l.id ? { ...x, quantity } : x
                                              ))
                                            }}
                                            onBlur={(e) => persistSvcLine({ ...l, quantity: Number(e.target.value), rate: Number(l.rate) || 0 })}
                                            className="w-16 border border-gray-300 rounded px-2 py-1 text-xs disabled:bg-gray-50"
                                          />
                                        </td>
                                        <td className="px-3 py-2 text-gray-500">{l.unit}</td>
                                        <td className="px-3 py-2">
                                          <input
                                            type="number"
                                            value={l.rate}
                                            disabled={!!bomDetail.is_certified}
                                            onChange={(e) => {
                                              const rate = Number(e.target.value)
                                              setSvcLines(prev => prev.map(x =>
                                                x.id === l.id ? { ...x, rate } : x
                                              ))
                                            }}
                                            onBlur={(e) => persistSvcLine({ ...l, rate: Number(e.target.value), quantity: Number(l.quantity) || 0 })}
                                            className="w-20 border border-gray-300 rounded px-2 py-1 text-xs disabled:bg-gray-50"
                                          />
                                        </td>
                                        <td className="px-3 py-2 tabular-nums font-medium">{fmt(lineAmt(l))}</td>
                                        <td className="px-3 py-2 text-gray-400">{l.remarks || '—'}</td>
                                        <td className="px-3 py-2">
                                          <button onClick={() => deleteLineMut.mutate({ bomId: selectedBomId!, lineId: l.id })}
                                            className="text-red-400 hover:text-red-600">✕</button>
                                        </td>
                                      </tr>
                                    ))}
                                  </tbody>
                                </table>
                              </div>
                            )}
                            {svcLines.length === 0 && (
                              <div className="text-xs text-gray-400 italic py-2 px-3 bg-gray-50 rounded-lg border border-dashed border-gray-200">
                                No process cost lines. Auto-load from routing or add manually.
                              </div>
                            )}

                            {showAddSvc && (
                              <div className="bg-gray-50 border border-gray-200 rounded-xl p-3 space-y-2">
                                <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                                  <div className="space-y-1">
                                    <label className="text-xs text-gray-500">Process *</label>
                                    <select value={newSvcLine.process_id}
                                      onChange={e => {
                                        const r = routingSteps.find(s => s.id === +e.target.value)
                                        setNewSvcLine(p => ({ ...p, process_id: e.target.value, name: r?.name ?? '' }))
                                      }}
                                      className="w-full border border-gray-200 rounded-lg px-2 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]">
                                      <option value="">— Select —</option>
                                      {routingSteps.map(r => <option key={r.id} value={r.id}>{r.name}</option>)}
                                    </select>
                                  </div>
                                  <div className="space-y-1">
                                    <label className="text-xs text-gray-500">Qty</label>
                                    <input type="number" value={newSvcLine.quantity} onChange={e => setNewSvcLine(p => ({ ...p, quantity: e.target.value }))}
                                      className="w-full border border-gray-200 rounded-lg px-2 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                                  </div>
                                  <div className="space-y-1">
                                    <label className="text-xs text-gray-500">Rate ₹</label>
                                    <input type="number" value={newSvcLine.rate} onChange={e => setNewSvcLine(p => ({ ...p, rate: e.target.value }))}
                                      className="w-full border border-gray-200 rounded-lg px-2 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                                  </div>
                                  <div className="col-span-2 space-y-1">
                                    <label className="text-xs text-gray-500">Remarks</label>
                                    <input type="text" value={newSvcLine.remarks} onChange={e => setNewSvcLine(p => ({ ...p, remarks: e.target.value }))}
                                      className="w-full border border-gray-200 rounded-lg px-2 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                                  </div>
                                </div>
                                <button
                                  onClick={() => {
                                    if (!newSvcLine.process_id) return
                                    addLineMut.mutate({ component_name: newSvcLine.name || 'Process', component_type: 'SVC', quantity: parseFloat(newSvcLine.quantity) || 1, unit: 'PCS', rate: parseFloat(newSvcLine.rate) || 0, process_id: +newSvcLine.process_id, shrinkage_pct: 0, wastage_pct: 0, remarks: newSvcLine.remarks })
                                    setNewSvcLine({ process_id: '', name: '', quantity: '1', unit: 'PCS', rate: '0', remarks: '' })
                                    setShowAddSvc(false)
                                  }}
                                  className="bg-[#002B5B] text-white text-xs px-3 py-1.5 rounded-lg hover:bg-[#003d80] transition-colors">
                                  Add Process Line
                                </button>
                              </div>
                            )}
                          </div>
                        )}

                        {/* ── CMT + Other + Grand Total ── */}
                        <div className="bg-gradient-to-r from-[#002B5B]/5 to-blue-50 border border-[#002B5B]/10 rounded-xl p-4 space-y-3">
                          <p className="text-xs font-semibold text-gray-700 uppercase tracking-wide">Cost Summary</p>
                          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 text-xs mb-1">
                            {Object.entries(costByType).filter(([t]) => t !== 'SVC').map(([type, amt]) => (
                              <div key={type} className="bg-white rounded-lg p-2 border border-gray-100">
                                <div className="text-gray-500">{type}</div>
                                <div className="font-semibold text-gray-900 mt-0.5">{fmt(amt)}</div>
                              </div>
                            ))}
                            {svcLines.length > 0 && (
                              <div className="bg-white rounded-lg p-2 border border-gray-100">
                                <div className="text-gray-500">Process (SVC)</div>
                                <div className="font-semibold text-gray-900 mt-0.5">{fmt(processCost)}</div>
                              </div>
                            )}
                          </div>
                          <div className="grid grid-cols-2 gap-3">
                            <div className="space-y-1">
                              <label className="text-xs text-gray-500">CMT Cost ₹</label>
                              <input type="number" value={bomCmtCost} onChange={e => setBomCmtCost(e.target.value)}
                                onBlur={() => updateBomCostsMut.mutate({ cmt_cost: parseFloat(bomCmtCost) || 0, other_cost: parseFloat(bomOtherCost) || 0 })}
                                disabled={!!bomDetail.is_certified}
                                className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B] disabled:bg-gray-50" />
                            </div>
                            <div className="space-y-1">
                              <label className="text-xs text-gray-500">Other Cost ₹</label>
                              <input type="number" value={bomOtherCost} onChange={e => setBomOtherCost(e.target.value)}
                                onBlur={() => updateBomCostsMut.mutate({ cmt_cost: parseFloat(bomCmtCost) || 0, other_cost: parseFloat(bomOtherCost) || 0 })}
                                disabled={!!bomDetail.is_certified}
                                className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B] disabled:bg-gray-50" />
                            </div>
                          </div>
                          <div className="flex items-center justify-between border-t border-[#002B5B]/10 pt-3">
                            <div className="text-xs text-gray-500 space-y-0.5">
                              <div>Material + Process: <span className="font-medium text-gray-700">{fmt(totalCost)}</span></div>
                              <div>CMT + Other: <span className="font-medium text-amber-700">{fmt((parseFloat(bomCmtCost) || 0) + (parseFloat(bomOtherCost) || 0))}</span></div>
                            </div>
                            <div className="text-right">
                              <div className="text-xs text-gray-500 uppercase tracking-wide">Grand Total</div>
                              <div className="text-xl font-extrabold text-[#002B5B]">{fmt(grandTotal)}</div>
                            </div>
                          </div>
                        </div>
                      </div>
                    )}
                  </>
                )}
              </div>
            </div>
            )}
            </div>
          )}

          {/* ================================================================
              TAB — SET COMPONENTS (multi-piece sets: Top/Pant/Dupatta)
              ================================================================ */}
          {activeTab === 'sets' && (
            <div className="space-y-4">
              <div className="bg-blue-50 border border-blue-100 rounded-xl p-4 text-sm text-blue-900">
                <p className="font-semibold">Multi-component set production</p>
                <p className="text-xs mt-1 text-blue-800">
                  Define which garment pieces make up one set for a style. When you create a <strong>Cutting</strong> job order for a size SKU,
                  the system creates one JO per component (e.g. <span className="font-mono">1001YKBEIGE-XS-TOP</span>, <span className="font-mono">…-PANT</span>, <span className="font-mono">…-DUPATTA</span>).
                  Use <strong>Production → Sets</strong> for Set Match at Finishing.
                </p>
              </div>
              <div className="flex gap-5 min-h-[420px]">
                <div className="w-64 flex-shrink-0 space-y-3">
                  <div className="text-xs font-semibold text-gray-500 uppercase tracking-wide">Select style / size SKU</div>
                  <input
                    type="text"
                    placeholder="Search e.g. 1001YKBEIGE…"
                    value={setItemSearch}
                    onChange={e => setSetItemSearch(e.target.value)}
                    className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]"
                  />
                  {setItemSearch.length >= 2 && setSearchResults.length > 0 && (
                    <div className="border border-gray-200 rounded-lg divide-y divide-gray-100 max-h-60 overflow-y-auto bg-white shadow-sm">
                      {setSearchResults.map(it => (
                        <button
                          key={it.id}
                          type="button"
                          onClick={() => {
                            setSetItemCode(it.item_code)
                            setSetItemName(it.item_name)
                            setSetItemSearch('')
                          }}
                          className="w-full text-left px-3 py-2 hover:bg-blue-50 transition-colors"
                        >
                          <div className="text-xs font-mono font-medium text-[#002B5B]">{it.item_code}</div>
                          <div className="text-xs text-gray-500">{it.item_name}</div>
                          <div className="text-[10px] text-gray-400 mt-0.5">
                            Style key: <span className="font-mono">{parentStyleKeyFromSku(it.item_code)}</span>
                          </div>
                        </button>
                      ))}
                    </div>
                  )}
                  {setItemCode && (
                    <div className="bg-blue-50 border border-blue-200 rounded-lg p-2 text-xs">
                      <div className="font-mono font-semibold text-[#002B5B]">{setItemCode}</div>
                      <div className="text-gray-600">{setItemName}</div>
                      <div className="text-gray-500 mt-1">Set BOM key: <span className="font-mono">{parentStyleKeyFromSku(setItemCode)}</span></div>
                    </div>
                  )}
                </div>
                <div className="flex-1">
                  {!setItemCode ? (
                    <div className="flex items-center justify-center h-64 text-gray-400 text-sm border border-dashed border-gray-200 rounded-xl">
                      Search and select a finished-good SKU to define its set components
                    </div>
                  ) : (
                    <SetBomPanel
                      key={setItemCode}
                      initialStyleKey={setItemCode}
                      initialStyleName={setItemName}
                      showSetMatch={false}
                    />
                  )}
                </div>
              </div>
            </div>
          )}

          {/* ================================================================
              TAB 3 — ROUTING MASTER
              ================================================================ */}
          {activeTab === 'routing' && (
            <div className="space-y-4 max-w-2xl">
              <div className="overflow-x-auto rounded-xl border border-gray-200">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="bg-gray-50 border-b border-gray-200">
                      {['#', 'Process Name', 'Description', 'Order', 'Action'].map(h => (
                        <th key={h} className="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide">{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-gray-100">
                    {routingSteps.map((r, i) => (
                      <tr key={r.id} className="hover:bg-gray-50 transition-colors">
                        <td className="px-4 py-3 text-gray-400 text-xs">{i + 1}</td>
                        <td className="px-4 py-3 font-medium text-gray-800">{r.name}</td>
                        <td className="px-4 py-3 text-gray-500">{r.description || '—'}</td>
                        <td className="px-4 py-3 text-gray-500">{r.sort_order}</td>
                        <td className="px-4 py-3">
                          <button onClick={() => { if (confirm(`Delete "${r.name}"?`)) deleteRouteMut.mutate(r.id) }}
                            className="text-red-400 hover:text-red-600 text-xs px-2 py-1 rounded hover:bg-red-50 transition-colors">
                            Delete
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Add routing step */}
              <div className="bg-gray-50 border border-gray-200 rounded-xl p-4 space-y-3">
                <p className="text-xs font-semibold text-gray-700 uppercase tracking-wide">Add Process</p>
                <div className="flex gap-3 flex-wrap">
                  <input type="text" placeholder="Process name *" value={newRoute.name}
                    onChange={e => setNewRoute(p => ({ ...p, name: e.target.value }))}
                    className="flex-1 min-w-[150px] border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                  <input type="text" placeholder="Description" value={newRoute.description}
                    onChange={e => setNewRoute(p => ({ ...p, description: e.target.value }))}
                    className="flex-1 min-w-[200px] border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                  <input type="number" placeholder="Sort #" value={newRoute.sort_order}
                    onChange={e => setNewRoute(p => ({ ...p, sort_order: e.target.value }))}
                    className="w-20 border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                  <button
                    onClick={() => createRouteMut.mutate({ name: newRoute.name, description: newRoute.description, sort_order: +newRoute.sort_order || 0 })}
                    disabled={!newRoute.name.trim()}
                    className="bg-[#002B5B] text-white text-sm px-4 py-2 rounded-lg hover:bg-[#003d80] disabled:opacity-50 transition-colors">
                    Add
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* ================================================================
              TAB 4 — IMPORT
              ================================================================ */}
          {activeTab === 'import' && (
            <div className="space-y-5 max-w-3xl">
              <div className="bg-blue-50 border border-blue-100 rounded-xl p-4">
                <p className="text-xs font-semibold text-blue-800 mb-2">Expected columns (Excel / CSV)</p>
                <div className="flex flex-wrap gap-1.5">
                  {['item_code *', 'item_name *', 'item_type', 'hsn_code', 'season', 'merchant_code', 'selling_price', 'purchase_price', 'sizes', 'launch_date', 'routing'].map(c => (
                    <span key={c} className={`px-2 py-0.5 rounded text-xs font-mono ${c.includes('*') ? 'bg-blue-600 text-white' : 'bg-white border border-blue-200 text-blue-700'}`}>{c}</span>
                  ))}
                </div>
                <p className="text-xs text-blue-600 mt-2">
                  <strong>item_type</strong> values: FG, SFG, RM, ACC, PKG, FUEL, SVC &nbsp;·&nbsp;
                  <strong>sizes</strong>: comma-separated e.g. "S,M,L,XL" &nbsp;·&nbsp;
                  <strong>routing</strong>: comma-separated process names e.g. "Cutting,Printing,Stitching,Finishing,Packing"
                </p>
              </div>

              <div
                className="border-2 border-dashed border-gray-300 rounded-xl p-10 text-center hover:border-[#002B5B] transition-colors cursor-pointer"
                onClick={() => importRef.current?.click()}
                onDragOver={e => e.preventDefault()}
                onDrop={e => {
                  e.preventDefault()
                  const f = e.dataTransfer.files[0]
                  if (f) { setImportFile(f); handleImportPreview(f) }
                }}>
                <div className="text-3xl mb-2">📥</div>
                <p className="text-sm text-gray-600 font-medium">Click or drag & drop your Excel / CSV file</p>
                <p className="text-xs text-gray-400 mt-1">.xlsx, .xls, .csv supported</p>
                <input ref={importRef} type="file" accept=".xlsx,.xls,.csv" className="hidden"
                  onChange={e => {
                    const f = e.target.files?.[0]
                    if (f) { setImportFile(f); handleImportPreview(f) }
                  }} />
              </div>

              {importMsg && (
                <p className={`text-sm font-medium ${importMsg.startsWith('✓') ? 'text-green-600' : 'text-red-500'}`}>{importMsg}</p>
              )}

              {importPreview && importPreview.length > 0 && (
                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <p className="text-sm font-medium text-gray-700">
                      Preview — showing {importPreview.length} of {importTotal} rows
                    </p>
                    <button onClick={handleImportConfirm} disabled={importing}
                      className="bg-green-600 text-white text-sm px-5 py-2 rounded-lg hover:bg-green-700 disabled:opacity-50 font-medium transition-colors">
                      {importing ? 'Importing…' : `Confirm Import (${importTotal} rows)`}
                    </button>
                  </div>
                  <div className="overflow-x-auto rounded-xl border border-gray-200">
                    <table className="w-full text-xs">
                      <thead>
                        <tr className="bg-gray-50 border-b border-gray-200">
                          {['item_code', 'item_name', 'item_type', 'routing_steps', 'hsn_code', 'season', 'sizes', 'selling_price', 'purchase_price'].map(h => (
                            <th key={h} className="px-3 py-2 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide whitespace-nowrap">{h}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-gray-100">
                        {importPreview.map((row, i) => (
                          <tr key={i} className="hover:bg-gray-50">
                            <td className="px-3 py-2 font-mono font-medium text-[#002B5B]">{row.item_code}</td>
                            <td className="px-3 py-2 text-gray-700">{row.item_name}</td>
                            <td className="px-3 py-2 text-gray-500">{row.item_type}</td>
                            <td className="px-3 py-2 text-purple-700">{(row.routing_steps ?? []).join(' → ') || '—'}</td>
                            <td className="px-3 py-2 text-gray-500">{row.hsn_code || '—'}</td>
                            <td className="px-3 py-2 text-gray-500">{row.season || '—'}</td>
                            <td className="px-3 py-2 text-blue-600">{(row.sizes ?? []).join(', ') || '—'}</td>
                            <td className="px-3 py-2 tabular-nums">{row.selling_price || '—'}</td>
                            <td className="px-3 py-2 tabular-nums">{row.purchase_price || '—'}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {canAdjustStock && (
                <div className="border-t border-gray-200 pt-6 space-y-3">
                  <h3 className="text-sm font-semibold text-[#002B5B]">Bulk Opening Stock (physical migration)</h3>
                  <div className="bg-blue-50 border border-blue-100 rounded-xl p-4 text-xs text-blue-900 space-y-1">
                    <p>Upload target physical stock from Excel. Codes must already exist in Item Master (no duplicates created).</p>
                    <p>Quantity is the <strong>target</strong> physical stock — the system posts the required IN/OUT adjustment automatically.</p>
                    <p>Active SO / Advance reservations are flagged and skipped. Release old reservations first under Grey Fabric → Planning → Release SO.</p>
                    <p>Re-uploading the same target is a no-op (no duplicate adjustments).</p>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    <a
                      href="/api/items/stock/opening-import/template"
                      className="px-3 py-1.5 text-xs font-medium border border-[#002B5B] text-[#002B5B] rounded-lg hover:bg-blue-50"
                      onClick={async e => {
                        e.preventDefault()
                        try {
                          const res = await api.get('/items/stock/opening-import/template', { responseType: 'blob' })
                          const url = URL.createObjectURL(res.data)
                          const a = document.createElement('a')
                          a.href = url
                          a.download = 'fabric_opening_stock_template.xlsx'
                          a.click()
                          URL.revokeObjectURL(url)
                        } catch {
                          setOpeningMsg('✗ Could not download template (Admin login required).')
                        }
                      }}
                    >Download Template</a>
                    <button type="button"
                      className="px-3 py-1.5 text-xs font-medium bg-[#002B5B] text-white rounded-lg disabled:opacity-50"
                      disabled={openingBusy}
                      onClick={() => openingImportRef.current?.click()}>
                      {openingBusy ? 'Working…' : 'Upload Excel'}
                    </button>
                    <input ref={openingImportRef} type="file" accept=".xlsx,.xls" className="hidden"
                      onChange={e => {
                        const f = e.target.files?.[0]
                        if (f) void handleOpeningPreview(f)
                      }} />
                    {openingPreview && (
                      <button type="button"
                        className="px-3 py-1.5 text-xs font-medium bg-green-600 text-white rounded-lg disabled:opacity-50"
                        disabled={openingBusy || !(openingPreview.actions > 0)}
                        onClick={() => void handleOpeningApply()}>
                        Apply {openingPreview.actions} adjustment(s)
                      </button>
                    )}
                  </div>
                  {openingMsg && (
                    <p className={`text-sm font-medium ${openingMsg.startsWith('✓') ? 'text-green-600' : openingMsg.startsWith('Preview') ? 'text-blue-700' : 'text-red-500'}`}>{openingMsg}</p>
                  )}
                  {openingPreview?.rows?.length > 0 && (
                    <div className="overflow-x-auto rounded-xl border border-gray-200 max-h-64">
                      <table className="w-full text-xs">
                        <thead className="bg-gray-50 sticky top-0">
                          <tr>
                            {['item_code', 'current', 'target', 'delta', 'reserved', 'note'].map(h => (
                              <th key={h} className="px-2 py-1.5 text-left text-gray-500 uppercase">{h}</th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {openingPreview.rows.slice(0, 80).map((r: any, i: number) => (
                            <tr key={i} className={`border-t ${r.reservation_conflict ? 'bg-amber-50' : r.ok === false ? 'bg-red-50' : ''}`}>
                              <td className="px-2 py-1 font-mono">{r.item_code}</td>
                              <td className="px-2 py-1 tabular-nums">{r.current_qty ?? '—'}</td>
                              <td className="px-2 py-1 tabular-nums">{r.target_qty}</td>
                              <td className="px-2 py-1 tabular-nums">{r.delta ?? '—'}</td>
                              <td className="px-2 py-1 tabular-nums">{r.reserved_qty ?? 0}</td>
                              <td className="px-2 py-1 text-gray-600">
                                {r.error || (r.reservation_conflict ? 'Reservation conflict — release first' : r.noop ? 'Already at target' : r.direction || '')}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              )}

              <div className="border-t border-gray-200 pt-6 space-y-3">
                <h3 className="text-sm font-semibold text-[#002B5B]">Bulk product images (ZIP)</h3>
                <div className="bg-amber-50 border border-amber-100 rounded-xl p-4 text-xs text-amber-900 space-y-1">
                  <p>Name each file after the <strong>Item / Style / P-Code</strong> exactly (e.g. <code className="font-mono bg-white px-1 rounded">STYLE123.jpg</code>, <code className="font-mono bg-white px-1 rounded">P00456.png</code>).</p>
                  <p>Put all photos in one ZIP and upload here. Images are auto-compressed to ≤100KB and then appear on JO / PO / JWO prints.</p>
                  <p>Excel embedded photos cannot be imported — use this ZIP method instead.</p>
                </div>
                <div
                  className="border-2 border-dashed border-gray-300 rounded-xl p-8 text-center hover:border-[#002B5B] transition-colors cursor-pointer"
                  onClick={() => bulkImgRef.current?.click()}
                  onDragOver={e => e.preventDefault()}
                  onDrop={e => {
                    e.preventDefault()
                    const f = e.dataTransfer.files[0]
                    if (f) void handleBulkImageZip(f)
                  }}>
                  <div className="text-3xl mb-2">🖼️</div>
                  <p className="text-sm text-gray-600 font-medium">{bulkImgBusy ? 'Uploading & optimizing…' : 'Click or drop a ZIP of item images'}</p>
                  <p className="text-xs text-gray-400 mt-1">.zip with .jpg / .png / .webp files</p>
                  <input ref={bulkImgRef} type="file" accept=".zip,application/zip" className="hidden"
                    onChange={e => {
                      const f = e.target.files?.[0]
                      if (f) void handleBulkImageZip(f)
                      e.target.value = ''
                    }} />
                </div>
                {bulkImgMsg && (
                  <p className={`text-sm font-medium ${bulkImgMsg.startsWith('✓') ? 'text-green-600' : 'text-red-500'}`}>{bulkImgMsg}</p>
                )}
                {bulkImgResult && (bulkImgResult.unmatched?.length > 0 || bulkImgResult.errors?.length > 0) && (
                  <div className="text-xs text-gray-600 space-y-1 rounded-lg border border-gray-200 p-3 bg-white max-h-40 overflow-y-auto">
                    {bulkImgResult.unmatched?.slice(0, 30).map(f => (
                      <p key={f}>Unmatched file: <span className="font-mono">{f}</span></p>
                    ))}
                    {bulkImgResult.errors?.slice(0, 20).map((err, i) => (
                      <p key={i} className="text-red-600">{err}</p>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* ================================================================
              TAB 6 — BUYER PACKAGING
              ================================================================ */}
          {activeTab === 'packaging' && (
            <div className="space-y-6">

              {/* ── Buyer Master ─────────────────────────────────────────── */}
              <div className="space-y-3">
                <h3 className="text-sm font-semibold text-gray-700">Buyer Master</h3>
                <div className="overflow-x-auto rounded-xl border border-gray-200">
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="bg-gray-50 border-b border-gray-200">
                        {['#', 'Buyer Code', 'Buyer Name', 'Action'].map(h => (
                          <th key={h} className="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide">{h}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-gray-100">
                      {buyers.length === 0 ? (
                        <tr><td colSpan={4} className="px-4 py-6 text-center text-gray-400 text-sm">No buyers yet. Add one below.</td></tr>
                      ) : buyers.map((b, i) => (
                        <tr key={b.id} className="hover:bg-gray-50 transition-colors">
                          <td className="px-4 py-2.5 text-gray-400 text-xs">{i + 1}</td>
                          <td className="px-4 py-2.5 font-mono font-medium text-[#002B5B]">{b.buyer_code}</td>
                          <td className="px-4 py-2.5 text-gray-800">{b.buyer_name}</td>
                          <td className="px-4 py-2.5">
                            <button onClick={() => { if (confirm(`Delete buyer "${b.buyer_code}"?`)) deleteBuyerMut.mutate(b.id) }}
                              className="text-red-400 hover:text-red-600 text-xs px-2 py-1 rounded hover:bg-red-50 transition-colors">
                              Delete
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="bg-gray-50 border border-gray-200 rounded-xl p-4 space-y-3">
                  <p className="text-xs font-semibold text-gray-700 uppercase tracking-wide">Add Buyer</p>
                  <div className="flex gap-3 flex-wrap">
                    <input type="text" placeholder="Buyer Code *" value={newBuyer.buyer_code}
                      onChange={e => setNewBuyer(p => ({ ...p, buyer_code: e.target.value }))}
                      className="flex-1 min-w-[130px] border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                    <input type="text" placeholder="Buyer Name *" value={newBuyer.buyer_name}
                      onChange={e => setNewBuyer(p => ({ ...p, buyer_name: e.target.value }))}
                      className="flex-1 min-w-[200px] border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                    <button
                      onClick={() => {
                        if (!newBuyer.buyer_code.trim() || !newBuyer.buyer_name.trim()) { setBuyerErr('Both fields required.'); return }
                        createBuyerMut.mutate(newBuyer)
                      }}
                      disabled={createBuyerMut.isPending}
                      className="bg-[#002B5B] text-white text-sm px-4 py-2 rounded-lg hover:bg-[#003d80] disabled:opacity-50 transition-colors">
                      Add
                    </button>
                  </div>
                  {buyerErr && <p className="text-xs text-red-500">{buyerErr}</p>}
                </div>
              </div>

              <hr className="border-gray-200" />

              {/* ── Packaging Configurator ───────────────────────────────── */}
              <div>
                <h3 className="text-sm font-semibold text-gray-700 mb-3">Define Packaging per Item per Buyer</h3>
                <div className="flex gap-5 min-h-[400px]">

                  {/* Left: item search + buyer selector */}
                  <div className="w-64 flex-shrink-0 space-y-4">
                    <div className="space-y-2">
                      <div className="text-xs font-semibold text-gray-500 uppercase tracking-wide">1. Select Item</div>
                      <input type="text" placeholder="Search item code / name…"
                        value={pkgItemSearch} onChange={e => setPkgItemSearch(e.target.value)}
                        className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                      {pkgItemSearch.length >= 2 && pkgItemSearchResults.length > 0 && (
                        <div className="border border-gray-200 rounded-lg divide-y divide-gray-100 max-h-52 overflow-y-auto bg-white shadow-sm">
                          {pkgItemSearchResults.map(it => (
                            <button key={it.id} onClick={() => {
                              setPkgItemId(it.id); setPkgItemName(it.item_code + ' — ' + it.item_name)
                              setPkgItemSearch(''); setPkgBuyerId(null); setPkgErr('')
                            }}
                              className="w-full text-left px-3 py-2 hover:bg-blue-50 transition-colors">
                              <div className="text-xs font-mono font-medium text-[#002B5B]">{it.item_code}</div>
                              <div className="text-xs text-gray-500">{it.item_name}</div>
                            </button>
                          ))}
                        </div>
                      )}
                      {pkgItemId && (
                        <div className="bg-blue-50 border border-blue-200 rounded-lg p-2 text-xs font-medium text-blue-800">{pkgItemName}</div>
                      )}
                    </div>

                    {pkgItemId && (
                      <div className="space-y-2">
                        <div className="text-xs font-semibold text-gray-500 uppercase tracking-wide">2. Select Buyer</div>
                        {buyers.length === 0 ? (
                          <p className="text-xs text-gray-400">Add buyers above first.</p>
                        ) : (
                          <div className="space-y-1">
                            <button
                              onClick={() => setPkgBuyerId(null)}
                              className={`w-full text-left px-3 py-2 rounded-lg text-xs font-medium transition-colors border ${
                                pkgBuyerId === null ? 'bg-[#002B5B] text-white border-[#002B5B]' : 'bg-white text-gray-700 border-gray-200 hover:border-[#002B5B]'
                              }`}>
                              All Buyers
                            </button>
                            {buyers.map(b => (
                              <button key={b.id}
                                onClick={() => setPkgBuyerId(b.id)}
                                className={`w-full text-left px-3 py-2 rounded-lg text-xs font-medium transition-colors border ${
                                  pkgBuyerId === b.id ? 'bg-[#002B5B] text-white border-[#002B5B]' : 'bg-white text-gray-700 border-gray-200 hover:border-[#002B5B]'
                                }`}>
                                <div className="font-mono">{b.buyer_code}</div>
                                <div className="opacity-70 font-normal">{b.buyer_name}</div>
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  {/* Right: packaging lines */}
                  <div className="flex-1 space-y-4">
                    {!pkgItemId ? (
                      <div className="flex items-center justify-center h-64 text-gray-400 text-sm">
                        Search and select an item to view/define its packaging
                      </div>
                    ) : (
                      <>
                        {/* Heading */}
                        <div className="flex items-center justify-between">
                          <div>
                            <span className="text-sm font-semibold text-gray-800">
                              {pkgBuyerId ? buyers.find(b => b.id === pkgBuyerId)?.buyer_name ?? '' : 'All Buyers'}
                            </span>
                            <span className="ml-2 text-xs text-gray-500">packaging for {pkgItemName.split('—')[0].trim()}</span>
                          </div>
                          {pkgBuyerId && (
                            <button onClick={() => { setShowPkgForm(true); setPkgErr('') }}
                              className="text-sm text-[#002B5B] hover:text-[#003d80] font-medium border border-dashed border-[#002B5B]/30 rounded-lg px-4 py-1.5 hover:bg-blue-50 transition-colors">
                              + Add Packaging
                            </button>
                          )}
                        </div>

                        {/* Packaging table */}
                        {packagingLines.length === 0 ? (
                          <div className="text-center py-10 text-gray-400 text-sm border border-dashed border-gray-200 rounded-xl">
                            {pkgBuyerId
                              ? 'No packaging defined for this buyer. Click "+ Add Packaging" to start.'
                              : 'Select a specific buyer to add packaging, or view all buyers below.'}
                          </div>
                        ) : (
                          <div className="overflow-x-auto rounded-xl border border-gray-200">
                            <table className="w-full text-xs">
                              <thead>
                                <tr className="bg-gray-50 border-b border-gray-200">
                                  {!pkgBuyerId && <th className="px-3 py-2.5 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide">Buyer</th>}
                                  <th className="px-3 py-2.5 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide">Packaging Item</th>
                                  <th className="px-3 py-2.5 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide">Type</th>
                                  <th className="px-3 py-2.5 text-right text-xs font-semibold text-gray-500 uppercase tracking-wide">Qty</th>
                                  <th className="px-3 py-2.5 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide">Unit</th>
                                  <th className="px-3 py-2.5 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide">Remarks</th>
                                  <th className="px-3 py-2.5"></th>
                                </tr>
                              </thead>
                              <tbody className="divide-y divide-gray-100">
                                {packagingLines.map((l: any) => (
                                  <tr key={l.id} className="hover:bg-gray-50 transition-colors">
                                    {!pkgBuyerId && (
                                      <td className="px-3 py-2">
                                        <div className="font-mono font-medium text-[#002B5B]">{l.buyer_code}</div>
                                        <div className="text-gray-400">{l.buyer_name}</div>
                                      </td>
                                    )}
                                    <td className="px-3 py-2">
                                      <div className="font-medium text-gray-800">{l.pkg_item_code}</div>
                                      <div className="text-gray-400">{l.pkg_item_name}</div>
                                    </td>
                                    <td className="px-3 py-2">
                                      <span className="bg-amber-50 text-amber-700 px-1.5 py-0.5 rounded text-xs">{l.pkg_item_type}</span>
                                    </td>
                                    <td className="px-3 py-2 text-right tabular-nums font-medium">{l.quantity}</td>
                                    <td className="px-3 py-2 text-gray-500">{l.unit}</td>
                                    <td className="px-3 py-2 text-gray-400 max-w-[140px] truncate">{l.remarks || '—'}</td>
                                    <td className="px-3 py-2">
                                      <button onClick={() => deletePkgLineMut.mutate({ buyerId: l.buyer_id, lineId: l.id })}
                                        className="text-red-400 hover:text-red-600 transition-colors">✕</button>
                                    </td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        )}

                        {/* Add packaging line form */}
                        {showPkgForm && pkgBuyerId && (
                          <div className="bg-gray-50 border border-gray-200 rounded-xl p-4 space-y-3">
                            <p className="text-xs font-semibold text-gray-700 uppercase tracking-wide">
                              Add packaging for {buyers.find(b => b.id === pkgBuyerId)?.buyer_name}
                            </p>
                            {/* Packaging item search */}
                            <div className="space-y-1">
                              <label className="text-xs text-gray-500">Packaging Item * (from Item Master)</label>
                              {newPkgLine.packaging_item_id ? (
                                <div className="flex items-center gap-2 bg-blue-50 border border-blue-200 rounded-lg px-3 py-2">
                                  <span className="text-xs font-medium text-blue-800 flex-1">{newPkgLine.pkg_label}</span>
                                  <button onClick={() => setNewPkgLine(p => ({ ...p, packaging_item_id: null, pkg_label: '' }))}
                                    className="text-gray-400 hover:text-red-500 text-xs">✕</button>
                                </div>
                              ) : (
                                <div className="relative">
                                  <input type="text" placeholder="Type item code or name (e.g. Polybag, Tag)…" value={pkgCompSearch}
                                    onChange={e => setPkgCompSearch(e.target.value)}
                                    className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                                  {pkgCompSearch.length >= 2 && pkgCompSearchResults.length > 0 && (
                                    <div className="absolute z-10 top-full mt-1 w-full border border-gray-200 rounded-lg divide-y divide-gray-100 max-h-48 overflow-y-auto bg-white shadow-lg">
                                      {pkgCompSearchResults.map(it => (
                                        <button key={it.id} onClick={() => {
                                          setNewPkgLine(p => ({ ...p, packaging_item_id: it.id, pkg_label: it.item_code + ' — ' + it.item_name }))
                                          setPkgCompSearch('')
                                        }}
                                          className="w-full text-left px-3 py-2 hover:bg-blue-50 transition-colors">
                                          <div className="text-xs font-mono font-medium text-[#002B5B]">{it.item_code}</div>
                                          <div className="text-xs text-gray-500">{it.item_name} · {it.item_type_code}</div>
                                        </button>
                                      ))}
                                    </div>
                                  )}
                                </div>
                              )}
                            </div>
                            <div className="flex gap-3 flex-wrap">
                              <div className="space-y-1 w-24">
                                <label className="text-xs text-gray-500">Quantity</label>
                                <input type="number" value={newPkgLine.quantity}
                                  onChange={e => setNewPkgLine(p => ({ ...p, quantity: e.target.value }))}
                                  className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                              </div>
                              <div className="space-y-1 w-28">
                                <label className="text-xs text-gray-500">Unit</label>
                                <select value={newPkgLine.unit}
                                  onChange={e => setNewPkgLine(p => ({ ...p, unit: e.target.value }))}
                                  className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]">
                                  {UNITS.map(u => <option key={u}>{u}</option>)}
                                </select>
                              </div>
                              <div className="space-y-1 flex-1 min-w-[160px]">
                                <label className="text-xs text-gray-500">Remarks</label>
                                <input type="text" placeholder="e.g. Per 12 pcs carton" value={newPkgLine.remarks}
                                  onChange={e => setNewPkgLine(p => ({ ...p, remarks: e.target.value }))}
                                  className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                              </div>
                            </div>
                            {pkgErr && <p className="text-xs text-red-500">{pkgErr}</p>}
                            <div className="flex gap-2">
                              <button
                                onClick={() => {
                                  if (!newPkgLine.packaging_item_id) { setPkgErr('Select a packaging item first.'); return }
                                  addPkgLineMut.mutate({
                                    packaging_item_id: newPkgLine.packaging_item_id,
                                    quantity: parseFloat(newPkgLine.quantity) || 1,
                                    unit: newPkgLine.unit,
                                    remarks: newPkgLine.remarks,
                                  })
                                }}
                                disabled={addPkgLineMut.isPending}
                                className="bg-[#002B5B] text-white text-xs px-4 py-2 rounded-lg hover:bg-[#003d80] disabled:opacity-50 transition-colors">
                                {addPkgLineMut.isPending ? 'Adding…' : 'Add'}
                              </button>
                              <button onClick={() => { setShowPkgForm(false); setPkgCompSearch(''); setPkgErr('') }}
                                className="text-gray-500 text-xs px-3 py-2 rounded-lg hover:bg-gray-100 transition-colors">Cancel</button>
                            </div>
                          </div>
                        )}
                      </>
                    )}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* ================================================================
              TAB 5 — MERCHANTS
              ================================================================ */}
          {activeTab === 'merchants' && (
            <div className="space-y-4 max-w-2xl">
              <p className="text-sm text-gray-500">
                Create merchant records here. The Merchant dropdown in the Item creation form will use this list.
              </p>

              {/* Merchants table */}
              <div className="overflow-x-auto rounded-xl border border-gray-200">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="bg-gray-50 border-b border-gray-200">
                      {['#', 'Merchant Code', 'Merchant Name', 'Action'].map(h => (
                        <th key={h} className="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wide">{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-gray-100">
                    {merchants.length === 0 ? (
                      <tr>
                        <td colSpan={4} className="px-4 py-8 text-center text-gray-400">
                          No merchants yet. Add one below.
                        </td>
                      </tr>
                    ) : merchants.map((m, i) => (
                      <tr key={m.id} className="hover:bg-gray-50 transition-colors">
                        <td className="px-4 py-3 text-gray-400 text-xs">{i + 1}</td>
                        <td className="px-4 py-3 font-mono font-medium text-[#002B5B]">{m.merchant_code}</td>
                        <td className="px-4 py-3 text-gray-800">{m.merchant_name}</td>
                        <td className="px-4 py-3">
                          <button onClick={() => { if (confirm(`Delete merchant "${m.merchant_code}"?`)) deleteMerchantMut.mutate(m.id) }}
                            className="text-red-400 hover:text-red-600 text-xs px-2 py-1 rounded hover:bg-red-50 transition-colors">
                            Delete
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Add merchant form */}
              <div className="bg-gray-50 border border-gray-200 rounded-xl p-4 space-y-3">
                <p className="text-xs font-semibold text-gray-700 uppercase tracking-wide">Add Merchant</p>
                <div className="flex gap-3 flex-wrap">
                  <input type="text" placeholder="Merchant Code * (e.g. YG001)" value={newMerchant.merchant_code}
                    onChange={e => setNewMerchant(p => ({ ...p, merchant_code: e.target.value }))}
                    className="flex-1 min-w-[140px] border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                  <input type="text" placeholder="Merchant Name *" value={newMerchant.merchant_name}
                    onChange={e => setNewMerchant(p => ({ ...p, merchant_name: e.target.value }))}
                    className="flex-1 min-w-[200px] border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#002B5B]" />
                  <button
                    onClick={() => {
                      if (!newMerchant.merchant_code.trim() || !newMerchant.merchant_name.trim()) {
                        setMerchantErr('Both fields are required.'); return
                      }
                      createMerchantMut.mutate(newMerchant)
                    }}
                    disabled={createMerchantMut.isPending}
                    className="bg-[#002B5B] text-white text-sm px-4 py-2 rounded-lg hover:bg-[#003d80] disabled:opacity-50 transition-colors">
                    Add
                  </button>
                </div>
                {merchantErr && <p className="text-xs text-red-500">{merchantErr}</p>}
              </div>
            </div>
          )}

        </div>
      </div>
    
      {stockItem && (
        <div style={{position:'fixed',inset:0,background:'rgba(0,0,0,0.4)',zIndex:50,display:'flex',alignItems:'center',justifyContent:'center',padding:'16px'}}>
          <div style={{background:'white',borderRadius:'16px',width:'100%',maxWidth:'900px',maxHeight:'90vh',overflowY:'auto',padding:'24px'}}>
            <div style={{display:'flex',justifyContent:'space-between',alignItems:'center',marginBottom:'16px'}}>
              <div>
                <h3 style={{fontSize:'18px',fontWeight:'bold',color:'#1a1a1a'}}>Stock Tracking</h3>
                <p style={{fontSize:'13px',color:'#666',fontFamily:'monospace'}}>{stockItem.code} — {stockItem.name}</p>
              </div>
              <button onClick={()=>setStockItem(null)} style={{fontSize:'20px',color:'#999',cursor:'pointer',border:'none',background:'none'}}>x</button>
            </div>
            <StockLedgerView itemId={stockItem.id} itemCode={stockItem.code} canAdjust={canAdjustStock} />
          </div>
        </div>
      )}
</div>
  )
}






interface StockTxn {
  date: string
  direction: 'IN' | 'OUT' | 'TRANSFER'
  txn_type: string
  doc_number: string
  doc_ref?: string
  party: string
  item_code: string
  item_name: string
  qty: number
  unit: string
  rate: number
  amount: number
  so_ref?: string
  balance: number
}

interface StockLedgerResponse {
  item_code: string
  total_in: number
  total_out: number
  current_stock: number
  ledger_stock?: number
  book_stock?: number
  transactions: StockTxn[]
}

const todayIso = () => new Date().toISOString().slice(0, 10)

function StockLedgerView({
  itemId,
  itemCode,
  canAdjust,
}: {
  itemId: number
  itemCode: string
  canAdjust: boolean
}) {
  const [from, setFrom] = useState('');
  const [to, setTo] = useState('');
  const [data, setData] = useState<StockLedgerResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [showAdjust, setShowAdjust] = useState(false);
  const [adjDir, setAdjDir] = useState<'IN' | 'OUT'>('IN');
  const [adjQty, setAdjQty] = useState('');
  const [adjDate, setAdjDate] = useState(todayIso);
  const [adjReason, setAdjReason] = useState('');
  const [adjRef, setAdjRef] = useState('');
  const [adjErr, setAdjErr] = useState('');
  const [adjBusy, setAdjBusy] = useState(false);

  const loadLedger = useCallback(() => {
    setLoading(true);
    const q = (from || to) ? '?from_date=' + from + '&to_date=' + to : '';
    fetch('/api/items/' + encodeURIComponent(itemCode) + '/tracking' + q)
      .then(r => r.json())
      .then(d => { setData(d as StockLedgerResponse); setLoading(false); })
      .catch(() => setLoading(false));
  }, [itemCode, from, to]);

  useEffect(() => {
    loadLedger();
  }, [loadLedger]);

  const fmtD = (n: number | string | undefined) => (Number(n) || 0).toFixed(2);

  const txns: StockTxn[] = data?.transactions || [];
  const sizes = [...new Set(txns.map((t) => t.item_code))];
  const [activeSize, setActiveSize] = useState<string>('ALL');
  const displayTxns = activeSize === 'ALL' ? txns : txns.filter((t) => t.item_code === activeSize);

  const submitAdjustment = async () => {
    const qty = parseFloat(adjQty);
    if (!qty || qty <= 0) {
      setAdjErr('Enter a quantity greater than zero.');
      return;
    }
    if (!adjReason.trim()) {
      setAdjErr('Reason is required (e.g. Opening / existing stock).');
      return;
    }
    setAdjErr('');
    setAdjBusy(true);
    try {
      await api.post(`/items/${itemId}/stock/adjust`, {
        qty,
        direction: adjDir,
        entry_date: adjDate || todayIso(),
        reason: adjReason.trim(),
        reference_no: adjRef.trim(),
      });
      setAdjQty('');
      setAdjRef('');
      setShowAdjust(false);
      loadLedger();
    } catch (e: unknown) {
      const msg = (e as { response?: { data?: { detail?: string } } })?.response?.data?.detail;
      setAdjErr(typeof msg === 'string' ? msg : 'Stock adjustment failed.');
    } finally {
      setAdjBusy(false);
    }
  };

  return (
    <div style={{display:'flex',flexDirection:'column',gap:'16px'}}>
      {canAdjust && (
        <div style={{display:'flex',justifyContent:'flex-end'}}>
          <button
            type="button"
            onClick={() => { setShowAdjust(v => !v); setAdjErr(''); }}
            style={{
              padding:'8px 14px', borderRadius:'8px', fontSize:'13px', fontWeight:600, cursor:'pointer',
              border:'1px solid #002B5B', background: showAdjust ? '#002B5B' : 'white',
              color: showAdjust ? 'white' : '#002B5B',
            }}>
            {showAdjust ? 'Cancel' : '+ Stock Adjustment'}
          </button>
        </div>
      )}

      {showAdjust && canAdjust && (
        <div style={{background:'#f0f7ff', border:'1px solid #bfdbfe', borderRadius:'12px', padding:'16px'}}>
          <p style={{fontSize:'13px', fontWeight:700, color:'#1e3a5f', marginBottom:'12px'}}>
            Manual stock adjustment (Admin)
          </p>
          <div style={{display:'grid', gridTemplateColumns:'repeat(auto-fit, minmax(140px, 1fr))', gap:'10px'}}>
            <label style={{fontSize:'12px', color:'#374151'}}>
              Direction
              <select value={adjDir} onChange={e => setAdjDir(e.target.value as 'IN' | 'OUT')}
                style={{display:'block', width:'100%', marginTop:'4px', padding:'6px 8px', borderRadius:'6px', border:'1px solid #d1d5db', fontSize:'13px'}}>
                <option value="IN">+ IN (add stock)</option>
                <option value="OUT">− OUT (remove stock)</option>
              </select>
            </label>
            <label style={{fontSize:'12px', color:'#374151'}}>
              Quantity *
              <input type="number" min="0" step="any" value={adjQty} onChange={e => setAdjQty(e.target.value)}
                placeholder="e.g. 100"
                style={{display:'block', width:'100%', marginTop:'4px', padding:'6px 8px', borderRadius:'6px', border:'1px solid #d1d5db', fontSize:'13px'}} />
            </label>
            <label style={{fontSize:'12px', color:'#374151'}}>
              Date
              <input type="date" value={adjDate} onChange={e => setAdjDate(e.target.value)}
                style={{display:'block', width:'100%', marginTop:'4px', padding:'6px 8px', borderRadius:'6px', border:'1px solid #d1d5db', fontSize:'13px'}} />
            </label>
            <label style={{fontSize:'12px', color:'#374151', gridColumn:'1 / -1'}}>
              Reason *
              <input type="text" value={adjReason} onChange={e => setAdjReason(e.target.value)}
                placeholder="Opening / existing stock, physical count correction…"
                style={{display:'block', width:'100%', marginTop:'4px', padding:'6px 8px', borderRadius:'6px', border:'1px solid #d1d5db', fontSize:'13px'}} />
            </label>
            <label style={{fontSize:'12px', color:'#374151', gridColumn:'1 / -1'}}>
              Reference (optional)
              <input type="text" value={adjRef} onChange={e => setAdjRef(e.target.value)}
                placeholder="Doc no., count sheet…"
                style={{display:'block', width:'100%', marginTop:'4px', padding:'6px 8px', borderRadius:'6px', border:'1px solid #d1d5db', fontSize:'13px'}} />
            </label>
          </div>
          {adjErr && <p style={{color:'#dc2626', fontSize:'12px', marginTop:'8px'}}>{adjErr}</p>}
          <button type="button" onClick={submitAdjustment} disabled={adjBusy}
            style={{marginTop:'12px', padding:'8px 16px', borderRadius:'8px', border:'none', cursor:'pointer',
              background:'#002B5B', color:'white', fontSize:'13px', fontWeight:600, opacity: adjBusy ? 0.6 : 1}}>
            {adjBusy ? 'Saving…' : 'Apply adjustment'}
          </button>
        </div>
      )}

      {/* Summary */}
      <div style={{display:'grid',gridTemplateColumns:'repeat(3,1fr)',gap:'12px'}}>
        {[
          ['Total IN', fmtD(data?.total_in||0), '#16a34a'],
          ['Total OUT', fmtD(data?.total_out||0), '#dc2626'],
          ['Current Stock', fmtD(data?.current_stock||0), '#1d4ed8'],
        ].map(([l,v,col]) => (
          <div key={l} style={{background:'#f9fafb',border:'1px solid #e5e7eb',borderRadius:'8px',padding:'12px',textAlign:'center'}}>
            <p style={{fontWeight:'bold',color:col,fontSize:'18px'}}>{v}</p>
            <p style={{fontSize:'11px',color:'#9ca3af',marginTop:'4px'}}>{l}</p>
          </div>
        ))}
      </div>

      {/* Size filter */}
      {sizes.length > 1 && (
        <div style={{display:'flex',gap:'6px',flexWrap:'wrap'}}>
          {['ALL',...sizes].map(s => (
            <button key={s} onClick={() => setActiveSize(s)}
              style={{padding:'4px 10px',borderRadius:'20px',fontSize:'11px',fontWeight:'600',cursor:'pointer',
                border:'1px solid '+(activeSize===s?'#002B5B':'#d1d5db'),
                background:activeSize===s?'#002B5B':'white',
                color:activeSize===s?'white':'#374151'}}>
              {s === 'ALL' ? 'All' : s.replace(itemCode+'-','')}
            </button>
          ))}
        </div>
      )}

      {/* Date filter */}
      <div style={{display:'flex',gap:'8px',alignItems:'center'}}>
        <input type="date" value={from} onChange={e=>setFrom(e.target.value)}
          style={{border:'1px solid #d1d5db',borderRadius:'6px',padding:'6px 10px',fontSize:'13px'}} />
        <span style={{color:'#9ca3af'}}>to</span>
        <input type="date" value={to} onChange={e=>setTo(e.target.value)}
          style={{border:'1px solid #d1d5db',borderRadius:'6px',padding:'6px 10px',fontSize:'13px'}} />
      </div>

      {loading && <p style={{textAlign:'center',color:'#9ca3af',padding:'16px'}}>Loading...</p>}

      {!loading && (
        <div style={{overflowX:'auto'}}>
          <table style={{width:'100%',borderCollapse:'collapse',fontSize:'12px'}}>
            <thead style={{background:'#f9fafb'}}>
              <tr>
                {['Date','Item/Size','Type','Document','Party / Process','IN','OUT','Balance','SO Ref'].map(h => (
                  <th key={h} style={{textAlign:['IN','OUT','Balance'].includes(h)?'right':'left',
                    padding:'8px 10px',color:'#9ca3af',fontWeight:'600',fontSize:'11px',
                    textTransform:'uppercase',borderBottom:'2px solid #e5e7eb',whiteSpace:'nowrap'}}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {displayTxns.map((t, i) => (
                <tr key={i} style={{borderBottom:'1px solid #f3f4f6',background:i%2===0?'white':'#fafafa'}}>
                  <td style={{padding:'8px 10px',whiteSpace:'nowrap'}}>{t.date}</td>
                  <td style={{padding:'8px 10px',fontFamily:'monospace',fontSize:'11px',color:'#1d4ed8',fontWeight:'600'}}>
                    {t.item_code}
                  </td>
                  <td style={{padding:'8px 10px'}}>
                    <span style={{padding:'2px 6px',borderRadius:'4px',fontSize:'10px',fontWeight:'700',
                      background:t.direction==='IN'?'#dcfce7':t.direction==='TRANSFER'?'#fef3c7':'#fee2e2',
                      color:t.direction==='IN'?'#16a34a':t.direction==='TRANSFER'?'#b45309':'#dc2626',marginRight:'6px'}}>
                      {t.direction==='TRANSFER'?'HELD':t.direction}
                    </span>
                    {t.txn_type}
                  </td>
                  <td style={{padding:'8px 10px',fontWeight:'600',color:'#1d4ed8',whiteSpace:'nowrap'}}>
                    {t.doc_number}
                    {t.doc_ref && <span style={{color:'#9ca3af',fontWeight:'400',marginLeft:'4px'}}>({t.doc_ref})</span>}
                  </td>
                  <td style={{padding:'8px 10px',color:'#6b7280',maxWidth:'140px',overflow:'hidden',textOverflow:'ellipsis',whiteSpace:'nowrap'}}>{t.party||'—'}</td>
                  <td style={{padding:'8px 10px',textAlign:'right',color:'#16a34a',fontWeight:'700'}}>
                    {t.direction==='IN'?fmtD(t.qty):'—'}
                  </td>
                  <td style={{padding:'8px 10px',textAlign:'right',color:'#dc2626',fontWeight:'700'}}>
                    {t.direction==='OUT'?fmtD(t.qty):'—'}
                  </td>
                  <td style={{padding:'8px 10px',textAlign:'right',fontWeight:'800',fontSize:'13px',
                    color:t.balance>0?'#1d4ed8':t.balance<0?'#dc2626':'#9ca3af'}}>
                    {fmtD(t.balance)}
                  </td>
                  <td style={{padding:'8px 10px',color:'#9ca3af',fontSize:'11px'}}>{t.so_ref||'—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {displayTxns.length===0 && (
            <p style={{textAlign:'center',color:'#9ca3af',padding:'32px',fontSize:'13px'}}>
              No transactions found for this item.
            </p>
          )}
        </div>
      )}
    </div>
  );
}

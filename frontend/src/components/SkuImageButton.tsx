import { useState } from 'react'
import { itemImageUrl } from '../lib/itemImage'

/** Opens the product photo on the current screen. Missing photos stay as a text button. */
export default function SkuImageButton({ code, label }: { code: string; label?: string }) {
  const [open, setOpen] = useState(false)
  const [missing, setMissing] = useState(false)
  const sku = String(code || '').trim()
  if (!sku) return null
  const src = itemImageUrl(sku)
  return (
    <>
      <button
        type="button"
        title={`View ${sku}`}
        onClick={e => { e.stopPropagation(); setOpen(true) }}
        className="inline-flex items-center gap-1 border border-gray-200 rounded px-1 py-0.5 bg-white text-[11px] text-[#002B5B]"
      >
        {!missing && (
          <img src={src} alt="" className="w-6 h-6 object-cover rounded" onError={() => setMissing(true)} />
        )}
        {label || (missing ? 'No photo' : 'Photo')}
      </button>
      {open && (
        <div
          className="fixed inset-0 z-[80] bg-black/50 flex items-center justify-center p-4"
          onClick={e => { e.stopPropagation(); setOpen(false) }}
        >
          <div className="bg-white rounded-xl p-3 max-w-lg w-full" onClick={e => e.stopPropagation()}>
            <div className="flex justify-between items-center mb-2">
              <p className="text-sm font-semibold text-[#002B5B]">{sku}</p>
              <button type="button" className="text-xs border rounded px-2 py-1" onClick={() => setOpen(false)}>Close</button>
            </div>
            {missing ? (
              <p className="text-sm text-gray-500 py-8 text-center">No product image is saved for this SKU.</p>
            ) : (
              <img src={src} alt={sku} className="w-full max-h-[70vh] object-contain bg-gray-50" onError={() => setMissing(true)} />
            )}
          </div>
        </div>
      )}
    </>
  )
}

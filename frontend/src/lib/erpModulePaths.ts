/** ERP modules backed by SQLite — no PO / warm-cache datasets required. */
export const ERP_MODULE_PATH_PREFIXES = [
  '/purchase',
  '/gate',
  '/production',
  '/finishing',
  '/items',
  '/sales',
  '/grey',
  '/fabric-warehouse',
  '/tna',
  '/stitching-costing',
  '/hrm',
] as const

export function isErpModulePath(pathname: string): boolean {
  const p = pathname.replace(/\/$/, '') || '/'
  return ERP_MODULE_PATH_PREFIXES.some(
    prefix => p === prefix || p.startsWith(`${prefix}/`),
  )
}

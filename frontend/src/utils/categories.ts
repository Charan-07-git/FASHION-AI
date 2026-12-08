// Centralized search-result category extraction and filtering.

interface CategorySource {
  metadata?: Record<string, unknown>
}

/** Extract the display category for a result item ("" when the item has none). */
export function getItemCategory(item: CategorySource): string {
  const meta = item.metadata ?? {}
  const c = meta.category
  if (typeof c === "string" && c.trim()) return c
  const cs = meta.categories
  if (Array.isArray(cs) && cs.length && typeof cs[0] === "string") return cs[0]
  return ""
}

/** Distinct, sorted, non-empty category labels present in a result set. */
export function getCategoryList(items: CategorySource[]): string[] {
  return [...new Set(items.map(getItemCategory))].filter(Boolean).sort()
}

/**
 * Filter items to those whose category is in `selected`.
 * Matching is case-insensitive and trimmed, so required display labels
 * (e.g. "Dress") match backend metadata categories (e.g. "dress").
 * An empty selection returns all items unchanged.
 */
export function filterByCategories<T extends CategorySource>(items: T[], selected: string[]): T[] {
  if (!selected.length) return items
  const norm = (s: string) => s.trim().toLowerCase()
  const sel = new Set(selected.map(norm))
  return items.filter(i => sel.has(norm(getItemCategory(i))))
}

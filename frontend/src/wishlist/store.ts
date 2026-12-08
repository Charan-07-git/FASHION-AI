import type { SearchResultItem } from "../api/types"

/**
 * Browser-only wishlist store.
 *
 * Everything lives in localStorage under a single versioned key. No network
 * call is made, so the wishlist works while the backend is offline and nothing
 * leaves the user's device. The store is a tiny external store consumed via
 * `useSyncExternalStore` so every mounted component (cards, preview, header
 * tab) stays in sync, including across browser tabs through the `storage`
 * event.
 */

export interface WishlistEntry {
  /** Stable identity: `${dataset}:${item_id}`. */
  key: string
  /** Trimmed snapshot of the result item, enough to render the card offline. */
  item: SearchResultItem
  addedAt: number
}

export const WISHLIST_STORAGE_KEY = "fashionWishlist.v1"

/** Hard cap so a runaway list can never exhaust the ~5 MB localStorage quota. */
const MAX_ENTRIES = 200

/** Only the metadata fields the UI actually renders are persisted. */
const META_KEYS = [
  "category",
  "categories",
  "category_group",
  "text",
  "title",
  "name",
  "gender",
  "colour",
  "color",
  "image_url",
] as const

export function wishlistKey(item: Pick<SearchResultItem, "dataset" | "item_id">): string {
  return `${item.dataset}:${item.item_id}`
}

function sanitizeMetadata(metadata: Record<string, unknown> | undefined): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  if (!metadata) return out
  for (const key of META_KEYS) {
    if (key in metadata && metadata[key] !== undefined) out[key] = metadata[key]
  }
  return out
}

/** Keep a small, serialisable copy instead of the whole backend payload. */
function sanitizeItem(item: SearchResultItem): SearchResultItem {
  const metadata = sanitizeMetadata(item.metadata)
  const imageUrl =
    item.image_url || (typeof metadata.image_url === "string" ? metadata.image_url : undefined)
  return {
    item_id: item.item_id,
    dataset: item.dataset,
    score: typeof item.score === "number" && Number.isFinite(item.score) ? item.score : 0,
    metadata,
    ...(imageUrl ? { image_url: imageUrl } : {}),
  }
}

function isEntry(value: unknown): value is WishlistEntry {
  if (!value || typeof value !== "object") return false
  const entry = value as Partial<WishlistEntry>
  if (typeof entry.key !== "string" || typeof entry.addedAt !== "number") return false
  const item = entry.item as Partial<SearchResultItem> | undefined
  return (
    !!item &&
    typeof item.item_id === "string" &&
    typeof item.dataset === "string" &&
    typeof item.score === "number"
  )
}

function readStorage(): WishlistEntry[] {
  if (typeof window === "undefined") return []
  try {
    const raw = window.localStorage.getItem(WISHLIST_STORAGE_KEY)
    if (!raw) return []
    const parsed: unknown = JSON.parse(raw)
    if (!Array.isArray(parsed)) return []
    return parsed.filter(isEntry).slice(0, MAX_ENTRIES)
  } catch {
    // Corrupt JSON or storage disabled (private mode / permissions): start empty.
    return []
  }
}

let entries: WishlistEntry[] = readStorage()
const listeners = new Set<() => void>()

function emit(): void {
  for (const listener of listeners) listener()
}

function persist(): void {
  if (typeof window === "undefined") return
  try {
    window.localStorage.setItem(WISHLIST_STORAGE_KEY, JSON.stringify(entries))
  } catch {
    // Quota or disabled storage — keep the in-memory list usable for this tab.
  }
}

function commit(next: WishlistEntry[]): void {
  entries = next
  persist()
  emit()
}

export function subscribe(listener: () => void): () => void {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

export function getWishlistSnapshot(): WishlistEntry[] {
  return entries
}

export function isWishlisted(item: Pick<SearchResultItem, "dataset" | "item_id">): boolean {
  const key = wishlistKey(item)
  return entries.some(entry => entry.key === key)
}

export function addToWishlist(item: SearchResultItem): void {
  const key = wishlistKey(item)
  if (entries.some(entry => entry.key === key)) return
  const entry: WishlistEntry = { key, item: sanitizeItem(item), addedAt: Date.now() }
  // Newest first, oldest evicted once the cap is reached.
  commit([entry, ...entries].slice(0, MAX_ENTRIES))
}

export function removeFromWishlist(key: string): void {
  if (!entries.some(entry => entry.key === key)) return
  commit(entries.filter(entry => entry.key !== key))
}

export function toggleWishlist(item: SearchResultItem): void {
  const key = wishlistKey(item)
  if (entries.some(entry => entry.key === key)) {
    removeFromWishlist(key)
  } else {
    addToWishlist(item)
  }
}

export function clearWishlist(): void {
  if (entries.length === 0) return
  commit([])
}

// Cross-tab sync: another tab writing the same key refreshes this tab too.
if (typeof window !== "undefined") {
  window.addEventListener("storage", event => {
    // `null` means another tab called localStorage.clear().
    if (event.key !== WISHLIST_STORAGE_KEY && event.key !== null) return
    entries = readStorage()
    emit()
  })
}

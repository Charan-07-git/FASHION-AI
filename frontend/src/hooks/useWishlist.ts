import { useSyncExternalStore } from "react"
import type { SearchResultItem } from "../api/types"
import {
  clearWishlist,
  getWishlistSnapshot,
  removeFromWishlist,
  subscribe,
  toggleWishlist,
  wishlistKey,
} from "../wishlist/store"

/**
 * Shared view over the browser-local wishlist.
 *
 * All components using this hook re-render together when the store changes, so
 * the heart state on a card, the tab counter, and the wishlist page never drift
 * apart. Persistence and cross-tab sync are handled inside the store.
 */
export function useWishlist() {
  const entries = useSyncExternalStore(subscribe, getWishlistSnapshot, getWishlistSnapshot)
  const keys = new Set(entries.map(entry => entry.key))

  return {
    entries,
    count: entries.length,
    has: (item: Pick<SearchResultItem, "dataset" | "item_id">) => keys.has(wishlistKey(item)),
    toggle: toggleWishlist,
    remove: removeFromWishlist,
    clear: clearWishlist,
  }
}

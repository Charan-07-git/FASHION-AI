import { useEffect, useState } from "react"
import { Heart, Search, Trash2 } from "lucide-react"
import { ProductCard } from "../components/ProductCard"
import { ProductPreview } from "../components/ProductPreview"
import { useWishlist } from "../hooks/useWishlist"
import type { SearchResultItem } from "../api/types"

interface WishlistPageProps {
  /** Switch back to the search tab. */
  onBrowse: () => void
}

export function WishlistPage({ onBrowse }: WishlistPageProps) {
  const { entries, count, clear } = useWishlist()
  const [preview, setPreview] = useState<SearchResultItem | null>(null)
  const [confirmClear, setConfirmClear] = useState(false)

  // The "Clear all" button needs a second click to confirm; disarm it after a
  // few seconds so a stale confirmation cannot delete the list later.
  useEffect(() => {
    if (!confirmClear) return
    const timer = window.setTimeout(() => setConfirmClear(false), 4000)
    return () => window.clearTimeout(timer)
  }, [confirmClear])

  return (
    <div className="space-y-5">
      <section className="rounded-2xl border border-gray-200 bg-white shadow-sm">
        <div className="h-1.5 w-full bg-gradient-to-r from-brand-500 via-fuchsia-500 to-brand-500" />
        <div className="flex flex-col gap-4 p-4 md:flex-row md:items-center md:justify-between md:p-5">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-brand-50 text-brand-600">
              <Heart className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-lg font-bold leading-tight text-gray-900 md:text-xl">Your wishlist</h2>
              <p className="text-sm text-gray-500">
                {count === 0
                  ? "No saved items yet."
                  : `${count} saved item${count === 1 ? "" : "s"} on this device.`}{" "}
                <span className="text-gray-400">Stored in this browser only — no account, no server.</span>
              </p>
            </div>
          </div>

          {count > 0 && (
            <button
              type="button"
              onClick={() => {
                if (confirmClear) {
                  clear()
                  setConfirmClear(false)
                } else {
                  setConfirmClear(true)
                }
              }}
              onBlur={() => setConfirmClear(false)}
              className={`inline-flex shrink-0 items-center justify-center gap-1.5 rounded-lg border px-3 py-2 text-sm font-medium shadow-sm transition-colors ${
                confirmClear
                  ? "border-red-300 bg-red-50 text-red-600 hover:bg-red-100"
                  : "border-gray-300 bg-white text-gray-600 hover:border-red-300 hover:text-red-600"
              }`}
            >
              <Trash2 className="h-4 w-4" />
              {confirmClear ? `Confirm clear all (${count})` : "Clear all"}
            </button>
          )}
        </div>
      </section>

      {count === 0 ? (
        <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-gray-300 bg-white px-6 py-16 text-center shadow-sm">
          <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-full bg-brand-50 text-brand-500">
            <Heart className="h-7 w-7" />
          </div>
          <p className="text-lg font-semibold text-gray-800">Your wishlist is empty</p>
          <p className="mt-1 max-w-md text-sm text-gray-500">
            Tap the heart on any result to save it here. Wishlist items stay in this browser even after you close the tab.
          </p>
          <button
            type="button"
            onClick={onBrowse}
            className="mt-5 inline-flex items-center gap-2 rounded-xl bg-brand-500 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-brand-600"
          >
            <Search className="h-4 w-4" />
            Browse the catalog
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-[repeat(auto-fill,minmax(175px,1fr))]">
          {entries.map(entry => (
            <ProductCard
              key={entry.key}
              item={entry.item}
              rank={0}
              showRank={false}
              showScore={false}
              onPreview={() => setPreview(entry.item)}
            />
          ))}
        </div>
      )}

      {preview && <ProductPreview item={preview} onClose={() => setPreview(null)} />}
    </div>
  )
}

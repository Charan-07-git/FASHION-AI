import { useEffect, useRef, useState } from "react"
import { createPortal } from "react-dom"
import { ArrowLeft, Heart, ImageOff, X } from "lucide-react"
import type { SearchResultItem } from "../api/types"
import { getImageUrl } from "../api/types"
import { getItemCategory } from "../utils/categories"
import { useWishlist } from "../hooks/useWishlist"

interface ProductPreviewProps {
  item: SearchResultItem
  rank?: number
  maxScore?: number
  onClose: () => void
}

const DATASET_LABEL: Record<string, string> = {
  deepfashion2: "DeepFashion2",
  fashioniq: "FashionIQ",
  polyvore: "Polyvore",
}

// Lightweight colour inference for catalogue rows that only have a title.
// Structured colour metadata takes precedence when present.
const COLOR_WORDS = [
  "black", "white", "red", "blue", "navy", "green", "yellow", "pink",
  "purple", "brown", "beige", "tan", "grey", "gray", "orange", "gold",
  "golden", "silver", "burgundy", "maroon", "teal", "cream", "ivory",
  "khaki", "olive", "coral", "mint", "lavender", "peach", "nude", "rose",
]

function metaString(value: unknown): string {
  return typeof value === "string" ? value.trim() : ""
}

function inferColour(meta: Record<string, unknown>, description: string): string {
  const structured = metaString(meta.colour) || metaString(meta.color)
  if (structured) return structured
  const haystack = `${description} ${metaString(meta.text)}`.toLowerCase()
  const match = COLOR_WORDS.find(word => new RegExp(`\\b${word}\\b`).test(haystack))
  return match ? match.charAt(0).toUpperCase() + match.slice(1) : ""
}

function getScoreBarColor(pct: number): string {
  if (pct >= 85) return "bg-emerald-500"
  if (pct >= 60) return "bg-amber-500"
  if (pct >= 30) return "bg-orange-500"
  return "bg-red-500"
}

export function ProductPreview({ item, rank, maxScore, onClose }: ProductPreviewProps) {
  const [visible, setVisible] = useState(false)
  const [imgLoading, setImgLoading] = useState(true)
  const [imgError, setImgError] = useState(false)
  const panelRef = useRef<HTMLDivElement>(null)
  const { has: isWishlisted, toggle: toggleWishlist } = useWishlist()
  const saved = isWishlisted(item)

  const meta = item.metadata ?? {}
  const category = getItemCategory(item)
  const description =
    metaString(meta.text) || metaString(meta.title) || metaString(meta.name) ||
    category || item.item_id
  const gender = metaString(meta.gender)
  const colour = inferColour(meta, description)
  const datasetLabel = DATASET_LABEL[item.dataset] || item.dataset
  const imageUrl = (meta.image_url as string) || getImageUrl(item.dataset, item.item_id)

  const score = typeof item.score === "number" ? item.score.toFixed(3) : ""
  const relPct = maxScore && maxScore > 0 ? (item.score / maxScore) * 100 : null

  // Animate in and lock background scrolling while the preview is open.
  useEffect(() => {
    const frame = requestAnimationFrame(() => setVisible(true))
    const previousOverflow = document.body.style.overflow
    document.body.style.overflow = "hidden"
    panelRef.current?.focus()
    return () => {
      cancelAnimationFrame(frame)
      document.body.style.overflow = previousOverflow
    }
  }, [])

  // Escape closes the preview (the parent also handles browser back).
  useEffect(() => {
    const handleKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault()
        onClose()
      }
    }
    window.addEventListener("keydown", handleKey)
    return () => window.removeEventListener("keydown", handleKey)
  }, [onClose])

  const content = (
    <div
      className="fixed inset-0 z-[100] flex items-center justify-center p-3 sm:p-6"
      role="dialog"
      aria-modal="true"
      aria-label={`Product preview: ${description}`}
    >
      <div
        data-preview-backdrop
        onClick={onClose}
        className={`absolute inset-0 bg-slate-900/70 backdrop-blur-sm transition-opacity duration-200 ${
          visible ? "opacity-100" : "opacity-0"
        }`}
      />

      <div
        ref={panelRef}
        tabIndex={-1}
        onClick={event => event.stopPropagation()}
        className={`relative w-full max-w-4xl max-h-[92vh] overflow-y-auto rounded-2xl bg-white shadow-2xl outline-none transition-all duration-200 ${
          visible ? "opacity-100 scale-100 translate-y-0" : "opacity-0 scale-95 translate-y-2"
        }`}
      >
        <div className="grid grid-cols-1 md:grid-cols-[minmax(0,1.05fr)_minmax(0,1fr)]">
          {/* Image side */}
          <div className="relative bg-gray-100 flex items-center justify-center min-h-[220px] md:min-h-[420px] md:max-h-[85vh]">
            {imgLoading && !imgError && (
              <div className="absolute inset-0 flex items-center justify-center">
                <div className="w-9 h-9 border-3 border-brand-500 border-t-transparent rounded-full animate-spin" />
              </div>
            )}
            {imgError ? (
              <div className="flex flex-col items-center justify-center text-gray-400 p-6 text-center">
                <ImageOff className="w-12 h-12 mb-2" />
                <span className="text-xs break-all">{item.item_id}</span>
                <span className="text-xs mt-1">Image unavailable</span>
              </div>
            ) : (
              <img
                src={imageUrl}
                alt={category || description}
                className={`w-full max-h-[85vh] object-contain transition-opacity duration-300 ${
                  imgLoading ? "opacity-0" : "opacity-100"
                }`}
                onLoad={() => setImgLoading(false)}
                onError={() => { setImgError(true); setImgLoading(false) }}
              />
            )}

            <button
              type="button"
              onClick={onClose}
              aria-label="Back to results"
              title="Back to results"
              className="absolute top-3 left-3 flex items-center gap-1.5 rounded-lg bg-white/95 px-2.5 py-2 text-sm font-medium text-gray-700 shadow-md backdrop-blur hover:bg-white hover:text-brand-600 transition-colors"
            >
              <ArrowLeft className="w-4 h-4" />
              <span className="hidden sm:inline">Back</span>
            </button>
          </div>

          {/* Detail side */}
          <div className="relative p-5 sm:p-6 md:p-7 space-y-4">
            <button
              type="button"
              onClick={onClose}
              aria-label="Close preview"
              title="Close preview"
              className="absolute top-3 right-3 p-2 rounded-lg text-gray-400 hover:text-gray-700 hover:bg-gray-100 transition-colors"
            >
              <X className="w-5 h-5" />
            </button>

            <div className="flex items-center gap-2 pr-10">
              <span className="text-[11px] px-2 py-0.5 rounded-md font-medium bg-gray-100 text-gray-600">
                {datasetLabel}
              </span>
              {typeof rank === "number" && (
                <span className="text-[11px] px-2 py-0.5 rounded-md font-semibold bg-brand-50 text-brand-600">
                  Rank #{rank}
                </span>
              )}
            </div>

            <h2 className="text-lg sm:text-xl font-bold text-gray-900 leading-snug break-words">
              {description}
            </h2>

            <div className="flex flex-wrap gap-1.5">
              {category && (
                <span className="text-[11px] px-2 py-0.5 rounded bg-brand-50 text-brand-600 font-medium">
                  {category}
                </span>
              )}
              {colour && (
                <span className="text-[11px] px-2 py-0.5 rounded bg-gray-100 text-gray-600 font-medium">
                  Colour: {colour}
                </span>
              )}
              {gender && (
                <span className="text-[11px] px-2 py-0.5 rounded bg-gray-100 text-gray-600 font-medium">
                  {gender}
                </span>
              )}
            </div>

            <button
              type="button"
              onClick={() => toggleWishlist(item)}
              aria-pressed={saved}
              className={`flex w-full items-center justify-center gap-2 rounded-xl border px-3 py-2 text-sm font-semibold transition-colors ${
                saved
                  ? "border-brand-500 bg-brand-500 text-white hover:bg-brand-600"
                  : "border-gray-300 bg-white text-gray-700 hover:border-brand-500 hover:text-brand-600"
              }`}
            >
              <Heart className={`w-4 h-4 ${saved ? "fill-current" : ""}`} />
              {saved ? "Saved to wishlist" : "Save to wishlist"}
            </button>
            <p className="-mt-2 text-[11px] text-gray-400">
              {saved ? "Stored in this browser only — click again to remove." : "Saved in this browser only. Nothing is uploaded."}
            </p>

            <dl className="space-y-2 text-sm">
              <div className="flex items-center justify-between">
                <dt className="text-gray-500">Similarity</dt>
                <dd className="font-mono font-semibold text-gray-900">
                  {score || "—"}
                </dd>
              </div>
              {relPct !== null && (
                <div className="flex items-center justify-between">
                  <dt className="text-gray-500">Relative match</dt>
                  <dd className="font-mono font-semibold text-gray-900">
                    {relPct.toFixed(1)}%
                  </dd>
                </div>
              )}
              <div className="flex items-center justify-between">
                <dt className="text-gray-500">Item ID</dt>
                <dd className="font-mono text-xs text-gray-600 break-all text-right max-w-[60%]">
                  {item.item_id}
                </dd>
              </div>
            </dl>

            {relPct !== null && (
              <div className="w-full bg-gray-100 rounded-full h-1.5 overflow-hidden">
                <div
                  className={`h-full rounded-full transition-all duration-500 ${getScoreBarColor(relPct)}`}
                  style={{ width: `${relPct}%` }}
                />
              </div>
            )}

            <p className="text-xs text-gray-400 leading-relaxed">
              Similarity is the raw FAISS cosine score between the query embedding and this
              item. Relative match compares it with the top result — it is not an accuracy
              percentage.
            </p>
          </div>
        </div>
      </div>
    </div>
  )

  return createPortal(content, document.body)
}

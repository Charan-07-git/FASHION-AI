import { useState } from "react"
import { Eye, Shuffle, ImageOff, Heart } from "lucide-react"
import type { SearchResultItem } from "../api/types"
import { getImageUrl } from "../api/types"
import { getItemCategory } from "../utils/categories"
import { useWishlist } from "../hooks/useWishlist"

interface ProductCardProps {
  item: SearchResultItem
  rank: number
  maxScore?: number
  onPreview?: () => void
  /** Hide the rank badge where ordinal ranking is not meaningful (e.g. wishlist). */
  showRank?: boolean
  /** Hide similarity bars where scores from different queries are not comparable. */
  showScore?: boolean
}

const DATASET_CONFIG: Record<string, { badge: string; label: string }> = {
  deepfashion2: { badge: "bg-blue-50 text-blue-700", label: "DeepFashion2" },
  fashioniq: { badge: "bg-emerald-50 text-emerald-700", label: "FashionIQ" },
  polyvore: { badge: "bg-amber-50 text-amber-700", label: "Polyvore" },
}

function getScoreColor(pct: number): string {
  if (pct >= 85) return "text-emerald-600"
  if (pct >= 60) return "text-amber-600"
  if (pct >= 30) return "text-orange-600"
  return "text-red-600"
}

function getScoreBarColor(pct: number): string {
  if (pct >= 85) return "bg-emerald-500"
  if (pct >= 60) return "bg-amber-500"
  if (pct >= 30) return "bg-orange-500"
  return "bg-red-500"
}

export function ProductCard({
  item,
  rank,
  maxScore,
  onPreview,
  showRank = true,
  showScore = true,
}: ProductCardProps) {
  const [imgError, setImgError] = useState(false)
  const [imgLoading, setImgLoading] = useState(true)
  const { has: isWishlisted, toggle: toggleWishlist } = useWishlist()
  const saved = isWishlisted(item)

  const meta = item.metadata ?? {}
  const category = getItemCategory(item)
  const description = (typeof meta.text === "string" && meta.text.trim()) ? meta.text : category || item.item_id
  const gender = (typeof meta.gender === "string" && meta.gender.trim()) ? meta.gender : null
  const colour = (typeof meta.colour === "string" && meta.colour.trim())
    ? meta.colour
    : (typeof meta.color === "string" && meta.color.trim() ? meta.color : null)

  const imageUrl = (meta.image_url as string) || getImageUrl(item.dataset, item.item_id)

  // Raw FAISS cosine similarity (verifiable, honest metric).
  const score = typeof item.score === "number" ? item.score.toFixed(3) : ""
  // Relative-to-top-result percentage, explicitly labeled as such — NOT accuracy.
  const relPct = maxScore && maxScore > 0 ? (item.score / maxScore) * 100 : null
  const relLabel = relPct === null ? "" : `${relPct.toFixed(1)}%`

  const cfg = DATASET_CONFIG[item.dataset] || { badge: "bg-gray-100 text-gray-600", label: item.dataset }
  const sourceLabel = cfg.label

  return (
    <article
      onClick={onPreview}
      onKeyDown={event => {
        if (!onPreview) return
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault()
          onPreview()
        }
      }}
      role={onPreview ? "button" : undefined}
      tabIndex={onPreview ? 0 : undefined}
      aria-label={onPreview ? `Preview ${description}` : undefined}
      className="rounded-xl border border-gray-200 bg-white overflow-hidden transition-all duration-200 hover:shadow-md hover:-translate-y-0.5 shadow-sm cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-brand-500 focus-visible:ring-offset-1"
    >
      <div className="aspect-[3/4] bg-gray-100 relative overflow-hidden">
        {imgLoading && !imgError && (
          <div className="absolute inset-0 flex items-center justify-center">
            <div className="w-6 h-6 border-2 border-brand-500 border-t-transparent rounded-full animate-spin" />
          </div>
        )}
        {imgError ? (
          <div className="absolute inset-0 flex flex-col items-center justify-center text-gray-400">
            <ImageOff className="w-8 h-8 mb-1" />
            <span className="text-xs px-2 text-center break-all">{item.item_id}</span>
          </div>
        ) : (
          <img
            src={imageUrl}
            alt={category || item.item_id}
            className={`w-full h-full object-cover transition-all duration-300 ${imgLoading ? "opacity-0" : "opacity-100"}`}
            loading="lazy"
            onLoad={() => setImgLoading(false)}
            onError={() => { setImgError(true); setImgLoading(false) }}
          />
        )}

        <span className={`absolute top-2 left-2 text-[10px] px-1.5 py-0.5 rounded-md font-medium shadow-sm ${cfg.badge}`}>
          {cfg.label}
        </span>

        <button
          type="button"
          aria-pressed={saved}
          aria-label={saved ? `Remove ${description} from wishlist` : `Save ${description} to wishlist`}
          title={saved ? "Saved — click to remove from wishlist" : "Save to wishlist"}
          onClick={event => {
            event.stopPropagation()
            toggleWishlist(item)
          }}
          onKeyDown={event => event.stopPropagation()}
          className={`absolute top-2 right-2 z-10 flex h-7 w-7 items-center justify-center rounded-full shadow-sm backdrop-blur transition-colors ${
            saved
              ? "bg-brand-500 text-white hover:bg-brand-600"
              : "bg-white/90 text-gray-500 hover:text-brand-600"
          }`}
        >
          <Heart className={`h-4 w-4 ${saved ? "fill-current" : ""}`} />
        </button>

        {showRank && (
          <span className="absolute bottom-2 right-2 bg-black/60 backdrop-blur rounded-md px-2 py-0.5 text-xs font-bold text-white">
            #{rank}
          </span>
        )}
      </div>

      <div className="p-3 space-y-2">
        <p className="text-sm font-medium text-gray-900 line-clamp-1 leading-tight" title={description}>
          {description}
        </p>

        {(category || gender || colour) && (
          <div className="flex flex-wrap gap-1">
            {category && (
              <span className="text-[10px] px-1.5 py-0.5 rounded bg-brand-50 text-brand-600 font-medium">{category}</span>
            )}
            {gender && (
              <span className="text-[10px] px-1.5 py-0.5 rounded bg-gray-100 text-gray-600 font-medium">{gender}</span>
            )}
            {colour && (
              <span className="text-[10px] px-1.5 py-0.5 rounded bg-gray-100 text-gray-600 font-medium">{colour}</span>
            )}
          </div>
        )}

        <div className="flex items-center justify-between pt-0.5">
          <span className="text-[10px] text-gray-400 font-mono truncate">#{item.item_id}</span>
          {showScore && score && <span className="text-xs font-semibold text-gray-800 font-mono">Similarity {score}</span>}
        </div>

        <div className="flex items-center justify-between gap-2 text-[10px] text-gray-500">
          <span className="truncate">Source: {sourceLabel}</span>
          {showScore && relLabel && (
            <span
              className={`font-mono shrink-0 ${getScoreColor(relPct ?? 0)}`}
              title="Similarity relative to the top result — not a retrieval-accuracy score"
            >
              Relative match {relLabel}
            </span>
          )}
        </div>

        {showScore && (
          <div className="w-full bg-gray-100 rounded-full h-1 overflow-hidden">
            <div
              className={`h-full rounded-full transition-all duration-500 ${getScoreBarColor(relPct ?? 0)}`}
              style={{ width: `${relPct ?? 0}%` }}
            />
          </div>
        )}

        <div className="flex gap-1.5 pt-1">
          <button
            type="button"
            className="flex-1 flex items-center justify-center gap-1 text-[10px] px-2 py-1.5 rounded-lg bg-gray-100 hover:bg-brand-50 text-gray-500 hover:text-brand-600 transition-colors"
            title="Find similar items"
            onClick={event => {
              event.stopPropagation()
              const params = new URLSearchParams({ similar: item.item_id, dataset: item.dataset })
              window.open(`/?${params}`, "_blank")
            }}
            onKeyDown={event => event.stopPropagation()}
          >
            <Eye className="w-3 h-3" />
            Similar
          </button>
          {item.dataset === "polyvore" && (
            <button
              type="button"
              className="flex-1 flex items-center justify-center gap-1 text-[10px] px-2 py-1.5 rounded-lg bg-gray-100 hover:bg-amber-50 text-gray-500 hover:text-amber-600 transition-colors"
              title="Recommend outfit"
              onClick={event => {
                event.stopPropagation()
                const params = new URLSearchParams({ recommend: item.item_id })
                window.open(`/?${params}`, "_blank")
              }}
              onKeyDown={event => event.stopPropagation()}
            >
              <Shuffle className="w-3 h-3" />
              Outfit
            </button>
          )}
        </div>
      </div>
    </article>
  )
}
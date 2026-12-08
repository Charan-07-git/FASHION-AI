import { ChevronLeft, ChevronRight, SearchX } from "lucide-react"
import type { SearchResponse, SearchResultItem } from "../api/types"
import { ProductCard } from "./ProductCard"
import { LoadingSkeleton } from "./LoadingSkeleton"
import { ErrorMessage } from "./ErrorMessage"

interface ResultsListProps {
  result: SearchResponse | null
  items: SearchResultItem[]
  loading: boolean
  error: string | null
  rankBase: number
  maxScore: number
  page: number
  pageSize: number
  onPageChange: (page: number) => void
  onPreview?: (item: SearchResultItem, rank: number) => void
}

const QUERY_LABEL: Record<string, string> = {
  text: "Text search",
  image: "Image search",
  sketch: "Sketch search",
  multimodal: "Text + image search",
  similar: "Similar items",
  recommend: "Outfit recommendations",
}

export function ResultsList({
  result,
  items,
  loading,
  error,
  rankBase,
  maxScore,
  page,
  pageSize,
  onPageChange,
  onPreview,
}: ResultsListProps) {
  if (error) return <ErrorMessage message={error} />

  if (loading || (!result && loading)) {
    return <LoadingSkeleton count={pageSize > 8 ? 8 : pageSize} />
  }

  if (!result) return null

  const totalResults = result.pagination?.total_results ?? result.total_results

  if (items.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center py-16 bg-white rounded-xl border border-gray-200 shadow-sm">
        <SearchX className="w-12 h-12 mb-3 text-gray-300" />
        <p className="text-lg font-medium text-gray-700">No close matches found</p>
        <p className="text-sm mt-1 text-gray-500">The catalog contains fashion clothing only — try a garment query such as "red dress", "denim jacket", or "white sneakers".</p>
      </div>
    )
  }

  const totalPages = result.pagination?.total_pages ?? 1

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between text-sm text-gray-500">
        <span>
          {totalResults} result{totalResults !== 1 ? "s" : ""}
          {" "}in {result.query_time_ms.toFixed(0)} ms
          <span className="mx-2 text-gray-300">·</span>
          {QUERY_LABEL[result.query_type] ?? result.query_type}
        </span>
        <span className="text-xs text-gray-400">Relative match</span>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-[repeat(auto-fill,minmax(175px,1fr))] gap-4">
        {items.map((item, i) => (
          <ProductCard
            key={`${item.dataset}-${item.item_id}-${i}`}
            item={item}
            rank={rankBase + i}
            maxScore={maxScore}
            onPreview={onPreview ? () => onPreview(item, rankBase + i) : undefined}
          />
        ))}
      </div>

      {totalPages > 1 && (
        <div className="flex items-center justify-between pt-2">
          <button
            type="button"
            disabled={page <= 1}
            onClick={() => onPageChange(page - 1)}
            className="flex items-center gap-1 px-3 py-2 rounded-lg text-sm border border-gray-300 bg-white text-gray-600 hover:border-brand-500 hover:text-brand-600 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
          >
            <ChevronLeft className="w-4 h-4" />
            Previous
          </button>
          <span className="text-sm text-gray-500">
            Page <span className="font-semibold text-gray-800">{page}</span> of {totalPages}
          </span>
          <button
            type="button"
            disabled={page >= totalPages}
            onClick={() => onPageChange(page + 1)}
            className="flex items-center gap-1 px-3 py-2 rounded-lg text-sm border border-gray-300 bg-white text-gray-600 hover:border-brand-500 hover:text-brand-600 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
          >
            Next
            <ChevronRight className="w-4 h-4" />
          </button>
        </div>
      )}
    </div>
  )
}
import { useEffect, useState } from "react"
import { Sparkles } from "lucide-react"
import { searchText } from "../api/client"
import type { SearchResponse } from "../api/types"
import { ProductCard } from "./ProductCard"

export interface CuratedQuery {
  label: string
  query: string
}

interface CuratedSection {
  label: string
  query: string
  result: SearchResponse
}

interface Props {
  queries: CuratedQuery[]
  onSearch: (query: string) => void
  enabled: boolean
}

const TOP_K = 6

export function CuratedInspiration({ queries, onSearch, enabled }: Props) {
  const [sections, setSections] = useState<CuratedSection[]>([])
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!enabled) return
    let cancelled = false
    setSections([])
    setError(null)
    Promise.all(
      queries.map(async ({ label, query }) => {
        const result = await searchText(query, TOP_K, undefined, 1, TOP_K)
        if (result.items.length === 0) return null
        return { label, query, result }
      }),
    )
      .then(loaded => {
        if (cancelled) return
        const ok = loaded.filter(Boolean) as CuratedSection[]
        setSections(ok)
        if (ok.length === 0) setError("Could not load live examples from the backend.")
      })
      .catch(() => {
        if (!cancelled) setError("Backend unavailable — live examples could not be loaded.")
      })
    return () => { cancelled = true }
  }, [queries, enabled])

  if (error) {
    return (
      <section className="rounded-2xl border border-gray-200 bg-white p-4 md:p-6 shadow-sm">
        <p className="text-sm text-gray-500">{error}</p>
      </section>
    )
  }

  if (sections.length === 0) return null

  return (
    <section className="space-y-6">
      <div className="flex items-end justify-between">
        <div>
          <h2 className="text-lg font-bold text-gray-900">Try these searches</h2>
          <p className="text-sm text-gray-500">
            Live results retrieved in real time from the indexed fashion catalog.
          </p>
        </div>
        <span className="flex items-center gap-1 text-[10px] pl-2 pr-3 py-1 rounded-full bg-emerald-50 text-emerald-600 font-semibold">
          <Sparkles className="w-3 h-3" />
          LIVE
        </span>
      </div>

      {sections.map(({ label, query, result }) => {
        const maxScore = Math.max(...result.items.map(i => i.score))
        return (
          <div key={query} className="space-y-2">
            <div className="flex items-center justify-between">
              <button
                type="button"
                onClick={() => onSearch(query)}
                className="text-sm font-semibold text-gray-800 hover:text-brand-600 transition-colors"
              >
                "{label}"
              </button>
              <span className="text-xs text-gray-400">{result.total_results} results</span>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-[repeat(auto-fill,minmax(185px,1fr))] gap-3">
              {result.items.map((item, i) => (
                <ProductCard key={`${item.dataset}-${item.item_id}`} item={item} rank={i + 1} maxScore={maxScore} />
              ))}
            </div>
          </div>
        )
      })}
    </section>
  )
}
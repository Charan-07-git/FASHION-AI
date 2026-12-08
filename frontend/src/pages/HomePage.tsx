import { useCallback, useEffect, useRef, useState } from "react"
import { ArrowLeft, Clock, Eye, Loader2, Shuffle, Sparkles, Trash2 } from "lucide-react"
import { Header } from "../components/Header"
import { SearchModes } from "../components/SearchModes"
import { SearchForm } from "../components/SearchForm"
import { ImageUploader } from "../components/ImageUploader"
import { SketchCanvas, type SketchCanvasHandle } from "../components/SketchCanvas"
import { ResultsList } from "../components/ResultsList"
import { ProductPreview } from "../components/ProductPreview"
import { CuratedInspiration, type CuratedQuery } from "../components/CuratedInspiration"
import { useSearch, type SearchMode } from "../hooks/useSearch"
import { getStats, getSimilarItems, recommendOutfit, DEFAULT_RECOMMEND_TOP_K } from "../api/client"
import type { SearchResponse, SearchResultItem } from "../api/types"

// Rotating demo-search pool: each page load advances to the next themed set so
// a refresh shows different example searches instead of the same ones.
const DEMO_SETS: CuratedQuery[][] = [
  [
    { label: "Red party dress", query: "red party dress" },
    { label: "Casual sneakers", query: "casual sneakers" },
    { label: "Formal black outfit", query: "formal black outfit" },
    { label: "Summer floral top", query: "summer floral top" },
  ],
  [
    { label: "Denim jacket", query: "denim jacket" },
    { label: "White cotton shirt", query: "white cotton shirt" },
    { label: "Black leather boots", query: "black leather boots" },
    { label: "Plaid flannel shirt", query: "plaid flannel shirt" },
  ],
  [
    { label: "Little black dress", query: "little black dress" },
    { label: "Striped t-shirt", query: "striped t-shirt" },
    { label: "Cozy knit sweater", query: "cozy knit sweater" },
    { label: "Polished suit", query: "polished suit" },
  ],
  [
    { label: "Beach sundress", query: "beach sundress" },
    { label: "Leather handbag", query: "leather handbag" },
    { label: "Running shoes", query: "running shoes" },
    { label: "Knit cardigan", query: "knit cardigan" },
  ],
  [
    { label: "Blue jeans", query: "blue jeans" },
    { label: "White sneakers", query: "white sneakers" },
    { label: "Black trench coat", query: "black trench coat" },
    { label: "Silk evening gown", query: "silk evening gown" },
  ],
  [
    { label: "Boho maxi skirt", query: "boho maxi skirt" },
    { label: "Button-down shirt", query: "button-down shirt" },
    { label: "Athletic hoodie", query: "athletic hoodie" },
    { label: "Strappy heels", query: "strappy heels" },
  ],
]

const DEMO_SET_KEY = "demoSetIndex"

function loadDemoSet(): CuratedQuery[] {
  let idx = 0
  try {
    const raw = localStorage.getItem(DEMO_SET_KEY)
    const cur = raw === null ? -1 : Number(raw)
    idx = Number.isFinite(cur) ? (cur + 1) % DEMO_SETS.length : 0
  } catch {
    idx = 0
  }
  try {
    localStorage.setItem(DEMO_SET_KEY, String(idx))
  } catch {
    /* storage unavailable — demo set stays static */
  }
  return DEMO_SETS[idx]
}

type DeepLink =
  | { type: "similar"; itemId: string; dataset: string }
  | { type: "recommend"; itemId: string }

interface PreviewState {
  item: SearchResultItem
  rank: number
  maxScore: number
}

interface IndexState {
  items: number
  ready: boolean | null
}

export function HomePage() {
  const {
    loading, error, result,
    history, search, loadDatasets,
    page, pageSize, goToPage, clearHistory,
  } = useSearch()

  const [mode, setMode] = useState<SearchMode>("text")
  const [text, setText] = useState("")
  const [file, setFile] = useState<File | null>(null)
  const [hint, setHint] = useState<string | null>(null)
  const [index, setIndex] = useState<IndexState>({ items: 0, ready: null })
  const sketchRef = useRef<SketchCanvasHandle>(null)
  // Lazy-init into a ref: loadDemoSet() mutates localStorage, and refs survive
  // React StrictMode's double render, so the counter advances exactly once.
  const demoSetRef = useRef<CuratedQuery[] | null>(null)
  if (demoSetRef.current === null) demoSetRef.current = loadDemoSet()
  const demoQueries = demoSetRef.current

  useEffect(() => { loadDatasets() }, [loadDatasets])

  useEffect(() => {
    let cancelled = false
    getStats()
      .then(s => { if (!cancelled) setIndex({ items: s.total_items, ready: true }) })
      .catch(() => { if (!cancelled) setIndex({ items: 0, ready: false }) })
    return () => { cancelled = true }
  }, [])

  const [deepLink, setDeepLink] = useState<DeepLink | null>(null)
  const [deepResult, setDeepResult] = useState<SearchResponse | null>(null)
  const [deepLoading, setDeepLoading] = useState(false)
  const [deepError, setDeepError] = useState<string | null>(null)

  useEffect(() => {
    const params = new URLSearchParams(window.location.search)
    const similar = params.get("similar")
    const datasetParam = params.get("dataset")
    const recommend = params.get("recommend")
    if (!similar && !recommend) return
    const link: DeepLink = similar
      ? { type: "similar", itemId: similar, dataset: datasetParam || "deepfashion2" }
      : { type: "recommend", itemId: recommend! }
    setDeepLink(link)
    ;(async () => {
      setDeepLoading(true)
      try {
        const res = link.type === "similar"
          ? await getSimilarItems(link.itemId, link.dataset, DEFAULT_RECOMMEND_TOP_K, 1, 20)
          : await recommendOutfit(link.itemId, DEFAULT_RECOMMEND_TOP_K)
        setDeepResult(res)
      } catch (e) {
        setDeepError(String(e))
      } finally {
        setDeepLoading(false)
      }
    })()
  }, [])

  const exitDeepLink = () => {
    const url = new URL(window.location.href)
    url.search = ""
    window.history.replaceState({}, "", url)
    setDeepLink(null)
    setDeepResult(null)
    setDeepError(null)
    setDeepLoading(false)
  }

  // Product preview uses the History API so the browser back button, Escape,
  // the in-panel back arrow and the backdrop all close it without re-running a
  // search. The preview payload lives in React state, so query, result order,
  // mode and scroll position stay intact.
  const [preview, setPreview] = useState<PreviewState | null>(null)
  const previewRef = useRef<PreviewState | null>(null)
  const previewScrollY = useRef(0)
  const previewHistoryPushed = useRef(false)

  const openPreview = useCallback((item: SearchResultItem, rank: number, maxScore: number) => {
    const payload = { item, rank, maxScore }
    previewScrollY.current = window.scrollY
    previewRef.current = payload
    setPreview(payload)
    if (!previewHistoryPushed.current) {
      window.history.pushState(
        { ...(window.history.state || {}), productPreview: true },
        "",
      )
      previewHistoryPushed.current = true
    }
  }, [])

  const restorePreviewScroll = useCallback(() => {
    const y = previewScrollY.current
    requestAnimationFrame(() => window.scrollTo({ top: y, behavior: "auto" }))
  }, [])

  const closePreview = useCallback(() => {
    if (!previewRef.current) return
    previewRef.current = null
    setPreview(null)
    if (previewHistoryPushed.current) {
      previewHistoryPushed.current = false
      // Revert the dedicated history entry we pushed when opening.
      window.history.back()
    }
    restorePreviewScroll()
  }, [restorePreviewScroll])

  useEffect(() => {
    const onPopState = () => {
      if (!previewRef.current) return
      previewRef.current = null
      previewHistoryPushed.current = false
      setPreview(null)
      restorePreviewScroll()
    }
    window.addEventListener("popstate", onPopState)
    return () => window.removeEventListener("popstate", onPopState)
  }, [restorePreviewScroll])

  const handleModeChange = (m: SearchMode) => {
    setMode(m)
    setHint(null)
  }

  const runExampleQuery = (query: string) => {
    setMode("text")
    setText(query)
    search("text", query, undefined, undefined, 1)
  }

  const handleSearch = () => {
    setHint(null)
    if (mode === "text") {
      if (!text.trim()) { setHint("Please enter a text query first."); return }
      search("text", text.trim(), undefined, undefined, 1)
    } else if (mode === "image") {
      if (!file) { setHint("Please upload an image first."); return }
      search("image", undefined, file, undefined, 1)
    } else if (mode === "sketch") {
      if (!sketchRef.current?.hasContent()) { setHint("Draw a sketch on the canvas first."); return }
      ;(async () => {
        const blob = await sketchRef.current?.exportPng()
        if (blob) search("sketch", undefined, new File([blob], "sketch.png", { type: "image/png" }), undefined, 1)
      })()
    } else {
      if (!file || !text.trim()) { setHint("Please upload an image and enter a text query."); return }
      search("multimodal", text.trim(), file, 0.5, 1)
    }
  }

  const handleSketchSearch = (blob: Blob) => {
    setHint(null)
    search("sketch", undefined, new File([blob], "sketch.png", { type: "image/png" }), undefined, 1)
  }

  const maxScore = result?.items?.length ? Math.max(...result.items.map(i => i.score)) : 0
  const rankBase = ((page - 1) * pageSize) + 1

  if (deepLink) {
    const deepMaxScore = deepResult?.items?.length
      ? Math.max(...deepResult.items.map(i => i.score))
      : 0
    return (
      <div className="space-y-5">
        <div className="flex flex-wrap items-center gap-3">
          <button
            onClick={exitDeepLink}
            className="flex items-center gap-1.5 px-3 py-2 rounded-lg border border-gray-300 bg-white text-sm text-gray-600 hover:border-brand-500 hover:text-brand-600 shadow-sm transition-colors"
          >
            <ArrowLeft className="w-4 h-4" />
            Back to search
          </button>
          <div className="flex items-center gap-2">
            <div className={`w-8 h-8 rounded-lg flex items-center justify-center ${deepLink.type === "similar" ? "bg-brand-50 text-brand-600" : "bg-amber-50 text-amber-600"}`}>
              {deepLink.type === "similar" ? <Eye className="w-4 h-4" /> : <Shuffle className="w-4 h-4" />}
            </div>
            <div>
              <h2 className="text-lg md:text-xl font-bold text-gray-900 leading-tight">
                {deepLink.type === "similar"
                  ? `Similar to #${deepLink.itemId}`
                  : `Recommended for #${deepLink.itemId}`}
              </h2>
              {deepLink.type === "similar" && (
                <p className="text-xs text-gray-500">Retrieved from the {deepLink.dataset} dataset</p>
              )}
            </div>
          </div>
        </div>

        <div className="bg-white rounded-2xl border border-gray-200 p-4 md:p-8 shadow-sm">
          <ResultsList
            result={deepResult}
            items={deepResult?.items ?? []}
            loading={deepLoading}
            error={deepError}
            rankBase={1}
            maxScore={deepMaxScore}
            page={1}
            pageSize={deepResult?.pagination?.page_size ?? 20}
            onPageChange={() => {}}
            onPreview={(item, rank) => openPreview(item, rank, deepMaxScore)}
          />
        </div>

        {preview && (
          <ProductPreview
            item={preview.item}
            rank={preview.rank}
            maxScore={preview.maxScore}
            onClose={closePreview}
          />
        )}
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <Header
        indexedProducts={index.items}
        indexReady={index.ready === true}
        indexChecking={index.ready === null}
      />

      {/* Search card */}
      <section className="rounded-2xl border border-gray-200 bg-white shadow-sm">
        <div className="h-1.5 w-full bg-gradient-to-r from-brand-500 via-fuchsia-500 to-brand-500" />
        <div className="p-4 md:p-5 space-y-4">
        <SearchModes mode={mode} onModeChange={handleModeChange} />

        <form
          className="space-y-5"
          onSubmit={e => {
            e.preventDefault()
            handleSearch()
          }}
        >
          {mode === "text" && <SearchForm value={text} onChange={setText} disabled={loading} />}

          {mode === "image" && <ImageUploader file={file} onChange={setFile} label="Upload a reference image" />}

          {mode === "sketch" && (
            <SketchCanvas
              ref={sketchRef}
              searching={loading}
              onSearch={handleSketchSearch}
            />
          )}

          {mode === "multimodal" && (
            <>
              <SearchForm value={text} onChange={setText} disabled={loading} />
              <ImageUploader file={file} onChange={setFile} label="Upload a reference image" />
            </>
          )}

          {hint && <p className="text-sm text-red-600">{hint}</p>}

          <div className="flex flex-col sm:flex-row sm:items-center gap-4 pt-1">
            <button
              type="submit"
              disabled={loading}
              className="flex items-center justify-center gap-2 w-full sm:w-auto px-6 py-2.5 rounded-xl bg-brand-500 text-white font-semibold hover:bg-brand-600 shadow-sm disabled:opacity-60 disabled:cursor-not-allowed transition-colors"
            >
              {loading ? (
                <>
                  <Loader2 className="w-5 h-5 animate-spin" />
                  Searching Fashion Catalog…
                </>
              ) : (
                <>
                  <Sparkles className="w-5 h-5" />
                  SEARCH
                </>
              )}
            </button>
            {!loading && !result && (
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs text-gray-400">Try:</span>
                {demoQueries.map(q => (
                  <button
                    key={q.query}
                    type="button"
                    onClick={() => { setMode("text"); setText(q.query); search("text", q.query, undefined, undefined, 1) }}
                    className="px-3 py-1.5 text-xs rounded-full bg-gray-100 text-gray-500 hover:bg-brand-50 hover:text-brand-600 transition-colors"
                  >
                    {q.label}
                  </button>
                ))}
              </div>
            )}
          </div>
        </form>
        </div>
      </section>

      {/* Recent searches */}
      {history.length > 0 && !result && !loading && (
        <div className="flex items-center gap-2 text-sm text-gray-500">
          <Clock className="w-4 h-4 shrink-0" />
          <span className="truncate">Recent: {history.slice(0, 5).join(", ")}</span>
          <button onClick={clearHistory} className="ml-auto text-gray-400 hover:text-red-500 transition-colors" title="Clear history">
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* Results area */}
      {result && !loading ? (
        <ResultsList
          result={result}
          items={result.items}
          loading={loading}
          error={error}
          rankBase={rankBase}
          maxScore={maxScore}
          page={page}
          pageSize={pageSize}
          onPageChange={goToPage}
          onPreview={(item, rank) => openPreview(item, rank, maxScore)}
        />
      ) : loading ? (
        <ResultsList
          result={null}
          items={[]}
          loading
          error={error}
          rankBase={1}
          maxScore={0}
          page={1}
          pageSize={pageSize}
          onPageChange={() => {}}
        />
      ) : error ? (
        <ResultsList
          result={null}
          items={[]}
          loading={false}
          error={error}
          rankBase={1}
          maxScore={0}
          page={1}
          pageSize={pageSize}
          onPageChange={() => {}}
        />
      ) : (
        <CuratedInspiration queries={demoQueries} onSearch={runExampleQuery} enabled={index.ready === true} />
      )}

      {preview && (
        <ProductPreview
          item={preview.item}
          rank={preview.rank}
          maxScore={preview.maxScore}
          onClose={closePreview}
        />
      )}
    </div>
  )
}
import { useState, useCallback } from "react"
import type { SearchResponse, DatasetInfo } from "../api/types"
import { searchText, searchImage, searchSketch, searchMultimodal, getDatasets, DEFAULT_SEARCH_TOP_K, DEFAULT_PAGE_SIZE } from "../api/client"

export type SearchMode = "text" | "image" | "sketch" | "multimodal"

interface SearchState {
  loading: boolean
  error: string | null
  result: SearchResponse | null
}

export function useSearch() {
  const [state, setState] = useState<SearchState>({ loading: false, error: null, result: null })
  const [datasets, setDatasets] = useState<DatasetInfo[]>([])
  const [selectedDatasets, setSelectedDatasets] = useState<string[]>([])
  const [history, setHistory] = useState<string[]>(() => {
    try { return JSON.parse(localStorage.getItem("searchHistory") || "[]") } catch { return [] }
  })
  const [page, setPage] = useState(1)
  const [pageSize, setPageSize] = useState(DEFAULT_PAGE_SIZE)
  const [lastQuery, setLastQuery] = useState<{ mode: SearchMode; text?: string; file?: File; textWeight?: number } | null>(null)

  const addToHistory = useCallback((query: string) => {
    setHistory(prev => {
      const next = [query, ...prev.filter(h => h !== query)].slice(0, 10)
      localStorage.setItem("searchHistory", JSON.stringify(next))
      return next
    })
  }, [])

  const loadDatasets = useCallback(async () => {
    const ds = await getDatasets()
    setDatasets(ds)
    setSelectedDatasets(ds.map(d => d.name))
    return ds
  }, [])

  const doSearch = useCallback(async (mode: SearchMode, text?: string, file?: File, textWeight?: number, p?: number, size?: number) => {
    setState({ loading: true, error: null, result: null })
    setLastQuery({ mode, text, file, textWeight })
    const pg = p ?? 1
    const sz = size ?? pageSize
    try {
      let res: SearchResponse
      switch (mode) {
        case "text":
          if (!text) throw new Error("Text required")
          addToHistory(text)
          res = await searchText(text, DEFAULT_SEARCH_TOP_K, selectedDatasets.length ? selectedDatasets : undefined, pg, sz)
          break
        case "image":
          if (!file) throw new Error("Image required")
          res = await searchImage(file, DEFAULT_SEARCH_TOP_K, pg, sz)
          break
        case "sketch":
          if (!file) throw new Error("Sketch required")
          res = await searchSketch(file, DEFAULT_SEARCH_TOP_K, pg, sz)
          break
        case "multimodal":
          if (!file || !text) throw new Error("Image and text required")
          addToHistory(text)
          res = await searchMultimodal(file, text, DEFAULT_SEARCH_TOP_K, textWeight, pg, sz)
          break
      }
      setState({ loading: false, error: null, result: res })
      setPage(pg)
    } catch (e) {
      setState({ loading: false, error: String(e), result: null })
    }
  }, [selectedDatasets, pageSize, addToHistory])

  const goToPage = useCallback((p: number) => {
    if (lastQuery) {
      doSearch(lastQuery.mode, lastQuery.text, lastQuery.file, lastQuery.textWeight, p, pageSize)
    }
  }, [lastQuery, doSearch, pageSize])

  const clearHistory = useCallback(() => {
    setHistory([])
    localStorage.removeItem("searchHistory")
  }, [])

  return {
    ...state,
    datasets,
    selectedDatasets,
    setSelectedDatasets,
    history,
    search: doSearch,
    loadDatasets,
    page,
    pageSize,
    setPageSize,
    goToPage,
    lastQuery,
    clearHistory,
  }
}

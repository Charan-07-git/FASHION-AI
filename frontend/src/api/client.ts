import { getApiBase } from "./types"

// Canonical result-count defaults. Keep in sync with the backend schemas
// (backend/app/schemas/requests.py): page_size default 30 (max 200),
// search top_k default 30 (max 100), similar/recommend top_k default 10 (max 50).
// Retrieval depth is bounded to ~1 page so a search never fabricates pages of
// low-relevance "similar" filler.
export const DEFAULT_PAGE_SIZE = 30
export const DEFAULT_SEARCH_TOP_K = 30
export const DEFAULT_RECOMMEND_TOP_K = 10

const DEFAULT_TIMEOUT_MS = 20_000 // lightweight metadata calls (stats, datasets, health)
export const SEARCH_TIMEOUT_MS = 120_000 // searches can be slow during a cold start (model + index load)

export class ApiTimeoutError extends Error {}

async function fetchWithTimeout(
  input: RequestInfo | URL,
  init: RequestInit = {},
  timeoutMs: number,
): Promise<Response> {
  const ctrl = new AbortController()
  const id = setTimeout(() => ctrl.abort(), timeoutMs)
  try {
    return await fetch(input, { ...init, signal: ctrl.signal })
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") {
      throw new ApiTimeoutError(
        `Search timed out after ${Math.round(timeoutMs / 1000)}s — the backend did not respond. ` +
          `Make sure the API server is running on port 8001 and the index is ready (check /api/stats). ` +
          `If it just started, try SEARCH again after the model has finished loading.`,
      )
    }
    throw e
  } finally {
    clearTimeout(id)
  }
}

async function request<T>(path: string, options?: RequestInit, timeoutMs = DEFAULT_TIMEOUT_MS): Promise<T> {
  const base = getApiBase()
  const res = await fetchWithTimeout(`${base}${path}`, {
    headers: { "Content-Type": "application/json", "Accept": "application/json" },
    ...options,
  }, timeoutMs)
  if (!res.ok) {
    const err = await res.text().catch(() => res.statusText)
    throw new Error(`API ${res.status}: ${err.slice(0, 200)}`)
  }
  return res.json()
}

export async function searchText(text: string, topK = DEFAULT_SEARCH_TOP_K, datasets?: string[], page = 1, pageSize = DEFAULT_PAGE_SIZE) {
  return request<import("./types").SearchResponse>("/search/text", {
    method: "POST",
    body: JSON.stringify({ text, top_k: topK, datasets, page, page_size: pageSize }),
  }, SEARCH_TIMEOUT_MS)
}

export async function searchImage(file: File, topK = DEFAULT_SEARCH_TOP_K, page = 1, pageSize = DEFAULT_PAGE_SIZE) {
  const base = getApiBase()
  const form = new FormData()
  form.append("file", file)
  form.append("top_k", String(topK))
  form.append("page", String(page))
  form.append("page_size", String(pageSize))
  const res = await fetchWithTimeout(`${base}/search/image`, { method: "POST", body: form }, SEARCH_TIMEOUT_MS)
  if (!res.ok) throw new Error(`Image search failed: ${res.status}`)
  return res.json() as Promise<import("./types").SearchResponse>
}

export async function searchSketch(file: File, topK = DEFAULT_SEARCH_TOP_K, page = 1, pageSize = DEFAULT_PAGE_SIZE) {
  const base = getApiBase()
  const form = new FormData()
  form.append("file", file)
  form.append("top_k", String(topK))
  form.append("page", String(page))
  form.append("page_size", String(pageSize))
  const res = await fetchWithTimeout(`${base}/search/sketch`, { method: "POST", body: form }, SEARCH_TIMEOUT_MS)
  if (!res.ok) throw new Error(`Sketch search failed: ${res.status}`)
  return res.json() as Promise<import("./types").SearchResponse>
}

export async function searchMultimodal(file: File, text: string, topK = DEFAULT_SEARCH_TOP_K, textWeight = 0.5, page = 1, pageSize = DEFAULT_PAGE_SIZE) {
  const base = getApiBase()
  const form = new FormData()
  form.append("file", file)
  form.append("text", text)
  form.append("top_k", String(topK))
  form.append("text_weight", String(textWeight))
  form.append("page", String(page))
  form.append("page_size", String(pageSize))
  const res = await fetchWithTimeout(`${base}/search/multimodal`, { method: "POST", body: form }, SEARCH_TIMEOUT_MS)
  if (!res.ok) throw new Error(`Multimodal search failed: ${res.status}`)
  return res.json() as Promise<import("./types").SearchResponse>
}

export async function getHealth() {
  return request<import("./types").HealthResponse>("/health")
}

export async function getDatasets() {
  return request<import("./types").DatasetInfo[]>("/datasets")
}

export async function getStats() {
  return request<import("./types").StatsResponse>("/stats")
}

export async function getCacheStats() {
  return request<import("./types").CacheStats>("/cache-stats")
}

export async function getSimilarItems(itemId: string, dataset: string, topK = DEFAULT_RECOMMEND_TOP_K, page = 1, pageSize = DEFAULT_PAGE_SIZE) {
  return request<import("./types").SearchResponse>("/similar", {
    method: "POST",
    body: JSON.stringify({ item_id: itemId, dataset, top_k: topK, page, page_size: pageSize }),
  })
}

export async function recommendOutfit(itemId: string, topK = DEFAULT_RECOMMEND_TOP_K) {
  return request<import("./types").SearchResponse>("/recommend", {
    method: "POST",
    body: JSON.stringify({ item_id: itemId, top_k: topK }),
  })
}

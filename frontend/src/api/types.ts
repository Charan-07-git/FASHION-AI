export interface PaginationMeta {
  page: number
  page_size: number
  total_results: number
  total_pages: number
  has_next: boolean
  has_previous: boolean
}

export interface SearchResultItem {
  item_id: string
  score: number
  dataset: string
  metadata: Record<string, unknown>
  image_url?: string
}

export interface SearchResponse {
  items: SearchResultItem[]
  pagination: PaginationMeta
  query_time_ms: number
  query_type: string
  total_results: number
  score_meaning?: string
}

export interface DatasetInfo {
  name: string
  items: number
  index_size: number
  categories: number | null
  embeddings_loaded: boolean
}

export interface DatasetStats {
  name: string
  items: number
  index_type: string
  embedding_dim: number
}

export interface StatsResponse {
  total_items: number
  total_datasets: number
  datasets: DatasetStats[]
  embedding_dim: number
  index_type: string
  faiss_index_type: string
}

export interface HealthResponse {
  status: string
  version: string
  profile: string
  gpu_available: boolean
  gpu_name: string
  gpu_memory_total_mb: number
  gpu_memory_used_mb: number
  loaded_datasets: string[]
  cache_stats: Record<string, unknown>
  embedding_dim?: number
  embedding_model?: string
  faiss_index_type?: string
  dataset_stats?: DatasetStats[]
}

export interface CacheStats {
  size: number
  max_size: number
  ttl_seconds: number
  hits: number
  misses: number
  hit_rate: number
}

export function getImageUrl(dataset: string, itemId: string): string {
  return `/api/images/${dataset}/${itemId}`
}

export function getApiBase(): string {
  const envBase = (import.meta.env.VITE_API_BASE_URL || "").trim()
  if (envBase) return envBase
  if (typeof window !== "undefined" && window.location.hostname === "127.0.0.1") {
    return "http://127.0.0.1:8001"
  }
  return "/api"
}

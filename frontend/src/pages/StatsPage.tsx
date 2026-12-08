import { useEffect, useState } from "react"
import { getStats, getHealth, getDatasets, getCacheStats } from "../api/client"
import type { StatsResponse, HealthResponse, DatasetInfo, CacheStats } from "../api/types"
import { BarChart3, Cpu, Database, HardDrive, Zap, Layers, Brain, Gauge, Activity, Sparkles } from "lucide-react"

const DS_COLORS = ["#6366f1", "#10b981", "#f59e0b"]
const DS_COLORS_BG = ["bg-indigo-500", "bg-emerald-500", "bg-amber-500"]

function DonutChart({ segments }: { segments: { label: string; value: number; color: string }[] }) {
  const total = segments.reduce((s, seg) => s + seg.value, 0)
  if (total === 0) return null

  let cumulative = 0
  const paths = segments.map(seg => {
    const pct = seg.value / total
    const startAngle = cumulative * 360
    const endAngle = (cumulative + pct) * 360
    cumulative += pct

    const startRad = ((startAngle - 90) * Math.PI) / 180
    const endRad = ((endAngle - 90) * Math.PI) / 180
    const r = 80
    const cx = 100, cy = 100

    const x1 = cx + r * Math.cos(startRad)
    const y1 = cy + r * Math.sin(startRad)
    const x2 = cx + r * Math.cos(endRad)
    const y2 = cy + r * Math.sin(endRad)

    const largeArc = pct > 0.5 ? 1 : 0

    return (
      <path
        key={seg.label}
        d={`M ${cx} ${cy} L ${x1} ${y1} A ${r} ${r} 0 ${largeArc} 1 ${x2} ${y2} Z`}
        fill={seg.color}
        opacity="0.85"
      />
    )
  })

  return (
    <svg viewBox="0 0 200 200" className="w-40 h-40">
      {paths}
      <circle cx="100" cy="100" r="50" fill="#ffffff" />
      <text x="100" y="96" textAnchor="middle" className="fill-gray-900 text-lg font-bold" fontSize="24">
        {total.toLocaleString()}
      </text>
      <text x="100" y="114" textAnchor="middle" className="fill-gray-500 text-xs" fontSize="10">
        total items
      </text>
    </svg>
  )
}

export function StatsPage() {
  const [stats, setStats] = useState<StatsResponse | null>(null)
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [datasets, setDatasets] = useState<DatasetInfo[]>([])
  const [cache, setCache] = useState<CacheStats | null>(null)

  useEffect(() => {
    getStats().then(setStats).catch(() => {})
    getHealth().then(setHealth).catch(() => {})
    getDatasets().then(setDatasets).catch(() => {})
    getCacheStats().then(setCache).catch(() => {})
  }, [])

  const totalIndexed = stats?.total_items ?? 0
  const dfSize = stats?.datasets?.find(d => d.name === "deepfashion2")?.items ?? 0
  const fiqSize = stats?.datasets?.find(d => d.name === "fashioniq")?.items ?? 0
  const pvSize = stats?.datasets?.find(d => d.name === "polyvore")?.items ?? 0

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-2">
        <div className="w-9 h-9 rounded-xl bg-brand-50 flex items-center justify-center">
          <Sparkles className="w-5 h-5 text-brand-500" />
        </div>
        <h1 className="text-2xl font-bold text-gray-900">System Statistics</h1>
      </div>

      {health && (
        <>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            {[
              { icon: Cpu, label: "Status", value: health.status, sub: "All systems operational" },
              { icon: Database, label: "Datasets", value: health.loaded_datasets.length.toString(), sub: "Active indexes" },
              { icon: BarChart3, label: "Profile", value: health.profile, sub: "Configuration mode" },
              { icon: Activity, label: "GPU", value: health.gpu_available ? health.gpu_name.split(" ").slice(0, 3).join(" ") : "N/A", sub: health.gpu_available ? "CUDA Enabled" : "CPU Mode" },
            ].map(s => (
              <div key={s.label} className="bg-white border border-gray-200 rounded-xl p-4 shadow-sm">
                <div className="flex items-center gap-2 text-gray-500 text-xs mb-2">
                  <s.icon className="w-4 h-4 text-brand-500" />
                  {s.label}
                </div>
                <div className="font-semibold text-sm text-gray-900 truncate" title={s.value}>{s.value}</div>
                <div className="text-[10px] text-gray-500 mt-0.5">{s.sub}</div>
              </div>
            ))}
          </div>

          {/* Model + System info */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            {[
              { icon: Brain, label: "Embedding Model", value: health.embedding_model ?? "ViT-B-32", sub: "OpenCLIP" },
              { icon: Layers, label: "Vector Dim", value: String(health.embedding_dim ?? 512), sub: "Feature size" },
              { icon: Gauge, label: "FAISS Index", value: health.faiss_index_type ?? "FlatIP", sub: "Exact search" },
              { icon: HardDrive, label: "Similarity", value: "Cosine", sub: "Score metric" },
            ].map(s => (
              <div key={s.label} className="bg-white border border-gray-200 rounded-xl p-4 shadow-sm">
                <div className="flex items-center gap-2 text-gray-500 text-xs mb-2">
                  <s.icon className="w-4 h-4 text-brand-500" />
                  {s.label}
                </div>
                <div className="font-semibold text-sm text-gray-900">{s.value}</div>
                <div className="text-[10px] text-gray-500 mt-0.5">{s.sub}</div>
              </div>
            ))}
          </div>

          {/* GPU Memory */}
          {health.gpu_available && (
            <div className="bg-white border border-gray-200 rounded-xl p-4 shadow-sm">
              <div className="flex items-center justify-between mb-3">
                <h2 className="font-semibold text-gray-900">GPU Memory</h2>
                <span className="text-xs text-gray-500">
                  {Math.round((health.gpu_memory_used_mb / Math.max(1, health.gpu_memory_total_mb)) * 100)}% utilized
                </span>
              </div>
              <div className="w-full bg-gray-100 rounded-full h-4 overflow-hidden">
                <div
                  className="h-full bg-gradient-to-r from-brand-500 to-fuchsia-500 rounded-full transition-all"
                  style={{ width: `${Math.min(100, (health.gpu_memory_used_mb / Math.max(1, health.gpu_memory_total_mb)) * 100)}%` }}
                />
              </div>
              <div className="flex justify-between text-xs text-gray-500 mt-1">
                <span>{health.gpu_memory_used_mb} MB used</span>
                <span>{health.gpu_memory_total_mb} MB total</span>
              </div>
            </div>
          )}
        </>
      )}

      {/* Cache */}
      {cache && (
        <div className="bg-white border border-gray-200 rounded-xl p-4 shadow-sm">
          <div className="flex items-center gap-2 mb-3">
            <Zap className="w-4 h-4 text-brand-500" />
            <h2 className="font-semibold text-gray-900">Response Cache</h2>
            <span className="text-[10px] px-1.5 py-0.5 rounded bg-brand-50 text-brand-600 font-medium">LRU</span>
          </div>
          <div className="grid grid-cols-2 md:grid-cols-5 gap-4 text-sm">
            {[
              { label: "Size", value: `${cache.size} / ${cache.max_size}` },
              { label: "TTL", value: `${cache.ttl_seconds}s` },
              { label: "Hits", value: cache.hits.toLocaleString() },
              { label: "Misses", value: cache.misses.toLocaleString() },
              { label: "Hit Rate", value: `${(cache.hit_rate * 100).toFixed(1)}%` },
            ].map(s => (
              <div key={s.label}>
                <div className="text-gray-500 text-xs">{s.label}</div>
                <div className="font-mono text-gray-900">{s.value}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Dataset overview with donut chart */}
      {stats && (
        <div className="bg-white border border-gray-200 rounded-xl p-4 md:p-6 shadow-sm">
          <div className="flex flex-col md:flex-row items-center gap-6 md:gap-10">
            <DonutChart
              segments={[
                { label: "DeepFashion2", value: dfSize, color: DS_COLORS[0] },
                { label: "FashionIQ", value: fiqSize, color: DS_COLORS[1] },
                { label: "Polyvore", value: pvSize, color: DS_COLORS[2] },
              ]}
            />
            <div className="flex-1 w-full">
              <h2 className="font-semibold text-gray-900 mb-3">Dataset Distribution</h2>
              <div className="space-y-3">
                {[
                  { name: "DeepFashion2", items: dfSize, color: DS_COLORS_BG[0], pct: totalIndexed ? (dfSize / totalIndexed) * 100 : 0 },
                  { name: "FashionIQ", items: fiqSize, color: DS_COLORS_BG[1], pct: totalIndexed ? (fiqSize / totalIndexed) * 100 : 0 },
                  { name: "Polyvore", items: pvSize, color: DS_COLORS_BG[2], pct: totalIndexed ? (pvSize / totalIndexed) * 100 : 0 },
                ].map(ds => (
                  <div key={ds.name}>
                    <div className="flex justify-between text-sm mb-1">
                      <div className="flex items-center gap-2">
                        <span className={`w-2 h-2 rounded-full ${ds.color}`} />
                        <span className="font-medium capitalize text-gray-800">{ds.name}</span>
                      </div>
                      <span className="text-gray-500 font-mono text-xs">{ds.items.toLocaleString()} ({ds.pct.toFixed(1)}%)</span>
                    </div>
                    <div className="w-full bg-gray-100 rounded-full h-2 overflow-hidden">
                      <div className={`h-full ${ds.color} rounded-full transition-all duration-700`} style={{ width: `${ds.pct}%` }} />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Index details */}
          {stats?.datasets && (
            <div className="mt-6 border-t border-gray-200 pt-4">
              <h3 className="text-sm font-medium text-gray-900 mb-3">Index Details</h3>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                {stats.datasets.map((ds, i) => (
                  <div key={ds.name} className={`bg-gray-50 rounded-lg p-3 border-l-2 ${DS_COLORS_BG[i] || "border-l-gray-300"}`}>
                    <span className="font-medium capitalize block mb-1 text-sm text-gray-800">{ds.name}</span>
                    <div className="text-xs text-gray-500 space-y-0.5">
                      <div>Index: <span className="text-gray-700">{ds.index_type}</span></div>
                      <div>Dimension: <span className="text-gray-700">{ds.embedding_dim}</span></div>
                      <div>Items: <span className="text-gray-700">{ds.items.toLocaleString()}</span></div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Dataset details */}
      {datasets.length > 0 && (
        <div className="bg-white border border-gray-200 rounded-xl p-4 shadow-sm">
          <h2 className="font-semibold text-gray-900 mb-3">Dataset Details</h2>
          {datasets.map(ds => (
            <div key={ds.name} className="py-2 border-b border-gray-200 last:border-0 flex items-center justify-between">
              <div className="font-medium text-gray-800 capitalize">{ds.name}</div>
              <div className="text-sm text-gray-500">{ds.items.toLocaleString()} items</div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

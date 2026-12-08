import { Search, RotateCw, Home } from "lucide-react"

interface HeaderProps {
  indexedProducts: number | null
  indexReady: boolean
  indexChecking: boolean
}

export function Header({ indexedProducts, indexReady, indexChecking }: HeaderProps) {
  return (
    <header className="relative -mt-6 w-screen left-1/2 -translate-x-1/2 bg-gradient-to-r from-brand-700 via-brand-500 to-fuchsia-500">
      <div className="mx-auto w-full max-w-[1600px] px-4 sm:px-6 lg:px-8 py-3 sm:py-4">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div className="flex items-center gap-3 sm:gap-4">
            <div className="w-9 h-9 sm:w-10 sm:h-10 shrink-0 rounded-lg bg-white/15 border border-white/25 flex items-center justify-center backdrop-blur">
              <Search className="w-5 h-5 text-white" />
            </div>
            <div>
              <h1 className="text-lg sm:text-xl lg:text-2xl font-bold text-white leading-tight tracking-tight">
                Autonomous Cross-Modal Fashion Retrieval
              </h1>
              <p className="text-xs sm:text-sm text-white/80">Vision-Language Fashion Search</p>
            </div>
          </div>

          <div className="flex items-center gap-2 sm:gap-3 shrink-0">
            <a
              href="/"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-white/15 border border-white/25 text-white text-xs font-medium hover:bg-white/25 transition-colors"
            >
              <Home className="w-3.5 h-3.5" />
              Home
            </a>
            <div
              className={`inline-flex items-center gap-2 text-xs px-3 py-1.5 rounded-full border backdrop-blur ${
              indexChecking
                ? "border-amber-200/40 bg-amber-400/20 text-amber-50"
                : indexReady
                  ? "border-emerald-200/50 bg-emerald-400/20 text-white"
                  : "border-red-200/40 bg-red-500/30 text-white"
            }`}
            role="status"
            aria-live="polite"
          >
            {indexChecking ? (
              <>
                <RotateCw className="w-4 h-4 animate-spin" />
                Checking index…
              </>
            ) : indexReady ? (
              <>
                <span className={`w-2 h-2 rounded-full ${indexReady ? "bg-emerald-400" : "bg-red-400"}`} />
                Index ready · {indexedProducts?.toLocaleString() ?? 0} products indexed
              </>
            ) : (
              "Index service unavailable — retry shortly"
            )}
            </div>
          </div>
        </div>
      </div>
    </header>
  )
}
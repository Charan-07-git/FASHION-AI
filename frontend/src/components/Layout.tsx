import React from "react"
import { Heart, Grid3X3, BarChart3 } from "lucide-react"
import { useWishlist } from "../hooks/useWishlist"

interface LayoutProps {
  children: React.ReactNode
  activeTab: string
  onTabChange: (tab: string) => void
}

export function Layout({ children, activeTab, onTabChange }: LayoutProps) {
  const { count: wishlistCount } = useWishlist()
  const tabs = [
    { id: "search", label: "Search", icon: Grid3X3, badge: 0 },
    { id: "wishlist", label: "Wishlist", icon: Heart, badge: wishlistCount },
    { id: "stats", label: "Statistics", icon: BarChart3, badge: 0 },
  ]

  return (
    <div className="min-h-screen bg-gray-100 text-gray-900">
      <header className="bg-white border-b border-gray-200 sticky top-0 z-50 shadow-sm">
        <div className="max-w-[1600px] mx-auto w-full px-4 sm:px-6 lg:px-8 h-14 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <div className="w-7 h-7 rounded-lg bg-brand-500 flex items-center justify-center">
              <Grid3X3 className="w-4 h-4 text-white" />
            </div>
            <span className="font-semibold text-lg text-gray-900">Fashion AI</span>
          </div>
          <nav className="flex gap-1 bg-gray-100 rounded-xl p-1">
            {tabs.map(tab => (
              <button
                key={tab.id}
                onClick={() => onTabChange(tab.id)}
                title={tab.label}
                aria-label={tab.badge > 0 ? `${tab.label}, ${tab.badge} saved item${tab.badge === 1 ? "" : "s"}` : tab.label}
                className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-sm transition-colors sm:px-3 ${
                  activeTab === tab.id
                    ? "bg-white text-brand-600 shadow-sm font-medium"
                    : "text-gray-500 hover:text-gray-700"
                }`}
              >
                <tab.icon className="w-4 h-4 shrink-0" />
                <span className="hidden sm:inline">{tab.label}</span>
                {tab.badge > 0 && (
                  <span
                    className={`ml-0.5 inline-flex min-w-[1.15rem] items-center justify-center rounded-full px-1 py-0.5 text-[10px] font-semibold leading-none ${
                      activeTab === tab.id ? "bg-brand-500 text-white" : "bg-brand-100 text-brand-700"
                    }`}
                    aria-hidden="true"
                  >
                    {tab.badge > 99 ? "99+" : tab.badge}
                  </span>
                )}
              </button>
            ))}
          </nav>
        </div>
      </header>
      <main className="max-w-[1600px] mx-auto w-full px-4 sm:px-6 lg:px-8 pt-6 pb-10">{children}</main>
      <footer className="border-t border-gray-200 bg-white">
        <div className="max-w-[1600px] mx-auto w-full px-4 sm:px-6 lg:px-8 py-5 flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-gray-500">
          <span>© 2026 Fashion AI · Cross-Modal Fashion Retrieval Platform</span>
          <span>Text · Image · Sketch · Multimodal search over the indexed fashion catalog</span>
        </div>
      </footer>
    </div>
  )
}
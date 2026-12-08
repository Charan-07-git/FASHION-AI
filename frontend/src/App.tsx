import { useState } from "react"
import { Layout } from "./components/Layout"
import { HomePage } from "./pages/HomePage"
import { StatsPage } from "./pages/StatsPage"
import { WishlistPage } from "./pages/WishlistPage"

export default function App() {
  const [tab, setTab] = useState("search")

  return (
    <Layout activeTab={tab} onTabChange={setTab}>
      {tab === "search" && <HomePage />}
      {tab === "wishlist" && <WishlistPage onBrowse={() => setTab("search")} />}
      {tab === "stats" && <StatsPage />}
    </Layout>
  )
}

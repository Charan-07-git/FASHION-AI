import { test, expect, type Page } from "@playwright/test"
import path from "node:path"
import fs from "node:fs"
import { fileURLToPath } from "node:url"

const BASE = "http://127.0.0.1:5174"
const __dirname = path.dirname(fileURLToPath(import.meta.url))
const ASSET = path.resolve(__dirname, "assets", "test-image.jpg")

const RESULTS_HEADER = page => page.getByText(/result(s)? in \d+ ms/, { exact: false })

async function track(page: Page) {
  const consoleErrors: string[] = []
  const failedRequests: string[] = []
  const searchCalls: { url: string; status: number }[] = []
  page.on("console", (m) => { if (m.type() === "error") consoleErrors.push(m.text()) })
  page.on("requestfailed", (r) => failedRequests.push(`${r.method()} ${r.url()} :: ${r.failure()?.errorText}`))
  page.on("response", (r) => {
    if (r.url().includes("/search/") && r.request().method() === "POST") {
      searchCalls.push({ url: r.url(), status: r.status() })
    }
  })
  return { consoleErrors, failedRequests, searchCalls }
}

/** Waits for the demo preview to be replaced by a live results section. */
async function waitForLiveResults(page: Page) {
  await page.waitForFunction(() => {
    const demo = Array.from(document.querySelectorAll("span")).some((s) => s.textContent === "DEMO")
    const resultsText = /result(s)? in \d+ ms/i.test(document.body.innerText)
    return !demo && resultsText
  }, null, { timeout: 60_000 })
}

async function runSearchViaQuery(page: Page, query: string) {
  const q = page.locator("#query-text")
  await q.fill(query)
  await page.locator(SEARCH_BTN).click()
}

const SEARCH_BTN = 'button[type="submit"]'

test("HOME PAGE: search UI loads, header shows indexed stats", async ({ page }) => {
  const t = await track(page)
  await page.goto(BASE, { waitUntil: "networkidle" })

  await expect(page.getByText("Autonomous Cross-Modal Fashion Retrieval")).toBeVisible()
  await expect(page.getByText("Vision-Language Fashion Search")).toBeVisible()
  await expect(page.getByText(/products indexed/i).first()).toBeVisible()
  await expect(page.getByText(/Describe the fashion item you are looking for/i)).toBeVisible()

  const searchBtn = page.locator(SEARCH_BTN)
  await expect(searchBtn).toBeVisible()
  await expect(searchBtn).toContainText("SEARCH")

  expect(t.consoleErrors).toEqual([])
  expect(t.failedRequests).toEqual([])
})

test("HOME PAGE: search mode tabs switch inputs in place", async ({ page }) => {
  await page.goto(BASE, { waitUntil: "networkidle" })

  const textTab = page.getByRole("button", { name: "Text", exact: true })
  const imageTab = page.getByRole("button", { name: "Image", exact: true })
  const sketchTab = page.getByRole("button", { name: "Sketch", exact: true })
  const mmTab = page.getByRole("button", { name: "Multimodal", exact: true })

  await expect(textTab).toHaveClass(/bg-brand-500/)
  await expect(page.locator("#query-text")).toBeVisible()

  await imageTab.click()
  await expect(imageTab).toHaveClass(/bg-brand-500/)
  await expect(page.getByLabel("Upload an image")).toBeVisible()
  await expect(page.getByText(/PNG, JPG up to 10 MB/i)).toBeVisible()

  await sketchTab.click()
  await expect(sketchTab).toHaveClass(/bg-brand-500/)
  await expect(page.locator("canvas").first()).toBeVisible()
  await expect(page.getByText(/draw a garment silhouette/i)).toBeVisible()

  await mmTab.click()
  await expect(mmTab).toHaveClass(/bg-brand-500/)
  await expect(page.locator("#query-text")).toBeVisible()
  await expect(page.getByLabel("Upload an image")).toBeVisible()
})

test("SEARCH (TEXT): loading state, real API round-trip, results grid with images + scores", async ({ page }) => {
  const t = await track(page)

  // Delay the REAL backend response (not mocked results) so the transient
  // "Searching Fashion Catalog…" loading state is observable/assertable.
  await page.route("http://127.0.0.1:8001/search/text", async (route) => {
    await new Promise((r) => setTimeout(r, 1200))
    await route.continue()
  })

  await page.goto(BASE, { waitUntil: "networkidle" })

  await runSearchViaQuery(page, "red party dress")
  await expect(page.locator(SEARCH_BTN)).toContainText("Searching", { timeout: 30_000 })
  await waitForLiveResults(page)
  await expect(RESULTS_HEADER(page)).toBeVisible()

  const cards = page.locator("article")
  expect(await cards.count()).toBeGreaterThanOrEqual(1)

  const imgs = cards.locator("img")
  for (let i = 0; i < Math.min(await cards.count(), 5); i++) {
    const img = cards.nth(i).locator("img")
    await expect(img).toBeVisible({ timeout: 20_000 })
    // lazy-loaded images decode after layout; wait until actually fetched
    await expect.poll(async () => img.evaluate((el) => (el as HTMLImageElement).naturalWidth), {
      timeout: 20_000,
    }).toBeGreaterThan(0)
  }

  const pct = cards.first().getByText(/\d+%/)
  await expect(pct).toBeVisible()

  // adopted result-card metadata is present (real raw cosine values from the API)
  const firstCard = cards.first().getByText(/Similarity \d+\.\d{3}/)
  await expect(firstCard).toBeVisible()

  // real backend search call happened
  expect(t.searchCalls.length).toBeGreaterThanOrEqual(1)
  expect(t.searchCalls.every((c) => c.status === 200)).toBe(true)
  expect(t.searchCalls.some((c) => c.url.includes("/search/text"))).toBe(true)
  expect(t.consoleErrors).toEqual([])
})

test("SEARCH (TEXT): empty query shows validation hint", async ({ page }) => {
  await page.goto(BASE, { waitUntil: "networkidle" })
  await page.locator(SEARCH_BTN).click()
  await expect(page.getByText("Please enter a text query first.")).toBeVisible()
})

test("SEARCH (IMAGE): upload target-project image, preview, real image→image retrieval", async ({ page }) => {
  const t = await track(page)
  await page.goto(BASE, { waitUntil: "networkidle" })
  await page.getByRole("button", { name: "Image", exact: true }).click()

  await page.setInputFiles('input[type="file"]', ASSET)
  await expect(page.getByAltText("Uploaded preview")).toBeVisible()

  await page.locator(SEARCH_BTN).click()
  await waitForLiveResults(page)
  await expect(RESULTS_HEADER(page)).toBeVisible()

  const cards = page.locator("article")
  expect(await cards.count()).toBeGreaterThanOrEqual(1)
  await expect(cards.first().locator("img")).toBeVisible()

  expect(t.searchCalls.length).toBeGreaterThanOrEqual(1)
  expect(t.searchCalls.some((c) => c.url.includes("/search/image"))).toBe(true)
  expect(t.searchCalls.every((c) => c.status === 200)).toBe(true)
  expect(t.consoleErrors).toEqual([])
})

test("SEARCH (IMAGE): no image selected shows hint", async ({ page }) => {
  await page.goto(BASE, { waitUntil: "networkidle" })
  await page.getByRole("button", { name: "Image", exact: true }).click()
  await page.locator(SEARCH_BTN).click()
  await expect(page.getByText("Please upload an image first.")).toBeVisible()
})

test("SEARCH (SKETCH): draw on canvas, search → real sketch→image retrieval", async ({ page }) => {
  const t = await track(page)
  await page.goto(BASE, { waitUntil: "networkidle" })
  await page.getByRole("button", { name: "Sketch", exact: true }).click()

  const canvas = page.locator("canvas").first()
  await expect(canvas).toBeVisible()
  const box = (await canvas.boundingBox())!

  await page.mouse.move(box.x + box.width * 0.3, box.y + box.height * 0.5)
  await page.mouse.down()
  await page.mouse.move(box.x + box.width * 0.7, box.y + box.height * 0.5, { steps: 8 })
  await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.7, { steps: 8 })
  await page.mouse.up()

  const sketchBtn = page.getByRole("button", { name: "Search Sketch" })
  await expect(sketchBtn).toBeEnabled()

  await sketchBtn.click()
  await waitForLiveResults(page)
  await expect(RESULTS_HEADER(page)).toBeVisible()

  const cards = page.locator("article")
  expect(await cards.count()).toBeGreaterThanOrEqual(1)

  expect(t.searchCalls.length).toBeGreaterThanOrEqual(1)
  expect(t.searchCalls.some((c) => c.url.includes("/search/sketch"))).toBe(true)
  expect(t.searchCalls.every((c) => c.status === 200)).toBe(true)
  expect(t.consoleErrors).toEqual([])
})

test("SEARCH (MULTIMODAL): text + image → real multimodal retrieval", async ({ page }) => {
  const t = await track(page)
  await page.goto(BASE, { waitUntil: "networkidle" })
  await page.getByRole("button", { name: "Multimodal", exact: true }).click()

  await page.locator("#query-text").fill("summer floral dress")
  await page.setInputFiles('input[type="file"]', ASSET)
  await page.locator(SEARCH_BTN).click()

  await waitForLiveResults(page)
  await expect(RESULTS_HEADER(page)).toBeVisible()

  const cards = page.locator("article")
  expect(await cards.count()).toBeGreaterThanOrEqual(1)

  expect(t.searchCalls.some((c) => c.url.includes("/search/multimodal"))).toBe(true)
  expect(t.searchCalls.every((c) => c.status === 200)).toBe(true)
  expect(t.consoleErrors).toEqual([])
})

test("RESULTS: no phantom pagination on bounded results", async ({ page }) => {
  await page.goto(BASE, { waitUntil: "networkidle" })
  await runSearchViaQuery(page, "red party dress")
  await waitForLiveResults(page)
  // Retrieval depth is bounded to top_k=30, so a default search is a single
  // page — no fabricated "Next" pages of near-duplicate filler.
  await expect(page.getByRole("button", { name: "Next" })).toHaveCount(0)
  await expect(page.getByText(/Page \d+ of \d+/)).toHaveCount(0)
})

test("ERROR STATE: backend rejection of a bad upload surfaces as visible error, not silent", async ({ page }) => {
  const t = await track(page)
  await page.goto(BASE, { waitUntil: "networkidle" })
  await page.getByRole("button", { name: "Image", exact: true }).click()

  // write a genuinely corrupt image file (correct extension, garbage bytes)
  const badFile = path.resolve(__dirname, "assets", "corrupt.jpg")
  await fs.promises.writeFile(badFile, Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46]))

  await page.setInputFiles('input[type="file"]', badFile)
  await page.locator(SEARCH_BTN).click()

  // backend must reject (422) and the UI must render the error banner
  const rejected = await page.waitForFunction(
    () =>
      /not a valid image|corrupt|failed|error|rejected/i.test(document.body.innerText),
    null,
    { timeout: 30_000 },
  )
  expect(rejected).toBeTruthy()
  const badStatus = t.searchCalls.find((c) => c.status >= 400)
  expect(badStatus).toBeDefined()
  // The 422 resource log is the browser's own notice for the deliberate bad
  // upload; no unexpected app-level console errors are allowed.
  const unexpected = t.consoleErrors.filter((e) => !/422|Failed to load resource/i.test(e))
  expect(unexpected).toEqual([])
})

test("DEEP LINK (SIMILAR): card action opens similar-items retrieval", async ({ page }) => {
  const t = await track(page)
  await page.goto(BASE, { waitUntil: "networkidle" })
  await runSearchViaQuery(page, "dress")
  await waitForLiveResults(page)

  const popupPromise = page.waitForEvent("popup", { timeout: 30_000 })
  await page.locator('article button[title="Find similar items"]').first().click()
  const popup = await popupPromise
  await popup.waitForLoadState("domcontentloaded")
  await waitForLiveResults(popup)
  expect(t.consoleErrors).toEqual([])
})

test("PREVIEW: card opens details; back arrow closes without re-searching", async ({ page }) => {
  const t = await track(page)
  await page.goto(BASE, { waitUntil: "networkidle" })
  await runSearchViaQuery(page, "red party dress")
  await waitForLiveResults(page)
  const callsBefore = t.searchCalls.length

  await page.locator("article").first().click({ position: { x: 20, y: 20 } })

  const dialog = page.getByRole("dialog")
  await expect(dialog).toBeVisible()
  await expect(dialog.getByText("Similarity", { exact: true })).toBeVisible()
  await expect(dialog.getByText("Relative match", { exact: true })).toBeVisible()
  await expect(dialog.getByText("Item ID", { exact: true })).toBeVisible()
  await expect(dialog.getByRole("button", { name: "Back to results" })).toBeVisible()

  // Results remain mounted behind the modal, preserving query and order.
  await expect(page.locator("article").first()).toBeVisible()

  await dialog.getByRole("button", { name: "Back to results" }).click()
  await expect(dialog).toBeHidden()
  await expect(page.locator("article").first()).toBeVisible()

  expect(t.searchCalls.length).toBe(callsBefore)
  expect(t.consoleErrors).toEqual([])
})

test("PREVIEW: Escape and browser back close it without losing results", async ({ page }) => {
  const t = await track(page)
  await page.goto(BASE, { waitUntil: "networkidle" })
  await runSearchViaQuery(page, "dress")
  await waitForLiveResults(page)
  const callsBefore = t.searchCalls.length

  const card = page.locator("article").first()

  await card.click({ position: { x: 20, y: 20 } })
  const dialog = page.getByRole("dialog")
  await expect(dialog).toBeVisible()
  await page.keyboard.press("Escape")
  await expect(dialog).toBeHidden()

  await card.click({ position: { x: 20, y: 20 } })
  await expect(dialog).toBeVisible()
  await page.evaluate(() => history.back())
  await expect(dialog).toBeHidden()

  await expect(page.locator("article").first()).toBeVisible()
  expect(t.searchCalls.length).toBe(callsBefore)
  expect(t.consoleErrors).toEqual([])
})

test("PREVIEW: card actions still open deep links instead of the preview", async ({ page }) => {
  await page.goto(BASE, { waitUntil: "networkidle" })
  await runSearchViaQuery(page, "dress")
  await waitForLiveResults(page)

  const popupPromise = page.waitForEvent("popup", { timeout: 30_000 })
  await page.locator('article button[title="Find similar items"]').first().click()
  const popup = await popupPromise
  await expect(page.getByRole("dialog")).toHaveCount(0)
  await popup.close()
})

test("PREVIEW: closing restores scroll position and result order", async ({ page }) => {
  await page.goto(BASE, { waitUntil: "networkidle" })
  await runSearchViaQuery(page, "dress")
  await waitForLiveResults(page)

  // Sort/order check: raw similarity must be non-increasing down the grid.
  const scores = await page.locator("article").evaluateAll((cards) =>
    cards.map((card) => {
      const match = card.textContent?.match(/Similarity (\d+\.\d+)/)
      return match ? Number(match[1]) : NaN
    }).filter((n) => !Number.isNaN(n)),
  )
  expect(scores.length).toBeGreaterThan(2)
  for (let i = 1; i < scores.length; i++) {
    expect(scores[i - 1]).toBeGreaterThanOrEqual(scores[i])
  }

  await page.evaluate(() => window.scrollTo(0, 320))
  const before = await page.evaluate(() => window.scrollY)
  expect(before).toBeGreaterThan(0)

  await page.locator("article").nth(4).click({ position: { x: 20, y: 20 } })
  const dialog = page.getByRole("dialog")
  await expect(dialog).toBeVisible()
  await dialog.getByRole("button", { name: "Back to results" }).click()
  await expect(dialog).toBeHidden()

  const after = await page.evaluate(() => window.scrollY)
  expect(Math.abs(after - before)).toBeLessThanOrEqual(5)
})
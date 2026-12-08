import { useCallback, useEffect, useImperativeHandle, useRef, useState, forwardRef } from "react"
import { Eraser, Search, Undo2 } from "lucide-react"

export interface SketchCanvasHandle {
  exportPng: () => Promise<Blob | null>
  clear: () => void
  hasContent: () => boolean
}

interface SketchCanvasProps {
  onSearch: (blob: Blob) => void
  searching?: boolean
}

const CANVAS_SIZE = 1024

export const SketchCanvas = forwardRef<SketchCanvasHandle, SketchCanvasProps>(function SketchCanvas(
  { onSearch, searching = false },
  ref,
) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const drawingRef = useRef(false)
  const lastRef = useRef<{ x: number; y: number } | null>(null)
  const hasStrokesRef = useRef(false)
  const historyRef = useRef<ImageData[]>([])
  const [hasStrokes, setHasStrokes] = useState(false)

  const markHasStrokes = useCallback((value: boolean) => {
    hasStrokesRef.current = value
    setHasStrokes(value)
  }, [])

  const clear = useCallback(() => {
    const canvas = canvasRef.current
    const ctx = canvas?.getContext("2d")
    if (!canvas || !ctx) return
    ctx.fillStyle = "#ffffff"
    ctx.fillRect(0, 0, canvas.width, canvas.height)
    lastRef.current = null
    historyRef.current = []
    markHasStrokes(false)
  }, [markHasStrokes])

  useEffect(() => {
    const canvas = canvasRef.current
    const ctx = canvas?.getContext("2d")
    if (!canvas || !ctx) return
    ctx.fillStyle = "#ffffff"
    ctx.fillRect(0, 0, canvas.width, canvas.height)
  }, [])

  const getPos = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current
    if (!canvas) return null
    const rect = canvas.getBoundingClientRect()
    return {
      x: ((e.clientX - rect.left) / rect.width) * canvas.width,
      y: ((e.clientY - rect.top) / rect.height) * canvas.height,
    }
  }

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current
    const ctx = canvas?.getContext("2d")
    const pos = getPos(e)
    if (!canvas || !ctx || !pos) return
    const history = historyRef.current
    if (history.length >= 30) history.shift()
    history.push(ctx.getImageData(0, 0, canvas.width, canvas.height))
    drawingRef.current = true
    canvas.setPointerCapture(e.pointerId)
    lastRef.current = pos
    ctx.beginPath()
    ctx.moveTo(pos.x, pos.y)
    ctx.lineWidth = 6
    ctx.lineCap = "round"
    ctx.lineJoin = "round"
    ctx.strokeStyle = "#000000"
    ctx.lineTo(pos.x, pos.y)
    ctx.stroke()
    if (!hasStrokesRef.current) markHasStrokes(true)
  }

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current || !lastRef.current) return
    const canvas = canvasRef.current
    const ctx = canvas?.getContext("2d")
    const pos = getPos(e)
    if (!canvas || !ctx || !pos) return
    ctx.beginPath()
    ctx.moveTo(lastRef.current.x, lastRef.current.y)
    ctx.lineTo(pos.x, pos.y)
    ctx.stroke()
    lastRef.current = pos
  }

  const endStroke = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current) return
    drawingRef.current = false
    lastRef.current = null
    const canvas = canvasRef.current
    if (canvas?.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId)
  }

  const undo = useCallback(() => {
    const canvas = canvasRef.current
    const ctx = canvas?.getContext("2d")
    const history = historyRef.current
    if (!canvas || !ctx || history.length === 0) return
    const prev = history.pop()
    drawingRef.current = false
    lastRef.current = null
    if (prev) {
      ctx.putImageData(prev, 0, 0)
    } else {
      ctx.fillStyle = "#ffffff"
      ctx.fillRect(0, 0, canvas.width, canvas.height)
    }
    markHasStrokes(history.length > 0)
  }, [markHasStrokes])

  useImperativeHandle(ref, () => ({
    exportPng: () =>
      new Promise<Blob | null>((resolve) => {
        const canvas = canvasRef.current
        if (!canvas) {
          resolve(null)
          return
        }
        canvas.toBlob((blob) => resolve(blob ?? null), "image/png")
      }),
    clear,
    hasContent: () => hasStrokesRef.current,
  }), [clear])

  const handleSearchClick = async () => {
    if (!hasStrokes || searching) return
    const blob = await (ref as React.RefObject<SketchCanvasHandle>).current?.exportPng()
    if (blob) onSearch(blob)
  }

  return (
    <div className="space-y-3">
      <div className="flex justify-center">
        <canvas
          ref={canvasRef}
          width={CANVAS_SIZE}
          height={CANVAS_SIZE}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={endStroke}
          onPointerCancel={endStroke}
          onPointerLeave={endStroke}
          className="aspect-square cursor-crosshair select-none touch-none rounded-2xl border-2 border-dashed border-gray-300 bg-white hover:border-brand-500 transition-colors"
          style={{
            width: "min(100%, min(768px, max(288px, calc((100vh - 360px) * 1.176))))", // reduced by 2% from 1.2 → 1.176
            aspectRatio: "1 / 1",
            touchAction: "none",
          }}
        />
      </div>

      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <span className="text-xs text-gray-500">Draw a garment silhouette with mouse, touch, or pen</span>
        <div className="flex gap-2">
          <button
            type="button"
            onClick={undo}
            disabled={!hasStrokes || searching}
            title="Undo last stroke"
            className="flex items-center gap-1 px-3 py-2 rounded-lg border border-gray-300 bg-white text-sm text-gray-600 hover:border-gray-400 disabled:opacity-40 transition-colors"
          >
            <Undo2 className="w-4 h-4" />
            Undo
          </button>
          <button
            type="button"
            onClick={clear}
            disabled={!hasStrokes || searching}
            className="flex items-center gap-1 px-3 py-2 rounded-lg border border-gray-300 bg-white text-sm text-gray-600 hover:border-gray-400 disabled:opacity-40 transition-colors"
          >
            <Eraser className="w-4 h-4" />
            Clear
          </button>
          <button
            type="button"
            onClick={handleSearchClick}
            disabled={!hasStrokes || searching}
            className="flex items-center gap-1.5 px-4 py-2 rounded-lg bg-brand-500 text-sm font-medium text-white hover:bg-brand-600 shadow-sm disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
          >
            <Search className="w-4 h-4" />
            {searching ? "Searching…" : "Search Sketch"}
          </button>
        </div>
      </div>
    </div>
  )
})
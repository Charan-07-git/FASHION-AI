import { Type, Image, PenTool, Combine } from "lucide-react"
import type { SearchMode } from "../hooks/useSearch"

const MODES: { id: SearchMode; label: string; icon: typeof Type }[] = [
  { id: "text", label: "Text", icon: Type },
  { id: "image", label: "Image", icon: Image },
  { id: "sketch", label: "Sketch", icon: PenTool },
  { id: "multimodal", label: "Multimodal", icon: Combine },
]

interface SearchModesProps {
  mode: SearchMode
  onModeChange: (mode: SearchMode) => void
}

export function SearchModes({ mode, onModeChange }: SearchModesProps) {
  return (
    <div className="flex flex-wrap gap-2">
      {MODES.map(m => {
        const active = mode === m.id
        return (
          <button
            key={m.id}
            type="button"
            onClick={() => onModeChange(m.id)}
            className={`flex items-center gap-2 px-3 py-1.5 rounded-lg text-sm font-medium transition-colors ${
              active
                ? "bg-brand-500 text-white shadow-sm"
                : "bg-gray-100 text-gray-600 hover:bg-gray-200"
            }`}
          >
            <m.icon className="w-4 h-4" />
            {m.label}
          </button>
        )
      })}
    </div>
  )
}
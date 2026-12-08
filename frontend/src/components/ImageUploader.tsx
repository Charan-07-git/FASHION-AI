import { useEffect, useRef, useState } from "react"
import { ImagePlus, Upload, X } from "lucide-react"

interface ImageUploaderProps {
  file: File | null
  onChange: (file: File | null) => void
  label?: string
}

export function ImageUploader({ file, onChange, label = "Upload an image" }: ImageUploaderProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [dragging, setDragging] = useState(false)
  const [typeError, setTypeError] = useState<string | null>(null)

  useEffect(() => {
    if (!file) {
      setPreview(null)
      return
    }
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  const selectFile = (f: File | null) => {
    setTypeError(null)
    if (!f) return
    if (f.type.startsWith("image/")) onChange(f)
    else setTypeError("Unsupported file type — please upload a JPG or PNG image.")
  }

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    setDragging(false)
    selectFile(e.dataTransfer.files?.[0] ?? null)
  }

  return (
    <div className="space-y-2">
      <span className="text-xs font-medium text-gray-500 uppercase tracking-wide">{label}</span>

      {preview ? (
        <div className="relative rounded-xl overflow-hidden border border-gray-200 bg-white">
          <img src={preview} alt="Uploaded preview" className="w-full h-52 object-contain bg-white" />
          <button
            type="button"
            onClick={() => onChange(null)}
            className="absolute top-2 right-2 flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-white border border-gray-300 text-sm text-gray-600 hover:text-red-600 hover:border-red-300 shadow-sm transition-colors"
          >
            <X className="w-4 h-4" />
            Remove
          </button>
        </div>
      ) : (
        <div
          role="button"
          tabIndex={0}
          aria-label="Upload an image"
          onClick={() => inputRef.current?.click()}
          onKeyDown={e => {
            if (e.key === "Enter" || e.key === " ") inputRef.current?.click()
          }}
          onDragOver={e => { e.preventDefault(); setDragging(true) }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          className={`flex flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed px-4 py-10 text-center transition-colors cursor-pointer ${
            dragging
              ? "border-brand-500 bg-brand-50"
              : "border-gray-300 bg-white hover:border-brand-500 hover:bg-brand-50"
          }`}
        >
          <div className="w-11 h-11 rounded-full bg-brand-50 flex items-center justify-center">
            <Upload className={`w-5 h-5 ${dragging ? "text-brand-600" : "text-brand-500"}`} />
          </div>
          <div className="text-sm text-gray-600">
            Click to upload or drag &amp; drop
          </div>
          <div className="text-xs text-gray-400">PNG, JPG up to 10 MB</div>
        </div>
      )}

      <input
        ref={inputRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={e => { selectFile(e.target.files?.[0] ?? null); e.target.value = "" }}
      />

      {!file && <p className="flex items-center gap-1.5 text-xs text-gray-400"><ImagePlus className="w-3.5 h-3.5" /> {label === "Upload an image" ? "Upload a reference garment image" : "Also upload a reference image"}</p>}

      {typeError && (
        <p className="flex items-center gap-1.5 text-xs text-red-600" role="alert">
          <ImagePlus className="w-3.5 h-3.5" />
          {typeError}
        </p>
      )}
    </div>
  )
}
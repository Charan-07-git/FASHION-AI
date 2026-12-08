import { AlertCircle } from "lucide-react"

interface ErrorMessageProps {
  message: string | null
}

export function ErrorMessage({ message }: ErrorMessageProps) {
  if (!message) return null
  return (
    <div className="flex items-start gap-2 bg-red-50 border border-red-200 text-red-700 rounded-xl px-4 py-3 text-sm">
      <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
      <span className="break-words">{message}</span>
    </div>
  )
}
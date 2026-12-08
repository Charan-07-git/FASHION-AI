import { Search } from "lucide-react"

interface SearchFormProps {
  value: string
  onChange: (value: string) => void
  disabled?: boolean
}

export function SearchForm({ value, onChange, disabled }: SearchFormProps) {
  return (
    <div className="space-y-1.5">
      <label htmlFor="query-text" className="text-[11px] font-semibold text-gray-500 uppercase tracking-[0.14em]">
        Describe the fashion item you are looking for…
      </label>
      <div className="group relative flex items-center overflow-hidden rounded-full border border-gray-200 bg-gray-50/80 shadow-sm transition-all focus-within:border-brand-400 focus-within:bg-white focus-within:ring-4 focus-within:ring-brand-500/10">
        <Search className="pointer-events-none absolute left-3.5 h-4 w-4 text-gray-400 transition-colors group-focus-within:text-brand-500" />
        <input
          id="query-text"
          type="text"
          value={value}
          onChange={e => onChange(e.target.value)}
          onKeyDown={e => {
            if (e.key === "Enter" && !disabled) (e.target as HTMLInputElement).form?.requestSubmit()
          }}
          placeholder="e.g. red summer dress with floral pattern"
          disabled={disabled}
          className="h-10 w-full bg-transparent pl-10 pr-4 text-sm text-gray-900 placeholder:text-gray-400 focus:outline-none disabled:opacity-60"
        />
        <kbd className="mr-2 hidden shrink-0 rounded-md border border-gray-200 bg-white px-1.5 py-0.5 font-sans text-[10px] font-medium text-gray-400 sm:block">
          Enter
        </kbd>
      </div>
    </div>
  )
}
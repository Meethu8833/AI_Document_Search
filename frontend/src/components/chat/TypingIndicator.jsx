import { SparkIcon } from '../icons/Icons'

/** Assistant placeholder shown while `/api/v1/chat` is in flight. */
export default function TypingIndicator() {
  return (
    <div className="flex animate-message-in gap-3 sm:gap-4">
      <span
        aria-hidden="true"
        className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-white text-indigo-600 ring-1 ring-slate-200"
      >
        <SparkIcon className="h-[18px] w-[18px]" />
      </span>

      <div role="status" className="flex items-center gap-2.5 pt-1.5">
        <span className="flex items-center gap-1" aria-hidden="true">
          {[0, 1, 2].map((index) => (
            <span
              key={index}
              className="h-1.5 w-1.5 animate-typing-dot rounded-full bg-slate-400"
              style={{ animationDelay: `${index * 160}ms` }}
            />
          ))}
        </span>
        <span className="text-sm text-slate-500">Thinking…</span>
      </div>
    </div>
  )
}

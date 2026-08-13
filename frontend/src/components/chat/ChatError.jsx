import { AlertIcon, RefreshIcon } from '../icons/Icons'

/**
 * A failed request, shown in the message stream.
 *
 * `message` is always one of the safe strings produced by the API layer, never
 * a raw backend error.
 *
 * @param {object}    props
 * @param {string}    props.message
 * @param {Function} [props.onRetry]
 */
export default function ChatError({ message, onRetry }) {
  return (
    <div
      role="alert"
      className="flex animate-message-in items-start gap-3 rounded-xl border border-rose-200/80 bg-rose-50/70 px-4 py-3"
    >
      <AlertIcon className="mt-px h-[18px] w-[18px] shrink-0 text-rose-500" />
      <div className="min-w-0 flex-1">
        <p className="text-sm leading-relaxed break-anywhere text-rose-900">
          {message}
        </p>
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="-ml-2 mt-1.5 inline-flex items-center gap-1.5 rounded-lg px-2 py-1 text-sm font-medium text-rose-700 transition-colors hover:bg-rose-100 focus-visible:ring-2 focus-visible:ring-rose-500 focus-visible:ring-offset-2 focus-visible:ring-offset-rose-50 focus-visible:outline-none"
          >
            <RefreshIcon className="h-4 w-4" />
            Try again
          </button>
        )}
      </div>
    </div>
  )
}

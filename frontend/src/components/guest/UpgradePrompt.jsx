import { SparkIcon } from '../icons/Icons'

/**
 * The panel a guest sees once the free tier runs out, or when they reach for
 * something it does not cover.
 *
 * Deliberately not a modal: a dialog would trap a visitor who is still reading
 * the answers they already have. This sits inline where the blocked action was,
 * so the conversation stays on screen behind it.
 *
 * @param {object}   props
 * @param {string}   props.title
 * @param {string}   props.message   Copy from the backend, which owns the exact limits.
 * @param {Function} props.onSignUp
 * @param {Function} props.onSignIn
 */
export default function UpgradePrompt({ title, message, onSignUp, onSignIn }) {
  return (
    <div
      role="status"
      className="mx-auto max-w-3xl rounded-2xl border border-indigo-100 bg-indigo-50/70 p-4 sm:p-5"
    >
      <div className="flex items-start gap-3">
        <span
          aria-hidden="true"
          className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-indigo-600 text-white"
        >
          <SparkIcon className="h-[18px] w-[18px]" />
        </span>

        <div className="min-w-0 flex-1">
          <p className="text-sm font-semibold text-slate-900">{title}</p>
          <p className="mt-1 text-sm text-slate-600">{message}</p>

          <div className="mt-3.5 flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={onSignUp}
              className="rounded-lg bg-indigo-600 px-3.5 py-2 text-sm font-medium text-white transition-colors hover:bg-indigo-700 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2"
            >
              Create free account
            </button>
            <button
              type="button"
              onClick={onSignIn}
              className="rounded-lg px-3.5 py-2 text-sm font-medium text-slate-600 transition-colors hover:bg-white focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2"
            >
              Sign in
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}

import { useGuest } from '../../context/guestContext'

/**
 * The header control for a visitor who has not signed in.
 *
 * Shows what is left of the free tier and offers the way out of it. It replaces
 * `AccountMenu` in the same slot, so the top-right corner always answers "who
 * am I and what can I do here" — for a guest the answer is "not signed in, and
 * this much allowance remains".
 *
 * @param {object}   props
 * @param {Function} props.onSignIn Switches to the sign-in screen.
 */
export default function GuestBadge({ onSignIn }) {
  const { questionsRemaining, questionsLimit, isStarting } = useGuest()

  // Until the first response reports a count there is nothing honest to show,
  // so the allowance is simply omitted rather than guessed at.
  const showCount = !isStarting && questionsLimit > 0

  return (
    <div className="flex shrink-0 items-center gap-2 sm:gap-3">
      {showCount && (
        <span
          // Polite, not assertive: the number changes as a side effect of an
          // answer arriving, and should not interrupt it being read.
          aria-live="polite"
          className={`hidden items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium sm:inline-flex ${
            questionsRemaining > 0
              ? 'bg-slate-100 text-slate-600'
              : 'bg-amber-50 text-amber-700'
          }`}
        >
          {questionsRemaining > 0
            ? `${questionsRemaining} of ${questionsLimit} free ${
                questionsLimit === 1 ? 'question' : 'questions'
              } left`
            : 'No free questions left'}
        </span>
      )}

      <button
        type="button"
        onClick={onSignIn}
        className="rounded-lg bg-indigo-600 px-3 py-1.5 text-sm font-medium text-white transition-colors hover:bg-indigo-700 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2"
      >
        Sign in
      </button>
    </div>
  )
}

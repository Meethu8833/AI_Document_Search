import { SparkIcon } from '../icons/Icons'

/**
 * Shown when the document's own questions are unavailable — no document
 * selected yet, the request still in flight, or generation having failed.
 *
 * Deliberately generic: they promise nothing about a particular document, so
 * offering them can never point the user at content that is not there.
 */
const FALLBACK_QUESTIONS = [
  'What is this document about?',
  'Summarize the main points.',
  'What are the key details?',
  'What topics does it cover?',
]

/**
 * Empty state for a conversation that has not started yet.
 *
 * Selecting an example only fills the composer — the user still decides when
 * to send it, and nothing is claimed about the document's contents.
 *
 * @param {object}   props
 * @param {Function} props.onSelectExample
 * @param {string[]} [props.suggestions] Questions derived from the selected
 *   document's content. Empty while loading, or when none could be generated.
 * @param {boolean}  [props.isLoadingSuggestions]
 */
export default function WelcomeState({
  onSelectExample,
  suggestions = [],
  isLoadingSuggestions = false,
}) {
  const hasDocumentQuestions = suggestions.length > 0
  const questions = hasDocumentQuestions ? suggestions : FALLBACK_QUESTIONS

  return (
    <div className="mx-auto flex h-full max-w-2xl flex-col items-center justify-center px-1 py-10 text-center">
      <span
        aria-hidden="true"
        className="flex h-12 w-12 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-sm shadow-indigo-600/25"
      >
        <SparkIcon className="h-6 w-6" />
      </span>

      <h2 className="mt-5 text-xl font-semibold tracking-tight text-slate-900 sm:text-2xl">
        Ask anything about your documents
      </h2>
      <p className="mt-2 max-w-md text-sm leading-relaxed text-slate-500">
        Select a document and ask questions using the information contained in
        it. Every answer cites the passages it came from.
      </p>

      {/* The heading is only qualified once the questions really do come from
          the document, so the generic set is never presented as its content. */}
      <p className="mt-8 mb-3 text-xs font-semibold tracking-wide text-slate-400 uppercase">
        {hasDocumentQuestions ? 'Try asking about this document' : 'Try asking'}
      </p>

      {/* The placeholder holds the grid's height while suggestions load, so
          arriving questions replace it in place instead of shifting the page. */}
      {isLoadingSuggestions ? (
        <div
          className="grid w-full gap-2.5 sm:grid-cols-2"
          role="status"
          aria-label="Loading suggested questions"
        >
          {FALLBACK_QUESTIONS.map((placeholder) => (
            <div
              key={placeholder}
              aria-hidden="true"
              className="h-[50px] animate-pulse rounded-xl border border-slate-200 bg-slate-100/70"
            />
          ))}
        </div>
      ) : (
        <ul className="grid w-full gap-2.5 sm:grid-cols-2">
          {questions.map((question) => (
            <li key={question}>
              <button
                type="button"
                onClick={() => onSelectExample(question)}
                className="group flex h-full w-full items-center justify-between gap-2 rounded-xl border border-slate-200 bg-white px-4 py-3 text-left text-sm text-slate-700 shadow-xs transition-all hover:-translate-y-px hover:border-indigo-300 hover:text-slate-900 hover:shadow-sm focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2 focus-visible:outline-none"
              >
                <span className="min-w-0">{question}</span>
                <span
                  aria-hidden="true"
                  className="shrink-0 text-slate-300 transition-colors group-hover:text-indigo-500"
                >
                  &rarr;
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

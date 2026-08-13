import { useEffect, useRef } from 'react'
import ChatError from './ChatError'
import ChatInput from './ChatInput'
import ChatMessage from './ChatMessage'
import TypingIndicator from './TypingIndicator'
import WelcomeState from './WelcomeState'
import { DocumentIcon } from '../icons/Icons'
import { useDocumentSuggestions } from '../../hooks/useDocumentSuggestions'

/**
 * The conversation surface: document header, message stream and composer.
 *
 * @param {object}   props
 * @param {object?}  props.document        Currently selected document.
 * @param {object[]} props.messages
 * @param {boolean}  props.isSending
 * @param {string?}  props.error           Safe, user-facing error message.
 * @param {string}   props.input
 * @param {Function} props.onInputChange
 * @param {Function} props.onSend
 * @param {Function} props.onRetry
 * @param {React.ReactNode} [props.composerReplacement] Rendered instead of the
 *   composer when asking is no longer possible — a guest out of free questions.
 *   Given as a node rather than a boolean so this component stays unaware of
 *   what tiers exist; it only knows the composer has been superseded.
 */
export default function ChatWindow({
  document,
  messages,
  isSending,
  error,
  input,
  onInputChange,
  onSend,
  onRetry,
  composerReplacement = null,
}) {
  const streamEndRef = useRef(null)
  const hasConversation = messages.length > 0
  // Opening questions drawn from this document's own content. Requested only
  // for the document on screen, so switching never leaves the previous
  // document's questions behind.
  const { suggestions, isLoading: isLoadingSuggestions } =
    useDocumentSuggestions(document)

  // Keep the newest turn in view as the conversation grows.
  useEffect(() => {
    streamEndRef.current?.scrollIntoView({ block: 'end', behavior: 'smooth' })
  }, [messages, isSending, error])

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {/* Always rendered so the stream never shifts when a document loads. */}
      <div className="flex h-12 shrink-0 items-center gap-2.5 border-b border-slate-200 bg-white px-4 sm:px-6">
        <DocumentIcon className="h-4 w-4 shrink-0 text-slate-400" />
        {document ? (
          <>
            {/* A locally renamed document reads the same here as in the
                sidebar; `displayName` falls back to the stored filename. */}
            <p
              className="truncate text-sm font-medium text-slate-800"
              title={document.displayName ?? document.filename}
            >
              {document.displayName ?? document.filename}
            </p>
            {document.isPlaceholder && (
              <span className="shrink-0 rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-500">
                Sample
              </span>
            )}
            {/* Page count only when the backend actually reported one. */}
            {document.stats?.pageCount ? (
              <span className="hidden shrink-0 text-xs text-slate-400 sm:inline">
                {document.stats.pageCount}
                {document.stats.pageCount === 1 ? ' page' : ' pages'}
              </span>
            ) : null}
          </>
        ) : (
          <p className="truncate text-sm text-slate-400">
            No document selected
          </p>
        )}
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain px-4 py-6 sm:px-6">
        {hasConversation ? (
          <div className="mx-auto max-w-3xl space-y-6">
            {messages.map((message) => (
              <ChatMessage key={message.id} message={message} />
            ))}
            {isSending && <TypingIndicator />}
            {error && <ChatError message={error} onRetry={onRetry} />}
            <div ref={streamEndRef} />
          </div>
        ) : (
          <WelcomeState
            onSelectExample={onInputChange}
            suggestions={suggestions}
            isLoadingSuggestions={isLoadingSuggestions}
          />
        )}
      </div>

      {composerReplacement ? (
        <div className="shrink-0 border-t border-slate-200 bg-white/90 px-4 pt-3 pb-3 backdrop-blur-sm sm:px-6 sm:pb-4">
          {composerReplacement}
        </div>
      ) : (
        <ChatInput
          value={input}
          onChange={onInputChange}
          onSubmit={onSend}
          isSending={isSending}
          disabled={!document}
        />
      )}
    </div>
  )
}

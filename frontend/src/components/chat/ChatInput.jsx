import { useEffect, useRef } from 'react'
import { SendIcon, SpinnerIcon } from '../icons/Icons'

const MAX_TEXTAREA_HEIGHT = 160

/**
 * Sticky composer at the bottom of the chat area.
 *
 * Enter sends, Shift+Enter inserts a newline, and an empty or whitespace-only
 * question can never be sent.
 *
 * @param {object}   props
 * @param {string}   props.value
 * @param {Function} props.onChange
 * @param {Function} props.onSubmit
 * @param {boolean}  props.isSending
 * @param {boolean} [props.disabled]  No document selected.
 * @param {string}  [props.placeholder]
 */
export default function ChatInput({
  value,
  onChange,
  onSubmit,
  isSending,
  disabled = false,
  placeholder = 'Ask a question about this document...',
}) {
  const textareaRef = useRef(null)
  const canSend = value.trim().length > 0 && !isSending && !disabled

  // Grow with the content, up to a cap, so the composer stays compact.
  useEffect(() => {
    const textarea = textareaRef.current
    if (!textarea) return

    textarea.style.height = 'auto'
    textarea.style.height = `${Math.min(textarea.scrollHeight, MAX_TEXTAREA_HEIGHT)}px`
  }, [value])

  function handleSubmit(event) {
    event.preventDefault()
    if (!canSend) return
    onSubmit()
  }

  function handleKeyDown(event) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      if (canSend) onSubmit()
    }
  }

  return (
    <div className="shrink-0 border-t border-slate-200 bg-white/90 px-4 pt-3 pb-3 backdrop-blur-sm sm:px-6 sm:pb-4">
      <form onSubmit={handleSubmit} className="mx-auto max-w-3xl">
        <div className="flex items-end gap-2 rounded-2xl border border-slate-200 bg-white p-2 shadow-xs transition-shadow focus-within:border-indigo-400 focus-within:shadow-sm focus-within:ring-4 focus-within:ring-indigo-500/10">
          <label htmlFor="chat-question" className="sr-only">
            Ask a question about this document
          </label>
          <textarea
            id="chat-question"
            ref={textareaRef}
            rows={1}
            value={value}
            onChange={(event) => onChange(event.target.value)}
            onKeyDown={handleKeyDown}
            disabled={disabled}
            placeholder={
              disabled ? 'Select a document to start asking' : placeholder
            }
            className="max-h-40 min-h-[40px] flex-1 resize-none bg-transparent px-2 py-2 text-[15px] leading-relaxed text-slate-900 placeholder:text-slate-400 focus:outline-none disabled:cursor-not-allowed"
          />

          <button
            type="submit"
            disabled={!canSend}
            aria-label={isSending ? 'Waiting for an answer' : 'Send question'}
            className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-indigo-600 text-white transition-colors hover:bg-indigo-700 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2 focus-visible:outline-none active:bg-indigo-800 disabled:cursor-not-allowed disabled:bg-slate-100 disabled:text-slate-300"
          >
            {isSending ? (
              <SpinnerIcon className="h-[18px] w-[18px]" />
            ) : (
              <SendIcon className="h-[18px] w-[18px]" />
            )}
          </button>
        </div>

        {/* The keyboard hint is desktop-only; it means nothing on a touch keyboard. */}
        <p className="mt-2 hidden px-1 text-center text-xs text-slate-400 sm:block">
          Enter to send · Shift + Enter for a new line
        </p>
      </form>
    </div>
  )
}

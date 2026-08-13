import MarkdownAnswer from './MarkdownAnswer'
import { SparkIcon } from '../icons/Icons'

/**
 * One turn of the conversation.
 *
 * The question is a compact right-aligned bubble; the answer is given the
 * width and typography of primary content rather than a mirrored bubble.
 *
 * @param {object} props
 * @param {{ role: 'user'|'assistant', content: string }} props.message
 */
export default function ChatMessage({ message }) {
  if (message.role === 'user') {
    return (
      <div className="flex animate-message-in justify-end">
        <div className="max-w-[85%] rounded-2xl rounded-br-md bg-indigo-600 px-4 py-2.5 text-[15px] leading-relaxed break-anywhere whitespace-pre-wrap text-white shadow-sm shadow-indigo-600/15 sm:max-w-[75%]">
          {message.content}
        </div>
      </div>
    )
  }

  return (
    <div className="flex animate-message-in gap-3 sm:gap-4">
      <span
        aria-hidden="true"
        className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-white text-indigo-600 ring-1 ring-slate-200"
      >
        <SparkIcon className="h-[18px] w-[18px]" />
      </span>

      <div className="min-w-0 flex-1">
        <div className="text-[15px] leading-7 break-anywhere text-slate-800">
          {message.content ? (
            <MarkdownAnswer>{message.content}</MarkdownAnswer>
          ) : (
            <p className="text-slate-400 italic">
              The assistant returned an empty answer.
            </p>
          )}
        </div>
      </div>
    </div>
  )
}

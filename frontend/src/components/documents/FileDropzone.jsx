import { useRef, useState } from 'react'
import { UploadIcon } from '../icons/Icons'
import {
  COMMON_FORMATS_LABEL,
  DOCUMENT_ACCEPT,
  GUEST_ACCEPT,
  GUEST_FORMATS_LABEL,
  isGuestAllowedDocument,
  isSupportedDocument,
} from '../../utils/files'

/**
 * Idle upload target: a drop area plus a browse button.
 *
 * Exactly one file may be uploaded at a time, so a multi-file drop is refused
 * with an explanation rather than silently picking one.
 *
 * @param {object}   props
 * @param {Function} props.onFileSelected
 * @param {Function} props.onInvalidFile   Called with a user-facing message,
 *   or with null to clear a previous one when a fresh attempt begins.
 * @param {boolean} [props.disabled]
 * @param {boolean} [props.isGuest] Restricts the accepted formats to the free
 *   tier's, and explains that the rest need an account rather than claiming
 *   they are unsupported.
 */
export default function FileDropzone({
  onFileSelected,
  onInvalidFile,
  disabled = false,
  isGuest = false,
}) {
  const inputRef = useRef(null)
  const [isDraggingOver, setIsDraggingOver] = useState(false)
  // dragenter/dragleave also fire for child elements, so nesting is counted.
  const dragDepth = useRef(0)

  function acceptFiles(files) {
    if (files.length === 0) return

    // Each attempt is judged on its own. Without this, a refusal from a previous
    // file outlives it: only a *successful* pick clears the message, so picking
    // a PDF and then a .txt left the .txt sitting under "guests can upload plain
    // text files only" — an accurate message about a file that is no longer
    // there, and unarguable evidence to the user that the app is broken.
    onInvalidFile(null)

    if (files.length > 1) {
      onInvalidFile('Please upload one file at a time.')
      return
    }
    const [file] = files

    // Two different refusals, and the distinction is the point: a guest picking
    // a PDF is told what to do about it, not that PDFs do not work.
    if (isGuest && !isGuestAllowedDocument(file)) {
      onInvalidFile(
        'Guests can upload plain text files only. Create a free account to upload PDFs, Word and Excel files.',
      )
      return
    }
    if (!isSupportedDocument(file)) {
      onInvalidFile(`That file type is not supported. Try ${COMMON_FORMATS_LABEL}.`)
      return
    }
    onFileSelected(file)
  }

  function handleDragEnter(event) {
    event.preventDefault()
    if (disabled) return
    dragDepth.current += 1
    setIsDraggingOver(true)
  }

  function handleDragLeave(event) {
    event.preventDefault()
    dragDepth.current = Math.max(0, dragDepth.current - 1)
    if (dragDepth.current === 0) setIsDraggingOver(false)
  }

  function handleDrop(event) {
    event.preventDefault()
    dragDepth.current = 0
    setIsDraggingOver(false)
    if (disabled) return
    acceptFiles(Array.from(event.dataTransfer.files ?? []))
  }

  return (
    <div
      onDragEnter={handleDragEnter}
      onDragOver={(event) => event.preventDefault()}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      className={`rounded-xl border border-dashed px-6 py-9 text-center transition-colors ${
        isDraggingOver
          ? 'border-indigo-400 bg-indigo-50/70'
          : 'border-slate-300 bg-slate-50/70'
      }`}
    >
      <span
        aria-hidden="true"
        className={`mx-auto flex h-11 w-11 items-center justify-center rounded-xl transition-colors ${
          isDraggingOver
            ? 'bg-indigo-100 text-indigo-600'
            : 'bg-white text-slate-400 ring-1 ring-slate-200'
        }`}
      >
        <UploadIcon />
      </span>

      <p className="mt-3.5 text-sm font-medium text-slate-800">
        Drop your document here
      </p>

      <button
        type="button"
        disabled={disabled}
        onClick={() => inputRef.current?.click()}
        className="mt-1 rounded-md px-1.5 py-0.5 text-sm font-medium text-indigo-600 underline decoration-indigo-300 underline-offset-2 transition-colors hover:text-indigo-700 hover:decoration-indigo-500 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2 focus-visible:outline-none disabled:cursor-not-allowed disabled:text-slate-400"
      >
        or browse files
      </button>

      <p className="mt-3.5 text-xs text-slate-400">
        {isGuest ? GUEST_FORMATS_LABEL : COMMON_FORMATS_LABEL}
      </p>

      <input
        ref={inputRef}
        type="file"
        accept={isGuest ? GUEST_ACCEPT : DOCUMENT_ACCEPT}
        className="sr-only"
        tabIndex={-1}
        aria-hidden="true"
        onChange={(event) => {
          acceptFiles(Array.from(event.target.files ?? []))
          // Allow re-picking the same file after a removal.
          event.target.value = ''
        }}
      />
    </div>
  )
}

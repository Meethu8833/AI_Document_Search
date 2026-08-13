import { useEffect, useRef, useState } from 'react'
import FileDropzone from '../documents/FileDropzone'
import SelectedFileCard from '../documents/SelectedFileCard'
import UpgradePrompt from '../guest/UpgradePrompt'
import { uploadDocument } from '../../api/documentApi'
import {
  ApiError,
  GUEST_FILE_TYPE_NOT_ALLOWED,
  GUEST_LIMIT_REACHED,
} from '../../api/client'
import { documentFromUploadResponse } from '../../data/documents'
import { AlertIcon, SparkIcon, SpinnerIcon, UploadIcon } from '../icons/Icons'

/** What the product does once a document is in, in the order it happens. */
const STEPS = [
  {
    title: 'Upload a document',
    body: 'PDF, Word, Excel, PowerPoint or plain text — one file to begin.',
  },
  {
    title: 'We read it',
    body: 'The text is extracted and split into passages we can search.',
  },
  {
    title: 'Ask anything',
    body: 'Every answer is drawn from your document and cites its passages.',
  },
]

/**
 * The first screen of an empty account: upload a document, and nothing else.
 *
 * Replaces the chat surface outright rather than sitting beside it disabled.
 * A composer with nothing to answer from is a dead control — there is exactly
 * one thing to do here, so this screen only offers that one thing, and the
 * chat appears once it has been done.
 *
 * The upload happens inline: opening a modal over an otherwise empty page would
 * add a dismissal step to the only action available.
 *
 * @param {object}   props
 * @param {Function} props.onUploaded  Receives `(document, guestLimits)` — the
 *   same contract as `UploadDialog`, so the caller treats both paths alike.
 * @param {boolean}  [props.isGuest]
 * @param {boolean}  [props.canUpload] False once a guest's allowance is spent.
 * @param {Function} [props.onSignUp]
 * @param {Function} [props.onSignIn]
 */
export default function EmptyStateUpload({
  onUploaded,
  isGuest = false,
  canUpload = true,
  onSignUp,
  onSignIn,
}) {
  const [file, setFile] = useState(null)
  const [isUploading, setIsUploading] = useState(false)
  const [error, setError] = useState(null)
  /**
   * Set when the backend refuses the upload for want of an account — an offer
   * to take rather than an error to correct, so it replaces the form.
   */
  const [blockedReason, setBlockedReason] = useState(null)

  const abortRef = useRef(null)

  // Either the server has refused, or we already know it would.
  const blocked =
    blockedReason ??
    (isGuest && !canUpload
      ? 'Guests can upload one document. Create a free account to upload more, and to keep them.'
      : null)

  // Drop an in-flight upload if this screen goes away.
  useEffect(() => () => abortRef.current?.abort(), [])

  async function handleUpload() {
    if (!file || isUploading) return

    setError(null)
    setIsUploading(true)

    const controller = new AbortController()
    abortRef.current = controller

    try {
      const response = await uploadDocument(file, { signal: controller.signal })
      // No success panel here: a successful upload unmounts this screen in
      // favour of the chat, which is the confirmation the user wanted.
      onUploaded(documentFromUploadResponse(response), response.guestLimits)
    } catch (caught) {
      // The API layer turns every failure into an ApiError; anything else is a
      // cancellation, which needs no message.
      if (caught instanceof ApiError) {
        if (
          caught.code === GUEST_FILE_TYPE_NOT_ALLOWED ||
          caught.code === GUEST_LIMIT_REACHED
        ) {
          setBlockedReason(caught.message)
        } else {
          setError(caught.message)
        }
      }
      // Only on failure: success replaces this screen, and clearing the flag
      // there would flash the idle form during the swap.
      if (abortRef.current === controller) setIsUploading(false)
    } finally {
      if (abortRef.current === controller) abortRef.current = null
    }
  }

  return (
    <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain px-4 py-10 sm:px-6">
      <div className="mx-auto flex max-w-xl flex-col items-center text-center">
        <span
          aria-hidden="true"
          className="flex h-12 w-12 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-sm shadow-indigo-600/25"
        >
          <SparkIcon className="h-6 w-6" />
        </span>

        <h1 className="mt-5 text-xl font-semibold tracking-tight text-slate-900 sm:text-2xl">
          Upload a document to get started
        </h1>
        <p className="mt-2 max-w-md text-sm leading-relaxed text-slate-500">
          There is nothing to search yet. Add your first document and you can
          start asking questions about it straight away.
        </p>

        <div className="mt-7 w-full text-left">
          {blocked ? (
            <UpgradePrompt
              title="Create a free account to continue"
              message={blocked}
              onSignUp={onSignUp}
              onSignIn={onSignIn}
            />
          ) : (
            <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs sm:p-5">
              {file ? (
                <div className="space-y-3">
                  <SelectedFileCard
                    file={file}
                    onRemove={isUploading ? undefined : () => setFile(null)}
                  />

                  {isUploading ? (
                    <div
                      role="status"
                      className="flex items-center gap-2.5 rounded-xl bg-indigo-50 px-3.5 py-3 text-sm text-indigo-800"
                    >
                      <SpinnerIcon className="h-4 w-4 text-indigo-600" />
                      Uploading and processing…
                    </div>
                  ) : (
                    <button
                      type="button"
                      onClick={handleUpload}
                      className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white shadow-sm shadow-indigo-600/20 transition-colors hover:bg-indigo-700 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2 focus-visible:outline-none active:bg-indigo-800"
                    >
                      <UploadIcon className="h-4 w-4" />
                      Upload document
                    </button>
                  )}
                </div>
              ) : (
                <FileDropzone
                  onFileSelected={(selected) => {
                    setError(null)
                    setFile(selected)
                  }}
                  onInvalidFile={setError}
                  isGuest={isGuest}
                />
              )}

              {error && (
                <div
                  role="alert"
                  className="mt-3 flex items-start gap-2.5 rounded-xl border border-red-200 bg-red-50 px-3.5 py-3"
                >
                  <AlertIcon className="mt-px h-4 w-4 shrink-0 text-red-500" />
                  <p className="text-sm text-red-800">{error}</p>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Hidden once the upgrade prompt is showing: what happens next is not
            the question in front of the user then. */}
        {!blocked && (
          <ol className="mt-8 grid w-full gap-3 text-left sm:grid-cols-3">
            {STEPS.map((step, index) => (
              <li
                key={step.title}
                className="rounded-xl border border-slate-200 bg-white/60 px-3.5 py-3"
              >
                <span
                  aria-hidden="true"
                  className="flex h-6 w-6 items-center justify-center rounded-full bg-indigo-50 text-xs font-semibold text-indigo-600"
                >
                  {index + 1}
                </span>
                <p className="mt-2 text-sm font-medium text-slate-800">
                  {step.title}
                </p>
                <p className="mt-1 text-xs leading-relaxed text-slate-500">
                  {step.body}
                </p>
              </li>
            ))}
          </ol>
        )}
      </div>
    </div>
  )
}

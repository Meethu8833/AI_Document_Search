import { useCallback, useEffect, useRef, useState } from 'react'
import FileDropzone from './FileDropzone'
import SelectedFileCard from './SelectedFileCard'
import { uploadDocument } from '../../api/documentApi'
import {
  ApiError,
  GUEST_FILE_TYPE_NOT_ALLOWED,
  GUEST_LIMIT_REACHED,
} from '../../api/client'
import UpgradePrompt from '../guest/UpgradePrompt'
import { documentFromUploadResponse } from '../../data/documents'
import {
  AlertIcon,
  CheckIcon,
  CloseIcon,
  SpinnerIcon,
} from '../icons/Icons'

const FOCUSABLE =
  'a[href], button:not([disabled]), input:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'

/**
 * Modal for uploading and ingesting a single document.
 *
 * The backend ingests synchronously, so "uploading" covers the whole pipeline
 * and is shown as an indeterminate state — no invented percentage. The dialog
 * refuses to close while that request is in flight.
 *
 * @param {object}   props
 * @param {Function} props.onClose
 * @param {Function} props.onUploaded Receives the created document and any
 *   guest allowance the server reported, so the sidebar updates and selects it
 *   while the summary is still on screen.
 * @param {boolean} [props.isGuest]   Restricts the accepted formats.
 * @param {boolean} [props.canUpload] False once a guest's upload allowance is spent.
 * @param {Function} [props.onSignUp]
 * @param {Function} [props.onSignIn]
 */
export default function UploadDialog({
  onClose,
  onUploaded,
  isGuest = false,
  canUpload = true,
  onSignUp,
  onSignIn,
}) {
  const [file, setFile] = useState(null)
  const [status, setStatus] = useState('idle') // idle | uploading | success
  const [error, setError] = useState(null)
  const [result, setResult] = useState(null)
  /**
   * Set when the backend refuses this upload for want of an account, which is
   * not an error to correct but an offer to take: the dialog swaps its body for
   * the upgrade prompt rather than showing a red message the user cannot act on.
   */
  const [blockedReason, setBlockedReason] = useState(null)

  const dialogRef = useRef(null)
  const abortRef = useRef(null)
  const isUploading = status === 'uploading'
  // Either the server has refused, or we already know it would.
  const blocked =
    blockedReason ??
    (isGuest && !canUpload
      ? 'Guests can upload one document. Create a free account to upload more, and to keep them.'
      : null)

  const requestClose = useCallback(() => {
    if (isUploading) return
    onClose()
  }, [isUploading, onClose])

  // Move focus into the dialog, and hand it back to the opener on close.
  useEffect(() => {
    const opener = document.activeElement
    dialogRef.current?.focus()
    return () => {
      if (opener instanceof HTMLElement) opener.focus()
    }
  }, [])

  // Escape closes; Tab stays inside the dialog.
  useEffect(() => {
    function onKeyDown(event) {
      if (event.key === 'Escape') {
        event.stopPropagation()
        requestClose()
        return
      }
      if (event.key !== 'Tab' || !dialogRef.current) return

      const focusable = Array.from(
        dialogRef.current.querySelectorAll(FOCUSABLE),
      )
      if (focusable.length === 0) return

      const first = focusable[0]
      const last = focusable[focusable.length - 1]
      const active = document.activeElement

      if (event.shiftKey && (active === first || active === dialogRef.current)) {
        event.preventDefault()
        last.focus()
      } else if (!event.shiftKey && active === last) {
        event.preventDefault()
        first.focus()
      }
    }

    document.addEventListener('keydown', onKeyDown, true)
    return () => document.removeEventListener('keydown', onKeyDown, true)
  }, [requestClose])

  // Drop an in-flight upload if the dialog goes away.
  useEffect(() => () => abortRef.current?.abort(), [])

  function handleFileSelected(selected) {
    setError(null)
    setFile(selected)
  }

  async function handleUpload() {
    if (!file || isUploading) return

    setError(null)
    setStatus('uploading')

    const controller = new AbortController()
    abortRef.current = controller

    try {
      const response = await uploadDocument(file, { signal: controller.signal })
      const document = documentFromUploadResponse(response)

      setResult(document)
      setStatus('success')
      onUploaded(document, response.guestLimits)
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
        setStatus('idle')
      }
    } finally {
      abortRef.current = null
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-end justify-center p-0 sm:items-center sm:p-4">
      <button
        type="button"
        tabIndex={-1}
        aria-hidden="true"
        onClick={requestClose}
        className="absolute inset-0 h-full w-full animate-overlay-in cursor-default bg-slate-900/40 backdrop-blur-[2px]"
      />

      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="upload-dialog-title"
        tabIndex={-1}
        className="relative flex max-h-[92dvh] w-full max-w-lg animate-dialog-in flex-col overflow-y-auto rounded-t-2xl bg-white p-5 shadow-2xl focus:outline-none sm:rounded-2xl sm:p-6"
      >
        <div className="flex items-start justify-between gap-4">
          <div>
            <h2
              id="upload-dialog-title"
              className="text-base font-semibold text-slate-900"
            >
              Upload a document
            </h2>
            <p className="mt-1 text-sm text-slate-500">
              Upload a document to start asking questions about it.
            </p>
          </div>

          <button
            type="button"
            onClick={requestClose}
            disabled={isUploading}
            aria-label="Close upload dialog"
            className="-mt-1 -mr-1 shrink-0 rounded-lg p-2 text-slate-400 transition-colors hover:bg-slate-100 hover:text-slate-600 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <CloseIcon />
          </button>
        </div>

        <div className="mt-5">
          {blocked ? (
            <UpgradePrompt
              title="Create a free account to continue"
              message={blocked}
              onSignUp={onSignUp}
              onSignIn={onSignIn}
            />
          ) : status === 'success' && result ? (
            <div className="text-center">
              <span
                aria-hidden="true"
                className="mx-auto flex h-11 w-11 items-center justify-center rounded-full bg-emerald-50 text-emerald-600"
              >
                <CheckIcon />
              </span>
              <p className="mt-3 text-sm font-medium text-slate-900">
                Document uploaded successfully
              </p>
              <p className="mt-1 truncate text-sm text-slate-500">
                {result.filename}
              </p>
            </div>
          ) : file ? (
            <div className="space-y-3">
              <SelectedFileCard
                file={file}
                onRemove={isUploading ? undefined : () => setFile(null)}
              />
              {isUploading && (
                <div
                  role="status"
                  className="flex items-center gap-2.5 rounded-xl bg-indigo-50 px-3.5 py-3 text-sm text-indigo-800"
                >
                  <SpinnerIcon className="h-4 w-4 text-indigo-600" />
                  Uploading and processing...
                </div>
              )}
            </div>
          ) : (
            <FileDropzone
              onFileSelected={handleFileSelected}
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

        <div className="mt-5 flex justify-end gap-2">
          {blocked ? (
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg px-4 py-2 text-sm font-medium text-slate-600 transition-colors hover:bg-slate-100 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2"
            >
              Close
            </button>
          ) : status === 'success' ? (
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-indigo-700 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2"
            >
              Start chatting
            </button>
          ) : (
            <>
              <button
                type="button"
                onClick={requestClose}
                disabled={isUploading}
                className="rounded-lg px-4 py-2 text-sm font-medium text-slate-600 transition-colors hover:bg-slate-100 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-40"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleUpload}
                disabled={!file || isUploading}
                className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-indigo-700 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-400"
              >
                {isUploading && <SpinnerIcon className="h-4 w-4" />}
                {isUploading ? 'Uploading…' : 'Upload'}
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  )
}

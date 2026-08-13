import DocumentList from '../documents/DocumentList'
import { AlertIcon, PlusIcon } from '../icons/Icons'

/**
 * Sidebar contents: the new-document action and the document list.
 *
 * Rendered inside both the desktop rail and the mobile drawer, so it owns no
 * layout of its own beyond filling its container.
 *
 * @param {object}   props
 * @param {object[]} props.documents
 * @param {boolean} [props.isLoading]  Initial catalog fetch in flight.
 * @param {string?} [props.syncError]  Safe message when the catalog could not load.
 * @param {string?}  props.selectedDocumentId
 * @param {Function} props.onSelectDocument
 * @param {Function} props.onOpenUpload
 * @param {Function} props.onRenameDocument
 * @param {Function} props.onTogglePinDocument
 * @param {Function} props.onRemoveDocument
 */
export default function Sidebar({
  documents,
  isLoading = false,
  syncError = null,
  selectedDocumentId,
  onSelectDocument,
  onOpenUpload,
  onRenameDocument,
  onTogglePinDocument,
  onRemoveDocument,
}) {
  return (
    <div className="flex h-full flex-col">
      <div className="px-4 pt-4">
        <button
          type="button"
          onClick={onOpenUpload}
          className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-3 py-2.5 text-sm font-medium text-white shadow-sm shadow-indigo-600/20 transition-colors hover:bg-indigo-700 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2 active:bg-indigo-800"
        >
          <PlusIcon className="h-4 w-4" />
          New Document
        </button>
      </div>

      <nav
        aria-label="Documents"
        className="mt-5 min-h-0 flex-1 overflow-y-auto px-4 pb-4"
      >
        <div className="flex items-center justify-between gap-2 px-3 pb-2">
          <h2 className="text-xs font-semibold tracking-wide text-slate-400 uppercase">
            Documents
          </h2>
          {!isLoading && documents.length > 0 && (
            <span className="text-xs tabular-nums text-slate-400">
              {documents.length}
            </span>
          )}
        </div>

        {syncError && (
          <div
            role="status"
            className="mb-2 flex items-start gap-2 rounded-lg bg-amber-50 px-3 py-2"
          >
            <AlertIcon className="mt-px h-3.5 w-3.5 shrink-0 text-amber-500" />
            <span className="min-w-0">
              <span className="block text-xs font-medium text-amber-900">
                Unable to sync documents
              </span>
              <span className="mt-0.5 block text-xs text-amber-700">
                {syncError}
              </span>
            </span>
          </div>
        )}

        <DocumentList
          documents={documents}
          isLoading={isLoading}
          selectedDocumentId={selectedDocumentId}
          onSelect={onSelectDocument}
          onOpenUpload={onOpenUpload}
          onRename={onRenameDocument}
          onTogglePin={onTogglePinDocument}
          onRemove={onRemoveDocument}
        />
      </nav>
    </div>
  )
}

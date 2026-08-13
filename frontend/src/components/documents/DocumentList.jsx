import DocumentListItem from './DocumentListItem'
import { DocumentIcon, PlusIcon } from '../icons/Icons'

/** Placeholder rows shown while the persisted catalog is loading. */
function DocumentListSkeleton() {
  return (
    <ul className="space-y-1" aria-hidden="true">
      {[0, 1, 2].map((index) => (
        <li key={index} className="flex items-center gap-3 px-3 py-2.5">
          <span className="h-5 w-5 shrink-0 animate-pulse rounded bg-slate-200" />
          <span
            className="h-3 animate-pulse rounded bg-slate-200"
            style={{ width: `${70 - index * 12}%` }}
          />
        </li>
      ))}
    </ul>
  )
}

/**
 * The list of available documents, a loading state, or an empty state.
 *
 * Documents arrive already filtered, ordered and named by the caller, so this
 * component only renders what it is handed.
 *
 * @param {object}   props
 * @param {object[]} props.documents
 * @param {boolean} [props.isLoading]
 * @param {string?}  props.selectedDocumentId
 * @param {Function} props.onSelect
 * @param {Function} props.onOpenUpload
 * @param {Function} props.onRename
 * @param {Function} props.onTogglePin
 * @param {Function} props.onRemove
 */
export default function DocumentList({
  documents,
  isLoading = false,
  selectedDocumentId,
  onSelect,
  onOpenUpload,
  onRename,
  onTogglePin,
  onRemove,
}) {
  if (isLoading) {
    return (
      <>
        <span className="sr-only" role="status">
          Loading documents
        </span>
        <DocumentListSkeleton />
      </>
    )
  }

  if (documents.length === 0) {
    return (
      <div className="rounded-xl border border-dashed border-slate-200 px-4 py-8 text-center">
        <DocumentIcon className="mx-auto h-6 w-6 text-slate-300" />
        <p className="mt-3 text-sm font-medium text-slate-700">
          No documents yet
        </p>
        <p className="mt-1 text-xs text-slate-500">
          Upload a document to start asking questions.
        </p>
        <button
          type="button"
          onClick={onOpenUpload}
          className="mt-4 inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-2 text-sm font-medium text-white transition-colors hover:bg-indigo-700 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2"
        >
          <PlusIcon className="h-4 w-4" />
          Upload document
        </button>
      </div>
    )
  }

  return (
    <ul className="space-y-1">
      {documents.map((document) => (
        <DocumentListItem
          key={document.id}
          document={document}
          isSelected={document.id === selectedDocumentId}
          isPinned={document.isPinned}
          onSelect={onSelect}
          onRename={onRename}
          onTogglePin={onTogglePin}
          onRemove={onRemove}
        />
      ))}
    </ul>
  )
}

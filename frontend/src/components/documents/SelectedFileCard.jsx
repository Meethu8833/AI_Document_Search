import { CloseIcon, DocumentIcon } from '../icons/Icons'
import { formatFileSize } from '../../utils/files'

/**
 * The chosen file, with a way to remove it again.
 *
 * @param {object}    props
 * @param {File}      props.file
 * @param {Function} [props.onRemove] Omitted while the upload is running.
 */
export default function SelectedFileCard({ file, onRemove }) {
  return (
    <div className="flex items-center gap-3 rounded-xl border border-slate-200 bg-white px-3.5 py-3">
      <span
        aria-hidden="true"
        className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-indigo-50 text-indigo-600"
      >
        <DocumentIcon />
      </span>

      <span className="min-w-0 flex-1">
        <span className="block truncate text-sm font-medium text-slate-800">
          {file.name}
        </span>
        <span className="mt-0.5 block text-xs text-slate-500">
          {formatFileSize(file.size)}
        </span>
      </span>

      {onRemove && (
        <button
          type="button"
          onClick={onRemove}
          aria-label={`Remove ${file.name}`}
          className="shrink-0 rounded-lg p-1.5 text-slate-400 transition-colors hover:bg-slate-100 hover:text-slate-600 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2"
        >
          <CloseIcon className="h-4 w-4" />
        </button>
      )}
    </div>
  )
}

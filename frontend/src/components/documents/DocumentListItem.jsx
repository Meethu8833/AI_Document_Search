import { useEffect, useRef, useState } from 'react'
import DocumentMenu from './DocumentMenu'
import { DocumentIcon, PinIcon } from '../icons/Icons'
import { MAX_DOCUMENT_NAME_LENGTH } from '../../utils/documentPrefs'

/**
 * A single selectable document row in the sidebar.
 *
 * The secondary line is data-driven: sample documents say so, and a real
 * document only annotates a status that is not the ordinary "completed".
 * Nothing is invented when the backend reports nothing.
 *
 * The row is a `div` carrying the click, not a `button`, because it contains
 * the overflow menu's own button and nesting one button inside another is
 * invalid HTML. Keyboard access is preserved explicitly: it is focusable, has
 * the `button` role, and answers Enter and Space.
 *
 * @param {object}   props
 * @param {object}   props.document     Carries `displayName`, already resolved
 *   from any local rename by the list.
 * @param {boolean}  props.isSelected
 * @param {boolean}  props.isPinned
 * @param {Function} props.onSelect
 * @param {Function} props.onRename     `(id, name)` — the trimmed new name.
 * @param {Function} props.onTogglePin  `(id)`
 * @param {Function} props.onRemove     `(id)`
 */
export default function DocumentListItem({
  document,
  isSelected,
  isPinned,
  onSelect,
  onRename,
  onTogglePin,
  onRemove,
}) {
  const [isRenaming, setIsRenaming] = useState(false)
  const [draftName, setDraftName] = useState(document.displayName)
  const inputRef = useRef(null)

  // Select the name (without any extension) as the field appears, so typing
  // replaces it outright while the extension stays there to keep or edit.
  useEffect(() => {
    if (!isRenaming) return
    const input = inputRef.current
    if (!input) return

    input.focus()
    const extensionAt = input.value.lastIndexOf('.')
    input.setSelectionRange(0, extensionAt > 0 ? extensionAt : input.value.length)
  }, [isRenaming])

  const detail = document.isPlaceholder
    ? 'Sample · not indexed'
    : document.status && document.status !== 'completed'
      ? document.status
      : null

  function startRenaming() {
    setDraftName(document.displayName)
    setIsRenaming(true)
  }

  /** Commit the draft; a blank or unchanged name simply closes the field. */
  function commitRename() {
    if (!isRenaming) return
    setIsRenaming(false)

    const name = draftName.trim()
    if (name !== '' && name !== document.displayName) {
      onRename(document.id, name)
    }
  }

  function handleRenameKeyDown(event) {
    if (event.key === 'Enter') {
      event.preventDefault()
      commitRename()
    } else if (event.key === 'Escape') {
      event.preventDefault()
      // Abandon the edit outright — Escape must not save a half-typed name.
      setIsRenaming(false)
    }
  }

  function handleRowKeyDown(event) {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault()
      onSelect(document.id)
    }
  }

  return (
    <li>
      <div
        role="button"
        tabIndex={isRenaming ? -1 : 0}
        onClick={() => !isRenaming && onSelect(document.id)}
        onKeyDown={handleRowKeyDown}
        aria-current={isSelected ? 'true' : undefined}
        title={document.displayName}
        className={`group relative flex w-full items-center gap-3 rounded-lg py-2.5 pr-1.5 pl-3.5 text-left transition-colors focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2 focus-visible:ring-offset-white focus-visible:outline-none ${
          isSelected
            ? 'bg-indigo-50 text-indigo-950'
            : 'text-slate-700 hover:bg-slate-100'
        }`}
      >
        {/* Accent rail: the selected document reads at a glance. */}
        <span
          aria-hidden="true"
          className={`absolute inset-y-1.5 left-0 w-0.5 rounded-full bg-indigo-600 transition-opacity ${
            isSelected ? 'opacity-100' : 'opacity-0'
          }`}
        />

        <DocumentIcon
          className={`h-5 w-5 shrink-0 transition-colors ${
            isSelected
              ? 'text-indigo-600'
              : 'text-slate-400 group-hover:text-slate-500'
          }`}
        />

        <span className="min-w-0 flex-1">
          {isRenaming ? (
            <input
              ref={inputRef}
              type="text"
              value={draftName}
              maxLength={MAX_DOCUMENT_NAME_LENGTH}
              aria-label={`Rename ${document.displayName}`}
              onChange={(event) => setDraftName(event.target.value)}
              onKeyDown={handleRenameKeyDown}
              onBlur={commitRename}
              // The row behind this field is clickable; without this a click
              // meant for the text would switch documents.
              onClick={(event) => event.stopPropagation()}
              className="w-full rounded border border-indigo-300 bg-white px-1.5 py-0.5 text-sm font-medium text-slate-900 focus:border-indigo-500 focus:outline-none"
            />
          ) : (
            <span
              className={`block truncate text-sm ${
                isSelected ? 'font-semibold' : 'font-medium'
              }`}
            >
              {document.displayName}
            </span>
          )}
          {detail && !isRenaming && (
            <span
              className={`mt-0.5 block truncate text-xs ${
                isSelected ? 'text-indigo-500' : 'text-slate-400'
              }`}
            >
              {detail}
            </span>
          )}
        </span>

        {/* The pin marks a pinned row at rest; the menu replaces it on hover,
            where the two would otherwise compete for the same corner. */}
        {isPinned && !isRenaming && (
          <PinIcon
            aria-label="Pinned"
            aria-hidden={undefined}
            className={`h-3.5 w-3.5 shrink-0 group-hover:hidden pointer-coarse:hidden ${
              isSelected ? 'text-indigo-400' : 'text-slate-400'
            }`}
          />
        )}

        {!isRenaming && (
          <DocumentMenu
            documentName={document.displayName}
            isPinned={isPinned}
            onRename={startRenaming}
            onTogglePin={() => onTogglePin(document.id)}
            onRemove={() => onRemove(document.id)}
          />
        )}
      </div>
    </li>
  )
}

import { useEffect, useRef, useState } from 'react'
import { MoreIcon, PencilIcon, PinIcon, TrashIcon } from '../icons/Icons'

/**
 * The per-document overflow menu in the sidebar: rename, pin, remove.
 *
 * Dismissal matches `AccountMenu` — Escape closes it and a pointer press
 * outside dismisses it — so every menu in the app behaves the same way.
 *
 * The trigger is only painted on hover or focus, or while the menu is open, so
 * a resting sidebar stays quiet; it remains in the tab order throughout, since
 * hiding it from the keyboard would make these actions unreachable.
 *
 * @param {object}   props
 * @param {string}   props.documentName Names the menu for screen readers.
 * @param {boolean}  props.isPinned     Drives the pin/unpin wording.
 * @param {Function} props.onRename     Ask the row to enter its rename state.
 * @param {Function} props.onTogglePin
 * @param {Function} props.onRemove
 */
export default function DocumentMenu({
  documentName,
  isPinned,
  onRename,
  onTogglePin,
  onRemove,
}) {
  const [isOpen, setIsOpen] = useState(false)
  const containerRef = useRef(null)

  useEffect(() => {
    if (!isOpen) return undefined

    function onKeyDown(event) {
      if (event.key === 'Escape') setIsOpen(false)
    }
    function onPointerDown(event) {
      if (!containerRef.current?.contains(event.target)) setIsOpen(false)
    }

    window.addEventListener('keydown', onKeyDown)
    window.addEventListener('mousedown', onPointerDown)
    return () => {
      window.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('mousedown', onPointerDown)
    }
  }, [isOpen])

  /** Every item closes the menu, so the choice is wrapped once here. */
  function choose(action) {
    setIsOpen(false)
    action()
  }

  const itemClass =
    'flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-sm font-medium transition-colors focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:outline-none'

  return (
    <div ref={containerRef} className="relative shrink-0">
      <button
        type="button"
        onClick={() => setIsOpen((open) => !open)}
        aria-haspopup="menu"
        aria-expanded={isOpen}
        aria-label={`Options for ${documentName}`}
        // `pointer-coarse:opacity-100` keeps the trigger permanently visible
        // on touch devices, where there is no hover to reveal it.
        className={`flex h-7 w-7 items-center justify-center rounded-md text-slate-400 transition hover:bg-slate-200/70 hover:text-slate-600 focus-visible:opacity-100 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:outline-none group-hover:opacity-100 pointer-coarse:opacity-100 ${
          isOpen ? 'bg-slate-200/70 text-slate-600 opacity-100' : 'opacity-0'
        }`}
      >
        <MoreIcon className="h-4 w-4" />
      </button>

      {isOpen && (
        <div
          role="menu"
          aria-label={`Options for ${documentName}`}
          className="absolute right-0 z-40 mt-1 w-[176px] rounded-xl border border-slate-200 bg-white p-1.5 shadow-xl"
        >
          <button
            type="button"
            role="menuitem"
            onClick={() => choose(onRename)}
            className={`${itemClass} text-slate-700 hover:bg-slate-50`}
          >
            <PencilIcon className="h-4 w-4 text-slate-400" />
            Rename
          </button>
          <button
            type="button"
            role="menuitem"
            onClick={() => choose(onTogglePin)}
            className={`${itemClass} text-slate-700 hover:bg-slate-50`}
          >
            <PinIcon className="h-4 w-4 text-slate-400" />
            {isPinned ? 'Unpin' : 'Pin'}
          </button>
          <button
            type="button"
            role="menuitem"
            onClick={() => choose(onRemove)}
            className={`${itemClass} mt-0.5 border-t border-slate-100 pt-2 text-rose-600 hover:bg-rose-50`}
          >
            <TrashIcon className="h-4 w-4" />
            Delete
          </button>
        </div>
      )}
    </div>
  )
}

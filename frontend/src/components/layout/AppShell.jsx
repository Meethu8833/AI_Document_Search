import { useEffect, useState } from 'react'
import { CloseIcon, MenuIcon, SparkIcon } from '../icons/Icons'

/**
 * Application chrome: top bar, a fixed-width sidebar rail on desktop, and the
 * same sidebar as an overlay drawer on small screens.
 *
 * @param {object}          props
 * @param {Function?}       props.renderSidebar Called with `{ onNavigate }`; call
 *   `onNavigate` after a selection so the mobile drawer closes itself. Pass null
 *   to drop the sidebar — and its trigger — entirely, for a state in which there
 *   is nothing to navigate between.
 * @param {React.ReactNode} [props.accountSlot] Rendered in the top-right corner.
 *   Omitted, the inert placeholder avatar is shown, so the shell still stands
 *   alone.
 * @param {React.ReactNode} props.children Main content area.
 */
export default function AppShell({ renderSidebar, accountSlot, children }) {
  const [isDrawerRequested, setIsDrawerRequested] = useState(false)
  const hasSidebar = typeof renderSidebar === 'function'
  // The sidebar can go away while its drawer is open — hiding the last document
  // does exactly that. Deriving openness from both facts, rather than storing it
  // and correcting it afterwards, means there is no stale flag to spring the
  // drawer open again the moment a sidebar returns.
  const isDrawerOpen = hasSidebar && isDrawerRequested

  // Escape closes the mobile drawer.
  useEffect(() => {
    if (!isDrawerOpen) return undefined

    function onKeyDown(event) {
      if (event.key === 'Escape') setIsDrawerRequested(false)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [isDrawerOpen])

  return (
    <div className="flex h-dvh flex-col overflow-hidden bg-slate-50">
      <header className="z-30 flex h-14 shrink-0 items-center justify-between gap-3 border-b border-slate-200 bg-white px-3 sm:px-4">
        <div className="flex min-w-0 items-center gap-2.5">
          {hasSidebar && (
            <button
              type="button"
              onClick={() => setIsDrawerRequested(true)}
              aria-label="Open documents"
              className="-ml-1 rounded-lg p-2 text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-700 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2 md:hidden"
            >
              <MenuIcon />
            </button>
          )}

          <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-indigo-600 text-white shadow-sm shadow-indigo-600/20">
            <SparkIcon className="h-[18px] w-[18px]" />
          </span>
          <span className="truncate text-[15px] font-semibold tracking-tight text-slate-900">
            AI Document Search
          </span>
        </div>

        {accountSlot ?? (
          <button
            type="button"
            aria-label="Account"
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-slate-100 text-xs font-semibold text-slate-600 transition-colors hover:bg-slate-200 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2"
          >
            U
          </button>
        )}
      </header>

      <div className="flex min-h-0 flex-1 overflow-hidden">
        {/* Desktop rail */}
        {hasSidebar && (
          <aside className="hidden w-[280px] shrink-0 border-r border-slate-200 bg-white md:block">
            {renderSidebar({ onNavigate: () => {} })}
          </aside>
        )}

        {/* Mobile drawer */}
        {isDrawerOpen && (
          <div className="fixed inset-0 z-40 md:hidden">
            <button
              type="button"
              aria-label="Close documents"
              onClick={() => setIsDrawerRequested(false)}
              className="absolute inset-0 h-full w-full animate-overlay-in bg-slate-900/40"
            />
            <aside
              aria-label="Documents"
              className="absolute inset-y-0 left-0 flex w-[280px] max-w-[85%] animate-panel-in-left flex-col bg-white shadow-2xl"
            >
              <div className="flex h-14 shrink-0 items-center justify-between border-b border-slate-200 pr-2 pl-4">
                <span className="text-sm font-semibold text-slate-900">
                  Documents
                </span>
                <button
                  type="button"
                  onClick={() => setIsDrawerRequested(false)}
                  aria-label="Close documents"
                  className="rounded-lg p-2 text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-700 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2"
                >
                  <CloseIcon />
                </button>
              </div>
              <div className="min-h-0 flex-1">
                {renderSidebar({ onNavigate: () => setIsDrawerRequested(false) })}
              </div>
            </aside>
          </div>
        )}

        <main className="flex min-w-0 flex-1 flex-col overflow-hidden">
          {children}
        </main>
      </div>
    </div>
  )
}

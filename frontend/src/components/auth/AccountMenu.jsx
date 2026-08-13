import { useEffect, useRef, useState } from 'react'
import { useAuth } from '../../context/authContext'

/**
 * The signed-in user's control in the app header: who you are, and a way out.
 *
 * Shows the email, which comes from `/auth/me` — i.e. from the token's verified
 * signature, not from anything typed into a form and not from decoding the JWT
 * in the browser. The account id is deliberately not rendered: nothing in this
 * UI needs it, so it stays off the screen.
 */
export default function AccountMenu() {
  const { user, logout } = useAuth()

  const [isOpen, setIsOpen] = useState(false)
  const containerRef = useRef(null)

  // Escape closes the menu and a click outside dismisses it, matching how the
  // mobile drawer in AppShell already behaves.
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

  if (!user) return null

  const initial = user.email?.[0]?.toUpperCase() ?? 'U'

  return (
    <div ref={containerRef} className="relative shrink-0">
      {/* The email is shown inline where there is room, so the common case
          needs no click at all; the avatar carries it on small screens. */}
      <button
        type="button"
        onClick={() => setIsOpen((open) => !open)}
        aria-haspopup="menu"
        aria-expanded={isOpen}
        aria-label={`Account: ${user.email}`}
        className="flex max-w-[220px] items-center gap-2 rounded-full py-1 pr-1 pl-1 transition-colors hover:bg-slate-100 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2 sm:pl-3"
      >
        <span className="hidden truncate text-sm text-slate-600 sm:block">
          {user.email}
        </span>
        <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-indigo-600 text-xs font-semibold text-white">
          {initial}
        </span>
      </button>

      {isOpen && (
        <div
          role="menu"
          aria-label="Account"
          className="absolute right-0 z-40 mt-2 w-[240px] rounded-xl border border-slate-200 bg-white p-1.5 shadow-xl"
        >
          <p className="border-b border-slate-100 px-2.5 pt-1.5 pb-2.5 text-sm break-anywhere text-slate-500">
            Signed in as
            <span className="mt-0.5 block font-medium text-slate-900">
              {user.email}
            </span>
          </p>
          <button
            type="button"
            role="menuitem"
            onClick={logout}
            className="mt-1 w-full rounded-lg px-2.5 py-2 text-left text-sm font-medium text-slate-700 transition-colors hover:bg-slate-50 focus-visible:ring-2 focus-visible:ring-indigo-500"
          >
            Sign out
          </button>
        </div>
      )}
    </div>
  )
}

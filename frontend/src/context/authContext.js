/**
 * The authentication context object and the hook that reads it.
 *
 * Kept apart from `AuthProvider.jsx` so that file exports a component and
 * nothing else, which is what React Fast Refresh needs to hot-reload it.
 */

import { createContext, useContext } from 'react'

/**
 * @typedef  {object}        AuthState
 * @property {object|null}   user            `{ id, email, isActive }` when signed in.
 * @property {boolean}       isAuthenticated
 * @property {boolean}       isLoading       A request is in flight (restore or submit).
 * @property {boolean}       isRestoring     A stored token is being checked on startup.
 * @property {string|null}   error           Safe message from the API layer.
 * @property {Function}      login           `({ email, password }) => Promise<void>`
 * @property {Function}      register        `({ email, password }) =>
 *   Promise<true|'registered'|false>` — `true` when the new account is also
 *   signed in, `'registered'` when it was created but no session opened.
 * @property {Function}      logout          `() => void`
 * @property {Function}      clearError      `() => void`
 */

export const AuthContext = createContext(null)

/**
 * Read the authentication state.
 *
 * @returns {AuthState}
 * @throws {Error} If used outside `AuthProvider` — a missing provider would
 *   otherwise surface as an unrelated "cannot read property of null".
 */
export function useAuth() {
  const context = useContext(AuthContext)
  if (context === null) {
    throw new Error('useAuth must be used within an AuthProvider.')
  }
  return context
}

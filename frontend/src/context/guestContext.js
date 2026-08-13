/**
 * The guest context object and the hook that reads it.
 *
 * Kept apart from `GuestProvider.jsx` so that file exports a component and
 * nothing else, which is what React Fast Refresh needs — the same split
 * `authContext.js` uses.
 */

import { createContext, useContext } from 'react'

/**
 * @typedef  {object}      GuestState
 * @property {string|null} guestId            Handle to the server-side allowance.
 * @property {boolean}     isStarting         A session is being created.
 * @property {string|null} error              Safe message from the API layer.
 * @property {number}      questionsLimit
 * @property {number}      questionsRemaining Mirrors the server; never computed locally.
 * @property {number}      uploadsLimit
 * @property {number}      uploadsRemaining
 * @property {string[]}    allowedExtensions  Formats the free tier permits.
 * @property {boolean}     hasQuestionsLeft
 * @property {boolean}     hasUploadsLeft
 * @property {Function}    syncLimits         `(partial) => void` — apply server-reported counts.
 * @property {Function}    exhaustQuestions   `() => void` — the server said the allowance is spent.
 * @property {Function}    restart            `() => Promise<void>` — start a fresh session.
 */

export const GuestContext = createContext(null)

/**
 * The state a signed-in user is in: no session, no limits, nothing to sync.
 *
 * Frozen and shared, so `useGuest()` returns a stable object and cannot become
 * a source of re-renders for the users who have no guest state at all.
 */
const NO_GUEST = Object.freeze({
  guestId: null,
  isStarting: false,
  error: null,
  questionsLimit: 0,
  questionsRemaining: Infinity,
  uploadsLimit: 0,
  uploadsRemaining: Infinity,
  allowedExtensions: [],
  hasQuestionsLeft: true,
  hasUploadsLeft: true,
  syncLimits: () => {},
  exhaustQuestions: () => {},
  restart: async () => {},
})

/**
 * Read the guest state.
 *
 * Unlike `useAuth`, a missing provider is *not* an error here. `App` renders
 * for both tiers, and a signed-in user is deliberately mounted without a
 * `GuestProvider` — so the absence of one is the answer, not a bug. Returning
 * an unlimited state lets every call site read `hasQuestionsLeft` without first
 * asking which tier it is in.
 *
 * @returns {GuestState}
 */
export function useGuest() {
  return useContext(GuestContext) ?? NO_GUEST
}

/** True when the caller is a metered guest rather than a signed-in user. */
export function useIsGuest() {
  return useContext(GuestContext) !== null
}

/**
 * Persistence for the guest session id, and nothing else.
 *
 * The id is a *handle* to an allowance the server owns, not the allowance
 * itself. That distinction is the whole design: clearing this key loses the
 * handle and starts a fresh session, but it cannot rewind a counter, because
 * the counter was never here to edit.
 *
 * Guarded the same way as `authStorage.js`: reading `window.localStorage` can
 * throw outright, so a failure degrades to a session that lasts until reload
 * rather than breaking the app.
 */

/** The guest session id. The only key this module reads or writes. */
export const GUEST_ID_STORAGE_KEY = 'ai-document-search.guest-id'

/** @returns {Storage|null} */
function getStorage() {
  try {
    return window.localStorage ?? null
  } catch {
    return null
  }
}

/**
 * Read the stored guest id.
 *
 * Treated as untrusted: only a non-empty string is returned, so a blank or
 * hand-edited value never becomes a literal `X-Guest-Id: undefined` header.
 * Whether the id is still *live* is not knowable here — the server answers that
 * by refusing it, at which point the app starts a new session.
 *
 * @returns {string|null}
 */
export function loadGuestId() {
  const storage = getStorage()
  if (!storage) return null

  try {
    const value = storage.getItem(GUEST_ID_STORAGE_KEY)
    if (typeof value !== 'string') return null

    const trimmed = value.trim()
    return trimmed === '' ? null : trimmed
  } catch {
    return null
  }
}

/**
 * Persist the guest id, or clear it when handed anything unusable.
 *
 * @param {string|null} guestId
 */
export function saveGuestId(guestId) {
  const storage = getStorage()
  if (!storage) return

  const trimmed = typeof guestId === 'string' ? guestId.trim() : ''
  if (trimmed === '') {
    clearGuestId()
    return
  }

  try {
    storage.setItem(GUEST_ID_STORAGE_KEY, trimmed)
  } catch {
    // Costs persistence across reloads, not the session: the provider keeps the
    // id in memory regardless.
  }
}

/** Remove the stored guest id. */
export function clearGuestId() {
  const storage = getStorage()
  if (!storage) return

  try {
    storage.removeItem(GUEST_ID_STORAGE_KEY)
  } catch {
    // Nothing useful to do; the in-memory session is cleared by the caller.
  }
}

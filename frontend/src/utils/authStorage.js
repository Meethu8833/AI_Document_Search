/**
 * Persistence for the access token, and nothing else.
 *
 * The token is kept in the browser's `localStorage` so a reload does not sign
 * the user out. That trade-off is deliberate and worth stating: anything able
 * to run script on this page can read the token, so an XSS bug becomes a
 * session compromise. The mitigation is that the token is the *only* credential
 * stored — the password is never written here, never held beyond the input that
 * submits it, and never logged.
 *
 * This module owns one key and deliberately knows nothing about the chat
 * history or the selected document, which live under their own keys in
 * `chatStorage.js`. Signing out clears the token and leaves those untouched.
 *
 * Every access is guarded: reading `window.localStorage` can throw on the
 * property itself (Safari private mode, disabled cookies, a full quota), so a
 * failure degrades to an in-memory session rather than breaking the app.
 */

/** The access token. The only key this module reads or writes. */
export const ACCESS_TOKEN_STORAGE_KEY = 'ai-document-search.access-token'

/**
 * `localStorage` access can throw on the property itself, not just on its
 * methods, so even reading `window.localStorage` needs a guard.
 *
 * @returns {Storage|null}
 */
function getStorage() {
  try {
    return window.localStorage ?? null
  } catch {
    return null
  }
}

/**
 * Read the stored token.
 *
 * Treated as untrusted: the value may have been hand-edited or left behind by
 * an older build. Only a non-empty string is returned, so callers never have to
 * defend against attaching `"undefined"` or `""` as a bearer token. Whether the
 * token is *valid* is not knowable here — only the backend can say, and it does
 * so by rejecting it with a 401.
 *
 * @returns {string|null}
 */
export function loadAccessToken() {
  const storage = getStorage()
  if (!storage) return null

  try {
    const token = storage.getItem(ACCESS_TOKEN_STORAGE_KEY)
    if (typeof token !== 'string') return null

    const trimmed = token.trim()
    return trimmed === '' ? null : trimmed
  } catch {
    return null
  }
}

/**
 * Persist the token, or clear it when handed anything unusable.
 *
 * Storing an empty or non-string value would leave the app looking signed in
 * with a token that cannot authenticate, so that case clears instead.
 *
 * @param {string|null} token
 */
export function saveAccessToken(token) {
  const storage = getStorage()
  if (!storage) return

  const trimmed = typeof token === 'string' ? token.trim() : ''
  if (trimmed === '') {
    clearAccessToken()
    return
  }

  try {
    storage.setItem(ACCESS_TOKEN_STORAGE_KEY, trimmed)
  } catch {
    // A full or unavailable quota costs persistence across reloads, not the
    // session itself: the provider keeps the token in memory regardless.
  }
}

/**
 * Remove the stored token.
 *
 * The chat threads and the selected document are under different keys and are
 * deliberately not touched — signing out ends the session, it does not erase
 * the user's work.
 */
export function clearAccessToken() {
  const storage = getStorage()
  if (!storage) return

  try {
    storage.removeItem(ACCESS_TOKEN_STORAGE_KEY)
  } catch {
    // Nothing useful to do: the in-memory session is cleared by the caller.
  }
}

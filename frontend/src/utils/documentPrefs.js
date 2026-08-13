/**
 * Per-document UI preferences: the custom name, the pin, and the hide flag.
 *
 * These are *local* view preferences, not document data. The backend owns the
 * documents; removing one here only hides it from this browser's sidebar — the
 * stored PDF, its catalog entry and its vectors are all left untouched, and the
 * document keeps answering questions if it is ever unhidden. Renaming likewise
 * changes only the label on screen, never the file on disk.
 *
 * Kept in `localStorage` alongside the chat history, so the same caveats apply:
 * the data lives only in this browser profile and is never sent to the backend.
 * Only a document id, a display name the user typed and two booleans are
 * written.
 *
 * Every read is treated as untrusted — hand-edited, left by an older build, or
 * written by another tab. Anything not matching the expected shape is dropped
 * rather than handed to React.
 */

/** Preferences, keyed by document id. */
export const DOCUMENT_PREFS_STORAGE_KEY = 'ai-document-search.document-prefs'

/**
 * Cap on a stored custom name. Long enough for any real filename, short enough
 * that a pathological value cannot bloat storage or the sidebar.
 */
export const MAX_DOCUMENT_NAME_LENGTH = 120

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
 * Rebuild one document's preferences, or return `null` when nothing about it is
 * worth keeping. Absent fields are omitted rather than stored as defaults, so an
 * entry only ever holds what the user actually changed.
 */
function sanitizeEntry(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null

  const entry = {}
  if (typeof value.name === 'string') {
    const name = value.name.trim().slice(0, MAX_DOCUMENT_NAME_LENGTH)
    if (name !== '') entry.name = name
  }
  if (value.pinned === true) entry.pinned = true
  if (value.hidden === true) entry.hidden = true

  return Object.keys(entry).length > 0 ? entry : null
}

/**
 * Rebuild the whole `{ documentId: prefs }` map, discarding entries that do not
 * survive validation. Keys are document ids and are preserved verbatim, so a
 * name can never be attributed to a different document.
 *
 * @param {unknown} value
 * @returns {Record<string, object>}
 */
function sanitizePrefs(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return {}

  const prefs = {}
  for (const [documentId, entry] of Object.entries(value)) {
    if (documentId === '') continue

    const sanitized = sanitizeEntry(entry)
    if (sanitized) prefs[documentId] = sanitized
  }
  return prefs
}

/**
 * Read the saved preferences.
 *
 * Never throws: missing, unreadable, malformed or partially corrupt data all
 * degrade to an empty map (or to the subset that is still valid).
 *
 * @returns {Record<string, {name?: string, pinned?: boolean, hidden?: boolean}>}
 */
export function loadDocumentPrefs() {
  const storage = getStorage()
  if (!storage) return {}

  let raw
  try {
    raw = storage.getItem(DOCUMENT_PREFS_STORAGE_KEY)
  } catch {
    return {}
  }
  if (!raw) return {}

  try {
    return sanitizePrefs(JSON.parse(raw))
  } catch {
    // Not JSON at all. Leave the bad value in place rather than deleting data
    // this build may simply not understand; the next save overwrites it.
    return {}
  }
}

/**
 * Write the preferences back.
 *
 * Entries that carry nothing are not stored — a document the user never renamed,
 * pinned or hid adds nothing to restore. Failures (quota exceeded, storage
 * disabled) are swallowed: the in-memory preferences are unaffected and the user
 * has nothing to act on.
 *
 * @param {Record<string, object>} prefs
 * @returns {boolean} True when the write landed.
 */
export function saveDocumentPrefs(prefs) {
  const storage = getStorage()
  if (!storage) return false

  const persistable = sanitizePrefs(prefs)

  try {
    if (Object.keys(persistable).length === 0) {
      storage.removeItem(DOCUMENT_PREFS_STORAGE_KEY)
    } else {
      storage.setItem(DOCUMENT_PREFS_STORAGE_KEY, JSON.stringify(persistable))
    }
    return true
  } catch {
    return false
  }
}

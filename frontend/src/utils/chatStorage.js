/**
 * Session persistence: the chat history, and which document was last open.
 *
 * Both are kept in the browser's `localStorage`, so a refresh does not lose
 * them. This is *not* server-side persistence: the data lives only in this
 * browser profile, is readable by anything with access to it, and is never sent
 * to the backend. Nothing beyond the message text, the source metadata already
 * on screen and a document id is written here — no tokens, credentials, URLs or
 * raw API responses.
 *
 * Every read is treated as untrusted: the value may have been hand-edited, left
 * behind by an older build, or written by another tab. Anything that does not
 * match the shape the renderer expects is dropped rather than handed to React.
 * Storage itself may also be unavailable (Safari private mode, disabled cookies,
 * a full quota), so every access is guarded — the app then simply runs in
 * memory for the session.
 *
 * The two keys are independent concerns and are read and written separately: a
 * lost or corrupt selection never costs a conversation, and vice versa.
 */

/** Conversations, keyed by document id. */
export const CHAT_THREADS_STORAGE_KEY = 'ai-document-search.chat-threads'

/** The document the user last had open — its id only, never the document. */
export const SELECTED_DOCUMENT_STORAGE_KEY = 'ai-document-search.selected-document'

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
 * Rebuild one message in exactly the shape `ChatMessage` consumes, or return
 * `null` if it cannot be trusted. Citations are no longer rendered, so any
 * `sources` array left in previously persisted history is dropped here rather
 * than being carried forward as dead weight.
 */
function sanitizeMessage(message) {
  if (!message || typeof message !== 'object') return null
  if (message.role !== 'user' && message.role !== 'assistant') return null
  if (typeof message.id !== 'string' || message.id === '') return null
  if (typeof message.content !== 'string') return null

  return {
    id: message.id,
    role: message.role,
    content: message.content,
  }
}

/**
 * Rebuild the whole `{ documentId: message[] }` map, discarding entries that do
 * not survive validation. Keys are document ids and are preserved verbatim, so
 * a thread can never be attributed to a different document.
 */
function sanitizeThreads(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return {}

  const threads = {}
  for (const [documentId, thread] of Object.entries(value)) {
    if (documentId === '' || !Array.isArray(thread)) continue

    const messages = thread.map(sanitizeMessage).filter(Boolean)
    if (messages.length > 0) threads[documentId] = messages
  }
  return threads
}

/**
 * Read the saved conversations.
 *
 * Never throws: missing, unreadable, malformed or partially corrupt data all
 * degrade to an empty map (or to the subset that is still valid).
 *
 * @returns {Record<string, object[]>} Messages keyed by document id.
 */
export function loadChatThreads() {
  const storage = getStorage()
  if (!storage) return {}

  let raw
  try {
    raw = storage.getItem(CHAT_THREADS_STORAGE_KEY)
  } catch {
    return {}
  }
  if (!raw) return {}

  try {
    return sanitizeThreads(JSON.parse(raw))
  } catch {
    // Not JSON at all. Leave the bad value in place rather than deleting data
    // this build may simply not understand; the next save overwrites it.
    return {}
  }
}

/**
 * Write the conversations back.
 *
 * Empty threads are not stored — a document that was selected but never asked
 * anything adds nothing to restore. Failures (quota exceeded, storage disabled)
 * are swallowed: the in-memory conversation is unaffected and the user has
 * nothing to act on.
 *
 * @param {Record<string, object[]>} threads
 * @returns {boolean} True when the write landed.
 */
export function saveChatThreads(threads) {
  const storage = getStorage()
  if (!storage) return false

  const persistable = sanitizeThreads(threads)

  try {
    if (Object.keys(persistable).length === 0) {
      storage.removeItem(CHAT_THREADS_STORAGE_KEY)
    } else {
      storage.setItem(CHAT_THREADS_STORAGE_KEY, JSON.stringify(persistable))
    }
    return true
  } catch {
    return false
  }
}

/**
 * Forget every saved conversation. Only the chat-threads key is removed; the
 * saved selection is a separate concern and is left alone.
 *
 * @returns {boolean} True when the removal landed.
 */
export function clearChatThreads() {
  const storage = getStorage()
  if (!storage) return false

  try {
    storage.removeItem(CHAT_THREADS_STORAGE_KEY)
    return true
  } catch {
    return false
  }
}

/**
 * Read the id of the document that was last selected.
 *
 * The value is stored as a bare string, so there is nothing to parse and no
 * shape to validate beyond "a non-blank string". It is *not* checked against the
 * document list here — this module has no idea which documents exist; the caller
 * resolves the id and falls back on its own when it names nothing.
 *
 * Never throws: missing, unreadable or blank values all yield `null`.
 *
 * @returns {string|null}
 */
export function loadSelectedDocumentId() {
  const storage = getStorage()
  if (!storage) return null

  let raw
  try {
    raw = storage.getItem(SELECTED_DOCUMENT_STORAGE_KEY)
  } catch {
    return null
  }

  // Returned verbatim when it holds anything: an id is matched by exact
  // equality, so trimming could only turn a miss into a different miss.
  return typeof raw === 'string' && raw.trim() !== '' ? raw : null
}

/**
 * Remember the selected document. Only its id is written — the rest of a
 * document (filename, stats, status) belongs to the backend and would go stale.
 *
 * A missing or empty id clears the key rather than storing a value that could
 * never resolve. Failures (quota exceeded, storage disabled) are swallowed: the
 * session continues in memory and the user has nothing to act on.
 *
 * @param {string?} documentId Backend document id.
 * @returns {boolean} True when the write landed.
 */
export function saveSelectedDocumentId(documentId) {
  const storage = getStorage()
  if (!storage) return false

  try {
    if (typeof documentId !== 'string' || documentId === '') {
      storage.removeItem(SELECTED_DOCUMENT_STORAGE_KEY)
    } else {
      storage.setItem(SELECTED_DOCUMENT_STORAGE_KEY, documentId)
    }
    return true
  } catch {
    return false
  }
}

/**
 * Forget the saved selection. Conversations are untouched.
 *
 * @returns {boolean} True when the removal landed.
 */
export function clearSelectedDocumentId() {
  const storage = getStorage()
  if (!storage) return false

  try {
    storage.removeItem(SELECTED_DOCUMENT_STORAGE_KEY)
    return true
  } catch {
    return false
  }
}

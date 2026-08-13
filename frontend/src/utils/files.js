/**
 * File helpers for the upload flow.
 *
 * Validation here is intentionally shallow — a friendly check so the user is
 * not made to wait on a request that cannot succeed. The backend performs the
 * authoritative validation and stays the source of truth.
 */

/**
 * Extensions the backend has a text extractor for.
 *
 * Mirrors SUPPORTED_EXTENSIONS in backend/app/services/document_extractors.py.
 * If the two drift, the backend still rejects with 415 and the message names
 * the valid types, so the user is informed either way.
 */
export const SUPPORTED_EXTENSIONS = [
  // Documents
  '.pdf', '.docx', '.rtf', '.epub', '.xps', '.mobi', '.fb2', '.cbz',
  // Spreadsheets and presentations
  '.xlsx', '.xlsm', '.pptx',
  // Structured text
  '.csv', '.tsv', '.json', '.html', '.htm', '.xml',
  // Plain text, config, and source
  '.txt', '.md', '.markdown', '.rst', '.log', '.yaml', '.yml', '.ini',
  '.cfg', '.toml', '.env', '.sql', '.py', '.js', '.jsx', '.ts', '.tsx',
  '.java', '.c', '.h', '.cpp', '.cs', '.go', '.rb', '.php', '.sh', '.css',
]

/** `accept` value for the document file input. */
export const DOCUMENT_ACCEPT = SUPPORTED_EXTENSIONS.join(',')

/** Short list of headline formats, for UI hints where the full list is too long. */
export const COMMON_FORMATS_LABEL = 'PDF, Word, Excel, PowerPoint, text & more'

/**
 * True when a file's extension has a matching backend extractor.
 *
 * Extension-based, like the backend: browsers report inconsistent MIME types
 * for the same file, so the type field is not consulted.
 */
export function isSupportedDocument(file) {
  const name = file.name.toLowerCase()
  return SUPPORTED_EXTENSIONS.some((extension) => name.endsWith(extension))
}

/** Human-readable file size, e.g. "1.4 MB". */
export function formatFileSize(bytes) {
  if (!Number.isFinite(bytes)) return ''
  if (bytes < 1024) return `${bytes} B`

  const units = ['KB', 'MB', 'GB']
  let size = bytes / 1024
  let unitIndex = 0
  while (size >= 1024 && unitIndex < units.length - 1) {
    size /= 1024
    unitIndex += 1
  }
  return `${size.toFixed(size >= 10 || unitIndex === 0 ? 0 : 1)} ${units[unitIndex]}`
}


/**
 * Extensions a guest may upload.
 *
 * Mirrors GUEST_ALLOWED_EXTENSIONS in backend/app/services/guest_service.py.
 * As with the full list above, this exists to give immediate feedback rather
 * than to enforce anything: the backend refuses everything else with 403 and a
 * message naming the remedy, whatever this file says.
 */
export const GUEST_EXTENSIONS = ['.txt', '.text', '.md', '.markdown', '.log']

/** `accept` value for a guest's file input. */
export const GUEST_ACCEPT = GUEST_EXTENSIONS.join(',')

/** Short description of the guest allowance, for UI hints. */
export const GUEST_FORMATS_LABEL = 'Plain text files (.txt, .md)'

/** True when a file is within the guest tier's permitted formats. */
export function isGuestAllowedDocument(file) {
  const name = file.name.toLowerCase()
  return GUEST_EXTENSIONS.some((extension) => name.endsWith(extension))
}

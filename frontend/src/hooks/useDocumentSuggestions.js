import { useEffect, useState } from 'react'
import { getDocumentSuggestions } from '../api/documentApi'

/**
 * Questions for the welcome screen, derived from the selected document.
 *
 * Results are memoised for the lifetime of the page. A document's content
 * cannot change under its id — re-uploading produces a new one — so switching
 * back and forth never re-requests. The backend caches too; this simply avoids
 * the round trip.
 *
 * @type {Map<string, string[]>}
 */
const cache = new Map()

/** Nothing loaded and nothing loading — the shape both idle branches resolve to. */
const NO_SUGGESTIONS = { suggestions: [], isLoading: false }

/**
 * Load the suggested opening questions for one document.
 *
 * Placeholder documents are skipped: they are not indexed, so there is nothing
 * to derive questions from and the request would only produce a 404.
 *
 * @param {import('../data/documents').DocumentSummary?} document
 * @returns {{ suggestions: string[], isLoading: boolean }}
 */
export function useDocumentSuggestions(document) {
  const documentId = document?.id ?? null
  const isEligible = Boolean(documentId) && document?.isPlaceholder !== true

  /**
   * Only what the network produced, keyed by the document it was fetched for.
   * Everything else — the ineligible case, a cache hit, the loading flag — is
   * derived below, so switching documents shows the right state on the very
   * first render rather than after an effect has run.
   *
   * @type {[{ documentId: string, suggestions: string[] }?, Function]}
   */
  const [fetched, setFetched] = useState(null)

  const cached = isEligible ? cache.get(documentId) : undefined
  const resolved = fetched?.documentId === documentId ? fetched.suggestions : null

  useEffect(() => {
    // An ineligible document has nothing to request, and a cached one has
    // nothing left to request.
    if (!isEligible || cache.has(documentId)) return undefined

    const controller = new AbortController()
    let cancelled = false

    getDocumentSuggestions(documentId, { signal: controller.signal })
      .then((suggestions) => {
        if (cancelled) return
        // Only a non-empty result is cached: an empty one means the document had
        // no usable text *or* that generation failed, and a later visit deserves
        // a fresh attempt rather than an inherited blank.
        if (suggestions.length > 0) cache.set(documentId, suggestions)
        setFetched({ documentId, suggestions })
      })
      .catch(() => {
        // The API layer already resolves failures to an empty list, so reaching
        // here means the request was cancelled — the effect that replaces this
        // one owns the state now, and must not be overwritten.
      })

    return () => {
      cancelled = true
      controller.abort()
    }
  }, [documentId, isEligible])

  if (!isEligible) return NO_SUGGESTIONS
  if (cached) return { suggestions: cached, isLoading: false }
  if (resolved) return { suggestions: resolved, isLoading: false }

  // Nothing cached and nothing returned yet for *this* document: the request is
  // either in flight or about to be, so the welcome screen shows placeholders.
  return { suggestions: [], isLoading: true }
}

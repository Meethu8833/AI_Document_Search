import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ApiError, GUEST_LIMIT_REACHED, GUEST_SESSION_REQUIRED } from './api/client'
import { sendChatMessage } from './api/chatApi'
import { getDocuments } from './api/documentApi'
import AccountMenu from './components/auth/AccountMenu'
import ChatWindow from './components/chat/ChatWindow'
import GuestBadge from './components/guest/GuestBadge'
import UpgradePrompt from './components/guest/UpgradePrompt'
import UploadDialog from './components/documents/UploadDialog'
import EmptyStateUpload from './components/onboarding/EmptyStateUpload'
import AppShell from './components/layout/AppShell'
import Sidebar from './components/layout/Sidebar'
import WakingScreen from './components/layout/WakingScreen'
import { useGuest, useIsGuest } from './context/guestContext'
import { mergeDocuments, upsertDocument } from './data/documents'
import {
  loadChatThreads,
  loadSelectedDocumentId,
  saveChatThreads,
  saveSelectedDocumentId,
} from './utils/chatStorage'
import { loadDocumentPrefs, saveDocumentPrefs } from './utils/documentPrefs'

/** Stable identity so an untouched document does not remount its stream. */
const EMPTY_THREAD = []

let messageCounter = 0
const nextMessageId = () => `message-${(messageCounter += 1)}`

/**
 * Restored messages carry ids minted by an earlier session, and the counter
 * above starts from zero on every load — resume past the highest one so a new
 * message can never collide with a persisted React key.
 *
 * @param {Record<string, object[]>} threads
 */
function resumeMessageIds(threads) {
  for (const thread of Object.values(threads)) {
    for (const message of thread) {
      const [, sequence] = /^message-(\d+)$/.exec(message.id) ?? []
      if (sequence) messageCounter = Math.max(messageCounter, Number(sequence))
    }
  }
}

/**
 * Root of the user-facing chat application.
 *
 * Owns the document list (seeded locally, extended by uploads), which document
 * is selected, one message thread per document, the composer value, the
 * in-flight flag and the current error.
 *
 * Renders for both tiers. The guest differences are deliberately shallow — a
 * different header control, a prompt in place of the composer once the free
 * questions run out — because the point of the free tier is to be the real
 * product, not a demonstration of it. `useGuest` returns an unlimited state
 * when a user is signed in, so the limit checks below need no tier branching.
 *
 * @param {object}   props
 * @param {Function} [props.onSignIn] Present only for a guest.
 * @param {Function} [props.onSignUp] Present only for a guest.
 */
export default function App({ onSignIn, onSignUp }) {
  const isGuest = useIsGuest()
  const {
    hasQuestionsLeft,
    hasUploadsLeft,
    questionsLimit,
    syncLimits,
    exhaustQuestions,
    restart: restartGuestSession,
  } = useGuest()

  const [documents, setDocuments] = useState([])
  /**
   * The id saved by the previous visit, if any. Kept apart from the selection
   * below because it may name a catalog document that has not arrived yet — see
   * `isRestorePending`. Read once, on the first render only.
   *
   * @type {[string?]}
   */
  const [restoredDocumentId] = useState(loadSelectedDocumentId)
  const [selectedDocumentId, setSelectedDocumentId] = useState(() =>
    isGuest ? null : (restoredDocumentId ?? null),
  )
  /**
   * Messages keyed by document id, seeded from the browser's saved history so a
   * refresh keeps every conversation. Reading is cheap and cannot throw, so it
   * happens inline — no loading state is needed for it.
   *
   * @type {[Record<string, object[]>, Function]}
   */
  const [threads, setThreads] = useState(() => {
    const restored = loadChatThreads()
    resumeMessageIds(restored)
    return restored
  })
  const [input, setInput] = useState('')
  const [isSending, setIsSending] = useState(false)
  const [error, setError] = useState(null)
  const [isUploadOpen, setIsUploadOpen] = useState(false)
  const [isLoadingDocuments, setIsLoadingDocuments] = useState(true)
  const [documentsError, setDocumentsError] = useState(null)
  /**
   * Local per-document view preferences — custom name, pin, hide — keyed by
   * document id and restored from the browser. Deliberately *not* document data:
   * the backend catalog stays authoritative and untouched, so hiding a document
   * here removes it from this sidebar only, leaving the stored PDF and its
   * vectors in place.
   *
   * @type {[Record<string, object>, Function]}
   */
  const [documentPrefs, setDocumentPrefs] = useState(loadDocumentPrefs)

  const abortRef = useRef(null)
  const lastQuestionRef = useRef('')
  const hasRestoredRef = useRef(false)
  const hasRestoredPrefsRef = useRef(false)

  /**
   * What the sidebar actually shows: hidden documents dropped, local renames
   * applied, pinned entries lifted to the top.
   *
   * The pinned partition is stable — within each group the catalog's own
   * newest-first order is preserved — so pinning moves one row and reorders
   * nothing else.
   */
  const visibleDocuments = useMemo(() => {
    const decorated = []
    for (const document of documents) {
      const prefs = documentPrefs[document.id]
      if (prefs?.hidden) continue

      decorated.push({
        ...document,
        displayName: prefs?.name ?? document.filename,
        isPinned: prefs?.pinned === true,
      })
    }
    return [
      ...decorated.filter((document) => document.isPinned),
      ...decorated.filter((document) => !document.isPinned),
    ]
  }, [documents, documentPrefs])

  /**
   * True for the window in which a restored id has not been found yet and the
   * catalog that may still produce it is in flight. Uploading during that window
   * takes over the selection, which ends the wait early.
   */
  const isRestorePending =
    restoredDocumentId !== null &&
    selectedDocumentId === restoredDocumentId &&
    isLoadingDocuments &&
    !visibleDocuments.some((document) => document.id === restoredDocumentId)

  // The backend catalog is the only source of documents, so a restored id can
  // name one that has since been deleted — or that belongs to a different
  // environment entirely. Falling back to the first visible entry keeps a real
  // document active instead of leaving the chat pointed at an id the backend
  // will reject with "document not found". The fallback is held
  // back only while a restore is still pending, so the conversation being
  // restored is never preceded by a flash of a different document's thread.
  //
  // Resolved against the visible list, so a hidden document can never remain
  // the active conversation: hiding the current one falls through to the first
  // document still on screen.
  const selectedDocument =
    visibleDocuments.find((document) => document.id === selectedDocumentId) ??
    (isRestorePending ? null : visibleDocuments[0]) ??
    null
  const activeDocumentId = selectedDocument?.id ?? null
  const messages = threads[activeDocumentId] ?? EMPTY_THREAD

  // Forget a saved id the catalog never produced, so the next visit does not
  // start out pointing at a document that no longer exists — or that belonged
  // to a different environment. Only the stored value is cleared: the live
  // selection already falls back to the first visible document above, so no
  // state is set here and the render is not restarted. Waits for the catalog to
  // finish loading, so a slow response is not mistaken for a missing document.
  useEffect(() => {
    if (isLoadingDocuments || restoredDocumentId === null) return
    if (documents.some((document) => document.id === restoredDocumentId)) return

    saveSelectedDocumentId(null)
  }, [isLoadingDocuments, restoredDocumentId, documents])

  /**
   * True when there is nothing to ask about, so the chat is replaced by the
   * upload screen rather than shown inert.
   *
   * Gated on the catalog having settled: during the initial fetch an existing
   * document list is merely unknown, not empty, and onboarding a returning user
   * for the moment it takes to find out would be a false start.
   */
  const needsFirstDocument = !isLoadingDocuments && visibleDocuments.length === 0

  /**
   * True while the very first catalog fetch is still in flight and nothing has
   * been uploaded in this session.
   *
   * Neither screen can be chosen yet, so neither is shown. Committing to the
   * chat window here — the previous behaviour — meant a first-time visitor
   * watched a chat they cannot use, then had it swapped for the upload screen
   * the moment the empty catalog landed. On a cold backend that swap is seconds
   * apart and reads as the app changing its mind.
   *
   * A visitor who *does* have documents waits the same moment, but arrives at
   * the chat once, already pointed at their restored conversation.
   */
  const isResolvingFirstScreen = isLoadingDocuments && documents.length === 0

  // Drop any in-flight request when the app unmounts.
  useEffect(() => () => abortRef.current?.abort(), [])

  // Persist the conversations whenever one changes. Only the messages travel:
  // the in-flight flag, the composer value and the current error are deliberately
  // left out of storage so a refresh never restores a half-finished turn. The
  // first run is skipped — it would only write back what was just read.
  useEffect(() => {
    if (!hasRestoredRef.current) {
      hasRestoredRef.current = true
      return
    }
    saveChatThreads(threads)
  }, [threads])

  // Persist the view preferences whenever one changes. The first run is skipped
  // — it would only write back what was just read.
  useEffect(() => {
    if (!hasRestoredPrefsRef.current) {
      hasRestoredPrefsRef.current = true
      return
    }
    saveDocumentPrefs(documentPrefs)
  }, [documentPrefs])

  // Load the persisted catalog once on startup. This is the only source of
  // documents the user has not uploaded in this session.
  useEffect(() => {
    const controller = new AbortController()
    let cancelled = false

    getDocuments({ signal: controller.signal })
      .then((catalogDocuments) => {
        if (cancelled) return
        // Merge against current state rather than replacing it, so a document
        // uploaded while this request was in flight is not dropped.
        setDocuments((previous) => mergeDocuments(catalogDocuments, previous))
      })
      .catch((caught) => {
        // Anything that is not an ApiError is a cancellation; documents
        // uploaded in this session remain usable either way.
        if (!cancelled && caught instanceof ApiError) setDocumentsError(caught.message)
      })
      .finally(() => {
        if (!cancelled) setIsLoadingDocuments(false)
      })

    return () => {
      cancelled = true
      controller.abort()
    }
  }, [])

  const appendMessage = useCallback((documentId, message) => {
    setThreads((previous) => ({
      ...previous,
      [documentId]: [...(previous[documentId] ?? []), message],
    }))
  }, [])

  // A mirror of `threads` that is safe to read from a memoised callback.
  //
  // `askQuestion` closes over the render that created it, so reading `threads`
  // there yields the thread as it was *before* the user's message was appended —
  // stale by exactly the turns that matter. A ref is written on every change and
  // always holds the current value, without the extra render pass that reading
  // through `setThreads` would schedule.
  const threadsRef = useRef(threads)
  useEffect(() => {
    threadsRef.current = threads
  }, [threads])

  const readThread = useCallback(
    (documentId) => threadsRef.current[documentId] ?? [],
    [],
  )

  const askQuestion = useCallback(
    async (documentId, question) => {
      lastQuestionRef.current = question
      setError(null)
      setIsSending(true)

      const controller = new AbortController()
      abortRef.current = controller

      // Everything before the question being asked. Both callers append the user
      // message first, so the trailing entry is this very question and would be
      // sent twice if it were left in.
      const priorTurns = readThread(documentId).slice(0, -1)

      try {
        const { answer, guestLimits } = await sendChatMessage({
          question,
          documentId,
          history: priorTurns,
          signal: controller.signal,
        })
        appendMessage(documentId, {
          id: nextMessageId(),
          role: 'assistant',
          content: answer,
        })
        // Adopt the server's count rather than decrementing one of our own, so
        // the number on screen is the number being enforced.
        if (guestLimits) syncLimits(guestLimits)
      } catch (caught) {
        // The API layer converts every failure into an ApiError; anything else
        // is a cancellation, which is not worth reporting.
        if (caught instanceof ApiError) {
          if (caught.code === GUEST_LIMIT_REACHED) {
            // Not an error to show in the error bar — it is the upgrade prompt's
            // cue, and the prompt replaces the composer below.
            exhaustQuestions()
          } else if (caught.code === GUEST_SESSION_REQUIRED) {
            // The session the server knew about is gone (a restart, an expiry).
            // Start a fresh one so the visitor is not stranded; their spent
            // questions are not refunded by this, because a merely *exhausted*
            // session is refused with a different code that does not land here.
            restartGuestSession()
            setError('Your guest session expired. Please try that again.')
          } else {
            setError(caught.message)
          }
        }
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null
          setIsSending(false)
        }
      }
    },
    [appendMessage, readThread, syncLimits, exhaustQuestions, restartGuestSession],
  )

  function handleSend() {
    const question = input.trim()
    if (!question || isSending || !activeDocumentId) return
    // Belt and braces: the composer is already replaced by the upgrade prompt
    // in this state, and the server would refuse the request regardless.
    if (!hasQuestionsLeft) return

    appendMessage(activeDocumentId, {
      id: nextMessageId(),
      role: 'user',
      content: question,
    })
    setInput('')
    askQuestion(activeDocumentId, question)
  }

  function handleRetry() {
    if (!activeDocumentId || isSending || !lastQuestionRef.current) return
    askQuestion(activeDocumentId, lastQuestionRef.current)
  }

  /** Switch documents, abandoning any answer still owed for the previous one. */
  function selectDocument(documentId) {
    if (documentId === activeDocumentId) return

    abortRef.current?.abort()
    abortRef.current = null

    setIsSending(false)
    setError(null)
    setInput('')
    setSelectedDocumentId(documentId)
    // Remember the choice for the next visit. Only a deliberate switch writes,
    // so a temporary fallback — the catalog having failed, say — never overwrites
    // a still-valid saved id.
    saveSelectedDocumentId(documentId)
  }

  /**
   * A freshly ingested document: add it (or refresh it, if the backend returned
   * an id already on screen) and make it the active one. Threads are keyed by
   * document id, so a new document always starts with an empty conversation.
   */
  function handleUploaded(document, guestLimits) {
    if (guestLimits) syncLimits(guestLimits)
    setDocuments((previous) => upsertDocument(previous, document))
    // Re-ingesting a document that was hidden brings it back: the user just
    // asked for it, so it must not land straight back out of sight.
    updateDocumentPrefs(document.id, { hidden: false })
    selectDocument(document.id)
  }

  /**
   * Merge a change into one document's preferences, dropping the entry entirely
   * once nothing is left to remember — so a renamed-then-restored document
   * leaves no residue behind in storage.
   */
  const updateDocumentPrefs = useCallback((documentId, changes) => {
    setDocumentPrefs((previous) => {
      const entry = { ...previous[documentId], ...changes }

      // Defaults are absences, not stored values.
      if (!entry.name) delete entry.name
      if (!entry.pinned) delete entry.pinned
      if (!entry.hidden) delete entry.hidden

      const next = { ...previous }
      if (Object.keys(entry).length === 0) delete next[documentId]
      else next[documentId] = entry
      return next
    })
  }, [])

  /** Rename for display only — the stored file keeps its original name. */
  const renameDocument = useCallback(
    (documentId, name) => updateDocumentPrefs(documentId, { name }),
    [updateDocumentPrefs],
  )

  const togglePinDocument = useCallback(
    (documentId) =>
      setDocumentPrefs((previous) => {
        const entry = { ...previous[documentId] }
        if (entry.pinned) delete entry.pinned
        else entry.pinned = true

        const next = { ...previous }
        if (Object.keys(entry).length === 0) delete next[documentId]
        else next[documentId] = entry
        return next
      }),
    [],
  )

  /**
   * Hide a document from this sidebar.
   *
   * A local view change only: no request is sent, and the document, its vectors
   * and its catalog entry all survive on the server. Its conversation is kept
   * too, so unhiding the entry restores the thread intact.
   */
  const removeDocument = useCallback(
    (documentId) => {
      updateDocumentPrefs(documentId, { hidden: true })

      // Hiding the open document abandons any answer still owed for it; the
      // selection then falls through to the first document still visible.
      if (documentId === activeDocumentId) {
        abortRef.current?.abort()
        abortRef.current = null
        setIsSending(false)
        setError(null)
        setInput('')
        setSelectedDocumentId(null)
        saveSelectedDocumentId(null)
      }
    },
    [activeDocumentId, updateDocumentPrefs],
  )

  return (
    <>
      <AppShell
        // Two tiers, one slot: a signed-in user gets their identity and a way
        // out; a guest gets what is left of the free tier and a way in.
        accountSlot={
          isGuest ? <GuestBadge onSignIn={onSignIn} /> : <AccountMenu />
        }
        // Hidden while onboarding: a rail whose only content is an empty-list
        // placeholder and a button that duplicates the one already filling the
        // page is the same dead chrome this screen exists to remove. Hidden
        // while the first screen is still being resolved too, so the rail does
        // not appear only to be taken away again if the catalog comes back
        // empty.
        renderSidebar={
          needsFirstDocument || isResolvingFirstScreen
            ? null
            : ({ onNavigate }) => (
                <Sidebar
                  documents={visibleDocuments}
                  isLoading={isLoadingDocuments}
                  syncError={documentsError}
                  selectedDocumentId={activeDocumentId}
                  onSelectDocument={(documentId) => {
                    selectDocument(documentId)
                    onNavigate()
                  }}
                  onOpenUpload={() => {
                    setIsUploadOpen(true)
                    onNavigate()
                  }}
                  onRenameDocument={renameDocument}
                  onTogglePinDocument={togglePinDocument}
                  onRemoveDocument={removeDocument}
                />
              )
        }
      >
        {isResolvingFirstScreen ? (
          <WakingScreen label="Loading your documents" fullscreen={false} />
        ) : needsFirstDocument ? (
          <EmptyStateUpload
            onUploaded={handleUploaded}
            isGuest={isGuest}
            canUpload={hasUploadsLeft}
            onSignUp={onSignUp}
            onSignIn={onSignIn}
          />
        ) : (
          <ChatWindow
            document={selectedDocument}
            messages={messages}
            isSending={isSending}
            error={error}
            input={input}
            onInputChange={setInput}
            onSend={handleSend}
            onRetry={handleRetry}
            // Replaces the composer once the allowance is spent. The conversation
            // stays on screen above it: the answers a guest already earned are
            // theirs to keep reading.
            composerReplacement={
              isGuest && !hasQuestionsLeft ? (
                <UpgradePrompt
                  title="You've used your free questions"
                  message={`Guests get ${questionsLimit} ${
                    questionsLimit === 1 ? 'question' : 'questions'
                  }. Create a free account to keep asking, upload PDFs, Word and Excel files, and keep your documents.`}
                  onSignUp={onSignUp}
                  onSignIn={onSignIn}
                />
              ) : null
            }
          />
        )}
      </AppShell>

      {/* The onboarding screen uploads inline, so the modal is never both
          available and needed at once. */}
      {isUploadOpen && !needsFirstDocument && (
        <UploadDialog
          onClose={() => setIsUploadOpen(false)}
          onUploaded={handleUploaded}
          isGuest={isGuest}
          canUpload={hasUploadsLeft}
          onSignUp={onSignUp}
          onSignIn={onSignIn}
        />
      )}
    </>
  )
}

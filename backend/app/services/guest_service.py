"""In-memory session store for the anonymous (unregistered) guest tier.

Visitors may try the product without creating an account. The free tier is
deliberately narrow — plain-text uploads only, and a couple of questions — so
the interesting question is where that allowance is *counted*.

It is counted here, on the server. The client is handed an opaque guest id and
echoes it back in the ``X-Guest-Id`` header; the quota hangs off that id rather
than off anything the browser could edit. Clearing ``localStorage`` therefore
loses the *handle* to a session, and a visitor who does that starts a fresh one
— but they can never rewind a session's counter by editing a stored number,
which is what a purely client-side count would allow.

Storage is a process-local dictionary, chosen to match how the free tier is
actually used: entries are worth pennies of compute, expire within the hour,
and are meant to nudge a visitor towards registering rather than to guard
anything of value. Two consequences are worth stating plainly rather than
discovering later:

* **A restart forgets every guest session.** Guests in the middle of their free
  questions get a new allowance. Registered accounts are untouched — those live
  in PostgreSQL.
* **It does not span processes.** Behind more than one uvicorn worker, a guest
  is only consistently counted if requests land on the same worker. Moving the
  quota to Redis or a table is the fix, and only ``GuestService`` would change:
  callers already treat it as an opaque store.

Neither is a reason to hold the count in the browser instead. A server-side
count that resets on deploy still costs an attacker more than a number they can
simply overwrite.
"""

import logging
import secrets
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.utils.exceptions import (
    GuestFileTypeNotAllowedError,
    GuestQuestionLimitReachedError,
    GuestSessionRequiredError,
)

logger = logging.getLogger(__name__)

# How many grounded answers a guest may receive before registering.
GUEST_QUESTION_LIMIT = 2

# How many documents a guest may ingest. One is enough to demonstrate the
# product, and it caps what an unauthenticated caller can push through the
# embedding and vector-store pipeline.
GUEST_UPLOAD_LIMIT = 1

# Extensions a guest may upload: plain text only.
#
# A subset of the ingestion registry, restricted on purpose. Plain text needs no
# binary parsing, so the free tier exposes the least parser surface to
# unauthenticated callers while still being genuinely useful. Everything else
# the pipeline supports — PDF, Word, Excel — is what an account unlocks.
GUEST_ALLOWED_EXTENSIONS = frozenset({".txt", ".text", ".md", ".markdown", ".log"})

# Guest sessions are transient by design; this bounds how long an abandoned one
# occupies memory.
GUEST_SESSION_TTL = timedelta(hours=6)

# A ceiling on live sessions, so an unauthenticated caller cannot grow this
# dictionary without limit by requesting sessions in a loop. On reaching it the
# oldest entries are dropped first.
MAX_GUEST_SESSIONS = 10_000


@dataclass
class GuestSession:
    """One anonymous visitor's allowance."""

    guest_id: str
    created_at: datetime
    questions_used: int = 0
    documents_used: int = 0
    document_ids: list[str] = field(default_factory=list)

    @property
    def questions_remaining(self) -> int:
        """Free questions still available. Never negative."""
        return max(0, GUEST_QUESTION_LIMIT - self.questions_used)

    @property
    def uploads_remaining(self) -> int:
        """Free uploads still available. Never negative."""
        return max(0, GUEST_UPLOAD_LIMIT - self.documents_used)

    def is_expired(self, now: datetime) -> bool:
        """True once the session has outlived its TTL."""
        return now - self.created_at > GUEST_SESSION_TTL


class GuestService:
    """Issues guest sessions and enforces the free tier's limits.

    Every mutating method takes the lock: uvicorn serves requests concurrently,
    and a check-then-increment split across two threads would let a guest spend
    the same free question twice.
    """

    def __init__(self) -> None:
        self._sessions: dict[str, GuestSession] = {}
        self._lock = threading.Lock()

    # -- session lifecycle -------------------------------------------------

    def create_session(self) -> GuestSession:
        """Mints a new guest session and returns it.

        The id comes from ``secrets``, not ``uuid4``, because it is used as a
        bearer-like handle: knowing someone else's guest id would let you spend
        their free questions. It grants nothing beyond an anonymous allowance,
        but it should still not be guessable.
        """
        now = datetime.now(timezone.utc)

        with self._lock:
            self._evict_expired(now)

            # Bound memory. Oldest first, so the sessions closest to expiring
            # are the ones that go.
            if len(self._sessions) >= MAX_GUEST_SESSIONS:
                oldest = sorted(self._sessions.values(), key=lambda s: s.created_at)
                for stale in oldest[: max(1, len(self._sessions) - MAX_GUEST_SESSIONS + 1)]:
                    self._sessions.pop(stale.guest_id, None)
                logger.warning(
                    "Guest session cap reached | evicted_to=%d | cap=%d",
                    len(self._sessions),
                    MAX_GUEST_SESSIONS,
                )

            session = GuestSession(guest_id=secrets.token_urlsafe(24), created_at=now)
            self._sessions[session.guest_id] = session

        logger.info(
            "Guest session created | questions_limit=%d | uploads_limit=%d",
            GUEST_QUESTION_LIMIT,
            GUEST_UPLOAD_LIMIT,
        )
        return session

    def get_session(self, guest_id: str | None) -> GuestSession:
        """Resolves a guest id to its live session.

        Raises:
            GuestSessionRequiredError: If the id is absent, unknown, or expired.
                One error for all three: the client's remedy is the same in
                every case — ask for a new session — and distinguishing them
                would confirm which ids exist.
        """
        if not guest_id or not guest_id.strip():
            raise GuestSessionRequiredError(
                "A guest session is required. Start one, or sign in to continue."
            )

        now = datetime.now(timezone.utc)

        with self._lock:
            session = self._sessions.get(guest_id.strip())

            if session is None:
                raise GuestSessionRequiredError(
                    "This guest session is no longer valid. "
                    "Reload the page to continue, or sign in."
                )

            if session.is_expired(now):
                self._sessions.pop(session.guest_id, None)
                raise GuestSessionRequiredError(
                    "This guest session has expired. "
                    "Reload the page to continue, or sign in."
                )

            return session

    # -- quota enforcement -------------------------------------------------

    def check_can_ask(self, session: GuestSession) -> None:
        """Asserts the guest has a free question left, without spending it.

        Separate from :meth:`consume_question` so the allowance is only spent
        once an answer was actually produced — a failed retrieval or an
        unreachable model must not cost the guest one of their two questions.

        Raises:
            GuestQuestionLimitReachedError: If the allowance is exhausted.
        """
        with self._lock:
            if session.questions_used >= GUEST_QUESTION_LIMIT:
                raise GuestQuestionLimitReachedError(
                    f"You have used all {GUEST_QUESTION_LIMIT} free questions. "
                    "Create a free account to keep asking."
                )

    def consume_question(self, session: GuestSession) -> GuestSession:
        """Spends one free question. Call only after an answer was delivered.

        Raises:
            GuestQuestionLimitReachedError: If the allowance was exhausted in
                the meantime — the case a concurrent request would otherwise
                slip through.
        """
        with self._lock:
            if session.questions_used >= GUEST_QUESTION_LIMIT:
                raise GuestQuestionLimitReachedError(
                    f"You have used all {GUEST_QUESTION_LIMIT} free questions. "
                    "Create a free account to keep asking."
                )
            session.questions_used += 1

        logger.info(
            "Guest question consumed | used=%d | limit=%d",
            session.questions_used,
            GUEST_QUESTION_LIMIT,
        )
        return session

    def check_can_upload(self, session: GuestSession, filename: str) -> None:
        """Asserts a guest may upload this file, without spending the allowance.

        Two independent checks, and the order matters: the file type is settled
        first, so someone who picked a PDF is told they need an account for
        *that format* rather than being told they are out of uploads.

        Raises:
            GuestFileTypeNotAllowedError: If the extension is outside the free
                tier.
            GuestQuestionLimitReachedError: If the upload allowance is spent.
        """
        extension = Path(filename or "").suffix.lower()

        if extension not in GUEST_ALLOWED_EXTENSIONS:
            allowed = ", ".join(sorted(GUEST_ALLOWED_EXTENSIONS))
            raise GuestFileTypeNotAllowedError(
                f"Guests can only upload plain text files ({allowed}). "
                f"Create a free account to upload {extension or 'this file type'} "
                "and every other supported format."
            )

        with self._lock:
            if session.documents_used >= GUEST_UPLOAD_LIMIT:
                raise GuestQuestionLimitReachedError(
                    f"Guests can upload {GUEST_UPLOAD_LIMIT} document. "
                    "Create a free account to upload more."
                )

    def consume_upload(self, session: GuestSession, document_id: str) -> GuestSession:
        """Records a successfully ingested guest document.

        Called after ingestion, for the same reason as
        :meth:`consume_question`: a failed upload must not cost the allowance.
        The document id is retained so a guest can only chat with what they
        themselves uploaded.
        """
        with self._lock:
            session.documents_used += 1
            if document_id not in session.document_ids:
                session.document_ids.append(document_id)

        logger.info(
            "Guest upload consumed | used=%d | limit=%d",
            session.documents_used,
            GUEST_UPLOAD_LIMIT,
        )
        return session

    # -- internals ---------------------------------------------------------

    def _evict_expired(self, now: datetime) -> None:
        """Drops timed-out sessions. Caller must hold the lock."""
        expired = [
            guest_id
            for guest_id, session in self._sessions.items()
            if session.is_expired(now)
        ]
        for guest_id in expired:
            self._sessions.pop(guest_id, None)

        if expired:
            logger.info("Guest sessions evicted | count=%d", len(expired))

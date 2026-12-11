"""Make sure each incoming email gets at most one automated reply.

Which emails were handled used to be kept only in memory and in Gmail's UNREAD flag. If the
process stopped between sending a reply and marking the email read, or marking it read failed,
the email came back on the next run and the customer got a second reply.

The ledger is a small SQLite table keyed by the Gmail message id:

* ``claim()`` is called before sending and records the email as ``sending``. Only one caller
  can claim an id.
* ``mark_sent()`` records the id of the reply once Gmail accepts it.
* ``release()`` removes the claim when the send definitely failed, so it can be retried.

An entry still in ``sending`` after a crash means it is unknown whether the reply went out. It
is never resent automatically; it is left for a person to check (at most once, not at least once).
"""

import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Optional

DEFAULT_PATH = os.getenv("SENT_LEDGER_PATH", os.path.join("cache", "sent_replies.sqlite3"))


class SentLedger:
    def __init__(self, path: str = DEFAULT_PATH):
        if path != ":memory:":
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS sent_replies (
                   message_id TEXT PRIMARY KEY,
                   thread_id  TEXT,
                   status     TEXT NOT NULL CHECK (status IN ('sending', 'sent')),
                   reply_id   TEXT,
                   updated_at TEXT NOT NULL
               )"""
        )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def status(self, message_id: str) -> Optional[str]:
        """'sending', 'sent', or None if this email was never replied to."""
        with self._lock:
            row = self._db.execute(
                "SELECT status FROM sent_replies WHERE message_id = ?", (message_id,)
            ).fetchone()
        return row[0] if row else None

    def claim(self, message_id: str, thread_id: Optional[str] = None) -> bool:
        """Reserve the right to reply. False if a reply was already sent or is in progress."""
        with self._lock:
            cur = self._db.execute(
                "INSERT OR IGNORE INTO sent_replies (message_id, thread_id, status, updated_at)"
                " VALUES (?, ?, 'sending', ?)",
                (message_id, thread_id, self._now()),
            )
        return cur.rowcount == 1

    def mark_sent(self, message_id: str, reply_id: Optional[str]) -> None:
        with self._lock:
            self._db.execute(
                "UPDATE sent_replies SET status = 'sent', reply_id = ?, updated_at = ? WHERE message_id = ?",
                (reply_id, self._now(), message_id),
            )

    def release(self, message_id: str) -> None:
        """Drop a claim whose send is known to have failed, so a later run may retry."""
        with self._lock:
            self._db.execute(
                "DELETE FROM sent_replies WHERE message_id = ? AND status = 'sending'", (message_id,)
            )

    def close(self) -> None:
        self._db.close()


# Outcomes of deliver_reply()
SENT = "sent"
ALREADY_SENT = "already_sent"
IN_DOUBT = "in_doubt"      # an earlier attempt was interrupted; a person must check the thread
FAILED = "failed"          # Gmail rejected the send; the claim is released so it can be retried


def deliver_reply(handler, ledger: SentLedger, email, body: str) -> str:
    """Send ``body`` as the reply to ``email`` unless this email was already answered.

    ``handler.send_reply`` must return the id of the sent message, or a falsy value on failure.
    """
    previous = ledger.status(email.id)
    if previous == "sent":
        return ALREADY_SENT
    if previous == "sending" or not ledger.claim(email.id, getattr(email, "thread_id", None)):
        return IN_DOUBT

    try:
        reply_id = handler.send_reply(email=email, reply_body=body)
    except Exception:
        # We cannot tell whether Gmail accepted the message before the error.
        return IN_DOUBT

    if not reply_id:
        ledger.release(email.id)
        return FAILED
    ledger.mark_sent(email.id, reply_id)
    return SENT

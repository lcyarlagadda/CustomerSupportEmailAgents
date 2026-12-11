"""Review queue and audit log for replies waiting on a person.

The LangGraph checkpointer holds the paused workflow itself; this store holds what a reviewer
needs to see and an append-only record of every decision.

* ``review_items`` has one row per (email, review round). A round starts each time the workflow
  pauses for review; asking for a rewrite produces a new draft and a new round. Rows are
  inserted with INSERT OR IGNORE, because LangGraph re-runs the paused node from the top when it
  resumes and the insert must not reopen an item that was already decided.
* ``claim()`` moves a row from ``pending`` to ``deciding`` in one UPDATE, so two reviewers
  acting on the same item cannot both win; the loser gets ``StaleDecision``.
* ``review_decisions`` records who decided what, when, the draft they saw and the text sent.
"""

import json
import os
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


class StaleDecision(Exception):
    """The item is no longer waiting for this decision (already decided, or never queued)."""


@dataclass
class ReviewItem:
    email_id: str
    round: int
    status: str
    sender: str
    subject: str
    body: str
    category: str
    priority: str
    qa_score: float
    qa_issues: List[str]
    reasons: List[str]
    draft: str
    context_sources: List[str]
    created_at: str


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ReviewStore:
    def __init__(self, path: str):
        if path != ":memory:":
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS review_items (
                email_id   TEXT NOT NULL,
                round      INTEGER NOT NULL,
                status     TEXT NOT NULL CHECK (status IN ('pending', 'deciding', 'decided')),
                sender     TEXT, subject TEXT, body TEXT,
                category   TEXT, priority TEXT,
                qa_score   REAL, qa_issues TEXT, reasons TEXT,
                draft      TEXT, context_sources TEXT,
                created_at TEXT NOT NULL,
                PRIMARY KEY (email_id, round)
            );
            CREATE TABLE IF NOT EXISTS review_decisions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                email_id    TEXT NOT NULL,
                round       INTEGER NOT NULL,
                reviewer    TEXT NOT NULL,
                action      TEXT NOT NULL,
                notes       TEXT,
                draft       TEXT,
                final_text  TEXT,
                outcome     TEXT,
                queued_at   TEXT,
                decided_at  TEXT NOT NULL
            );
            """
        )

    # --- queue ---------------------------------------------------------------------------

    def enqueue(self, email_id: str, round: int, *, sender: str, subject: str, body: str,
                category: str, priority: str, qa_score: float, qa_issues: List[str],
                reasons: List[str], draft: str, context_sources: List[str]) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR IGNORE INTO review_items VALUES (?,?,'pending',?,?,?,?,?,?,?,?,?,?,?)",
                (email_id, round, sender, subject, body, category, priority, qa_score,
                 json.dumps(qa_issues), json.dumps(reasons), draft, json.dumps(context_sources), _now()),
            )

    def _item(self, row: sqlite3.Row) -> ReviewItem:
        data = dict(row)
        for key in ("qa_issues", "reasons", "context_sources"):
            data[key] = json.loads(data[key] or "[]")
        return ReviewItem(**data)

    def pending(self) -> List[ReviewItem]:
        """Items waiting for a person, oldest first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM review_items WHERE status = 'pending' ORDER BY created_at, email_id"
            ).fetchall()
        return [self._item(r) for r in rows]

    def get(self, email_id: str) -> Optional[ReviewItem]:
        """The latest round for this email."""
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM review_items WHERE email_id = ? ORDER BY round DESC LIMIT 1", (email_id,)
            ).fetchone()
        return self._item(row) if row else None

    def claim(self, email_id: str) -> ReviewItem:
        item = self.get(email_id)
        if item is None or item.status != "pending":
            raise StaleDecision(f"{email_id} is not waiting for review")
        with self._lock:
            cur = self._db.execute(
                "UPDATE review_items SET status = 'deciding' WHERE email_id = ? AND round = ? AND status = 'pending'",
                (email_id, item.round),
            )
        if cur.rowcount != 1:
            raise StaleDecision(f"{email_id} was decided by someone else")
        item.status = "deciding"
        return item

    def unclaim(self, item: ReviewItem) -> None:
        """Put an item back in the queue when applying the decision failed."""
        with self._lock:
            self._db.execute(
                "UPDATE review_items SET status = 'pending' WHERE email_id = ? AND round = ? AND status = 'deciding'",
                (item.email_id, item.round),
            )

    def record(self, item: ReviewItem, *, reviewer: str, action: str, notes: str = "",
               final_text: str = "", outcome: str = "") -> None:
        with self._lock:
            self._db.execute(
                "UPDATE review_items SET status = 'decided' WHERE email_id = ? AND round = ?",
                (item.email_id, item.round),
            )
            self._db.execute(
                "INSERT INTO review_decisions (email_id, round, reviewer, action, notes, draft, final_text,"
                " outcome, queued_at, decided_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (item.email_id, item.round, reviewer, action, notes, item.draft, final_text, outcome,
                 item.created_at, _now()),
            )

    # --- reporting -----------------------------------------------------------------------

    def decisions(self, email_id: Optional[str] = None) -> List[Dict[str, Any]]:
        query, args = "SELECT * FROM review_decisions", ()
        if email_id:
            query, args = query + " WHERE email_id = ?", (email_id,)
        with self._lock:
            return [dict(r) for r in self._db.execute(query + " ORDER BY id", args).fetchall()]

    def stats(self) -> Dict[str, Any]:
        """How reviewers treat drafts: a high edit or rewrite rate means the prompts need work."""
        decisions = self.decisions()
        counts: Dict[str, int] = {}
        waits = []
        for d in decisions:
            counts[d["action"]] = counts.get(d["action"], 0) + 1
            try:
                waits.append((datetime.fromisoformat(d["decided_at"])
                              - datetime.fromisoformat(d["queued_at"])).total_seconds())
            except (TypeError, ValueError):
                pass
        total = len(decisions)
        waits.sort()
        return {
            "pending": len(self.pending()),
            "decisions": total,
            "by_action": counts,
            "approved_unchanged_rate": (counts.get("approve", 0) / total) if total else None,
            "median_minutes_to_decision": (waits[len(waits) // 2] / 60) if waits else None,
        }

    def close(self) -> None:
        self._db.close()

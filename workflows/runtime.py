"""Builds the pieces main.py, review.py and review_app.py share, wired the same way:

    mailbox (Gmail or the sample emails)
    send-once ledger            <state dir>/sent_replies.sqlite3
    paused workflow runs        <state dir>/checkpoints.sqlite3
    review queue + audit log    <state dir>/reviews.sqlite3

The state dir is ``cache/`` for Gmail and ``cache/demo/`` for the sample emails, so demo runs
never touch the real mailbox's records.
"""

import os
import shutil
import sqlite3
from dataclasses import dataclass
from typing import Optional

from langgraph.checkpoint.sqlite import SqliteSaver

from utils.config import GMAIL_EMAIL
from utils.email_handler import GmailHandler, MockEmailHandler
from utils.review_store import ReviewStore
from utils.sent_ledger import SentLedger, deliver_reply
from utils.state_paths import state_dir
from workflows.review_service import ReviewService
from workflows.support_workflow import SupportWorkflow

DEFAULT_APPROVAL_MODE = os.getenv("APPROVAL_MODE", "risky")


# Gmail labels the system uses
LABEL_AWAITING = "AWAITING_APPROVAL"
LABEL_NEEDS_HUMAN = "NEEDS_REVIEW"


def update_mailbox(handler, email_id: str, result: dict, follow_up: bool = False) -> None:
    """Reflect a workflow result in the mailbox.

    Emails stay unread until they are finished with, so nothing is lost if the process stops.
    """
    status = result.get("status")
    label = getattr(handler, "add_label", None)
    if status in ("sent", "completed_skipped") or result.get("feedback_saved"):
        handler.mark_as_read(email_id)
        if follow_up and label:
            label(email_id, LABEL_NEEDS_HUMAN)  # the reply promised a team would follow up
    elif status == "awaiting_approval" and label:
        label(email_id, LABEL_AWAITING)
    elif status in ("escalated", "requires_manual_review") and label:
        label(email_id, LABEL_NEEDS_HUMAN)
    # send_failed / error: leave unread so the next run retries


@dataclass
class Runtime:
    handler: object
    workflow: SupportWorkflow
    ledger: SentLedger
    store: ReviewStore
    reviews: ReviewService
    state_dir: str


def build_runtime(mock: bool, max_revisions: int = 2, approval_mode: Optional[str] = None,
                  reset_demo: bool = False, on_review_result=None) -> Runtime:
    directory = state_dir(mock)
    if mock and reset_demo and os.path.isdir(directory):
        shutil.rmtree(directory)  # the sample emails reuse the same ids every run
    os.makedirs(directory, exist_ok=True)

    handler = MockEmailHandler(GMAIL_EMAIL) if mock else GmailHandler(GMAIL_EMAIL)
    ledger = SentLedger(os.path.join(directory, "sent_replies.sqlite3"))
    store = ReviewStore(os.path.join(directory, "reviews.sqlite3"))
    conn = sqlite3.connect(os.path.join(directory, "checkpoints.sqlite3"), check_same_thread=False)

    workflow = SupportWorkflow(
        max_revisions=max_revisions,
        approval_mode=approval_mode or DEFAULT_APPROVAL_MODE,
        deliver=lambda email, body: deliver_reply(handler, ledger, email, body),
        checkpointer=SqliteSaver(conn),
        review_store=store,
    )

    def after_decision(email_id: str, result: dict) -> None:
        update_mailbox(handler, email_id, result)
        if on_review_result:
            on_review_result(email_id, result)

    reviews = ReviewService(workflow, store, on_result=after_decision)
    return Runtime(handler, workflow, ledger, store, reviews, directory)

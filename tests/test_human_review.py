"""Human-in-the-loop: the graph pauses for review, survives a restart, and resumes on a decision."""

import sqlite3
from types import SimpleNamespace

import pytest
from conftest import Email
from langgraph.checkpoint.sqlite import SqliteSaver

from test_workflow import FakeQA, JOHN, billing_email  # noqa: F401  (fixture helpers)
from utils.review_store import ReviewStore, StaleDecision
from utils.sent_ledger import SentLedger, deliver_reply
from workflows.review_service import ReviewService

pytest_plugins = ["test_workflow"]  # reuse the make_workflow fixture


class Outbox:
    """Stands in for Gmail: records replies, can be told to reject or to break mid-send."""

    def __init__(self):
        self.sent, self.reject = [], False

    def send_reply(self, email, reply_body):
        if self.reject:
            return None
        self.sent.append((email.id, reply_body))
        return f"reply-{email.id}-{len(self.sent)}"


@pytest.fixture
def env(tmp_path, make_workflow):
    """A workflow wired like main.py: SQLite checkpoints, review queue, send-once ledger."""
    outbox, ledger = Outbox(), SentLedger(str(tmp_path / "ledger.sqlite3"))
    store = ReviewStore(str(tmp_path / "reviews.sqlite3"))
    conns = []

    def build(**kw):
        conn = sqlite3.connect(str(tmp_path / "checkpoints.sqlite3"), check_same_thread=False)
        conns.append(conn)
        kw.setdefault("approval_mode", "risky")
        wf, responder = make_workflow(
            checkpointer=SqliteSaver(conn), review_store=store,
            deliver=lambda email, body: deliver_reply(outbox, ledger, email, body), **kw)
        return wf, responder, ReviewService(wf, store)

    yield SimpleNamespace(build=build, outbox=outbox, store=store, ledger=ledger)
    for c in conns:
        c.close()


def doc_email(i="1"):
    return Email(id=f"d{i}", sender="a@x.com", subject="Cannot sync", body="My tasks do not sync.")


def test_safe_documentation_reply_is_sent_without_review(env):
    wf, _, _ = env.build(qa=FakeQA((True, 9.5, [])))
    result = wf.process_email(doc_email())
    assert result["status"] == "sent"
    assert len(env.outbox.sent) == 1
    assert env.store.pending() == []


def test_billing_reply_waits_for_approval_and_lists_reasons(env):
    wf, _, _ = env.build(category="billing", accounts={"john@example.com": JOHN})
    result = wf.process_email(billing_email("john@example.com"))
    assert result["status"] == "awaiting_approval"
    assert env.outbox.sent == []
    [item] = env.store.pending()
    assert item.email_id == "e" and "account record" in " ".join(item.reasons)
    assert "John Doe" in item.draft


def test_approval_survives_a_restart_and_sends_once(env):
    wf, _, _ = env.build(category="billing", accounts={"john@example.com": JOHN})
    wf.process_email(billing_email("john@example.com"))

    # new process: fresh workflow objects, same SQLite files
    wf2, responder2, service = env.build(category="billing", accounts={"john@example.com": JOHN})
    assert wf2.process_email(billing_email("john@example.com"))["status"] == "awaiting_approval"
    assert responder2.generations == []  # polling again does not redo any work

    result = service.decide("e", "approve", reviewer="sam")
    assert result["status"] == "sent"
    assert [eid for eid, _ in env.outbox.sent] == ["e"]
    assert wf2.process_email(billing_email("john@example.com"))["status"] == "sent"
    assert len(env.outbox.sent) == 1

    [decision] = env.store.decisions("e")
    assert decision["reviewer"] == "sam" and decision["action"] == "approve"
    assert decision["outcome"] == "sent" and "John Doe" in decision["final_text"]


def test_edit_sends_the_reviewers_text(env):
    wf, _, service = env.build(approval_mode="all")
    wf.process_email(doc_email())
    service.decide("d1", "edit", reviewer="sam", text="Hi,\n\nPlease update to v2.3.\n\nThanks")
    assert env.outbox.sent == [("d1", "Hi,\n\nPlease update to v2.3.\n\nThanks")]


def test_rewrite_feeds_notes_to_the_model_and_comes_back_for_review(env):
    wf, responder, service = env.build(approval_mode="all")
    wf.process_email(doc_email())
    result = service.decide("d1", "rewrite", reviewer="sam", notes="Mention the offline mode setting.")
    assert result["status"] == "awaiting_approval"
    assert "Mention the offline mode setting." in responder.generations[1]["revision_feedback"]
    item = env.store.get("d1")
    assert item.round == 1 and item.status == "pending" and "Draft 2" in item.draft

    service.decide("d1", "approve", reviewer="sam")
    assert len(env.outbox.sent) == 1 and "Draft 2" in env.outbox.sent[0][1]


def test_escalate_sends_nothing(env):
    wf, _, service = env.build(approval_mode="all")
    wf.process_email(doc_email())
    result = service.decide("d1", "escalate", reviewer="sam", notes="Known outage, I'll call them")
    assert result["status"] == "escalated"
    assert env.outbox.sent == []


def test_second_decision_on_the_same_item_is_refused(env):
    wf, _, service = env.build(approval_mode="all")
    wf.process_email(doc_email())
    service.decide("d1", "approve", reviewer="sam")
    with pytest.raises(StaleDecision):
        service.decide("d1", "edit", reviewer="kim", text="something else")
    assert len(env.outbox.sent) == 1


def test_invalid_decisions_leave_the_item_pending(env):
    wf, _, service = env.build(approval_mode="all")
    wf.process_email(doc_email())
    with pytest.raises(ValueError):
        service.decide("d1", "edit", reviewer="sam", text="   ")
    with pytest.raises(ValueError):
        service.decide("d1", "rewrite", reviewer="sam")
    assert env.store.get("d1").status == "pending"


def test_rejected_send_is_retried_on_the_next_run(env):
    wf, _, _ = env.build(qa=FakeQA((True, 9.5, [])))
    env.outbox.reject = True
    assert wf.process_email(doc_email())["status"] == "send_failed"
    env.outbox.reject = False
    assert wf.process_email(doc_email())["status"] == "sent"
    assert len(env.outbox.sent) == 1


def test_qa_rejected_draft_reaches_a_person_even_in_none_mode(env):
    wf, _, _ = env.build(approval_mode="none", qa=FakeQA((False, 5.0, ["made up a price"])))
    assert wf.process_email(doc_email())["status"] == "awaiting_approval"
    assert "QA did not approve" in env.store.pending()[0].reasons[0]


def test_review_stats(env):
    wf, _, service = env.build(approval_mode="all")
    for i in "123":
        wf.process_email(doc_email(i))
    service.decide("d1", "approve", reviewer="sam")
    service.decide("d2", "edit", reviewer="sam", text="Hi, fixed.")
    stats = env.store.stats()
    assert stats["pending"] == 1 and stats["decisions"] == 2
    assert stats["approved_unchanged_rate"] == 0.5

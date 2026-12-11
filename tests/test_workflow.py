"""Workflow regression tests for the cache, revision loop, retrieval and billing-context fixes.

The LangGraph graph is the real one; only the agents behind each node are fakes.
"""

from types import SimpleNamespace

import pytest
from conftest import Email

import workflows.support_workflow as sw
from agents.qa_agent import QAResult


class FakeClassifier:
    def __init__(self, category):
        self.category = category

    def classify(self, email_data):
        return SimpleNamespace(category=self.category, priority="medium", confidence=0.9)

    def should_process(self, classification):
        return classification.category != "unrelated"


class FakeResponder:
    def __init__(self):
        self.retrievals, self.generations = [], []

    def retrieve_context(self, query, k=2, category=None, email_subject=None):
        self.retrievals.append({"query": query, "category": category})
        return [{"content": f"DOC about {category}: Pro plan is $49.99/month.", "query_info": {}}]

    def generate_response(self, email_data, category, context=None, revision_feedback=None):
        self.generations.append({"context": context, "revision_feedback": revision_feedback})
        return f"Hi,\n\nDraft {len(self.generations)} for {email_data['sender']} using: {context}"

    def add_signature(self, text):
        return text + "\n\nThanks,\nSupport"


class FakeQA:
    """Returns scripted (approved, score, issues) results in order; repeats the last one."""

    def __init__(self, *results):
        self.results, self.calls = list(results), []

    def quick_check(self, response):
        return {}

    def review(self, original_email, generated_response, category, priority, context=""):
        self.calls.append({"response": generated_response, "context": context})
        approved, score, issues = self.results[min(len(self.calls), len(self.results)) - 1]
        return QAResult(approved=approved, quality_score=score, issues=issues,
                        suggestions=["fix it"] if issues else [], tone_assessment="ok",
                        reasoning="scripted"), None


class FakeDB:
    def __init__(self, accounts):
        self.accounts = accounts

    def should_check_database(self, category, body):
        return category == "billing"

    def get_customer_by_email(self, email):
        return self.accounts.get(email)

    def format_account_context(self, account):
        return f"CUSTOMER ACCOUNT INFORMATION:\n- Customer Name: {account.name}\n- Last Payment: $49.99"


@pytest.fixture
def make_workflow(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the response cache file lives under ./cache

    def _make(category="technical_support", qa=None, accounts=None, max_revisions=0,
              approval_mode="none", **workflow_kwargs):
        responder = FakeResponder()
        monkeypatch.setattr(sw, "EmailClassifierAgent", lambda: FakeClassifier(category))
        monkeypatch.setattr(sw, "ResponseAgent", lambda **kw: responder)
        monkeypatch.setattr(sw, "QAAgent", lambda: qa or FakeQA((True, 9.0, [])))
        monkeypatch.setattr(sw, "get_database_agent", lambda: FakeDB(accounts or {}))
        wf = sw.SupportWorkflow(max_revisions=max_revisions, use_parallel=True, use_cache=True,
                                approval_mode=approval_mode, **workflow_kwargs)
        return wf, responder

    return _make


JOHN = SimpleNamespace(customer_id="CUST-1", name="John Doe")


def billing_email(sender, n="", verified=True):
    return Email(id=f"e{n}", sender=sender, subject="Question about my recent charge",
                 body="Hi, what was the $49.99 charge on my card for, and when is my next billing date? Thanks",
                 sender_verified=verified)


# --- Bug 1: personalized replies must never be cached or served to someone else ---------

def test_billing_reply_with_account_data_is_not_cached(make_workflow):
    wf, _ = make_workflow(category="billing", accounts={"john@example.com": JOHN})
    result = wf.process_email(billing_email("john@example.com"))
    assert result["status"] == "completed_approved"
    assert result["rag_sources"][0]["type"] == "database"
    assert wf.response_cache.get_stats()["total_entries"] == 0


def test_other_customer_never_receives_johns_reply(make_workflow):
    wf, responder = make_workflow(category="billing", accounts={"john@example.com": JOHN,
                                                                "bob@example.com": SimpleNamespace(
                                                                    customer_id="CUST-2", name="Bob Ray")})
    wf.process_email(billing_email("john@example.com", 1))
    bob = wf.process_email(billing_email("bob@example.com", 2))  # same wording as John's email
    assert "john@example.com" not in bob["final_response"]
    assert "Bob Ray" in responder.generations[-1]["context"]


def test_documentation_replies_are_still_cached(make_workflow):
    wf, responder = make_workflow(category="technical_support")
    email = Email(id="t1", sender="a@x.com", subject="Cannot sync", body="My tasks do not sync between devices.")
    wf.process_email(email)
    assert wf.response_cache.get_stats()["total_entries"] == 1
    wf.process_email(Email(id="t2", sender="b@x.com", subject=email.subject, body=email.body))
    assert len(responder.generations) == 1  # second email served from cache


# --- Bug 2: the revision loop must terminate and use QA feedback ----------------------------

def test_revision_uses_feedback_then_is_approved(make_workflow):
    qa = FakeQA((False, 6.0, ["states a price not in the docs"]), (True, 9.0, []))
    wf, responder = make_workflow(qa=qa, max_revisions=1)
    result = wf.process_email(Email(id="r1", sender="a@x.com", subject="Sync", body="Sync is broken"))
    assert result["status"] == "completed_approved"
    assert result["revision_count"] == 1
    assert responder.generations[0]["revision_feedback"] is None
    feedback = responder.generations[1]["revision_feedback"]
    assert "states a price not in the docs" in feedback and "Draft 1" in feedback


@pytest.mark.parametrize("max_revisions", [0, 2])
def test_revisions_stop_at_the_limit(make_workflow, max_revisions):
    qa = FakeQA((False, 5.0, ["wrong"]))  # never approves
    wf, responder = make_workflow(qa=qa, max_revisions=max_revisions)
    result = wf.process_email(Email(id="r2", sender="a@x.com", subject="Sync", body="Sync is broken"))
    # a draft QA never approved is not sent: it waits for a person, whatever the approval mode
    assert result["status"] == "awaiting_approval"
    assert len(responder.generations) == max_revisions + 1


# --- Bug 3: product inquiries are answered from retrieved documentation ---------------------

def test_product_inquiry_retrieves_documentation(make_workflow):
    wf, responder = make_workflow(category="product_inquiry")
    wf.process_email(Email(id="p1", sender="a@x.com", subject="Team plan price",
                           body="How much does the team plan cost?"))
    assert responder.retrievals, "product inquiry skipped retrieval"
    assert len(responder.generations) == 1
    assert responder.generations[0]["context"].startswith("DOC about product_inquiry")


# --- Bug 4 / 5: billing replies see the account; QA sees the same context -------------------

def test_billing_reply_and_qa_both_see_account_context(make_workflow):
    qa = FakeQA((True, 9.0, []))
    wf, responder = make_workflow(category="billing", qa=qa, accounts={"john@example.com": JOHN})
    wf.process_email(billing_email("john@example.com"))
    assert "CUSTOMER ACCOUNT INFORMATION" in responder.generations[0]["context"]
    assert "CUSTOMER ACCOUNT INFORMATION" in qa.calls[0]["context"]


# --- Account data needs an authenticated sender -----------------------------------------------

def test_unauthenticated_sender_gets_no_account_data(make_workflow):
    wf, responder = make_workflow(category="billing", accounts={"john@example.com": JOHN})
    result = wf.process_email(billing_email("john@example.com", verified=False))  # forged From
    assert all(src.get("type") != "database" for src in result["rag_sources"])
    assert "CUSTOMER ACCOUNT INFORMATION" not in responder.generations[0]["context"]

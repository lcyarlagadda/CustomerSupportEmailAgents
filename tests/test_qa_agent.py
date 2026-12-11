"""QA agent: approval follows the score, the reviewer sees the context, and failures fail closed."""

import pytest

import agents.qa_agent as qa_mod
from agents.qa_agent import APPROVAL_THRESHOLD, QAAgent, QAResult

EMAIL = {"sender": "john@example.com", "subject": "Charge", "body": "What was the $49.99 charge for?"}
REPLY = ("Hi John,\n\nThe $49.99 charge on 2026-11-18 is your monthly Pro Plan subscription. "
         "Your next billing date is 2026-12-18.\n\nHope you have a great day!")
CONTEXT = "CUSTOMER ACCOUNT INFORMATION:\n- Current Plan: Pro Plan\n- Price: $49.99/monthly"


@pytest.fixture
def agent():
    return QAAgent(enable_pii_detection=True, enable_toxic_detection=True, enable_topic_validation=False)


def model_says(monkeypatch, **fields):
    seen = {}

    def fake(prompt, response_model, **kw):
        seen["prompt"] = prompt
        base = dict(approved=True, quality_score=9.0, issues=[], suggestions=[], tone_assessment="ok",
                    reasoning="fine")
        return QAResult(**(base | fields))

    monkeypatch.setattr(qa_mod, "get_structured_response", fake)
    return seen


def test_good_grounded_reply_is_approved_and_reviewer_sees_context(agent, monkeypatch):
    seen = model_says(monkeypatch)
    result, _ = agent.review(EMAIL, REPLY, category="billing", context=CONTEXT)
    assert result.approved and result.quality_score >= APPROVAL_THRESHOLD
    assert "Price: $49.99/monthly" in seen["prompt"]


def test_low_score_is_not_approved_even_if_model_says_approved(agent, monkeypatch):
    model_says(monkeypatch, approved=True, quality_score=6.5)
    result, _ = agent.review(EMAIL, REPLY, category="billing", context=CONTEXT)
    assert not result.approved


def test_safety_findings_cap_score_and_block_approval(agent, monkeypatch):
    model_says(monkeypatch, approved=True, quality_score=9.5)
    short = "Call us at 555-123-4567."  # phone number + too short
    result, redacted = agent.review(EMAIL, short, category="billing", context=CONTEXT)
    assert result.quality_score <= 7.0 and not result.approved
    assert redacted and "555-123-4567" not in redacted


def test_qa_model_failure_fails_closed(agent, monkeypatch):
    def boom(*a, **k):
        raise TimeoutError("groq timed out")

    monkeypatch.setattr(qa_mod, "get_structured_response", boom)
    escalation = REPLY + "\nI have escalated this to our billing team."
    result, _ = agent.review(EMAIL, escalation, category="billing", context=CONTEXT)
    assert not result.approved  # previously: auto-approved at 9.0 because it mentions escalation
    assert "needs human review" in result.reasoning


def test_prompt_no_longer_auto_approves_escalations(agent):
    assert "automatically approve" not in agent.quality_prompt
    assert "{context}" in agent.quality_prompt

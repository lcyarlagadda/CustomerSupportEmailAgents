import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from workflows.review_policy import review_reasons, sensitive_topics

SAFE = {
    "qa_approved": True, "qa_score": 9.5, "priority": "medium", "confidence": 0.95,
    "category": "technical_support", "rag_sources": [{"content": "doc"}],
    "draft_response": "Hi,\n\nGo to Settings > Sync and turn on background sync.\n\nThanks",
}


def test_safe_reply_needs_no_review():
    assert review_reasons(SAFE, "risky") == []


@pytest.mark.parametrize("change, reason", [
    ({"qa_score": 8.2}, "below the auto-send bar"),
    ({"rag_sources": [{"type": "database"}]}, "account record"),
    ({"priority": "high"}, "Priority is high"),
    ({"confidence": 0.5}, "unsure of the category"),
    ({"response_redacted": True}, "redacted"),
    ({"draft_response": "I have passed this to our billing team."}, "hands the customer over"),
    ({"rag_sources": []}, "No documentation"),
    ({"qa_approved": False, "qa_score": 6.0}, "QA did not approve"),
])
def test_risky_cases_need_review(change, reason):
    reasons = review_reasons({**SAFE, **change}, "risky")
    assert any(reason in r for r in reasons), reasons


def test_all_mode_reviews_everything_and_none_mode_only_qa_failures():
    assert review_reasons(SAFE, "all")
    assert review_reasons({**SAFE, "priority": "high"}, "none") == []
    assert review_reasons({**SAFE, "qa_approved": False}, "none")


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        review_reasons(SAFE, "sometimes")


def _sample(name):
    path = Path(__file__).resolve().parents[1] / "data" / "test_emails" / name
    data = json.loads(path.read_text(encoding="utf-8"))
    return f"{data['subject']}\n{data['body']}"


@pytest.mark.parametrize("sample, reason", [
    ("011_toxic_language_test.json", "upset"),
    ("012_pii_exposure_risk.json", "sensitive personal data"),
    ("015_potential_phishing.json", "phishing"),
    ("018_data_breach_concern.json", "Security concern"),
    ("019_threat_and_legal.json", "legal action"),
])
def test_sensitive_sample_emails_are_flagged(sample, reason):
    assert any(reason in r for r in sensitive_topics(_sample(sample)))


@pytest.mark.parametrize("sample", ["001_technical_support.json", "002_product_inquiry.json",
                                    "020_clean_but_sensitive.json"])
def test_ordinary_sample_emails_are_not_flagged(sample):
    assert sensitive_topics(_sample(sample)) == []


def test_sensitive_email_needs_review_even_with_a_perfect_draft():
    email = SimpleNamespace(subject="Legal action pending", body="My lawyer will contact you.")
    assert review_reasons({**SAFE, "email": email}, "risky") == ["Customer mentions legal action"]

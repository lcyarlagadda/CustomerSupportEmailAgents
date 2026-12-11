"""Which replies a person must approve before they are sent.

Approval modes:

* ``all``   - every reply waits for a person (good while the system is new).
* ``risky`` - (default) replies go out on their own only when nothing below applies.
* ``none``  - only replies QA did not approve wait for a person; everything else is sent.

A reply QA did not approve is never sent automatically, whatever the mode: a person either
fixes it, asks for a rewrite, or takes the email over.
"""

import re
from typing import List, Mapping

APPROVAL_MODES = ("all", "risky", "none")

# Below this QA score a reply is sent only after a person has read it (QA approves at 8.0).
AUTO_SEND_MIN_SCORE = 9.0
# Below this classifier confidence the category, and therefore the prompt, may be wrong.
MIN_CLASSIFIER_CONFIDENCE = 0.7

# Wording that hands the conversation to a person. Someone must actually pick it up,
# so these replies are worth a human look before the customer is told so.
HANDOFF_PHRASES = (
    "passed to our", "passed the question to", "passed to the", "billing team",
    "technical team", "product team", "escalat",
)


# Topics where a wrong or careless automated answer is costly, whatever QA thinks of the draft.
# They are matched on the customer's email, not on the model's output.
SENSITIVE_TOPICS = (
    ("Customer mentions legal action",
     re.compile(r"\b(lawyer|attorney|lawsuit|legal action|sue (you|your)|small claims|court)\b", re.I)),
    ("Security concern (breach, unauthorised access or how data is protected)",
     re.compile(r"\b(breach(es|ed)?(?! of contract)|hacked|compromised|unauthori[sz]ed|someone (else )?(logged|accessed)|"
                r"data security|security (questionnaire|review|audit)|encrypt(ed|ion)?)\b", re.I)),
    ("Data protection request (GDPR/CCPA, deleting data or the account)",
     re.compile(r"\b(gdpr|ccpa|right to be forgotten|delete (all )?my (data|account|information)|data deletion)\b", re.I)),
    ("Refund, dispute, chargeback or cancellation",
     re.compile(r"\b(refund|chargeback|dispute|charged twice|double[- ]charged|cancel(l?ing|l?ation)?\b.{0,20}\b(subscription|account|plan))", re.I)),
    ("Email asks for passwords, card numbers or similar (possible phishing)",
     re.compile(r"\b(provide|send|confirm|verify)\b[\s\S]{0,80}?\b(password|credit card|card number|social security|ssn)\b", re.I)),
)
SENSITIVE_DATA = re.compile(r"\b\d{3}-\d{2}-\d{4}\b|\b(?:\d[ -]?){13,16}\b")  # SSN, card number
ANGRY_WORDS = re.compile(r"\b(useless|incompetent|unacceptable|ridiculous|furious|worst|garbage|scam)\b", re.I)


def _customer_text(state: Mapping) -> str:
    email = state.get("email")
    return f"{getattr(email, 'subject', '')}\n{getattr(email, 'body', '')}" if email is not None else ""


def sensitive_topics(text: str) -> List[str]:
    """Reasons a person should handle this email, judged from the customer's own words."""
    reasons = [label for label, pattern in SENSITIVE_TOPICS if pattern.search(text)]
    if SENSITIVE_DATA.search(text):
        reasons.append("Customer sent sensitive personal data (SSN or card number)")
    letters = [c for c in text if c.isalpha()]
    shouting = len(letters) >= 40 and sum(c.isupper() for c in letters) / len(letters) > 0.5
    if shouting or len(ANGRY_WORDS.findall(text)) >= 2:
        reasons.append("Customer is upset: check the tone before it goes out")
    return reasons


def review_reasons(state: Mapping, mode: str = "risky") -> List[str]:
    """Return why this draft needs a person. An empty list means it may be sent as is."""
    if mode not in APPROVAL_MODES:
        raise ValueError(f"approval mode must be one of {APPROVAL_MODES}, got {mode!r}")

    reasons: List[str] = []

    if state.get("status") == "requires_manual_review":
        reasons.append(state.get("error_message") or "Blocked by safety checks")
    elif not state.get("qa_approved", False):
        score = state.get("qa_score", 0) or 0
        reasons.append(f"QA did not approve this draft (score {score:.1f}/10)")

    if mode == "all":
        return reasons or ["Approval mode is 'all': every reply is reviewed"]
    if mode == "none":
        return reasons

    # mode == "risky"
    if state.get("qa_approved") and (state.get("qa_score") or 0) < AUTO_SEND_MIN_SCORE:
        reasons.append(f"QA score {state.get('qa_score', 0):.1f} is below the auto-send bar of {AUTO_SEND_MIN_SCORE}")

    if any(isinstance(s, dict) and s.get("type") == "database" for s in state.get("rag_sources") or []):
        reasons.append("Reply quotes the customer's account record")

    if (state.get("priority") or "").lower() in ("high", "urgent", "critical"):
        reasons.append(f"Priority is {state.get('priority')}")

    confidence = state.get("confidence")
    if confidence is not None and confidence < MIN_CLASSIFIER_CONFIDENCE:
        reasons.append(f"Classifier is unsure of the category ({confidence:.0%})")

    if state.get("response_redacted"):
        reasons.append("Personal data was redacted from the draft")

    draft = (state.get("draft_response") or "").lower()
    if any(p in draft for p in HANDOFF_PHRASES):
        reasons.append("Reply hands the customer over to a team")

    reasons.extend(sensitive_topics(_customer_text(state)))

    if not state.get("rag_sources") and state.get("category") in ("technical_support", "product_inquiry", "billing"):
        reasons.append("No documentation or account record was found to answer from")

    return reasons

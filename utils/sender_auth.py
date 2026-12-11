"""Decide whether an email really comes from the address in its From header.

Account data is looked up by the sender's address, so a forged From header would let anyone
read another customer's billing details. Gmail checks SPF, DKIM and DMARC on arrival and
records the outcome in an ``Authentication-Results`` header; this module reads that header.

Only the topmost ``Authentication-Results`` header written by the receiving server is trusted.
Headers lower down were present before the message reached Gmail and can be forged by the
sender.
"""

import re
from typing import Dict, Iterable, List, Optional

TRUSTED_AUTHSERV_IDS = ("mx.google.com",)

_RESULT = re.compile(r"\b(dmarc|dkim|spf)\s*=\s*(\w+)([^;]*)", re.IGNORECASE)
_PROP = re.compile(r"\b(header\.from|header\.d|header\.i|smtp\.mailfrom)\s*=\s*([^\s;()]+)", re.IGNORECASE)


def _domain(value: str) -> str:
    value = value.strip().strip("<>\"'").lower()
    return value.rsplit("@", 1)[-1]


def _aligned(signer: str, sender_domain: str) -> bool:
    """Relaxed DMARC alignment: same organisational domain (subdomains allowed)."""
    signer = _domain(signer)
    return bool(signer) and (
        signer == sender_domain
        or sender_domain.endswith("." + signer)
        or signer.endswith("." + sender_domain)
    )


def _trusted_results(headers: Iterable[Dict[str, str]],
                     authserv_ids: Iterable[str]) -> Optional[str]:
    for header in headers:
        if header.get("name", "").lower() != "authentication-results":
            continue
        value = header.get("value", "")
        authserv_id = value.split(";", 1)[0].strip().lower()
        if authserv_id in authserv_ids:
            return value
        # The topmost one was not written by our server: do not look further down.
        return None
    return None


def is_sender_authenticated(headers: List[Dict[str, str]], sender: str,
                            authserv_ids: Iterable[str] = TRUSTED_AUTHSERV_IDS) -> bool:
    """True if DMARC passed, or DKIM/SPF passed for a domain aligned with the From address."""
    if not sender or "@" not in sender:
        return False
    results = _trusted_results(headers, tuple(a.lower() for a in authserv_ids))
    if not results:
        return False

    sender_domain = _domain(sender)
    for method, outcome, props in _RESULT.findall(results):
        if outcome.lower() != "pass":
            continue
        values = {k.lower(): v for k, v in _PROP.findall(props)}
        method = method.lower()
        if method == "dmarc":
            if _aligned(values.get("header.from", sender_domain), sender_domain):
                return True
        elif method == "dkim":
            signer = values.get("header.d") or values.get("header.i", "")
            if _aligned(signer, sender_domain):
                return True
        elif method == "spf":
            if _aligned(values.get("smtp.mailfrom", ""), sender_domain):
                return True
    return False

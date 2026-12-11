from types import SimpleNamespace

import pytest

from utils.sent_ledger import (ALREADY_SENT, FAILED, IN_DOUBT, SENT, SentLedger, deliver_reply)


class Handler:
    def __init__(self, result="reply-1"):
        self.result = result
        self.sent = []

    def send_reply(self, email, reply_body):
        self.sent.append(email.id)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


EMAIL = SimpleNamespace(id="m1", thread_id="t1")


@pytest.fixture
def ledger(tmp_path):
    led = SentLedger(str(tmp_path / "ledger.sqlite3"))
    yield led
    led.close()


def test_sends_once_and_survives_a_restart(tmp_path):
    path = str(tmp_path / "ledger.sqlite3")
    handler = Handler()
    first = SentLedger(path)
    assert deliver_reply(handler, first, EMAIL, "hi") == SENT
    first.close()

    restarted = SentLedger(path)  # e.g. the process stopped before mark_as_read
    assert deliver_reply(handler, restarted, EMAIL, "hi") == ALREADY_SENT
    assert handler.sent == ["m1"]
    restarted.close()


def test_rejected_send_can_be_retried(ledger):
    assert deliver_reply(Handler(result=None), ledger, EMAIL, "hi") == FAILED
    assert ledger.status("m1") is None
    assert deliver_reply(Handler(), ledger, EMAIL, "hi") == SENT


def test_interrupted_send_is_never_repeated(ledger):
    handler = Handler(result=TimeoutError("connection dropped after upload"))
    assert deliver_reply(handler, ledger, EMAIL, "hi") == IN_DOUBT
    ok = Handler()
    assert deliver_reply(ok, ledger, EMAIL, "hi") == IN_DOUBT
    assert ok.sent == []


def test_only_one_claim_wins(ledger):
    assert ledger.claim("m2")
    assert not ledger.claim("m2")

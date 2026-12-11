from utils.sender_auth import is_sender_authenticated


def ar(value):
    return {"name": "Authentication-Results", "value": value}


GMAIL_PASS = ar(
    "mx.google.com;\r\n       dkim=pass header.i=@example.com header.s=s1 header.b=abc;\r\n"
    "       spf=pass (google.com: domain of john@example.com designates 1.2.3.4 as permitted sender)"
    " smtp.mailfrom=john@example.com;\r\n       dmarc=pass (p=REJECT sp=REJECT dis=NONE) header.from=example.com"
)


def test_dmarc_pass_is_authenticated():
    assert is_sender_authenticated([GMAIL_PASS], "john@example.com")


def test_pass_for_another_domain_is_not_enough():
    # attacker signs with their own domain but puts the victim in From
    forged = ar("mx.google.com; dkim=pass header.i=@evil.test; spf=pass smtp.mailfrom=x@evil.test;"
                " dmarc=fail header.from=example.com")
    assert not is_sender_authenticated([forged], "john@example.com")


def test_aligned_dkim_without_dmarc_record():
    h = ar("mx.google.com; dkim=pass header.i=@mail.example.com; spf=neutral; dmarc=none")
    assert is_sender_authenticated([h], "john@example.com")


def test_failures_are_not_authenticated():
    h = ar("mx.google.com; dkim=fail header.i=@example.com; spf=softfail smtp.mailfrom=example.com;"
           " dmarc=fail header.from=example.com")
    assert not is_sender_authenticated([h], "john@example.com")


def test_missing_header_is_not_authenticated():
    assert not is_sender_authenticated([{"name": "From", "value": "john@example.com"}], "john@example.com")


def test_header_written_by_the_sender_is_ignored():
    # A sender can include their own Authentication-Results; only the topmost one,
    # added by Gmail on arrival, counts.
    gmail_fail = ar("mx.google.com; dkim=none; spf=fail smtp.mailfrom=example.com; dmarc=fail header.from=example.com")
    planted = ar("mx.google.com; dmarc=pass header.from=example.com")
    assert not is_sender_authenticated([gmail_fail, planted], "john@example.com")

    other_server_on_top = ar("attacker.test; dmarc=pass header.from=example.com")
    assert not is_sender_authenticated([other_server_on_top, GMAIL_PASS], "john@example.com")

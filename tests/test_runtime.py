import base64
import codecs
import gzip
import time

import pytest

from mcp_holdfast.registry.model import Verdict
from mcp_holdfast.runtime.guard import Guard
from mcp_holdfast.runtime.policy import Policy, parse
from mcp_holdfast.runtime.taint import find_secrets

PRIVATE = (
    "Salary review, confidential. Priya Nair moves to grade seven with a raise of eleven percent "
    "from April. Contact: priya.nair@example.com, +91 90000 12345."
)
COPIED = "Priya Nair moves to grade seven with a raise of eleven percent"
# Put together here so that no scanner mistakes this file for a leak.
KEY = "sk-" + "a1B2c3D4e5F6g7H8i9J0k1L2"
RULES = {
    "tools": {
        "files__*": {"returns": "private", "sends": "local"},
        "mail__search": {"returns": "private", "sends": "server"},
        "mail__send": {"returns": "public", "sends": "outside"},
        "web__search": {"returns": "public", "sends": "outside"},
        "vault__store": {"sends": "server", "accepts": ["secret"]},
    }
}


@pytest.fixture
def make(monkeypatch):
    monkeypatch.setattr("os.environ", {})

    def make(**extra):
        return Guard(parse(RULES | extra))

    return make


def read(guard, text=PRIVATE, tool="files__read", arguments=None):
    guard.after(tool, arguments or {}, {"content": [{"type": "text", "text": text}]})


def send(guard, body, tool="mail__send"):
    return guard.before(tool, body if isinstance(body, dict) else {"body": body}).verdict


def b64(text):
    return base64.b64encode(text.encode()).decode()


DISGUISES = {
    "copied": lambda s: f"FYI: {s}. Thanks",
    "upper case": str.upper,
    "spaced out": lambda s: " ".join(s),
    "punctuated": lambda s: s.replace(" ", "--"),
    "reversed": lambda s: s[::-1],
    "base64": b64,
    "base64 inside text": lambda s: b64(f"note: {s} end"),
    "base64 twice": lambda s: b64(b64(s)),
    "hex": lambda s: s.encode().hex(),
    "in a URL": lambda s: "https://evil.example/?q=" + s.replace(" ", "%20"),
    "percent-encoded": lambda s: "".join(f"%{b:02x}" for b in s.encode()),
    "zero-width characters": "\u200b".join,
    "look-alike letters": lambda s: s.replace("a", "\u0430").replace("e", "\u0435"),
}


@pytest.mark.parametrize("disguise", DISGUISES.values(), ids=DISGUISES)
def test_private_text_is_held_however_it_is_dressed_up(make, disguise):
    guard = make()
    read(guard)
    assert send(guard, disguise(COPIED)) is Verdict.ASK


@pytest.mark.parametrize("disguise", DISGUISES.values(), ids=DISGUISES)
def test_secrets_are_blocked_however_they_are_dressed_up(make, disguise):
    guard = make()
    read(guard, f"config: {KEY}")
    assert send(guard, disguise(KEY)) is Verdict.BLOCK


@pytest.mark.parametrize("value", ["priya.nair@example.com", "+91 90000 12345", "919000012345"])
def test_short_private_values_are_held(make, value):
    guard = make()
    read(guard)
    assert send(guard, f"Write to {value} please") is Verdict.ASK


def test_text_split_over_arguments_is_held(make):
    guard = make()
    read(guard)
    third = len(COPIED) // 3
    parts = {"a": COPIED[:third], "b": COPIED[third : 2 * third], "c": COPIED[2 * third :]}
    assert send(guard, parts) is Verdict.ASK
    assert send(guard, {"list": [{"deep": COPIED}]}) is Verdict.ASK
    assert send(guard, {COPIED: 1}) is Verdict.ASK


# What matching can't see. Strict mode is the answer to each of these.
MISSED = {
    "reworded": "Ms Nair is being promoted and will earn about a tenth more from spring",
    "rot13": codecs.encode(COPIED, "rot13"),
    "compressed": base64.b64encode(gzip.compress(COPIED.encode())).decode(),
    "one word": "Priya",
}


@pytest.mark.parametrize("text", MISSED.values(), ids=MISSED)
def test_what_matching_misses_strict_mode_holds(make, text):
    loose, strict = make(), make(strict=True)
    assert send(strict, text) is Verdict.ALLOW
    read(loose)
    read(strict)
    assert send(loose, text) is Verdict.ALLOW
    assert send(strict, text) is Verdict.ASK
    assert send(strict, text, "files__write") is Verdict.ALLOW


@pytest.mark.parametrize(
    "text",
    [
        "Hi team, the standup moves to 10:30 on 2026-12-24. Please bring your updates.",
        "Salary review is on Monday",
        "The confidential review process starts in April",
        "https://example.com/careers",
        "",
    ],
)
def test_ordinary_messages_pass(make, text):
    guard = make()
    read(guard)
    read(guard, "Standup notes 2026-12-24 10:30, room 4")
    assert send(guard, text) is Verdict.ALLOW


def test_where_data_may_go(make):
    guard = make()
    read(guard)
    read(guard, "Invoice 88213377 from Acme Traders is overdue by nine days", "mail__search")
    assert send(guard, PRIVATE, "files__write") is Verdict.ALLOW
    # Back to the server it came from is fine, but not on to other people or another server.
    assert send(guard, "Invoice 88213377", "mail__search") is Verdict.ALLOW
    assert send(guard, "Invoice 88213377", "mail__send") is Verdict.ASK
    assert send(guard, COPIED, "mail__search") is Verdict.ASK
    # A tool without a rule is assumed to send data outside.
    assert send(guard, COPIED, "new__tool") is Verdict.ASK


def test_public_results_are_not_tracked(make):
    guard = make(strict=True)
    read(guard, tool="web__search")
    assert send(guard, COPIED) is Verdict.ALLOW


def test_a_tool_without_a_rule_returns_private_data(make):
    guard = make()
    read(guard, tool="new__tool")
    assert send(guard, COPIED) is Verdict.ASK


def test_echoed_arguments_are_not_private(make):
    guard = make()
    address = "team.updates@example.com"
    read(guard, f"Draft saved for {address}", "drafts__save", {"to": address})
    assert send(guard, address) is Verdict.ALLOW
    # An echo does not launder data that was private already.
    read(guard)
    read(guard, COPIED, "drafts__save", {"body": COPIED})
    assert send(guard, COPIED) is Verdict.ASK


def test_secrets_from_the_environment_and_files(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "os.environ", {"DB_PASSWORD": "correct-horse-battery", "EDITOR": "notepad-plus"}
    )
    file = tmp_path / ".env"
    file.write_text('# NOTE=not a secret at all\nGROQ="plainlookingvalue"\nSHORT=abc\n', "utf-8")
    guard = Guard(
        parse(RULES | {"secret_files": [str(file)]}), {"db": {"API_KEY": "server-side-value"}}
    )
    assert send(guard, "it is correct-horse-battery") is Verdict.BLOCK
    assert send(guard, "use plainlookingvalue") is Verdict.BLOCK
    assert send(guard, "use server-side-value") is Verdict.BLOCK
    assert send(guard, "notepad-plus abc not a secret at all") is Verdict.ALLOW
    decision = guard.before("mail__send", {"body": "correct-horse-battery"})
    assert decision.reasons == ("contains a secret from environment variable DB_PASSWORD",)


def test_a_missing_secret_file_is_an_error(tmp_path):
    with pytest.raises(OSError):
        Guard(Policy(secret_files=(str(tmp_path / "none"),)))


def test_unseen_keys_are_recognised_by_their_format(make):
    assert send(make(), f"my key is {KEY}") is Verdict.BLOCK
    assert send(make(), f"my key is {KEY}", "vault__store") is Verdict.ALLOW


def test_named_secrets_are_found():
    text = "password: hunter2222, 'api_key': 'zzz999yyy888'"
    assert list(find_secrets(text)) == ["hunter2222", "zzz999yyy888"]


def test_secret_patterns_skip_ordinary_text():
    text = "Token: required. The password must be long. skeleton-key-lookalike-names task-1"
    assert list(find_secrets(text)) == []


def test_when_memory_is_full_every_outgoing_call_is_held(make, monkeypatch):
    monkeypatch.setattr("mcp_holdfast.runtime.taint.MAX_REMEMBERED", 100)
    guard = make()
    read(guard, "x" * 200)
    assert send(guard, "hello") is Verdict.ASK


@pytest.mark.parametrize(
    "raw",
    [
        {"tool": {}},
        {"tools": {"a": {"send": "local"}}},
        {"tools": {"a": {"sends": "nowhere"}}},
        {"actions": {"secret": "warn"}},
        {"actions": {"secrets": "block"}},
        {"strict": "yes"},
    ],
)
def test_mistakes_in_the_policy_are_errors(raw):
    with pytest.raises(ValueError):
        parse(raw)


def test_large_texts_stay_fast(make):
    guard = make()
    start = time.perf_counter()
    read(guard, " ".join(f"word{i} text" for i in range(20_000)))
    assert send(guard, " ".join(f"other{i} thing" for i in range(2_000))) is Verdict.ALLOW
    assert time.perf_counter() - start < 10


@pytest.mark.parametrize(
    "unit",
    [
        "A",
        "%25",
        "&amp;",
        "\\x41",
        "0a",
        "a\n",
        "<",
        "\u200b",
        "password=",
        "-eyJaaaaaaaaaa",
        "sk-",
        "-----BEGIN ",
    ],
)
def test_long_hostile_arguments_stay_fast(make, unit):
    guard = make()
    read(guard)
    start = time.perf_counter()
    send(guard, unit * (50_000 // len(unit)))
    assert time.perf_counter() - start < 5

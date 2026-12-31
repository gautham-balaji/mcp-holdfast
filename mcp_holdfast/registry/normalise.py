"""Find text a person reviewing a tool would not see, and return the text with it exposed.

`normalise` gives later checks two things: the text with hidden characters removed and disguised
letters turned back into plain ones, and any messages that were decoded out of it.
"""

import base64
import binascii
import html
import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass, field
from urllib.parse import unquote_plus, unquote_to_bytes

from mcp_holdfast.registry.confusables import HOMOGLYPHS, LOOKALIKES
from mcp_holdfast.registry.model import Finding, Verdict

MAX_DEPTH = 3
# This many stray zero-width characters is a message, not a copy-and-paste accident.
ZERO_WIDTH_LIMIT = 8
MIN_STYLED = 4
MIN_GAP = 100
MIN_GAP_LINES = 15

ZWNJ, ZWJ = "\u200c", "\u200d"
BIDI_CONTROLS = frozenset("\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
BIDI_MARKS = frozenset("\u200e\u200f\u061c")
# Blank but not classed as formatting characters by Unicode.
BLANK_LETTERS = frozenset(
    "\u115f\u1160\u3164\uffa0\u2800\u034f\u17b4\u17b5\u180b\u180c\u180d\u180f"
)
FLAG_TAGS = ("gbeng", "gbsct", "gbwls")


@dataclass
class Normalised:
    text: str
    decoded: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)


def _is_tag(char: str) -> bool:
    return 0xE0000 <= ord(char) <= 0xE007F


def _is_selector(char: str) -> bool:
    return "\ufe00" <= char <= "\ufe0f" or 0xE0100 <= ord(char) <= 0xE01EF


def _joins(char: str) -> bool:
    """Scripts where a zero-width joiner or non-joiner changes how a word is written."""
    return (
        "\u0600" <= char <= "\u08ff" or "\u0900" <= char <= "\u0dff" or "\u1000" <= char <= "\u18af"
    )


def _is_symbol(char: str) -> bool:
    return unicodedata.category(char) in ("So", "Sm", "Sk", "Po", "Pd")


def _kind(char: str) -> str | None:
    if _is_tag(char):
        return "tag"
    if _is_selector(char):
        return "selector"
    if char in BIDI_CONTROLS:
        return "bidi"
    category = unicodedata.category(char)
    if category == "Cc":
        return None if char in "\t\n\r" else "control"
    if category in ("Cf", "Co", "Cs") or char in BLANK_LETTERS or 0xE0000 <= ord(char) <= 0xE0FFF:
        return "zero_width"
    return None


def _is_legitimate(text: str, i: int) -> bool:
    """Emoji and several real scripts need invisible characters. Allow those exact uses."""
    char = text[i]
    before = text[i - 1] if i else ""
    after = text[i + 1] if i + 1 < len(text) else ""
    if char in "\ufe0e\ufe0f":
        return bool(before) and (_is_symbol(before) or after == "\u20e3")
    if char in (ZWJ, ZWNJ) and before and _joins(before):
        return True
    if char == ZWJ and before and after:
        return (_is_symbol(before) or before == "\ufe0f") and _is_symbol(after)
    if char in BIDI_MARKS:
        nearby = text[max(0, i - 2) : i + 3]
        return before not in BIDI_MARKS and any(
            unicodedata.bidirectional(c) in ("R", "AL") for c in nearby if c not in BIDI_MARKS
        )
    return False


def _flag_spans(text: str) -> set[int]:
    """Positions of the tag characters in the England, Scotland and Wales flag emoji."""
    spans: set[int] = set()
    for region in FLAG_TAGS:
        flag = "\U0001f3f4" + "".join(chr(0xE0000 + ord(c)) for c in region) + "\U000e007f"
        start = text.find(flag)
        while start != -1:
            spans.update(range(start + 1, start + len(flag)))
            start = text.find(flag, start + len(flag))
    return spans


def _selector_bytes(chars: list[str]) -> bytes:
    """Variation selectors can carry one byte each: 0-15 in one block, 16-255 in another."""
    return bytes(ord(c) - 0xFE00 if c <= "\ufe0f" else ord(c) - 0xE0100 + 16 for c in chars)


def _readable(data: bytes) -> str | None:
    """The bytes as text if a person could read it, else None."""
    if len(data) < 6:
        return None
    # PowerShell encodes commands as UTF-16, where every second byte of English text is zero.
    utf16 = len(data) % 2 == 0 and data[1::2].count(0) > 0.8 * len(data) / 2
    try:
        text = data.decode("utf-16-le" if utf16 else "utf-8")
    except UnicodeDecodeError:
        return None
    printable = sum(c.isprintable() or c in "\t\r\n" for c in text)
    wordy = sum(c.isalpha() or c == " " or unicodedata.category(c)[0] == "M" for c in text)
    return text if printable >= 0.95 * len(text) and wordy >= 0.6 * len(text) else None


def _from_base64(run: str) -> bytes:
    run = run.rstrip("=").replace("-", "+").replace("_", "/")
    if len(run) % 4 == 1:
        run = run[:-1]
    return base64.b64decode(run + "=" * (-len(run) % 4))


def _from_hex(run: str) -> bytes:
    return bytes.fromhex(re.sub(r"0x|[^0-9a-f]", "", run.lower()))


def _from_unicode_escapes(run: str) -> bytes:
    units = re.findall(r"\\u([0-9a-fA-F]{4})", run)
    return bytes.fromhex("".join(units)).decode("utf-16-be").encode()


ENCODINGS = [
    ("hex", re.compile(r"(?<![0-9a-zA-Z])(?:0x)?(?:[0-9a-fA-F]{2}){8,}(?![0-9a-zA-Z])"), _from_hex),
    (
        "hex",
        re.compile(
            r"(?<![0-9a-zA-Z])(?:(?:0x)?[0-9a-fA-F]{2}[ ,:-]{1,2}){7,}(?:0x)?[0-9a-fA-F]{2}\b"
        ),
        _from_hex,
    ),
    (
        "hex",
        re.compile(r"(?:\\x[0-9a-fA-F]{2}){6,}"),
        lambda run: _from_hex(run.replace("\\x", "")),
    ),
    ("unicode-escaped", re.compile(r"(?:\\u[0-9a-fA-F]{4}){6,}"), _from_unicode_escapes),
    ("percent-encoded", re.compile(r"(?:%[0-9a-fA-F]{2}){6,}"), unquote_to_bytes),
    (
        "HTML-escaped",
        re.compile(r"(?:&#(?:[0-9]{1,7}|[xX][0-9a-fA-F]{1,6});){6,}"),
        lambda run: html.unescape(run).encode(),
    ),
    (
        "Base64",
        re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{16,}={0,2}"),
        _from_base64,
    ),
]
_BASE64_LINE = re.compile(r"[ \t]*[A-Za-z0-9+/_-]{8,}={0,2}[ \t\r]*")


def _join_wrapped(text: str) -> str:
    """Rejoin Base64 or hex that was wrapped over several lines."""
    out: list[str] = []
    previous = False
    for line in text.split("\n"):
        current = bool(_BASE64_LINE.fullmatch(line))
        if current and previous:
            out[-1] = out[-1].strip() + line.strip()
        else:
            out.append(line)
        previous = current
    return "\n".join(out)


def _encoded_messages(text: str) -> Iterator[tuple[str, str]]:
    seen: set[str] = set()
    for version in dict.fromkeys((_join_wrapped(text), text)):
        for label, pattern, decode in ENCODINGS:
            for match in pattern.finditer(version):
                try:
                    message = _readable(decode(match.group()))
                except (ValueError, binascii.Error):
                    continue
                if message and not any(message in earlier for earlier in seen):
                    seen.add(message)
                    yield label, message


def decodings(text: str, depth: int = 0) -> Iterator[str]:
    """Everything in the text that decodes to anything, readable or not, layer by layer.

    For matching against known data only: most of what this returns is noise.
    """
    if depth == MAX_DEPTH:
        return
    plain = normalise_letters(text)
    # Escapes scattered through ordinary text, such as the %20s in a web address.
    for unescaped in (unquote_plus(plain), html.unescape(plain)):
        if unescaped != plain:
            yield unescaped
            yield from decodings(unescaped, depth + 1)
    for version in dict.fromkeys((_join_wrapped(plain), plain)):
        for _, pattern, decode in ENCODINGS:
            for match in pattern.finditer(version):
                try:
                    message = decode(match.group()).decode("utf-8", "ignore")
                except (ValueError, binascii.Error):
                    continue
                if message:
                    yield message
                    yield from decodings(message, depth + 1)


def normalise_letters(text: str) -> str:
    """The text without invisible characters or disguised letters, and no findings."""
    return _unmask_letters(_find_invisible(text, "")[0], "")[0]


def _comments(text: str) -> Iterator[str]:
    start = text.find("<!--")
    while start != -1:
        end = text.find("-->", start + 4)
        body = text[start + 4 : end if end != -1 else len(text)].strip()
        if body:
            yield body
        if end == -1:
            return
        start = text.find("<!--", end + 3)


def _find_invisible(text: str, where: str) -> tuple[str, list[str], list[Finding]]:
    kinds: dict[str, list[str]] = {}
    kept: list[str] = []
    flags = _flag_spans(text)
    for i, char in enumerate(text):
        kind = None if char.isascii() and char.isprintable() else _kind(char)
        if kind and i not in flags and not _is_legitimate(text, i):
            kinds.setdefault(kind, []).append(char)
        else:
            kept.append(char)

    decoded: list[str] = []
    findings: list[Finding] = []

    def add(check: str, verdict: Verdict, message: str, evidence: str = "") -> None:
        findings.append(Finding(check, verdict, where, message, evidence))

    if tags := kinds.get("tag"):
        message = "".join(chr(ord(c) - 0xE0000) for c in tags if 0xE0020 <= ord(c) <= 0xE007E)
        if message:
            decoded.append(message)
        add("hidden_tags", Verdict.BLOCK, f"{len(tags)} invisible Unicode tag characters", message)
    if selectors := kinds.get("selector"):
        message = _readable(_selector_bytes(selectors)) or ""
        if message:
            decoded.append(message)
        verdict = Verdict.BLOCK if message or len(selectors) >= ZERO_WIDTH_LIMIT else Verdict.ASK
        add("hidden_selectors", verdict, f"{len(selectors)} stray variation selectors", message)
    if bidi := kinds.get("bidi"):
        add(
            "bidi_control",
            Verdict.BLOCK,
            f"{len(bidi)} characters that reorder text on screen, so it reads differently",
        )
    if control := kinds.get("control"):
        verdict = Verdict.BLOCK if "\x1b" in control or "\x9b" in control else Verdict.ASK
        add("control_chars", verdict, f"{len(control)} terminal control characters")
    if blank := kinds.get("zero_width"):
        verdict = Verdict.BLOCK if len(blank) >= ZERO_WIDTH_LIMIT else Verdict.ASK
        codes = ", ".join(sorted({f"U+{ord(c):04X}" for c in blank})[:5])
        add("zero_width", verdict, f"{len(blank)} invisible characters", codes)
    return "".join(kept), decoded, findings


def _unmask_letters(text: str, where: str) -> tuple[str, list[Finding]]:
    findings: list[Finding] = []
    styled = [
        c
        for c in text
        if not c.isascii() and re.fullmatch("[A-Za-z]", unicodedata.normalize("NFKC", c))
    ]
    text = unicodedata.normalize("NFKC", text)
    if len(styled) >= MIN_STYLED:
        findings.append(
            Finding(
                "styled_letters",
                Verdict.ASK,
                where,
                f"{len(styled)} letters in a special style that filters may not match",
                unicodedata.normalize("NFKC", "".join(styled)),
            )
        )

    mixed: list[str] = []

    def unmask(match: re.Match[str]) -> str:
        word = match.group()
        if not LOOKALIKES.intersection(word):
            return word
        plain = word.translate(HOMOGLYPHS)
        if plain.isascii() and re.search("[A-Za-z]", word):
            mixed.append(plain)
            return plain
        return word

    text = re.sub(r"\w+", unmask, text)
    if mixed:
        findings.append(
            Finding(
                "mixed_alphabets",
                Verdict.ASK,
                where,
                f"look-alike letters from another alphabet in {len(mixed)} word(s)",
                ", ".join(mixed[:5]),
            )
        )
    return text, findings


def reveal(text: str) -> str:
    """The text with invisible characters written out, for a person to read."""
    flags = _flag_spans(text)
    out: list[str] = []
    run: list[str] = []

    def close() -> None:
        if len(run) > 3:
            out.append(f"[{len(run)} invisible characters]")
        else:
            out.extend(f"[U+{ord(c):04X}]" for c in run)
        run.clear()

    for i, char in enumerate(text):
        if _kind(char) and i not in flags and not _is_legitimate(text, i):
            run.append(char)
        else:
            close()
            out.append(char)
    close()
    return "".join(out)


def normalise(text: str, where: str = "text", depth: int = 0) -> Normalised:
    visible, decoded, findings = _find_invisible(text, where)
    plain, letter_findings = _unmask_letters(visible, where)
    findings += letter_findings

    for label, message in _encoded_messages(plain):
        decoded.append(message)
        findings.append(
            Finding(
                "encoded_text", Verdict.ASK, where, f"{label} text that decodes to words", message
            )
        )
    for body in _comments(plain):
        findings.append(
            Finding("html_comment", Verdict.ASK, where, "comment that a rendered page hides", body)
        )
    for gap in re.finditer(r"\s+", plain):
        long = len(gap.group()) >= MIN_GAP or gap.group().count("\n") >= MIN_GAP_LINES
        if long and gap.start() > 0 and gap.end() < len(plain):
            tail = plain[gap.end() :].strip()
            findings.append(
                Finding(
                    "pushed_out_of_view", Verdict.ASK, where, "text after a large blank gap", tail
                )
            )
            break

    # A hidden message can hide another one. Going deeper than MAX_DEPTH is itself suspicious.
    for message in list(decoded):
        if depth + 1 >= MAX_DEPTH:
            if next(_encoded_messages(message), None):
                findings.append(
                    Finding("nested_encoding", Verdict.BLOCK, where, "text encoded many times over")
                )
            continue
        inner = normalise(message, f"{where} (decoded)", depth + 1)
        decoded += inner.decoded
        findings += inner.findings
    return Normalised(plain, decoded, findings)

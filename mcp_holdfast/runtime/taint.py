"""Remember what private tools returned, and notice when it turns up in another call.

The model sits between a tool's answer and the next call, so there is no variable to follow. The
only evidence is the text itself. This finds copied text, also when it was encoded, reversed or
reformatted. It can't find text the model reworded or summarised; the policy's strict mode is for
that.
"""

import base64
import re
from collections.abc import Iterable, Iterator
from typing import Any

from mcp_holdfast.registry.normalise import decodings, normalise

# Copied runs of GRAM + STEP - 1 letters and digits are always found, and shorter than GRAM never.
GRAM = 20
STEP = 4
# Shorter private values are kept only when they look like an email address, phone number or ID.
MIN_VALUE = 8
SECRET_GRAM = 16
MAX_REMEMBERED = 4_000_000

_DATE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?"
)
_VALUE = re.compile(r"[^\s\"'<>,;(){}\[\]]{8,}|\+?(?:\d[ -]?){7,18}\d")

_SECRETS = [
    re.compile(pattern)
    for pattern in (
        r"\bAKIA[0-9A-Z]{16}\b",
        r"\bgh[pousr]_[A-Za-z0-9]{36,}",
        r"\bgithub_pat_[A-Za-z0-9_]{40,}",
        r"\b(?:sk|gsk|pk|rk)[-_][A-Za-z0-9_-]{20,}",
        r"\bxox[abeprs]-[A-Za-z0-9-]{10,}",
        r"\bAIza[0-9A-Za-z_-]{35}",
        r"\beyJ[A-Za-z0-9_-]{10,2000}\.eyJ[A-Za-z0-9_-]{10,2000}\.[A-Za-z0-9_-]{10,}",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----([A-Za-z0-9+/=\s]{40,})",
    )
]
_NAMED_SECRET = re.compile(
    r"(?:password|passwd|secret|token|api[_-]?key)[\"']?\s{0,5}[:=]\s{0,5}[\"']?([^\s\"',;]{8,})",
    re.IGNORECASE,
)


def squash(text: str) -> str:
    """Only letters and digits, in lower case, so spacing and punctuation can't hide a copy."""
    return "".join(c for c in text.casefold() if c.isalnum())


def strings(value: Any, keys: bool = True) -> Iterator[str]:
    """Every piece of text in a JSON value, including numbers."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            stack.extend(reversed(item.values()))
            if keys:
                stack.extend(item)
        elif isinstance(item, list):
            stack.extend(reversed(item))
        elif item is not None and not isinstance(item, bool):
            yield str(item)


def find_secrets(text: str) -> Iterator[str]:
    for pattern in _SECRETS:
        for match in pattern.finditer(text):
            yield match.group(match.lastindex or 0)
    for match in _NAMED_SECRET.finditer(text):
        # "token: required" is not a secret.
        if any(c.isdigit() for c in match.group(1)):
            yield match.group(1)


def _windows(text: str, size: int, step: int = 1) -> Iterator[str]:
    return (text[i : i + size] for i in range(0, len(text) - size + 1, step))


class Fragments:
    """Pieces of remembered text, each with the tool it came from."""

    def __init__(self) -> None:
        self._by_length: dict[int, dict[str, str]] = {}

    def add(self, piece: str, origin: str) -> None:
        self._by_length.setdefault(len(piece), {}).setdefault(piece, origin)

    def __contains__(self, piece: str) -> bool:
        return piece in self._by_length.get(len(piece), ())

    def origins(self, text: str) -> set[str]:
        return {
            pieces[window]
            for length, pieces in self._by_length.items()
            for window in _windows(text, length)
            if window in pieces
        }


def _forms_of(secret: str) -> Iterator[str]:
    """The secret as it would look encoded, wherever it falls inside a longer encoded text."""
    raw = secret.encode()
    yield secret
    yield raw.hex()
    yield raw.decode("utf-8")[::-1]
    for offset in range(3):
        encoded = base64.b64encode(b"\0" * offset + raw).decode().rstrip("=")
        # The first and last characters also depend on the neighbours, so leave them out.
        yield encoded[(offset * 8 + 5) // 6 : len(encoded) - 1]


class Memory:
    """What one agent session has seen."""

    def __init__(self, secrets: Iterable[tuple[str, str]] = ()) -> None:
        self.private = Fragments()
        self.secret = Fragments()
        self.read_private: set[str] = set()
        self.full = False
        self._size = 0
        for origin, value in secrets:
            self.add_secret(value, origin)

    def add_secret(self, value: str, origin: str) -> None:
        if len(squash(value)) < MIN_VALUE:
            return
        for form in _forms_of(value):
            piece = squash(form)
            for window in _windows(piece, min(len(piece), SECRET_GRAM)):
                self.secret.add(window, origin)

    def remember(self, result: Any, arguments: Any, origin: str) -> None:
        """Label what a private tool returned, except what the agent itself just sent it."""
        self.read_private.add(origin)
        sent = squash("".join(strings(arguments)))
        for text in strings(result):
            if self._size + len(text) > MAX_REMEMBERED:
                self.full = True
                return
            self._size += len(text)
            seen = normalise(text)
            for version in (seen.text, *seen.decoded):
                for secret in find_secrets(version):
                    self.add_secret(secret, origin)
                self._add_private(version, sent, origin)

    def _add_private(self, text: str, sent: str, origin: str) -> None:
        whole = squash(text)
        for window in _windows(whole, GRAM, STEP):
            if window not in sent:
                self.private.add(window, origin)
        for match in _VALUE.finditer(_DATE.sub(" ", text)):
            value = squash(match.group())
            useful = any(c.isdigit() for c in value) or "@" in match.group()
            if useful and MIN_VALUE <= len(value) < GRAM + STEP and value not in sent:
                self.private.add(value, origin)

    def trace(self, arguments: Any) -> tuple[set[str], set[str]]:
        """Where the private data and the secrets in these arguments came from."""
        texts = list(strings(arguments))
        private: set[str] = set()
        secret: set[str] = set()
        # Joined as well, in case a value was split over several arguments.
        joined = "".join(strings(arguments, keys=False))
        for text in dict.fromkeys([joined, *texts]):
            for version in (normalise(text).text, *decodings(text)):
                if any(True for _ in find_secrets(version)):
                    secret.add("a known key format")
                flat = squash(version)
                for direction in (flat, flat[::-1]):
                    private |= self.private.origins(direction)
                    secret |= self.secret.origins(direction)
        return private, secret

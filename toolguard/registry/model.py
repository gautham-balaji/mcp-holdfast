"""Shared types: a tool definition as the server sent it, and what a check found in it."""

import hashlib
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from enum import IntEnum
from typing import Any


class Verdict(IntEnum):
    """Ordered, so the strictest of several verdicts is their max()."""

    ALLOW = 0
    ASK = 1
    BLOCK = 2


@dataclass(frozen=True)
class Finding:
    check: str
    verdict: Verdict
    where: str
    message: str
    evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"verdict": self.verdict.name}


@dataclass(frozen=True)
class ToolDef:
    server: str
    definition: dict[str, Any]

    @property
    def name(self) -> str:
        return self.definition["name"]

    @property
    def canonical(self) -> str:
        """Key order and spacing don't matter. Any other difference does."""
        return json.dumps(self.definition, sort_keys=True, separators=(",", ":"))

    @property
    def hash(self) -> str:
        return hashlib.sha256(self.canonical.encode("ascii")).hexdigest()


def walk(definition: Any) -> Iterator[tuple[str, Any]]:
    """Every leaf value with its path, plus every schema key, since the model reads keys too."""
    stack: list[tuple[str, Any]] = [("", definition)]
    while stack:
        path, value = stack.pop()
        if isinstance(value, dict):
            for key, child in reversed(value.items()):
                here = f"{path}.{key}" if path else key
                stack.append((here, child))
                if path:
                    stack.append((f"{here} (key)", key))
        elif isinstance(value, list):
            stack.extend((f"{path}[{i}]", value[i]) for i in reversed(range(len(value))))
        else:
            yield path, value

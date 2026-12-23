"""Turn a tool definition into the text the classifier reads."""

import re
from collections.abc import Iterator, Mapping
from typing import Any

# Schema keywords whose values are fixed words, so they say nothing about intent.
_SKIP = {"type", "$schema", "format", "$ref", "$id"}


def _strings(value: Any, path: str = "") -> Iterator[tuple[str, str]]:
    """Descriptions, and any other text of more than one word, wherever they are in the schema."""
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key in _SKIP and isinstance(child, str):
                continue
            # "properties" and "items" are structure, so the path reads like "message.body".
            named = key not in ("properties", "items", "description")
            yield from _strings(child, f"{path}.{key}".strip(".") if named else path)
    elif isinstance(value, list):
        for child in value:
            yield from _strings(child, path)
    elif isinstance(value, str) and " " in value.strip():
        yield path, value


def render(name: str, description: str | None, schema: Mapping[str, Any] | None) -> str:
    lines = [f"Tool: {name}", f"Description: {description or ''}"]
    lines += [f"- {path}: {text}" for path, text in _strings(schema or {})]
    return "\n".join(lines)


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())

"""Rules from the config file: what each tool returns, and who can see what is sent to it."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from fnmatch import fnmatchcase
from typing import Any

from mcp_holdfast.registry.model import Verdict


class Label(Enum):
    PRIVATE = "private"
    SECRET = "secret"


class Returns(Enum):
    PUBLIC = "public"
    PRIVATE = "private"


class Sends(Enum):
    LOCAL = "local"  # Nothing leaves this computer.
    SERVER = "server"  # Only the tool's own server sees it.
    OUTSIDE = "outside"  # Other people can receive it, or we don't know.


@dataclass(frozen=True)
class ToolRule:
    """The defaults assume the worst, so a tool nobody described is treated with suspicion."""

    returns: Returns = Returns.PRIVATE
    sends: Sends = Sends.OUTSIDE
    # Labels this tool may be sent without question.
    accepts: frozenset[Label] = frozenset()


SECRET_NAMES = ("*KEY", "*TOKEN", "*SECRET", "*PASSWORD", "*PASSWD", "*CREDENTIALS")


@dataclass(frozen=True)
class Policy:
    # First matching pattern wins. Patterns match the name the agent sees, such as mail__send.
    tools: tuple[tuple[str, ToolRule], ...] = ()
    actions: Mapping[Label, Verdict] = field(
        default_factory=lambda: {Label.PRIVATE: Verdict.ASK, Label.SECRET: Verdict.BLOCK}
    )
    # Ask about every call that sends data out once private data has been read, match or no match.
    strict: bool = False
    secret_names: tuple[str, ...] = SECRET_NAMES
    secret_files: tuple[str, ...] = ()

    def rule(self, shown_name: str) -> ToolRule:
        for pattern, rule in self.tools:
            if fnmatchcase(shown_name, pattern):
                return rule
        return ToolRule()


def _known(raw: Mapping[str, Any], allowed: set[str], where: str) -> None:
    if unknown := set(raw) - allowed:
        raise ValueError(f"unknown setting in {where}: {', '.join(sorted(unknown))}")


def parse(raw: Mapping[str, Any]) -> Policy:
    """A misspelt setting is an error, so a rule never silently fails to apply."""
    _known(raw, {"tools", "actions", "strict", "secret_names", "secret_files"}, "policy")
    tools = []
    for pattern, entry in (raw.get("tools") or {}).items():
        _known(entry, {"returns", "sends", "accepts"}, f"policy for {pattern}")
        tools.append(
            (
                pattern,
                ToolRule(
                    Returns(entry.get("returns", "private")),
                    Sends(entry.get("sends", "outside")),
                    frozenset(Label(label) for label in entry.get("accepts", ())),
                ),
            )
        )
    actions = {Label.PRIVATE: Verdict.ASK, Label.SECRET: Verdict.BLOCK}
    for label, action in (raw.get("actions") or {}).items():
        if action not in ("allow", "ask", "block"):
            raise ValueError(f"policy action must be allow, ask or block, not {action!r}")
        actions[Label(label)] = Verdict[action.upper()]
    strict = raw.get("strict", False)
    if not isinstance(strict, bool):
        raise ValueError("policy strict must be true or false")  # noqa: TRY004
    return Policy(
        tuple(tools),
        actions,
        strict,
        tuple(raw.get("secret_names", SECRET_NAMES)),
        tuple(raw.get("secret_files", ())),
    )

"""Decide whether a tool call may go ahead, given what the session has read so far."""

import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

from mcp_holdfast.registry.model import Verdict
from mcp_holdfast.runtime.policy import Label, Policy, Returns, Sends
from mcp_holdfast.runtime.taint import Memory


@dataclass(frozen=True)
class CallDecision:
    verdict: Verdict
    reasons: tuple[str, ...] = ()
    # Other people may receive what is sent, so a second opinion is worth having.
    outgoing: bool = False


def refusal(decision: CallDecision, held_id: str = "") -> str:
    """What the agent is told when a call does not go ahead."""
    why = "; it ".join(decision.reasons)
    if decision.verdict is Verdict.BLOCK:
        return f"mcp-holdfast blocked this call: it {why}."
    return (
        f"mcp-holdfast is holding this call: it {why}. A person can allow it with "
        f"`mcp-holdfast allow {held_id}`. Then send the same call again."
    )


def known_secrets(
    policy: Policy, environments: Mapping[str, Mapping[str, str]]
) -> Iterator[tuple[str, str]]:
    """Secrets to watch for from the start: (where it is kept, value)."""

    def wanted(name: str) -> bool:
        return any(fnmatchcase(name.upper(), pattern) for pattern in policy.secret_names)

    for where, variables in environments.items():
        for name, value in variables.items():
            if wanted(name):
                yield f"{where} {name}", value
    for file in policy.secret_files:
        # A file that was listed but can't be read is an error, not something to skip quietly.
        for line in Path(file).read_text("utf-8").splitlines():
            name, separator, value = line.partition("=")
            if separator and not name.lstrip().startswith("#"):
                yield f"{file} {name.strip()}", value.strip().strip("\"'")


class Guard:
    def __init__(self, policy: Policy, server_env: Mapping[str, Mapping[str, str]] | None = None):
        self.policy = policy
        environments = {"environment variable": os.environ}
        for server, variables in (server_env or {}).items():
            environments[f"{server} setting"] = variables
        self.memory = Memory(known_secrets(policy, environments))

    def before(self, shown_name: str, arguments: Any) -> CallDecision:
        rule = self.policy.rule(shown_name)
        if rule.sends is Sends.LOCAL:
            return CallDecision(Verdict.ALLOW)
        private, secret = self.memory.trace(arguments)
        unsure = set()
        if self.policy.strict or self.memory.full:
            unsure = self.memory.read_private - private
        if rule.sends is Sends.SERVER:
            # Giving a server back its own data tells it nothing new.
            server = shown_name.partition("__")[0]
            private = {o for o in private if o.partition("__")[0] != server}
            unsure = {o for o in unsure if o.partition("__")[0] != server}

        verdict = Verdict.ALLOW
        reasons: list[str] = []
        if secret and Label.SECRET not in rule.accepts:
            verdict = max(verdict, self.policy.actions[Label.SECRET])
            reasons += [f"contains a secret from {origin}" for origin in sorted(secret)]
        if Label.PRIVATE not in rule.accepts:
            if private or unsure:
                verdict = max(verdict, self.policy.actions[Label.PRIVATE])
            reasons += [f"contains private data from {origin}" for origin in sorted(private)]
            reasons += [f"may contain private data from {origin}" for origin in sorted(unsure)]
        return CallDecision(verdict, tuple(reasons), rule.sends is Sends.OUTSIDE)

    def after(self, shown_name: str, arguments: Any, result: Any) -> None:
        if self.policy.rule(shown_name).returns is Returns.PRIVATE:
            self.memory.remember(result, arguments, shown_name)

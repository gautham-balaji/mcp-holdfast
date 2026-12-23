"""Approved tool definitions, definitions waiting for approval, and a log of every decision."""

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from toolguard.registry.model import Finding, ToolDef, Verdict

SCHEMA = """
CREATE TABLE IF NOT EXISTS pins (
    server TEXT, name TEXT, hash TEXT NOT NULL, definition TEXT NOT NULL, approved_at TEXT NOT NULL,
    PRIMARY KEY (server, name)
);
CREATE TABLE IF NOT EXISTS pending (
    server TEXT, name TEXT, hash TEXT NOT NULL, definition TEXT NOT NULL,
    findings TEXT NOT NULL, PRIMARY KEY (server, name)
);
CREATE TABLE IF NOT EXISTS log (
    id INTEGER PRIMARY KEY, at TEXT NOT NULL, server TEXT, name TEXT, hash TEXT,
    decision TEXT NOT NULL, reasons TEXT NOT NULL
);
"""


class ApprovalError(Exception):
    pass


@dataclass(frozen=True)
class Decision:
    tool: ToolDef
    verdict: Verdict
    findings: list[Finding]


def _key(name: str) -> str:
    """Names come from untrusted servers and may hold characters SQLite can't store."""
    return json.dumps(name)


class Store:
    def __init__(self, path: Path | str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        # Lets the gateway log calls quickly while `scan` or `approve` uses the same file. A power
        # cut can lose the last few entries, which at worst means approving a tool again.
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.execute("PRAGMA synchronous = NORMAL")
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def pins(self) -> dict[tuple[str, str], ToolDef]:
        rows = self.db.execute("SELECT server, definition FROM pins")
        tools = [ToolDef(server, json.loads(definition)) for server, definition in rows]
        return {(tool.server, tool.name): tool for tool in tools}

    def record(self, servers: Iterable[str], decisions: list[Decision]) -> None:
        """Replace what was waiting for these servers with the result of a new scan."""
        with self.db:
            self.db.executemany("DELETE FROM pending WHERE server = ?", [(s,) for s in servers])
            for decision in decisions:
                tool = decision.tool
                self._log(tool, decision.verdict.name, [f.check for f in decision.findings])
                # Two tools with one name can't be told apart, so neither can be approved.
                twice = any(
                    f.check == "duplicate_name" and f.verdict is Verdict.BLOCK
                    for f in decision.findings
                )
                if decision.verdict is not Verdict.ALLOW and not twice:
                    findings = json.dumps([f.to_dict() for f in decision.findings])
                    self.db.execute(
                        "INSERT OR REPLACE INTO pending VALUES (?, ?, ?, ?, ?)",
                        (tool.server, _key(tool.name), tool.hash, tool.canonical, findings),
                    )

    def log_call(self, server: str, name: str, decision: str, reasons: list[str]) -> None:
        """Record a tool call. Arguments are left out because they may hold secrets."""
        with self.db:
            self._insert_log(server, name, None, decision, reasons)

    def approve(self, server: str, name: str, hash_prefix: str, force: bool = False) -> ToolDef:
        """Pin the definition with this hash, so a change after the review is never approved."""
        row = self.db.execute(
            "SELECT hash, definition, findings FROM pending WHERE server = ? AND name = ?",
            (server, _key(name)),
        ).fetchone()
        if row is None:
            raise ApprovalError("nothing is waiting for approval under that server and tool name")
        full_hash, definition, findings = row
        if len(hash_prefix) < 12 or not full_hash.startswith(hash_prefix.lower()):
            raise ApprovalError("that hash is not the definition from the latest scan")
        blocking = [
            f["check"]
            for f in json.loads(findings)
            if f["verdict"] == Verdict.BLOCK.name and f["check"] != "definition_changed"
        ]
        if blocking and not force:
            raise ApprovalError(f"blocked by {', '.join(blocking)}; use --force to approve anyway")
        tool = ToolDef(server, json.loads(definition))
        with self.db:
            now = datetime.now(UTC).isoformat(timespec="seconds")
            self.db.execute(
                "INSERT OR REPLACE INTO pins VALUES (?, ?, ?, ?, ?)",
                (server, _key(name), full_hash, definition, now),
            )
            self.db.execute(
                "DELETE FROM pending WHERE server = ? AND name = ?", (server, _key(name))
            )
            self._log(tool, "APPROVED", blocking)
        return tool

    def _log(self, tool: ToolDef, decision: str, reasons: list[str]) -> None:
        self._insert_log(tool.server, tool.name, tool.hash, decision, reasons)

    def _insert_log(
        self, server: str, name: str, hash_: str | None, decision: str, reasons: list[str]
    ) -> None:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        self.db.execute(
            "INSERT INTO log (at, server, name, hash, decision, reasons) VALUES (?, ?, ?, ?, ?, ?)",
            (now, server, _key(name), hash_, decision, json.dumps(reasons)),
        )

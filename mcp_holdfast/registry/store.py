"""Approved tool definitions, definitions waiting for approval, and a log of every decision."""

import hashlib
import json
import secrets
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from mcp_holdfast.registry.model import Finding, ToolDef, Verdict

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
CREATE INDEX IF NOT EXISTS log_tool ON log (server, name);
CREATE TABLE IF NOT EXISTS held (
    id TEXT PRIMARY KEY, at TEXT NOT NULL, call TEXT NOT NULL UNIQUE, tool TEXT NOT NULL,
    reasons TEXT NOT NULL, arguments TEXT NOT NULL, allowed INTEGER NOT NULL DEFAULT 0
);
"""


# A held call, and a person's permission for it, are forgotten after this long.
HELD_FOR = timedelta(hours=1)


class ApprovalError(Exception):
    pass


@dataclass(frozen=True)
class Decision:
    tool: ToolDef
    verdict: Verdict
    findings: list[Finding]


@dataclass(frozen=True)
class Pending:
    tool: ToolDef
    findings: list[Finding]

    @property
    def verdict(self) -> Verdict:
        return max(f.verdict for f in self.findings)


@dataclass(frozen=True)
class LogEntry:
    id: int
    at: str
    server: str
    name: str
    decision: str
    reasons: list[str]


@dataclass(frozen=True)
class HeldCall:
    id: str
    at: str
    tool: str
    reasons: list[str]
    arguments: str


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _call_hash(tool: ToolDef, arguments: Any) -> str:
    text = json.dumps([tool.server, tool.name, tool.hash, arguments], sort_keys=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _key(name: str) -> str:
    """Names come from untrusted servers and may hold characters SQLite can't store."""
    return json.dumps(name)


class Store:
    def __init__(self, path: Path | str, one_thread: bool = True):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=one_thread)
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

    def is_pinned(self, tool: ToolDef) -> bool:
        row = self.db.execute(
            "SELECT 1 FROM pins WHERE server = ? AND name = ? AND hash = ?",
            (tool.server, _key(tool.name), tool.hash),
        ).fetchone()
        return row is not None

    def pending(self) -> list[Pending]:
        """Tools a person has not approved, most serious first."""
        rows = self.db.execute("SELECT server, definition, findings FROM pending")
        found = [
            Pending(
                ToolDef(server, json.loads(definition)),
                [Finding(**f | {"verdict": Verdict[f["verdict"]]}) for f in json.loads(findings)],
            )
            for server, definition, findings in rows
        ]
        return sorted(found, key=lambda p: (-p.verdict, p.tool.server, p.tool.name))

    def approved(self) -> list[tuple[str, ToolDef]]:
        """When each tool was approved, and the tool."""
        rows = self.db.execute(
            "SELECT approved_at, server, definition FROM pins ORDER BY server, name"
        )
        return [(at, ToolDef(server, json.loads(d))) for at, server, d in rows]

    def revoke(self, server: str, name: str) -> None:
        """Take back an approval. The gateway refuses the tool from its next call on."""
        with self.db:
            row = self.db.execute(
                "DELETE FROM pins WHERE server = ? AND name = ? RETURNING definition",
                (server, _key(name)),
            ).fetchone()
            if row is None:
                raise ApprovalError("that tool is not approved")
            self._log(ToolDef(server, json.loads(row[0])), "REVOKED", [])

    def history(self, decisions: Iterable[str], limit: int = 100) -> list[LogEntry]:
        wanted = list(decisions)
        rows = self.db.execute(
            "SELECT id, at, server, name, decision, reasons FROM log "
            f"WHERE decision IN ({', '.join('?' * len(wanted))}) ORDER BY id DESC LIMIT ?",
            (*wanted, limit),
        )
        return [
            LogEntry(i, at, server, json.loads(name), decision, json.loads(reasons))
            for i, at, server, name, decision, reasons in rows
        ]

    def count_since(self, moment: datetime) -> dict[str, int]:
        """How many of each decision there were."""
        return dict(
            self.db.execute(
                "SELECT decision, COUNT(*) FROM log WHERE at >= ? GROUP BY decision",
                (moment.astimezone(UTC).isoformat(timespec="seconds"),),
            )
        )

    def record(self, servers: Iterable[str], decisions: list[Decision]) -> None:
        """Replace what was waiting for these servers with the result of a new scan."""
        with self.db:
            self.db.executemany("DELETE FROM pending WHERE server = ?", [(s,) for s in servers])
            for decision in decisions:
                tool = decision.tool
                self._log_scan(tool, decision.verdict.name, [f.check for f in decision.findings])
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
            self.db.execute(
                "INSERT OR REPLACE INTO pins VALUES (?, ?, ?, ?, ?)",
                (server, _key(name), full_hash, definition, _now()),
            )
            self.db.execute(
                "DELETE FROM pending WHERE server = ? AND name = ?", (server, _key(name))
            )
            self._log(tool, "APPROVED", blocking)
        return tool

    def hold(self, tool: ToolDef, arguments: Any, reasons: Iterable[str]) -> str:
        """Keep a call for a person to look at. Returns the ID they can allow it by."""
        with self.db:
            self._forget_old()
            call = _call_hash(tool, arguments)
            self.db.execute(
                "INSERT OR IGNORE INTO held (id, at, call, tool, reasons, arguments) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    secrets.token_hex(4),
                    _now(),
                    call,
                    json.dumps(f"{tool.server}/{tool.name}"),
                    json.dumps(list(reasons)),
                    json.dumps(arguments),
                ),
            )
            [held_id] = self.db.execute("SELECT id FROM held WHERE call = ?", (call,)).fetchone()
            return held_id

    def held(self) -> list[HeldCall]:
        with self.db:
            self._forget_old()
        rows = self.db.execute(
            "SELECT id, at, tool, reasons, arguments FROM held WHERE NOT allowed ORDER BY at"
        )
        return [HeldCall(i, at, json.loads(t), json.loads(r), a) for i, at, t, r, a in rows]

    def allow(self, held_id: str) -> None:
        """Let one held call through, once, with exactly the same arguments."""
        with self.db:
            self._forget_old()
            found = self.db.execute("UPDATE held SET allowed = 1 WHERE id = ?", (held_id,))
            if not found.rowcount:
                raise ApprovalError("no held call has that ID; it may have expired")

    def refuse(self, held_id: str) -> None:
        """Forget a held call. If the agent sends it again, it is held again."""
        with self.db:
            row = self.db.execute(
                "DELETE FROM held WHERE id = ? RETURNING tool", (held_id,)
            ).fetchone()
            if row is None:
                raise ApprovalError("no held call has that ID; it may have expired")
            server, _, name = json.loads(row[0]).partition("/")
            self._insert_log(server, name, None, "CALL_REFUSED", ["refused by a person"])

    def use_permission(self, tool: ToolDef, arguments: Any) -> bool:
        with self.db:
            self._forget_old()
            used = self.db.execute(
                "DELETE FROM held WHERE call = ? AND allowed = 1", (_call_hash(tool, arguments),)
            )
            return used.rowcount == 1

    def _forget_old(self) -> None:
        oldest = (datetime.now(UTC) - HELD_FOR).isoformat(timespec="seconds")
        self.db.execute("DELETE FROM held WHERE at < ?", (oldest,))

    def _log(self, tool: ToolDef, decision: str, reasons: list[str]) -> None:
        self._insert_log(tool.server, tool.name, tool.hash, decision, reasons)

    def _log_scan(self, tool: ToolDef, decision: str, reasons: list[str]) -> None:
        """An agent asks for the tools often, so only a result that differs from the last counts."""
        last = self.db.execute(
            "SELECT hash, decision, reasons FROM log WHERE server = ? AND name = ? "
            "AND decision NOT LIKE 'CALL%' ORDER BY id DESC LIMIT 1",
            (tool.server, _key(tool.name)),
        ).fetchone()
        if last != (tool.hash, decision, json.dumps(reasons)):
            self._log(tool, decision, reasons)

    def _insert_log(
        self, server: str, name: str, hash_: str | None, decision: str, reasons: list[str]
    ) -> None:
        self.db.execute(
            "INSERT INTO log (at, server, name, hash, decision, reasons) VALUES (?, ?, ?, ?, ?, ?)",
            (_now(), server, _key(name), hash_, decision, json.dumps(reasons)),
        )

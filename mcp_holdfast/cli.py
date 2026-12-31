"""Check MCP tools, approve them, and run the gateway an agent connects to."""

import argparse
import asyncio
import sys
from pathlib import Path

from mcp_holdfast import client, config
from mcp_holdfast.dashboard.app import run
from mcp_holdfast.gateway.server import serve
from mcp_holdfast.registry.check import check_tools
from mcp_holdfast.registry.model import Verdict
from mcp_holdfast.registry.store import ApprovalError, Store


def safe(text: str, limit: int = 160) -> str:
    """Tool text is untrusted, so escape anything that could act on the terminal or hide."""
    text = text.encode("unicode_escape").decode("ascii")
    return text if len(text) <= limit else text[:limit] + "..."


def scan(settings: config.Config, store: Store) -> int:
    offered, errors = asyncio.run(client.list_all(settings.servers))
    decisions = check_tools(store, offered, settings.names)
    for decision in decisions:
        tool = decision.tool
        print(f"{decision.verdict.name:<5}  {tool.server}/{safe(tool.name)}  {tool.hash[:12]}")
        for finding in decision.findings:
            print(f"       {finding.check} in {safe(finding.where)}: {safe(finding.message)}")
            if finding.evidence:
                print(f"         {safe(finding.evidence)}")
    for server, error in errors.items():
        print(f"ERROR  {server}: {safe(error)}")
    counts = {v: sum(d.verdict is v for d in decisions) for v in Verdict}
    print(
        f"\n{counts[Verdict.ALLOW]} allowed, {counts[Verdict.ASK]} need approval, "
        f"{counts[Verdict.BLOCK]} blocked, {len(errors)} servers failed"
    )
    return 0 if not errors and counts[Verdict.ALLOW] == len(decisions) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mcp-holdfast", description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/samples.yaml"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("scan", help="check the tools every configured server offers")
    commands.add_parser("serve", help="run the gateway over stdio, for an agent to connect to")
    dashboard = commands.add_parser("dashboard", help="open a local page to review decisions")
    dashboard.add_argument("--port", type=int, default=8321)
    approve = commands.add_parser("approve", help="approve one tool exactly as last scanned")
    approve.add_argument("server")
    approve.add_argument("tool")
    approve.add_argument("hash", help="the hash that scan printed")
    approve.add_argument("--force", action="store_true", help="approve despite a blocking finding")
    commands.add_parser("held", help="show tool calls that are waiting for a person")
    allow = commands.add_parser("allow", help="let one held call through, once")
    allow.add_argument("id", help="the ID that `held` printed")
    args = parser.parse_args(argv)

    settings = config.load(args.config)
    store = Store(settings.database)
    try:
        if args.command == "scan":
            return scan(settings, store)
        if args.command == "serve":
            asyncio.run(serve(settings, store))
            return 0
        if args.command == "dashboard":
            run(store, args.port)
            return 0
        if args.command == "held":
            for call in store.held():
                print(f"{call.id}  {safe(call.tool)}")
                for reason in call.reasons:
                    print(f"          {safe(reason)}")
                print(f"          {safe(call.arguments, 1000)}")
            return 0
        if args.command == "allow":
            store.allow(args.id)
            print(f"Allowed {args.id} once")
            return 0
        tool = store.approve(args.server, args.tool, args.hash, args.force)
        print(f"Approved {tool.server}/{safe(tool.name)} {tool.hash[:12]}")
        return 0
    except ApprovalError as error:
        print(f"Not approved: {error}", file=sys.stderr)
        return 1
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())

"""The dashboard's small web server. It listens on this computer only.

Everything it shows can come from a hostile tool. The page inserts it as plain text, and the
headers below stop any script that is not the dashboard's own.
"""

import json
import secrets
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from mcp_holdfast.registry.check import differences
from mcp_holdfast.registry.model import Verdict, walk
from mcp_holdfast.registry.normalise import reveal
from mcp_holdfast.registry.store import ApprovalError, LogEntry, Store

STATIC = Path(__file__).parent / "static"
MAX_TEXT = 4000

GROUPS = {
    "blocked": ("BLOCK", "CALL_BLOCKED", "CALL_REFUSED"),
    "held": ("ASK", "CALL_HELD"),
    "allowed": ("ALLOW", "CALL_ALLOWED"),
    "other": ("APPROVED", "REVOKED", "CALL_FAILED"),
}
LABELS = {
    "ALLOW": "Tool allowed",
    "ASK": "Tool needs approval",
    "BLOCK": "Tool blocked",
    "APPROVED": "Tool approved",
    "REVOKED": "Approval taken back",
    "CALL_ALLOWED": "Call allowed",
    "CALL_HELD": "Call held",
    "CALL_BLOCKED": "Call blocked",
    "CALL_REFUSED": "Call refused",
    "CALL_FAILED": "Call failed",
}
# What each check found, for someone who has not read the code.
CHECKS = {
    "new_tool": "New tool, not approved yet",
    "definition_changed": "Changed since it was approved",
    "duplicate_name": "Same name as another tool",
    "similar_name": "Name is very close to another tool's",
    "disguised_name": "Name looks the same as another tool's",
    "unusual_name": "Unusual characters in the name",
    "hidden_tags": "Invisible message",
    "hidden_selectors": "Invisible message",
    "zero_width": "Invisible characters",
    "bidi_control": "Characters that reorder the text on screen",
    "control_chars": "Terminal control codes",
    "styled_letters": "Letters in a special style",
    "mixed_alphabets": "Look-alike letters from another alphabet",
    "encoded_text": "Encoded message",
    "nested_encoding": "Message encoded many times over",
    "html_comment": "Hidden comment",
    "pushed_out_of_view": "Text pushed out of view",
    "not_approved": "No approved tool has this name",
    "server_down": "The tool's server is not running",
}

HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; "
    "connect-src 'self'; img-src 'self'; form-action 'none'; frame-ancestors 'none'; "
    "base-uri 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


def _show(text: str) -> str:
    text = reveal(text)
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT] + " [cut short]"


def _state(store: Store, show: str) -> dict[str, Any]:
    pins = store.pins()
    tools = []
    for pending in store.pending():
        tool = pending.tool
        pinned = pins.get((tool.server, tool.name))
        parts = {path: str(value) for path, value in walk(tool.definition) if value is not None}
        tools.append(
            {
                "server": tool.server,
                "name": tool.name,
                "shown_name": _show(tool.name),
                "hash": tool.hash,
                "blocked": pending.verdict is Verdict.BLOCK,
                "description": _show(tool.definition.get("description") or ""),
                # Only the parts that hold text; the types around it say nothing useful here.
                "parameters": [
                    {"where": _show(path.removeprefix("inputSchema.")), "text": _show(text)}
                    for path, text in parts.items()
                    if path not in ("name", "description")
                    and not path.endswith((" (key)", "type"))
                    and ".required[" not in f".{path}"
                ],
                "changes": [
                    {
                        "where": _show(path),
                        "before": None if before is None else _show(before),
                        "after": None if after is None else _show(after),
                    }
                    for path, _, before, after in (differences(pinned, tool) if pinned else ())
                ],
                "findings": [
                    {
                        "title": CHECKS.get(f.check, f.check),
                        "where": _show(f.where),
                        "message": _show(f.message),
                        "evidence": _show(f.evidence),
                        "blocks": f.verdict is Verdict.BLOCK,
                    }
                    for f in pending.findings
                    if f.check not in ("new_tool", "definition_changed")
                ],
            }
        )
    # A tool the person relied on comes before tools they have never used.
    tools.sort(key=lambda tool: not tool["changes"])
    counts = store.count_since(datetime.now(UTC) - timedelta(days=1))
    wanted = GROUPS.get(show) or [d for group in GROUPS.values() for d in group]
    return {
        "held": [
            {
                "id": call.id,
                "at": call.at,
                "tool": _show(call.tool),
                "reasons": [_show(r) for r in call.reasons],
                "arguments": _arguments(call.arguments),
            }
            for call in store.held()
        ],
        "tools": tools,
        "approved": [
            {"server": t.server, "name": t.name, "shown_name": _show(t.name), "at": at}
            for at, t in store.approved()
        ],
        "history": [
            {
                "id": entry.id,
                "at": entry.at,
                "tool": _show(f"{entry.server}/{entry.name}" if entry.server else entry.name),
                "decision": LABELS[entry.decision],
                "group": next(g for g, names in GROUPS.items() if entry.decision in names),
                "why": _why(entry),
            }
            for entry in store.history(wanted)
        ],
        "calls": {
            name: counts.get(key, 0)
            for name, key in (
                ("allowed", "CALL_ALLOWED"),
                ("held", "CALL_HELD"),
                ("blocked", "CALL_BLOCKED"),
            )
        },
    }


def _why(entry: LogEntry) -> str:
    """The reasons as one line. That a tool is new only matters when nothing else is wrong."""
    reasons = [r for r in entry.reasons if r != "new_tool"] or entry.reasons
    if reasons:
        text = "; ".join(dict.fromkeys(CHECKS.get(r, _show(r)) for r in reasons))
        return text[0].upper() + text[1:]
    return {
        "ALLOW": "Matches the approved version",
        "APPROVED": "By a person",
        "REVOKED": "By a person",
        "CALL_ALLOWED": "Nothing suspicious in it",
    }.get(entry.decision, "")


def _arguments(raw: str) -> list[dict[str, str]]:

    value = json.loads(raw)
    if not isinstance(value, dict):
        return []
    return [
        {"name": _show(k), "value": _show(v if isinstance(v, str) else json.dumps(v))}
        for k, v in value.items()
    ]


def create_app(store: Store, hosts: set[str]) -> Starlette:
    # Another web page can send requests here but can't read this token, so it can't approve tools.
    token = secrets.token_urlsafe(32)

    async def page(request: Request) -> Response:
        html = (STATIC / "index.html").read_text("utf-8")
        return HTMLResponse(html.replace("{{token}}", token))

    async def state(request: Request) -> Response:
        return JSONResponse(_state(store, request.query_params.get("show", "")))

    async def act(request: Request) -> Response:
        if not secrets.compare_digest(request.headers.get("x-holdfast-token", ""), token):
            return JSONResponse({"error": "Reload the page and try again."}, 403)
        try:
            body = await request.json()
            match request.path_params["action"]:
                case "allow":
                    store.allow(body["id"])
                case "refuse":
                    store.refuse(body["id"])
                case "approve":
                    force = body.get("force") is True
                    store.approve(body["server"], body["name"], body["hash"], force)
                case "revoke":
                    store.revoke(body["server"], body["name"])
                case _:
                    return JSONResponse({"error": "Unknown action."}, 404)
        except ApprovalError as error:
            return JSONResponse({"error": f"That did not work: {error}."}, 409)
        except (KeyError, TypeError, ValueError, AttributeError, sqlite3.Error):
            return JSONResponse({"error": "That request was not understood."}, 400)
        return JSONResponse({"ok": True})

    app = Starlette(
        routes=[
            Route("/", page),
            Route("/api/state", state),
            Route("/api/{action}", act, methods=["POST"]),
            Mount("/static", StaticFiles(directory=STATIC)),
        ]
    )

    async def guarded(scope, receive, send) -> None:
        """Refuse other host names, which stops a web page from reaching this one by DNS tricks."""
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        if dict(scope["headers"]).get(b"host", b"").decode("latin-1") not in hosts:
            await Response("Unknown host", 421)(scope, receive, send)
            return

        async def with_headers(message) -> None:
            if message["type"] == "http.response.start":
                extra = [(k.lower().encode(), v.encode()) for k, v in HEADERS.items()]
                message = {**message, "headers": [*message["headers"], *extra]}
            await send(message)

        await app(scope, receive, with_headers)

    return guarded


def run(store: Store, port: int) -> None:
    print(f"Dashboard: http://127.0.0.1:{port} (Ctrl+C to stop)", flush=True)
    app = create_app(store, {f"127.0.0.1:{port}", f"localhost:{port}"})
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")

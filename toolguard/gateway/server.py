"""One MCP server that passes on only the approved tools of the servers behind it.

The agent never receives any text from a tool that is not approved, only a count on stderr for the
person running the gateway. Server instructions, prompts and resources are not passed on at all.
"""

import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from mcp import Client, StdioServerParameters, types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from toolguard.client import TIMEOUT_SECONDS, fetch_tools
from toolguard.config import Config
from toolguard.registry.check import check_tools
from toolguard.registry.model import ToolDef, Verdict
from toolguard.registry.store import Store
from toolguard.runtime.guard import Guard


def _error(text: str) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=True)


class Gateway:
    def __init__(self, settings: Config, store: Store):
        self.settings = settings
        self.store = store
        self.guard = Guard(
            settings.policy,
            {
                name: server.env
                for name, server in settings.servers.items()
                if isinstance(server, StdioServerParameters) and server.env
            },
        )
        self.clients: dict[str, Client] = {}
        # Tools the agent may call, by the name the agent sees. None until the first check.
        self.allowed: dict[str, ToolDef] | None = None
        self._lock = asyncio.Lock()
        self._last_report = ""

    @asynccontextmanager
    async def connected(self) -> AsyncIterator[None]:
        """Keep every server open. One that fails or crashes does not take the others down."""
        stop = asyncio.Event()

        async def hold(name: str, ready: asyncio.Event) -> None:
            try:
                async with Client(self.settings.servers[name]) as client:
                    self.clients[name] = client
                    ready.set()
                    await stop.wait()
            except Exception as error:  # noqa: BLE001
                self._report(f"server {name} failed: {type(error).__name__}")
            finally:
                self.clients.pop(name, None)
                ready.set()

        ready = {name: asyncio.Event() for name in self.settings.servers}
        tasks = [asyncio.create_task(hold(name, event)) for name, event in ready.items()]
        waiting = [asyncio.create_task(event.wait()) for event in ready.values()]
        try:
            if waiting:
                _, late = await asyncio.wait(waiting, timeout=TIMEOUT_SECONDS)
                for task in late:
                    task.cancel()
            for name, event in ready.items():
                if not event.is_set():
                    self._report(f"server {name} did not start in {TIMEOUT_SECONDS} seconds")
            yield
        finally:
            stop.set()
            for task, event in zip(tasks, ready.values()):
                if not event.is_set():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def refresh(self) -> dict[str, ToolDef]:
        """Ask every server for its tools again and check them all."""
        async with self._lock:
            clients = dict(self.clients)

            async def one(name: str) -> list[ToolDef]:
                async with asyncio.timeout(TIMEOUT_SECONDS):
                    return await fetch_tools(name, clients[name])

            results = await asyncio.gather(*map(one, clients), return_exceptions=True)
            offered: dict[str, list[ToolDef]] = {}
            for name, result in zip(clients, results):
                if isinstance(result, BaseException):
                    self._report(f"server {name} could not list its tools: {type(result).__name__}")
                else:
                    offered[name] = result
            decisions = check_tools(self.store, offered, self.settings.names)
            self.allowed = {
                f"{d.tool.server}__{d.tool.name}": d.tool
                for d in decisions
                if d.verdict is Verdict.ALLOW
            }
            held = sum(d.verdict is Verdict.ASK for d in decisions)
            blocked = sum(d.verdict is Verdict.BLOCK for d in decisions)
            report = f"{len(self.allowed)} tools allowed, {held} need approval, {blocked} blocked"
            if report != self._last_report:
                self._last_report = report
                self._report(report + ("; run `toolguard scan`" if held or blocked else ""))
            return self.allowed

    async def list_tools(self, ctx, params) -> types.ListToolsResult:
        tools = await self.refresh()
        return types.ListToolsResult(
            tools=[
                types.Tool.model_validate(tool.definition | {"name": shown})
                for shown, tool in tools.items()
            ]
        )

    async def call_tool(self, ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
        allowed = self.allowed if self.allowed is not None else await self.refresh()
        tool = allowed.get(params.name)
        # Checked on every call, so taking back an approval works at once.
        if tool is None or not self.store.is_pinned(tool):
            self.store.log_call("", params.name, "CALL_BLOCKED", ["not_approved"])
            return _error("ToolGuard blocked this call: no approved tool has that name.")
        client = self.clients.get(tool.server)
        if client is None:
            self.store.log_call(tool.server, tool.name, "CALL_FAILED", ["server_down"])
            return _error("The server for this tool is not running.")

        decision = self.guard.before(params.name, params.arguments)
        reasons = list(decision.reasons)
        if decision.verdict is Verdict.BLOCK:
            self.store.log_call(tool.server, tool.name, "CALL_BLOCKED", reasons)
            return _error(f"ToolGuard blocked this call: it {'; it '.join(reasons)}.")
        if decision.verdict is Verdict.ASK:
            if not self.store.use_permission(tool, params.arguments):
                held_id = self.store.hold(tool, params.arguments, reasons)
                self.store.log_call(tool.server, tool.name, "CALL_HELD", reasons)
                self._report(f"held a call to {params.name}; run `toolguard held`")
                return _error(
                    f"ToolGuard is holding this call: it {'; it '.join(reasons)}. A person can "
                    f"allow it with `toolguard allow {held_id}`. Then send the same call again."
                )
            reasons.append("allowed by a person")
        self.store.log_call(tool.server, tool.name, "CALL_ALLOWED", reasons)

        try:
            result = await client.call_tool(tool.name, params.arguments)
            self.guard.after(params.name, params.arguments, result.model_dump(mode="json"))
            return result
        except Exception as error:  # noqa: BLE001
            self.store.log_call(tool.server, tool.name, "CALL_FAILED", [type(error).__name__])
            return _error(f"The tool failed: {type(error).__name__}")

    def as_server(self) -> Server:
        return Server("toolguard", on_list_tools=self.list_tools, on_call_tool=self.call_tool)

    def _report(self, text: str) -> None:
        """To stderr, because stdout carries the MCP messages."""
        print(f"toolguard: {text}", file=sys.stderr, flush=True)


async def serve(settings: Config, store: Store) -> None:
    gateway = Gateway(settings, store)
    async with gateway.connected(), stdio_server() as (read, write):
        server = gateway.as_server()
        await server.run(read, write, server.create_initialization_options())

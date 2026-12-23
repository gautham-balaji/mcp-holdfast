"""Ask MCP servers which tools they offer."""

import asyncio

from mcp import Client, StdioServerParameters

from toolguard.registry.model import ToolDef

TIMEOUT_SECONDS = 30
MAX_PAGES = 100


async def _list_tools(name: str, server: StdioServerParameters | str) -> list[ToolDef]:
    tools: list[ToolDef] = []
    async with Client(server) as client:
        cursor = None
        for _ in range(MAX_PAGES):
            page = await client.list_tools(cursor=cursor, cache_mode="bypass")
            tools += [
                ToolDef(name, tool.model_dump(mode="json", by_alias=True, exclude_none=True))
                for tool in page.tools
            ]
            cursor = page.next_cursor
            if cursor is None:
                return tools
    raise RuntimeError(f"more than {MAX_PAGES} pages of tools")


async def list_all(
    servers: dict[str, StdioServerParameters | str],
) -> tuple[dict[str, list[ToolDef]], dict[str, str]]:
    """Tools by server, and the error for each server that could not be read."""

    async def one(name: str) -> list[ToolDef]:
        async with asyncio.timeout(TIMEOUT_SECONDS):
            return await _list_tools(name, servers[name])

    results = await asyncio.gather(*(one(name) for name in servers), return_exceptions=True)
    tools: dict[str, list[ToolDef]] = {}
    errors: dict[str, str] = {}
    for name, result in zip(servers, results):
        if isinstance(result, BaseException):
            errors[name] = f"{type(result).__name__}: {result}"
        else:
            tools[name] = result
    return tools, errors

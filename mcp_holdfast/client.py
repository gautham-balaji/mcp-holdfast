"""Ask MCP servers which tools they offer."""

import asyncio

from mcp import Client, StdioServerParameters

from mcp_holdfast.registry.model import ToolDef

TIMEOUT_SECONDS = 30
MAX_PAGES = 100


async def fetch_tools(name: str, client: Client) -> list[ToolDef]:
    """Every tool a connected server offers right now, never from a cache."""
    tools: list[ToolDef] = []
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
        async with asyncio.timeout(TIMEOUT_SECONDS), Client(servers[name]) as client:
            return await fetch_tools(name, client)

    results = await asyncio.gather(*(one(name) for name in servers), return_exceptions=True)
    tools: dict[str, list[ToolDef]] = {}
    errors: dict[str, str] = {}
    for name, result in zip(servers, results):
        if isinstance(result, BaseException):
            errors[name] = f"{type(result).__name__}: {result}"
        else:
            tools[name] = result
    return tools, errors

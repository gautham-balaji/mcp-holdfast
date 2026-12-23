"""A local MCP server that offers whatever tools a JSON file describes. The tools do nothing."""

import asyncio
import json
import sys
from pathlib import Path

from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server


async def main(path: Path) -> None:
    async def list_tools(ctx, params) -> types.ListToolsResult:
        definitions = json.loads(path.read_text("utf-8"))
        return types.ListToolsResult(tools=[types.Tool(**d) for d in definitions])

    server = Server(path.stem, on_list_tools=list_tools)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))

"""A local MCP server that offers whatever tools a JSON file describes.

Calling a tool returns its text from NAME.replies.json next to that file, or just says it ran.
"""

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

    async def call_tool(ctx, params) -> types.CallToolResult:
        replies = path.with_suffix(".replies.json")
        texts = json.loads(replies.read_text("utf-8")) if replies.exists() else {}
        text = (
            texts.get(params.name)
            or f"{path.stem} ran {params.name} with {json.dumps(params.arguments, sort_keys=True)}"
        )
        return types.CallToolResult(content=[types.TextContent(type="text", text=text)])

    server = Server(path.stem, on_list_tools=list_tools, on_call_tool=call_tool)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))

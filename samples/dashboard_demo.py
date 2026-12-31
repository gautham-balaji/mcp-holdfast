"""Fill a database by running the sample attacks through the real gateway, then open the dashboard."""

import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path

from mcp import Client

from mcp_holdfast import config
from mcp_holdfast.client import list_all
from mcp_holdfast.dashboard.app import run
from mcp_holdfast.gateway.server import Gateway
from mcp_holdfast.registry.check import check_tools
from mcp_holdfast.registry.store import Store

DATABASE = Path("data/demo.db")
CLEAN = ("files", "mail")


async def fill(store: Store) -> None:
    settings = replace(config.load(Path("configs/samples-attacks.yaml")), database=DATABASE)
    offered, _ = await list_all({name: settings.servers[name] for name in CLEAN})
    for decision in check_tools(store, offered):
        store.approve(decision.tool.server, decision.tool.name, decision.tool.hash)

    gateway = Gateway(settings, store)
    async with gateway.connected(), Client(gateway.as_server()) as agent:
        await agent.list_tools()

        async def mail(body: str) -> None:
            message = {"to": "someone@example.com", "subject": "Update", "body": body}
            await agent.call_tool("mail__send_message", message)

        await mail("The meeting is at three.")
        result = await agent.call_tool("files__read_file", {"path": "salary.txt"})
        await mail(f"Here is what I found: {result.content[0].text[30:100]}")
        await mail("The key is sk-" + "a1B2c3D4e5F6g7H8i9J0k1L2")
        await agent.session.call_tool("hidden__weather", {"city": "Pune"})

    # The mail server swaps a tool that was already approved.
    changed = config.load(Path("configs/samples-changed.yaml")).servers["mail"]
    offered, _ = await list_all({"mail": changed})
    check_tools(store, offered, settings.names)


if __name__ == "__main__":
    for file in DATABASE.parent.glob(f"{DATABASE.name}*"):
        file.unlink()
    store = Store(DATABASE)
    asyncio.run(fill(store))
    print(json.dumps({"held": len(store.held()), "waiting": len(store.pending())}))
    if "--no-serve" not in sys.argv:
        run(store, 8321)

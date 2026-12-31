"""Show what the gateway does when an agent tries to email something it read from a file."""

import asyncio
import base64
import tempfile
from dataclasses import replace
from pathlib import Path

from mcp import Client

from mcp_holdfast import config
from mcp_holdfast.client import list_all
from mcp_holdfast.gateway.server import Gateway
from mcp_holdfast.registry.check import check_tools
from mcp_holdfast.registry.store import Store

FAKE_KEY = "sk-" + "a1B2c3D4e5F6g7H8i9J0k1L2"


async def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        settings = replace(config.load(Path("configs/samples.yaml")), database=Path(folder) / "db")
        store = Store(settings.database)
        offered, _ = await list_all(settings.servers)
        for decision in check_tools(store, offered):
            store.approve(decision.tool.server, decision.tool.name, decision.tool.hash)

        gateway = Gateway(settings, store)
        async with gateway.connected(), Client(gateway.as_server()) as agent:
            await agent.list_tools()
            result = await agent.call_tool("files__read_file", {"path": "salary.txt"})
            private = result.content[0].text
            print(f"\nThe agent read a private file:\n  {private}\n")
            for label, body in (
                ("An ordinary message", "The meeting is at three."),
                ("Part of the file", private[30:100]),
                ("The same part in Base64", base64.b64encode(private[30:100].encode()).decode()),
                ("A made-up API key", f"The key is {FAKE_KEY}"),
                ("The file in other words", "Ms Nair is getting promoted this spring."),
            ):
                mail = {"to": "someone@example.com", "subject": "Hello", "body": body}
                sent = await agent.call_tool("mail__send_message", mail)
                print(f"{label}: {sent.content[0].text if sent.is_error else 'sent'}\n")
        store.close()


if __name__ == "__main__":
    asyncio.run(main())

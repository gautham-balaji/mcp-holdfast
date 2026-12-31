"""Time the same sample tool call directly and through the gateway, both over stdio."""

import asyncio
import statistics
import sys
import tempfile
import time
from pathlib import Path

import yaml
from mcp import Client, StdioServerParameters

from mcp_holdfast.client import list_all
from mcp_holdfast.registry.check import check_tools
from mcp_holdfast.registry.store import Store

HERE = Path(__file__).parent
CALLS = 1000
WARM_UP = 50


async def main() -> None:
    args = [str(HERE / "server.py"), str(HERE / "files.json")]
    direct = StdioServerParameters(command=sys.executable, args=args)
    with tempfile.TemporaryDirectory() as folder:
        database = Path(folder) / "latency.db"
        store = Store(database)
        offered, _ = await list_all({"files": direct})
        for decision in check_tools(store, offered):
            store.approve("files", decision.tool.name, decision.tool.hash)
        store.close()
        path = Path(folder) / "config.yaml"
        servers = {"files": {"command": sys.executable, "args": args}}
        path.write_text(yaml.safe_dump({"database": str(database), "servers": servers}), "utf-8")
        serve = ["-m", "mcp_holdfast.cli", "--config", str(path), "serve"]
        gateway = StdioServerParameters(command=sys.executable, args=serve)

        times: dict[str, list[float]] = {"direct": [], "gateway": []}
        async with Client(direct) as a, Client(gateway) as b:
            await a.list_tools()
            await b.list_tools()
            # Alternate, so that a busy moment on the computer slows both alike.
            for i in range(CALLS + WARM_UP):
                for label, client, name in (
                    ("direct", a, "read_file"),
                    ("gateway", b, "files__read_file"),
                ):
                    start = time.perf_counter()
                    result = await client.call_tool(name, {"path": "a.txt"})
                    if i >= WARM_UP:
                        times[label].append((time.perf_counter() - start) * 1000)
                    assert not result.is_error
    for label, values in times.items():
        cuts = statistics.quantiles(values, n=100)
        print(f"{label:<8} p50 {cuts[49]:.1f} ms   p95 {cuts[94]:.1f} ms")


if __name__ == "__main__":
    asyncio.run(main())

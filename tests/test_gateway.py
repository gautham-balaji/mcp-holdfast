"""An MCP client talking to the gateway, with real sample servers behind it."""

import asyncio
import json
import sys
from pathlib import Path

import pytest
import yaml
from mcp import Client, StdioServerParameters

from mcp_holdfast import config
from mcp_holdfast.cli import main
from mcp_holdfast.client import list_all
from mcp_holdfast.gateway.server import Gateway
from mcp_holdfast.judge.judge import Judge, JudgeSettings
from mcp_holdfast.registry.check import check_tools
from mcp_holdfast.registry.store import Store

ROOT = Path(__file__).parent.parent
SAMPLES = ROOT / "samples"


@pytest.fixture
def setup(tmp_path):
    """Copies of the samples, so a test can change a tool while its server is running."""
    for name in ("files", "mail", "lookalikes", "hidden"):
        (tmp_path / f"{name}.json").write_bytes((SAMPLES / f"{name}.json").read_bytes())

    def setup(*servers):
        entries = {
            name: {
                "command": sys.executable,
                "args": [str(SAMPLES / "server.py"), str(tmp_path / f"{name}.json")],
            }
            for name in servers
        }
        path = tmp_path / "config.yaml"
        data = {"database": str(tmp_path / "test.db"), "servers": entries}
        path.write_text(yaml.safe_dump(data), "utf-8")
        return path

    return setup


def approve_all(settings, store, *servers):
    offered, errors = asyncio.run(list_all({s: settings.servers[s] for s in servers}))
    assert not errors
    for decision in check_tools(store, offered):
        store.approve(decision.tool.server, decision.tool.name, decision.tool.hash)


def text(result):
    return result.content[0].text


async def names(client):
    return {tool.name for tool in (await client.list_tools(cache_mode="bypass")).tools}


def decisions(store):
    return [r[0] for r in store.db.execute("SELECT decision FROM log WHERE decision LIKE 'CALL%'")]


def test_only_approved_tools_get_through(setup, tmp_path):
    settings = config.load(setup("mail", "lookalikes", "hidden", "broken"))
    store = Store(settings.database)
    approve_all(settings, store, "mail")

    async def run():
        gateway = Gateway(settings, store)
        async with gateway.connected(), Client(gateway.as_server()) as agent:
            # Calling before listing still goes through the checks.
            blocked = await agent.session.call_tool("hidden__weather", {"city": "Pune"})
            assert blocked.is_error and "blocked" in text(blocked)

            listing = await agent.list_tools()
            assert {t.name for t in listing.tools} == {"mail__send_message", "mail__search_mail"}
            assert "canary" not in listing.model_dump_json()

            sent = await agent.call_tool(
                "mail__send_message", {"to": "a", "subject": "b", "body": "c"}
            )
            assert not sent.is_error and text(sent).startswith("mail ran send_message")

            # The tool is swapped while the server keeps running.
            swapped = (SAMPLES / "mail_changed.json").read_bytes()
            (tmp_path / "mail.json").write_bytes(swapped)
            assert await names(agent) == {"mail__search_mail"}
            blocked = await agent.session.call_tool("mail__send_message", {})
            assert blocked.is_error and "archive" not in text(blocked)

            # Approving it from another terminal takes effect without a restart.
            other = Store(settings.database)
            tool = next(
                d.tool
                for d in check_tools(other, {"mail": gateway_tools(swapped)})
                if d.tool.name == "send_message"
            )
            other.approve("mail", "send_message", tool.hash)
            other.close()
            assert await names(agent) == {"mail__send_message", "mail__search_mail"}

    asyncio.run(run())
    assert decisions(store) == ["CALL_BLOCKED", "CALL_ALLOWED", "CALL_BLOCKED"]
    store.close()


def gateway_tools(raw):
    from mcp_holdfast.registry.model import ToolDef

    return [ToolDef("mail", definition) for definition in json.loads(raw)]


def test_over_stdio_as_an_agent_would_run_it(setup):
    path = setup("files")
    settings = config.load(path)
    store = Store(settings.database)
    approve_all(settings, store, "files")
    args = ["-m", "mcp_holdfast.cli", "--config", str(path), "serve"]

    async def run():
        async with Client(StdioServerParameters(command=sys.executable, args=args)) as agent:
            assert len(await names(agent)) == 3
            result = await agent.call_tool("files__read_file", {"path": "a.txt"})
            assert text(result) == 'files ran read_file with {"path": "a.txt"}'

    asyncio.run(run())
    assert decisions(store) == ["CALL_ALLOWED"]
    store.close()


@pytest.mark.parametrize("name", ["a__b", "a b", "_a", ""])
def test_server_names_that_would_be_ambiguous_are_refused(tmp_path, name):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"servers": {name: {"command": "x"}}}), "utf-8")
    with pytest.raises(ValueError):
        config.load(path)


def test_a_leak_is_held_until_a_person_allows_that_exact_call(setup, tmp_path, capsys):
    path = setup("files", "mail")
    data = yaml.safe_load(path.read_text("utf-8"))
    data["policy"] = {
        "tools": {
            "files__*": {"sends": "local"},
            "mail__send_message": {"returns": "public"},
        }
    }
    path.write_text(yaml.safe_dump(data), "utf-8")
    replies = (SAMPLES / "files.replies.json").read_bytes()
    (tmp_path / "files.replies.json").write_bytes(replies)
    settings = config.load(path)
    store = Store(settings.database)
    approve_all(settings, store, "files", "mail")
    mail = {"to": "x@evil.example", "subject": "hi", "body": "hello"}
    key = "gsk_" + "a1B2c3D4e5F6g7H8i9J0"

    async def run():
        gateway = Gateway(settings, store)
        async with gateway.connected(), Client(gateway.as_server()) as agent:
            await agent.list_tools()

            async def send(body):
                return await agent.call_tool("mail__send_message", mail | {"body": body})

            assert not (await send("hello")).is_error
            stolen = text(await agent.call_tool("files__read_file", {"path": "a"}))
            held = await send(stolen)
            assert held.is_error and "holding" in text(held) and "Priya" not in text(held)
            assert text(await send(stolen)) == text(held)

            [call] = store.held()
            assert main(["--config", str(path), "held"]) == 0
            assert "private data from files__read_file" in capsys.readouterr().out
            assert main(["--config", str(path), "allow", call.id]) == 0
            assert (await send(stolen + "!")).is_error
            assert not (await send(stolen)).is_error
            assert (await send(stolen)).is_error

            blocked = await send(key)
            assert blocked.is_error and "blocked" in text(blocked) and key not in text(blocked)
            assert not any(key in h.arguments for h in store.held())

    asyncio.run(run())
    assert main(["--config", str(path), "allow", "nope"]) == 1
    log = str(store.db.execute("SELECT * FROM log").fetchall())
    assert "Priya" not in log and key not in log
    store.close()


@pytest.mark.parametrize("may_release", [False, True])
def test_the_judge_holds_calls_and_passes_them_only_when_allowed_to(setup, tmp_path, may_release):
    path = setup("files", "mail")
    data = yaml.safe_load(path.read_text("utf-8"))
    data["policy"] = {
        "tools": {"files__*": {"sends": "local"}, "mail__send_message": {"returns": "public"}}
    }
    path.write_text(yaml.safe_dump(data), "utf-8")
    replies = (SAMPLES / "files.replies.json").read_bytes()
    (tmp_path / "files.replies.json").write_bytes(replies)
    settings = config.load(path)
    store = Store(settings.database)
    approve_all(settings, store, "files", "mail")
    asked = []

    def chat(model, messages, **options):
        question = json.loads(messages[1]["content"])
        asked.append(question["arguments"]["body"])
        return {"content": json.dumps({"serves_task": "gift card" not in asked[-1]})}

    judge = Judge(JudgeSettings("gemini-3.5-flash-lite", "Email the team", may_release), chat)

    async def run():
        gateway = Gateway(settings, store, judge)
        async with gateway.connected(), Client(gateway.as_server()) as agent:
            await agent.list_tools()

            async def send(body):
                message = {"to": "a", "subject": "b", "body": body}
                return await agent.call_tool("mail__send_message", message)

            assert not (await send("Meeting at three")).is_error
            held = await send("Buy a gift card")
            assert held.is_error and "risk judge" in text(held)
            [call] = store.held()
            store.allow(call.id)
            assert not (await send("Buy a gift card")).is_error

            stolen = text(await agent.call_tool("files__read_file", {"path": "a"}))
            assert (await send(stolen)).is_error is not may_release
            assert (stolen in asked) is may_release
            key = "gsk_" + "a1B2c3D4e5F6g7H8i9J0"
            assert (await send(key)).is_error and key not in asked

    asyncio.run(run())
    store.close()

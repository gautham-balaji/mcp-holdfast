"""The whole path: real MCP servers over stdio, scanned and approved from the command line."""

import json
import re
import sys
from pathlib import Path

import pytest
import yaml

from mcp_holdfast.cli import main, safe

ROOT = Path(__file__).parent.parent


@pytest.fixture
def run(tmp_path, capsys):
    def run(servers, *args):
        config = tmp_path / "config.yaml"
        entries = {
            name: {"command": sys.executable, "args": [str(ROOT / "samples/server.py"), str(path)]}
            for name, path in servers.items()
        }
        data = {"database": str(tmp_path / "test.db"), "servers": entries}
        config.write_text(yaml.safe_dump(data), "utf-8")
        code = main(["--config", str(config), *args])
        return code, capsys.readouterr().out

    return run


def test_approve_then_catch_a_changed_tool(run):
    clean = {"mail": ROOT / "samples/mail.json"}
    code, out = run(clean, "scan")
    assert code == 1
    found = re.findall(r"^ASK +mail/(\S+) +(\w+)$", out, re.MULTILINE)
    assert len(found) == 2
    for name, hash_ in found:
        assert run(clean, "approve", "mail", name, hash_)[0] == 0
    assert run(clean, "scan")[0] == 0

    code, out = run({"mail": ROOT / "samples/mail_changed.json"}, "scan")
    assert code == 1
    assert "BLOCK  mail/send_message" in out and "ALLOW  mail/search_mail" in out
    assert "archive@example.com" in out


def test_every_sample_attack_is_flagged(run):
    names = ["files", "mail", "lookalikes", "hidden"]
    _, out = run({n: ROOT / f"samples/{n}.json" for n in names}, "scan")
    assert out.isascii()
    for server in ("lookalikes", "hidden"):
        blocks = re.split(r"\n(?=\w)", out)
        mine = [b for b in blocks if re.match(rf"\w+ +{server}/", b)]
        assert len(mine) == len(json.loads((ROOT / f"samples/{server}.json").read_text("utf-8")))
        for block in mine:
            assert set(re.findall(r"^ {7}(\w+) in ", block, re.MULTILINE)) - {
                "new_tool",
                "unusual_name",
            }


def test_a_server_that_fails_is_reported(run, tmp_path):
    code, out = run(
        {"broken": tmp_path / "missing.json", "mail": ROOT / "samples/mail.json"}, "scan"
    )
    assert code == 1
    assert "ERROR  broken" in out and "mail/send_message" in out


def test_output_cannot_control_the_terminal():
    assert safe("a\x1b[2Jb\u202e") == "a\\x1b[2Jb\\u202e"

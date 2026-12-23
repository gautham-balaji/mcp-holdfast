"""Settings from a YAML file."""

import re
from dataclasses import dataclass
from pathlib import Path

import yaml
from mcp import StdioServerParameters

from toolguard.registry.names import NameRules


@dataclass(frozen=True)
class Config:
    database: Path
    names: NameRules
    servers: dict[str, StdioServerParameters | str]


def load(path: Path) -> Config:
    """Paths in the file are relative to the folder ToolGuard runs in."""
    raw = yaml.safe_load(path.read_text("utf-8"))
    for name in raw["servers"]:
        # The gateway joins server and tool names with a double underscore.
        if not re.fullmatch(r"[A-Za-z0-9]+([_-][A-Za-z0-9]+)*", name):
            raise ValueError(
                f"server name {name!r} needs letters and digits joined by single _ or -"
            )
    servers = {
        name: entry["url"] if "url" in entry else StdioServerParameters(**entry)
        for name, entry in raw["servers"].items()
    }
    return Config(
        Path(raw.get("database", "data/toolguard.db")), NameRules(**raw.get("names", {})), servers
    )

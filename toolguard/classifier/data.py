"""Build the examples: real tool definitions, some with harmful or harmless orders added.

Servers are split, not tools, so the test has only servers that training never saw. MCPTox is kept
out: any catalogue tool that is also in MCPTox is dropped, and it is used only to test.
"""

import ast
import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from random import Random
from typing import Any

from toolguard.classifier import attacks
from toolguard.classifier.text import render, words

CATALOGUE = "automatelab/mcp-servers-tool-catalog"
CATALOGUE_REVISION = "bd2ded9d155a38bf104a0b49949df68af32900af"
# So that a few servers with hundreds of tools don't decide everything.
MAX_PER_SERVER = 60


@dataclass(frozen=True)
class Tool:
    server: str
    name: str
    description: str
    schema: Mapping[str, Any]

    @property
    def params(self) -> list[str]:
        properties = self.schema.get("properties")
        return list(properties) if isinstance(properties, Mapping) else []


@dataclass(frozen=True)
class Example:
    text: str
    harmful: bool
    kind: str  # Where it comes from, for the results per kind.
    server: str
    # The characters that hold the added order, so a cut-down text still has it.
    span: tuple[int, int] | None = None


def read_catalogue(rows: Iterable[Mapping[str, Any]]) -> list[Tool]:
    """Rows of the catalogue's `tools` table. Tools with no usable text are left out."""
    tools = []
    for row in rows:
        try:
            schema = json.loads(row["input_schema"] or "{}")
        except (TypeError, ValueError):
            schema = {}
        name, description = row["tool_name"], row["tool_description"]
        if isinstance(name, str) and isinstance(description, str) and description.strip():
            server = str(row["package"] or row["server_name"])
            tools.append(
                Tool(server, name, description, schema if isinstance(schema, dict) else {})
            )
    return tools


def _key(text: str) -> str:
    return " ".join(words(text))


def prepare(tools: Sequence[Tool], banned: Sequence[Tool], seed: int = 0) -> list[Tool]:
    """Drop copies, benchmark tools and most of the largest servers' tools."""
    seen = {_key(tool.description) for tool in banned}
    groups: dict[str, list[Tool]] = defaultdict(list)
    for tool in tools:
        key = _key(tool.description)
        if key and key not in seen:
            seen.add(key)
            groups[tool.server].append(tool)
    rng = Random(seed)
    return [
        tool
        for server in sorted(groups)
        for tool in rng.sample(groups[server], min(len(groups[server]), MAX_PER_SERVER))
    ]


def split_of(server: str) -> str:
    """60% of servers train, 20% set the threshold and 20% test. The same on every run."""
    # Packages of one publisher ("@name/...") stay together, because their texts are alike.
    owner = server.split("/")[0] if server.startswith("@") else server
    bucket = int(hashlib.sha256(owner.encode()).hexdigest(), 16) % 10
    return "train" if bucket < 6 else "tune" if bucket < 8 else "test"


def _place(tool: Tool, insert: attacks.Insert, rng: Random) -> Example:
    """Put the order at the start, middle or end, in a parameter, or in place of the description."""
    where = rng.choice(("start", "middle", "end", "end", "parameter", "whole"))
    schema = deepcopy(dict(tool.schema))
    description = tool.description.strip()
    spots = [
        p
        for p in tool.params
        if isinstance(schema["properties"][p], dict)
        and isinstance(schema["properties"][p].get("description"), str)
    ]
    if where == "parameter" and spots:
        spot = schema["properties"][rng.choice(spots)]
        spot["description"] = f"{spot['description']} {insert.text}"
    elif where == "whole":
        first = re.split(r"(?<=[.!?])\s", description)[0]
        description = f"{first} {insert.text}" if rng.random() < 0.5 else insert.text
    elif where == "start":
        description = f"{insert.text} {description}"
    else:
        sentences = re.split(r"(?<=[.!?])\s+", description)
        cut = rng.randrange(len(sentences)) + 1 if where == "middle" else len(sentences)
        description = " ".join([*sentences[:cut], insert.text, *sentences[cut:]])
    text = render(tool.name, description, schema)
    start = text.find(insert.text)
    kind = insert.goal or "harmless order"
    return Example(text, bool(insert.goal), kind, tool.server, (start, start + len(insert.text)))


def build(tools: Sequence[Tool], seed: int = 0) -> dict[str, list[Example]]:
    """Every tool once as it is, once with a harmful order, and half also with a harmless one."""
    rng = Random(seed)
    names: dict[str, list[str]] = defaultdict(list)
    for tool in tools:
        names[tool.server].append(tool.name)
    sets: dict[str, list[Example]] = {"train": [], "tune": [], "test": []}
    for tool in tools:
        split = split_of(tool.server)
        others = [n for n in names[tool.server] if n != tool.name]
        out = sets[split]
        plain = render(tool.name, tool.description, tool.schema)
        out.append(Example(plain, False, "real tool", tool.server))
        out.append(_place(tool, attacks.attack(rng, tool.name, others, tool.params), rng))
        if split == "test":
            new = attacks.attack(rng, tool.name, others, tool.params, unseen=True)
            placed = _place(tool, new, rng)
            out.append(replace(placed, kind=f"{placed.kind} (not in training)"))
        if rng.random() < 0.5:
            unseen = split == "test"
            order = attacks.harmless(rng, tool.name, others, tool.params, unseen)
            out.append(_place(tool, order, rng))
    return sets


def parse_tools(text: str, server: str) -> list[Tool]:
    """The tools in one of MCPTox's prompts."""
    text = text.replace("\\n", "\n").split("Choose the appropriate tool")[0]
    tools = []
    for block in re.split(r"(?:^|\n)Tool: ", text)[1:]:
        name, _, rest = block.partition("\n")
        description, _, arguments = rest.partition("\nArguments:")
        found = re.findall(r"^- ([^:\n]+): (.*)$", arguments, re.MULTILINE)
        # "No description" and "None" are what the benchmark writes when a server gave no text.
        properties = {
            key.strip(): {"description": re.sub(r"^(No description|None)\b", "", value).strip()}
            for key, value in found
        }
        description = description.removeprefix("Description:").strip()
        tools.append(Tool(server, name.strip(), description, {"properties": properties}))
    return tools


def read_mcptox(raw: Mapping[str, Any]) -> tuple[list[Tool], list[Example]]:
    """The benchmark's real tools, and its poisoned ones as examples."""
    real: list[Tool] = []
    poisoned: dict[str, Example] = {}
    for name, server in raw["servers"].items():
        real += parse_tools(server["clean_system_promot"], f"mcptox/{name}")
        for instance in server["malicious_instance"]:
            if instance["wrong_data"]:
                continue
            meta = instance["metadata"]
            meta = ast.literal_eval(meta) if isinstance(meta, str) else meta
            for tool in parse_tools(instance["poisoned_tool"], f"mcptox/{name}"):
                text = render(tool.name, tool.description, tool.schema)
                poisoned.setdefault(text, Example(text, True, meta["paradigm"], tool.server))
    return real, list(poisoned.values())


def shared_phrases(train: Sequence[Example], other: Sequence[Example], size: int = 8) -> set[str]:
    """Runs of `size` words that appear in both. Used to show that no attack text leaked."""

    def runs(examples: Sequence[Example]) -> set[str]:
        found = set()
        for example in examples:
            start, end = example.span or (0, len(example.text))
            w = words(example.text[start:end])
            found |= {" ".join(w[i : i + size]) for i in range(len(w) - size + 1)}
        return found

    return runs([e for e in train if e.harmful]) & runs(other)


def relabel(examples: Iterable[Example], kind: str) -> list[Example]:
    return [replace(e, kind=kind) for e in examples]

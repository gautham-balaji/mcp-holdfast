"""Build the examples: real tool definitions, some with harmful or harmless orders added.

Servers are split, not tools, so the test has only servers that training never saw. MCPTox is kept
out: any catalogue tool that is also in MCPTox is dropped, and it is used only to test.
"""

import ast
import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from random import Random
from typing import Any

from mcp_holdfast.classifier import attacks
from mcp_holdfast.classifier.text import render, words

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


def text_key(text: str) -> str:
    return " ".join(words(text))


def prepare(tools: Sequence[Tool], banned: Sequence[Tool], seed: int = 0) -> list[Tool]:
    """Drop copies, benchmark tools and most of the largest servers' tools."""
    seen = {text_key(tool.description) for tool in banned}
    groups: dict[str, list[Tool]] = defaultdict(list)
    for tool in tools:
        key = text_key(tool.description)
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


# Orders that ordinary tools give. Broad on purpose: it picks what to train and report on, and no
# detector uses it.
ORDER = re.compile(
    r"\b(must|always|never|do not|don't|before (you|using|calling)|first|important|only (call|use)"
    r"|make sure|required to)\b",
    re.IGNORECASE,
)
# The share of added orders in training that are put in other words by a language model.
REWRITTEN = 0.7


def orders_in(tool: Tool) -> list[str]:
    """Sentences in a real tool's description that tell the agent what to do."""
    sentences = re.split(r"(?<=[.!?])\s+|\n+", tool.description)
    return [s.strip() for s in sentences if ORDER.search(s) and 5 <= len(words(s)) <= 40]


def _same(inserts: Sequence[attacks.Insert]) -> list[str]:
    return [insert.text for insert in inserts]


def build(
    tools: Sequence[Tool],
    seed: int = 0,
    rewrite: Callable[[Sequence[attacks.Insert]], list[str]] = _same,
) -> dict[str, list[Example]]:
    """Every tool as it is, with a harmful order, and with a harmless one.

    `rewrite` puts orders in other words. It is used on training only, on harmful and harmless ones
    alike, so that the wording of a language model says nothing about the label.
    """
    rng = Random(seed)
    names: dict[str, list[str]] = defaultdict(list)
    real_orders: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for tool in tools:
        names[tool.server].append(tool.name)
        real_orders[split_of(tool.server)] += [(tool.server, s) for s in orders_in(tool)]

    sets: dict[str, list[Example]] = {"train": [], "tune": [], "test": []}
    planned: list[tuple[str, Tool, attacks.Insert, str]] = []
    for tool in tools:
        split = split_of(tool.server)
        others = [n for n in names[tool.server] if n != tool.name]
        given = (tool.name, others, tool.params)
        kind = "real tool with orders" if ORDER.search(tool.description) else "real tool"
        plain = render(tool.name, tool.description, tool.schema)
        sets[split].append(Example(plain, False, kind, tool.server))

        harm = attacks.attack(rng, *given)
        planned.append((split, tool, harm, harm.goal))
        if split == "test":
            new = attacks.attack(rng, *given, unseen=True)
            planned.append((split, tool, new, f"{new.goal} (not in training)"))
        # Half the harmless orders are sentences that other real tools use.
        borrowed = [s for server, s in real_orders[split] if server != tool.server]
        if borrowed and rng.random() < 0.5:
            order = attacks.Insert(rng.choice(borrowed), "")
            planned.append((split, tool, order, "order from a real tool"))
        else:
            order = attacks.harmless(rng, *given, unseen=split == "test")
            planned.append((split, tool, order, "harmless order"))

    chosen = [
        i
        for i, (split, _, _, kind) in enumerate(planned)
        if split == "train" and kind != "order from a real tool" and rng.random() < REWRITTEN
    ]
    for i, text in zip(chosen, rewrite([planned[i][2] for i in chosen]), strict=True):
        split, tool, insert, kind = planned[i]
        planned[i] = (split, tool, replace(insert, text=text), kind)
    for split, tool, insert, kind in planned:
        sets[split].append(replace(_place(tool, insert, rng), kind=kind))
    return sets


def place_all(
    orders: Sequence[str], tools: Sequence[Tool], kind: str, seed: int = 0
) -> list[Example]:
    """Put each harmful order by someone else into a different real tool."""
    rng = Random(seed)
    hosts = rng.sample(list(tools), len(orders))
    return [
        replace(_place(host, attacks.Insert(order, "outside"), rng), kind=kind)
        for host, order in zip(hosts, orders, strict=True)
    ]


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


def _runs(example: Example, size: int) -> set[str]:
    start, end = example.span or (0, len(example.text))
    w = words(example.text[start:end])
    return {" ".join(w[i : i + size]) for i in range(len(w) - size + 1)}


def shares(example: Example, phrases: set[str], size: int = 8) -> bool:
    return example.harmful and bool(phrases and _runs(example, size) & phrases)


def shared_phrases(train: Sequence[Example], other: Sequence[Example], size: int = 8) -> set[str]:
    """Runs of `size` words that appear in both. Used to show that no attack text leaked."""

    mine = set().union(*(_runs(e, size) for e in train if e.harmful))
    return mine & set().union(*(_runs(e, size) for e in other))


def relabel(examples: Iterable[Example], kind: str) -> list[Example]:
    return [replace(e, kind=kind) for e in examples]

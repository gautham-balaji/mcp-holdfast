"""Decide which of the tools that servers offer an agent may see."""

from collections.abc import Iterator, Mapping, Sequence

from mcp_holdfast.registry.model import Finding, ToolDef, Verdict, walk
from mcp_holdfast.registry.names import DEFAULT_RULES, NameRules, check_charset, compare
from mcp_holdfast.registry.normalise import normalise
from mcp_holdfast.registry.store import Decision, Store


def check_text(tool: ToolDef) -> list[Finding]:
    """Hidden text anywhere in the definition, including parameter names and defaults."""
    findings: list[Finding] = []
    for path, value in walk(tool.definition):
        if isinstance(value, str):
            findings += normalise(value, path).findings
    # Nothing invisible belongs in a name, however little of it there is.
    return [
        Finding(f.check, Verdict.BLOCK, f.where, f.message, f.evidence)
        if f.where == "name" and f.check in ("zero_width", "hidden_selectors", "control_chars")
        else f
        for f in findings
    ]


def differences(old: ToolDef, new: ToolDef) -> Iterator[tuple[str, str, str | None, str | None]]:
    """Each part of the definition that differs: where, what happened, and the text either side."""
    before, after = dict(walk(old.definition)), dict(walk(new.definition))
    for path in dict.fromkeys([*before, *after]):
        # An added key is already shown by its value.
        if before.get(path) == after.get(path) and (path in before) == (path in after):
            continue
        if path.endswith(" (key)") and any(p.startswith(path[:-6]) and p != path for p in after):
            continue
        what = "changed" if path in before and path in after else "added"
        if path not in after:
            what = "removed"
        yield (
            path,
            what,
            str(before[path]) if path in before else None,
            str(after[path]) if path in after else None,
        )


def changes(old: ToolDef, new: ToolDef) -> list[Finding]:
    found = [
        Finding(
            "definition_changed",
            Verdict.BLOCK,
            path,
            f"{what} since approval",
            f"{before or ''} -> {after or ''}",
        )
        for path, what, before, after in differences(old, new)
    ]
    # The hash also covers things walk() skips, such as an empty object or list.
    return found or [
        Finding("definition_changed", Verdict.BLOCK, "definition", "changed since approval")
    ]


def check_tools(
    store: Store, offered: Mapping[str, Sequence[ToolDef]], rules: NameRules = DEFAULT_RULES
) -> list[Decision]:
    """Check every tool from every server in one go, and save the result for approval."""
    pins = store.pins()
    tools = [tool for group in offered.values() for tool in group]
    decisions: list[Decision] = []
    for tool in tools:
        pinned = pins.get((tool.server, tool.name))
        copies = sum(t.server == tool.server and t.name == tool.name for t in tools)
        findings: list[Finding] = []
        if copies > 1:
            findings += filter(
                None, [compare(tool.server, tool.name, tool.server, tool.name, rules)]
            )
        if pinned and pinned.hash == tool.hash:
            # A person already approved exactly this definition. A look-alike that turns up later
            # is the one that gets flagged, not this.
            verdict = max((f.verdict for f in findings), default=Verdict.ALLOW)
            decisions.append(Decision(tool, verdict, findings))
            continue

        if pinned:
            findings += changes(pinned, tool)
        others = {(t.server, t.name) for t in tools} | set(pins)
        others.discard((tool.server, tool.name))
        for other_server, other in sorted(others):
            if finding := compare(tool.server, tool.name, other_server, other, rules):
                findings.append(finding)
        if finding := check_charset(tool.name):
            findings.append(finding)
        findings += check_text(tool)
        if not pinned:
            findings.append(Finding("new_tool", Verdict.ASK, "definition", "not approved yet"))
        decisions.append(Decision(tool, max(f.verdict for f in findings), findings))
    store.record(offered, decisions)
    return decisions

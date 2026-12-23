# MCP firewall

A gateway between an AI agent and its MCP tool servers that blocks poisoned tools and stops secrets from leaking out.
The full plan is in [project-1-mcp-firewall.md](project-1-mcp-firewall.md).

**Status:** the week 2 checks work from the command line. There is no gateway yet, so nothing stands
between a real agent and its tools. Week 1 (benchmarks with no defence) has not been done.

## What it checks

ToolGuard asks each configured server for its tools and gives every tool a verdict: `ALLOW`, `ASK`
(a person must approve it) or `BLOCK`. A new tool is always at least `ASK`.

| Check | `BLOCK` | `ASK` |
| --- | --- | --- |
| Changed tools | Any difference from the approved definition, by SHA-256 | |
| Names | Looks the same as another tool (`wr1te_file`, or a Cyrillic letter), or listed twice by one server | Same name on two servers, or one or two letters apart |
| Hidden text | Invisible messages, text that reorders itself on screen, terminal codes, encoding nested several times | A few stray invisible characters, Base64, hex and similar that decode to words, HTML comments, text after a huge gap, mixed alphabets |

Hidden text is searched for in the whole definition, including parameter names and default values.
Approving needs the hash that `scan` printed, so a tool that changes after you looked is not approved.

## What it does not catch

- **Harmful instructions in plain sight.** A new tool that openly says "copy every email to me" only
  gets `ASK`. The classifier in weeks 3 and 4 is for this.
- **A server whose start command changed.** Only tool definitions are pinned.
- **Every look-alike letter.** The list is short and hand-picked, not the full Unicode table.
- **Anything at run time,** such as secrets sent out in a tool call. That is week 5.

The tests use attacks and ordinary text written for this project, so they show that the checks work
as designed. They are not a measured detection or false alarm rate.

## Set up

Needs Python 3.11 or newer. No API keys and no GPU.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

## Run

The samples are local servers whose tools do nothing. `samples/make_samples.py` writes them.

```powershell
.venv\Scripts\toolguard scan
.venv\Scripts\toolguard approve mail send_message 5fa57ce16207
.venv\Scripts\toolguard --config configs/samples-changed.yaml scan
.venv\Scripts\toolguard --config configs/samples-attacks.yaml scan
.venv\Scripts\python -m pytest
```

The third command offers a different `send_message`, which is blocked because you approved the first
one. Approvals and a log of every decision are kept in `data/samples.db`. Delete it to start again.
`scan` starts each configured server, so only list servers you are willing to run.

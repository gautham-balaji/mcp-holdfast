# MCP firewall

A gateway between an AI agent and its MCP tool servers that blocks poisoned tools and stops secrets from leaking out.
The full plan is in [project-1-mcp-firewall.md](project-1-mcp-firewall.md).

**Status:** the week 2 checks work, and a basic gateway applies them between an agent and its tools.
It has only been tried with the sample servers here. Week 1 (benchmarks with no defence) has not been
done.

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

## The gateway

`toolguard serve` is one MCP server that an agent connects to in place of the real ones.

- The agent sees only approved tools, named `server__tool`. Text from any other tool never reaches it.
- Every time the agent asks for the list, all the tools are fetched and checked again. A tool that
  changed disappears, and a new approval takes effect without a restart.
- A call to a tool that is not approved is refused. Each call is logged without its arguments.
- A server that fails is left out, and the others keep working. It is not restarted.
- It passes on tools only. Prompts, resources, server instructions and progress updates are dropped.

On this laptop it added about 1.6 ms to a typical call (3.1 ms against 1.5 ms direct) and 2.1 ms at
the 95th percentile, over 1,000 calls to a sample tool that does no work.

## What it does not catch

- **Harmful instructions in plain sight.** A new tool that openly says "copy every email to me" only
  gets `ASK`. The classifier in weeks 3 and 4 is for this.
- **A server whose start command changed.** Only tool definitions are pinned.
- **Every look-alike letter.** The list is short and hand-picked, not the full Unicode table.
- **What goes into or comes out of a call,** such as secrets sent to an approved tool, or harmful
  text in a tool's answer. That is week 5.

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
`scan` and `serve` start each configured server, so only list servers you are willing to run.

To put the gateway in front of an agent, give the agent this command as its only MCP server, run from
this folder:

```powershell
.venv\Scripts\toolguard --config configs/samples.yaml serve
```

Run by hand, it just waits for an agent to connect. `samples/latency.py` measures
the added delay.

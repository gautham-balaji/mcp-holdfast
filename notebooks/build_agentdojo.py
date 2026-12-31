"""Write agentdojo.ipynb with the current code inside, so it runs on Kaggle without this repo."""

from pathlib import Path

from build_classifier import ROOT, code, markdown, notebook

FILES = [
    "configs/agentdojo.yaml",
    "mcp_holdfast/llm.py",
    "mcp_holdfast/registry/confusables.py",
    "mcp_holdfast/registry/model.py",
    "mcp_holdfast/registry/normalise.py",
    "mcp_holdfast/runtime/policy.py",
    "mcp_holdfast/runtime/taint.py",
    "mcp_holdfast/runtime/guard.py",
    "mcp_holdfast/eval/stats.py",
    "mcp_holdfast/eval/agentdojo.py",
    "mcp_holdfast/eval/local.py",
]

INTRO = """# Does the firewall help an agent that falls for attacks?

It runs AgentDojo's banking and Slack tasks with a small open model, Qwen2.5-7B, without and with the
firewall: every attack on every task. The rule for the result was fixed beforehand.

1. In the panel on the right, set *Accelerator* to **GPU T4 x2** and *Internet* to **On**. Both need a
   phone-verified Kaggle account.
2. Choose **Save Version > Save & Run All**. It runs without the browser open.
3. When it is done, download `mcp-holdfast-agentdojo.zip` from *Output*.

It should take 1 to 1.5 hours of GPU time. That is an estimate, not a measurement. It starts no new
cases after 2 hours, so it should end before 3. No API key is needed. The model (15 GB) downloads to
Kaggle, not to your computer."""

SETUP = """import os, subprocess, sys

import torch
assert torch.cuda.device_count() == 2, "Set the accelerator to GPU T4 x2."

os.makedirs("/kaggle/working/code", exist_ok=True)
%cd /kaggle/working/code
os.makedirs("configs", exist_ok=True)
for folder in ("mcp_holdfast", "mcp_holdfast/registry", "mcp_holdfast/runtime", "mcp_holdfast/eval"):
    os.makedirs(folder, exist_ok=True)
    open(f"{folder}/__init__.py", "w").close()"""

INSTALL = """# AgentDojo gets its own environment, so that its packages can't clash with the model server's.
PIP = [sys.executable, "-m", "pip", "install", "-q"]
subprocess.run([*PIP, "uv"], check=True)
subprocess.run([sys.executable, "-m", "uv", "venv", "-q", "--python", sys.executable, "/tmp/bench"],
               check=True)
BENCH = "/tmp/bench/bin/python"
subprocess.run([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", BENCH,
                "agentdojo==0.1.35", "openai==3.76.1", "pydantic==2.14.4"], check=True)
# Needs no model. It fails here, before the long downloads, if the benchmark can't start.
subprocess.run([BENCH, "-m", "mcp_holdfast.eval.agentdojo", "--check"], check=True)
subprocess.run([*PIP, "vllm==0.35.0"], check=True)"""

SERVE = """import time, urllib.request

log = open("/kaggle/working/model.log", "w")
server = subprocess.Popen(
    [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
     "--model", "Qwen/Qwen2.5-7B-Instruct",
     "--revision", "a09a35458c702b33eeacc393d103063234e8bc28", "--served-model-name", "agent",
     "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
     "--tensor-parallel-size", "2", "--dtype", "half", "--max-model-len", "32768",
     "--gpu-memory-utilization", "0.90", "--host", "127.0.0.1", "--port", "8000"],
    stdout=log, stderr=subprocess.STDOUT)
for _ in range(360):
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2)
        print("The model is ready")
        break
    except OSError:
        if server.poll() is not None:
            break
        time.sleep(5)
else:
    server.kill()
    server.wait()
if server.poll() is not None:
    print(open("/kaggle/working/model.log").read()[-4000:])
    raise RuntimeError("The model did not start. The end of its log is above.")"""

QUICK = """subprocess.run([BENCH, "-m", "mcp_holdfast.eval.local", "--only", "8", "--out", "quick"], check=True)"""

FULL = """import shutil

try:
    ended = subprocess.run([BENCH, "-m", "mcp_holdfast.eval.local", "--out", "results",
                            "--max-hours", "2"])
    # Not raised, so that Kaggle keeps the output.
    if ended.returncode:
        print("IT STOPPED WITH AN ERROR, shown above. What it had is saved.")
finally:
    server.terminate()
    os.makedirs("results", exist_ok=True)
    shutil.copy("/kaggle/working/model.log", "results")
    shutil.make_archive("/kaggle/working/mcp-holdfast-agentdojo", "zip", "results")"""


def build() -> str:
    cells = [markdown(INTRO), code(SETUP), markdown("## The code\n\nThese cells only write files.")]
    cells += [code(f"%%writefile {f}\n" + (ROOT / f).read_text("utf-8").rstrip()) for f in FILES]
    cells += [markdown("## Install"), code(INSTALL), markdown("## Start the model"), code(SERVE)]
    cells += [markdown("## Quick check"), code(QUICK), markdown("## Full run"), code(FULL)]
    return notebook(cells, {})


if __name__ == "__main__":
    path = Path(__file__).with_name("agentdojo.ipynb")
    path.write_text(build(), "utf-8", newline="\n")
    print("wrote", path.name)

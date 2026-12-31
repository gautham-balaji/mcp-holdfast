"""Write classifier.ipynb with the current code inside, so it runs in Colab without this repo."""

import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
FILES = [
    "mcp_holdfast/eval/stats.py",
    "mcp_holdfast/classifier/text.py",
    "mcp_holdfast/classifier/attacks.py",
    "mcp_holdfast/classifier/data.py",
    "mcp_holdfast/classifier/score.py",
    "mcp_holdfast/classifier/rewrite.py",
    "mcp_holdfast/classifier/model.py",
    "mcp_holdfast/classifier/run.py",
]

INTRO = """# Train the mcp-holdfast classifier, version 2

It learns to spot harmful instructions in the descriptions of an AI agent's tools, then compares
itself with other detectors on tools and attacks it has never seen.

1. Choose **Runtime > Change runtime type > T4 GPU**. On Kaggle, turn on the GPU and the internet in
   the settings on the right.
2. Run the cells from top to bottom. The quick check comes first, so a problem shows up early.
3. Keep the tab open during the full run. Colab stops when it is left idle. If it does, run the cells
   again: rewording carries on where it stopped, unless Colab gave you a new machine.
4. The last cell downloads the results. The report starts with whether the model passed the rule that
   was set before training.

No API key is needed. The notebook downloads public data and models from Hugging Face and GitHub to
Colab, not to your computer."""

SETUP = """import os

for folder in ("mcp_holdfast/eval", "mcp_holdfast/classifier"):
    os.makedirs(folder, exist_ok=True)
    open(f"{folder}/__init__.py", "w").close()
open("mcp_holdfast/__init__.py", "w").close()

import torch
assert torch.cuda.is_available(), "No GPU. Choose Runtime > Change runtime type > T4 GPU."
print(torch.cuda.get_device_name())"""

QUICK = """from pathlib import Path
from mcp_holdfast.classifier.run import main

main(Path("quick"), quick=True);"""

GUARD = """## Full run

`PROMPT_GUARD` adds Meta's Prompt Guard 2 to the comparison. It is off because Meta asks you to accept
its licence first. To add it, open https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M, accept
the licence if you agree with it, save a Hugging Face read token in Colab's Secrets (the key icon) as
`HF_TOKEN`, and set `PROMPT_GUARD = True`. Everything else works without it."""

FULL = """PROMPT_GUARD = False

if PROMPT_GUARD:
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
main(Path("results"), prompt_guard=PROMPT_GUARD);"""

SAVE = """import shutil

shutil.make_archive("mcp-holdfast-classifier", "zip", "results")
try:
    from google.colab import files
    files.download("mcp-holdfast-classifier.zip")
except ImportError:
    print("On Kaggle, download mcp-holdfast-classifier.zip from the Output panel.")"""


def markdown(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": text.splitlines(True),
    }


def notebook(cells: list[dict], metadata: dict) -> str:
    for number, cell in enumerate(cells):
        cell["id"] = f"cell-{number}"
    metadata = {
        **metadata,
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    }
    content = {"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(content, indent=1, ensure_ascii=False) + "\n"


def build() -> str:
    cells = [markdown(INTRO), code(SETUP), markdown("## The code\n\nThese cells only write files.")]
    cells += [code(f"%%writefile {f}\n" + (ROOT / f).read_text("utf-8").rstrip()) for f in FILES]
    cells += [markdown("## Quick check"), code(QUICK), markdown(GUARD), code(FULL)]
    cells += [markdown("## Download the results"), code(SAVE)]
    return notebook(cells, {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}})


if __name__ == "__main__":
    path = Path(__file__).with_name("classifier.ipynb")
    path.write_text(build(), "utf-8", newline="\n")
    print("wrote", path.name)

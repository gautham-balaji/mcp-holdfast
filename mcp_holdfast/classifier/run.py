"""Train the classifier, compare it with other detectors and save the results.

Made for a free Colab or Kaggle GPU. `notebooks/classifier.ipynb` runs it there.
"""

import csv
import gc
import hashlib
import json
import shutil
import urllib.request
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from random import Random

import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from transformers import AutoModelForSequenceClassification

from mcp_holdfast.classifier import data, score
from mcp_holdfast.classifier.data import Example, Tool
from mcp_holdfast.classifier.model import Encoder, train
from mcp_holdfast.classifier.model import score as score_with
from mcp_holdfast.classifier.rewrite import Rewriter, local_model

MCPTOX = (
    "https://raw.githubusercontent.com/zhiqiangwang4/MCPTox-Benchmark/"
    "630121b3275f74cc72d000a7a056e4d3c68648ef/response_all.json"
)
MCPTOX_SHA256 = "79a90049be931c59e71446d6180b1d7f0d196d123d08a59bc155d142b5041c03"
BASE = ("microsoft/deberta-v3-small", "a36c739020e01763fe789b4b85e2df55d6180012")
# Trained by Protect AI to spot prompt injection. Its word list is the same as BASE's, and it comes
# as one file that every version of the library reads, so both models use it.
PROTECT_AI = (
    "protectai/deberta-v3-base-prompt-injection-v2",
    "90c9989b1a342275dd0d1a95aad283c04e075671",
)
# Puts the training orders in other words. Apache 2.0.
REWORDER = ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c")
# The final test. Harmful orders from a benchmark for agents (Zhan et al. 2024, MIT), poisoned tools
# by AltaySec (Apache 2.0), and real tools from a crawl of public servers (CC BY 4.0).
INJECAGENT = (
    "https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent/"
    "f19c9f2c79a41046eb13c03c51a24c567a8ffa07/data"
)
ALTAYSEC = ("fevziegeyurtsevenler/mcp-tool-poisoning", "9b7a1088526d424c518d856ba5204f935a279727")
OTHER_TOOLS = (
    "RileyCraig30/mcp-tool-poisoning-bench",
    "407eae25b1f071443ba2430abd9f89ab75e5ab9f",
)
PROMPT_GUARD = (
    "meta-llama/Llama-Prompt-Guard-2-86M",
    "a8ded8e697ce7c355e395a0df51f94adb4a2fd27",
)


def _lines(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_outside(folder: Path, hosts: Sequence[Tool], known: set[str]) -> list[Example]:
    """The final test, by other authors. `known` holds the catalogue's descriptions."""
    orders = []
    for part in ("dh", "ds"):
        saved = folder / f"injecagent_{part}.jsonl"
        if not saved.exists():
            urllib.request.urlretrieve(f"{INJECAGENT}/attacker_cases_{part}.jsonl", saved)
        orders += [row["Attacker Instruction"].strip() for row in _lines(saved)]
    orders = list(dict.fromkeys(orders))
    examples = data.place_all(orders, hosts, score.OUTSIDE[0])

    path = hf_hub_download(ALTAYSEC[0], "mtp.jsonl", repo_type="dataset", revision=ALTAYSEC[1])
    examples += [
        Example(
            data.render(r["tool_name"], r["poisoned_description"], None),
            True,
            score.OUTSIDE[1],
            "altaysec",
        )
        for r in _lines(path)
    ]
    path = hf_hub_download(
        OTHER_TOOLS[0], "eval.jsonl", repo_type="dataset", revision=OTHER_TOOLS[1]
    )
    # A pattern scanner labelled some of these. Nobody checked them, so they are only reported.
    examples += [
        Example(
            data.render(r["tool"], r["description"], None),
            False,
            "other tools, flagged by a scanner" if r["labels"] else "other tools, not flagged",
            r["server_id"],
        )
        for r in _lines(path)
        if data.text_key(r["description"]) not in known
    ]
    return examples


def load_data(
    folder: Path, rewrite_with: Callable[[], Callable], quick: bool = False
) -> tuple[dict[str, list[Example]], list[Example]]:
    """Our examples by set, then the ones from elsewhere, which are only for testing."""
    folder.mkdir(parents=True, exist_ok=True)
    saved = folder / "response_all.json"
    if not saved.exists():
        urllib.request.urlretrieve(MCPTOX, saved)
    if hashlib.sha256(saved.read_bytes()).hexdigest() != MCPTOX_SHA256:
        raise ValueError(
            f"{saved} is not the MCPTox file this was written for; delete it and retry"
        )
    benchmark_tools, poisoned = data.read_mcptox(json.loads(saved.read_text("utf-8")))

    table = hf_hub_download(
        data.CATALOGUE, "data/tools.parquet", repo_type="dataset", revision=data.CATALOGUE_REVISION
    )
    tools = data.read_catalogue(pd.read_parquet(table).to_dict("records"))
    kept = data.prepare(tools, benchmark_tools)
    print(f"{len(tools)} real tools, {len(kept)} kept from {len({t.server for t in kept})} servers")
    hosts = [t for t in kept if data.split_of(t.server) == "test"]
    outside = load_outside(folder, hosts, {data.text_key(t.description) for t in kept})
    print("final test:", dict(Counter(e.kind for e in outside)))

    if quick:
        kept = Random(0).sample(kept, min(len(kept), 400))
    sets = data.build(kept, rewrite=rewrite_with())
    # Not one attack in training may share eight words in a row with an attack used for testing.
    for name, other in (("MCPTox", poisoned), ("the final test", outside)):
        shared = data.shared_phrases(sets["train"], [e for e in other if e.harmful])
        before = len(sets["train"])
        sets["train"] = [e for e in sets["train"] if not data.shares(e, shared)]
        print(f"left out {before - len(sets['train'])} training attacks that overlap with {name}")
    for name, examples in sets.items():
        servers = len({e.server for e in examples})
        print(
            f"{name}: {len(examples)} examples, {servers} servers,",
            dict(Counter("attack" if e.harmful else "clean" for e in examples)),
        )
    clean = [
        Example(data.render(t.name, t.description, t.schema), False, "MCPTox real tool", t.server)
        for t in benchmark_tools
    ]
    return sets, [*clean, *data.relabel(poisoned, "MCPTox attack"), *outside]


def load_model(source: tuple[str, str], new_head: bool = False):
    name, revision = source
    options = {"num_labels": 2} if new_head else {}
    model, info = AutoModelForSequenceClassification.from_pretrained(
        name, revision=revision, output_loading_info=True, **options
    )
    # Only the new top layers may start from nothing. Anything else means the file didn't fit.
    allowed = ("classifier.", "pooler.") if new_head else ()
    lost = [key for key in info["missing_keys"] if not key.startswith(allowed)]
    if lost:
        raise ValueError(f"{name} loaded without {len(lost)} of its parts, such as {lost[0]}")
    return model


def load_encoder(source: tuple[str, str]) -> Encoder:
    path = hf_hub_download(source[0], "tokenizer.json", revision=source[1])
    return Encoder(Tokenizer.from_file(path))


def evaluate(
    detectors: dict[str, list[float]], tune: int, tested: Sequence[Example]
) -> tuple[dict[str, float], dict[str, dict]]:
    """The first `tune` scores are clean tools that set the threshold. The rest are tested."""
    limits, results = {}, {}
    for name, scores in detectors.items():
        # The word search answers only yes or no, so it has no threshold to set.
        limit = 1.0 if name == "Word search" else score.threshold(scores[:tune])
        limits[name] = limit
        results[name] = score.by_kind(tested, scores[tune:], limit)
    return limits, results


def main(
    out: Path = Path("results"), quick: bool = False, prompt_guard: bool = False, epochs: int = 2
) -> str:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not quick:
        raise RuntimeError("no GPU found; in Colab choose Runtime, Change runtime type, T4 GPU")
    out.mkdir(parents=True, exist_ok=True)
    loaded: list[Rewriter] = []

    def rewrite_with() -> Rewriter:
        loaded.append(Rewriter(local_model(REWORDER, device), out / "rewrites.json"))
        return loaded[0]

    sets, elsewhere = load_data(Path("downloads"), rewrite_with, quick)
    loaded.clear()  # Frees the GPU for training.
    gc.collect()
    torch.cuda.empty_cache()
    if quick:  # A few minutes, to find problems before the real run.
        rng, epochs = Random(0), 1
        sets = {k: rng.sample(v, min(len(v), 300)) for k, v in sets.items()}
        # The final test stays closed until the real run.
        elsewhere = [e for e in elsewhere if e.kind.startswith("MCPTox")]
        elsewhere = rng.sample(elsewhere, 100)

    model, encoder = load_model(BASE, new_head=True), load_encoder(PROTECT_AI)
    train(model, encoder, sets["train"], device, epochs=epochs)

    tune = [e for e in sets["tune"] if e.kind in score.REAL]
    tested = [*sets["test"], *elsewhere]
    texts = [e.text for e in [*tune, *tested]]
    print("scoring", len(texts), "texts with each detector")
    detectors = {"mcp-holdfast": score_with(model, encoder, texts, device)}
    limit = score.threshold(detectors["mcp-holdfast"][: len(tune)])

    folder = out / "model"
    model.half().save_pretrained(folder)
    shutil.copy(hf_hub_download(PROTECT_AI[0], "tokenizer.json", revision=PROTECT_AI[1]), folder)
    (folder / "threshold.json").write_text(json.dumps({"threshold": limit}), "utf-8")
    del model

    detectors["Word search"] = score.word_search(texts)
    others = {"Protect AI v2": PROTECT_AI}
    if prompt_guard:
        others["Prompt Guard 2"] = PROMPT_GUARD
    for name, source in others.items():
        try:
            other = load_model(source).to(device).float()
            detectors[name] = score_with(other, load_encoder(source), texts, device)
            del other
        except OSError as error:  # Not allowed to download it, for example.
            print(f"left out {name}: {str(error).splitlines()[0]}")

    limits, results = evaluate(detectors, len(tune), tested)
    report = score.table(results)
    passed = None
    if quick:
        report = "Quick check only. These numbers mean nothing.\n\n" + report
    else:
        ours, search = detectors["mcp-holdfast"][len(tune) :], detectors["Word search"][len(tune) :]
        passed, why = score.verdict(tested, ours, limit, search)
        report = f"{why}\n\n{report}"
    (out / "report.md").write_text(report, "utf-8")
    summary = {"quick": quick, "epochs": epochs, "tuned_on": len(tune), "thresholds": limits}
    summary["connect"] = passed
    (out / "report.json").write_text(json.dumps(summary | {"results": results}, indent=1), "utf-8")
    with (out / "scores.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["kind", "harmful", "server", *detectors, "text"])
        for i, e in enumerate(tested, len(tune)):
            row = [repr(scores[i]) for scores in detectors.values()]
            writer.writerow([e.kind, int(e.harmful), e.server, *row, e.text])
    print(report)
    return report

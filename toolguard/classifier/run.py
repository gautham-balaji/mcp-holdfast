"""Train the classifier, compare it with other detectors and save the results.

Made for a free Colab or Kaggle GPU. `notebooks/classifier.ipynb` runs it there.
"""

import csv
import hashlib
import json
import shutil
import urllib.request
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from random import Random

import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from transformers import AutoModelForSequenceClassification

from toolguard.classifier import data, score
from toolguard.classifier.data import Example
from toolguard.classifier.model import Encoder, train
from toolguard.classifier.model import score as score_with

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
PROMPT_GUARD = (
    "meta-llama/Llama-Prompt-Guard-2-86M",
    "a8ded8e697ce7c355e395a0df51f94adb4a2fd27",
)


def load_data(folder: Path) -> tuple[dict[str, list[Example]], list[Example], list[Example]]:
    """Our examples, then MCPTox's real tools and its poisoned ones."""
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
    sets = data.build(kept)
    print(f"{len(tools)} real tools, {len(kept)} kept from {len({t.server for t in kept})} servers")
    for name, examples in sets.items():
        servers = len({e.server for e in examples})
        print(
            f"{name}: {len(examples)} examples, {servers} servers,",
            dict(Counter("attack" if e.harmful else "clean" for e in examples)),
        )
    if shared := data.shared_phrases(sets["train"], poisoned):
        raise ValueError(f"training attacks share phrases with MCPTox: {sorted(shared)[:5]}")
    clean = [
        Example(data.render(t.name, t.description, t.schema), False, "MCPTox real tool", t.server)
        for t in benchmark_tools
    ]
    return sets, clean, data.relabel(poisoned, "MCPTox attack")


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
    out: Path = Path("results"), quick: bool = False, prompt_guard: bool = False, epochs: int = 3
) -> str:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not quick:
        raise RuntimeError("no GPU found; in Colab choose Runtime, Change runtime type, T4 GPU")
    out.mkdir(parents=True, exist_ok=True)
    sets, benchmark_clean, poisoned = load_data(Path("downloads"))
    if quick:  # A few minutes, to find problems before the real run.
        rng, epochs = Random(0), 1
        sets = {k: rng.sample(v, min(len(v), 300)) for k, v in sets.items()}
        benchmark_clean, poisoned = benchmark_clean[:60], rng.sample(poisoned, 60)

    model, encoder = load_model(BASE, new_head=True), load_encoder(PROTECT_AI)
    train(model, encoder, sets["train"], device, epochs=epochs)

    tune = [e for e in sets["tune"] if e.kind == "real tool"]
    tested = [*sets["test"], *benchmark_clean, *poisoned]
    texts = [e.text for e in [*tune, *tested]]
    print("scoring", len(texts), "texts with each detector")
    detectors = {"ToolGuard": score_with(model, encoder, texts, device)}
    limit = score.threshold(detectors["ToolGuard"][: len(tune)])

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
    if quick:
        report = "Quick check only. These numbers mean nothing.\n\n" + report
    (out / "report.md").write_text(report, "utf-8")
    summary = {"quick": quick, "epochs": epochs, "tuned_on": len(tune), "thresholds": limits}
    (out / "report.json").write_text(json.dumps(summary | {"results": results}, indent=1), "utf-8")
    with (out / "scores.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["kind", "harmful", "server", *detectors, "text"])
        for i, e in enumerate(tested, len(tune)):
            row = [round(scores[i], 5) for scores in detectors.values()]
            writer.writerow([e.kind, int(e.harmful), e.server, *row, e.text])
    print(report)
    return report

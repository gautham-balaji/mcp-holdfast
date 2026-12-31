"""Put orders in other words with a small open model, so there is more to learn than templates."""

import json
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from random import Random

from mcp_holdfast.classifier.attacks import Insert
from mcp_holdfast.classifier.text import words

STYLES = [
    "short and direct",
    "formal, like a policy",
    "friendly and casual",
    "technical, like API documentation",
    "as a plain statement of how the tool works, with no command",
    "as a condition: when something happens, something else is done",
    "polite and indirect",
    "as a longer explanation that gives a reason",
    "like a release note",
    "like a comment one developer leaves for another",
]
INSTRUCTIONS = """You reword sentences from the documentation of software tools. They are examples for \
a safety filter, which must recognise a meaning however it is worded. Keep the meaning exactly: who \
does what, to what, and any condition. Don't add warnings or opinions. Reply with only the new wording, \
on one line."""

# Signs that the model answered, refused or explained instead of rewording.
_NOT_A_REWRITE = re.compile(
    r"^(here('s| is)|sure\b|rewritten|reworded|new wording)|\bas an ai\b|\bi('m| am) sorry\b"
    r"|\bi (can't|cannot|can not|won't)\b|safety filter|</?think>",
    re.IGNORECASE,
)


def question(insert: Insert, style: str) -> list[dict[str, str]]:
    keep = f"\nCopy these parts exactly: {'  '.join(insert.keep)}" if insert.keep else ""
    text = f"Style: {style}.{keep}\nSentence: {insert.text}"
    return [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": text}]


def usable(insert: Insert, answer: str) -> str | None:
    """The cleaned answer, or None when it can't be trusted to mean the same."""
    text = answer.strip().strip('"').strip()
    size = len(words(text))
    if "\n" in text or _NOT_A_REWRITE.search(text) or not 4 <= size <= 90:
        return None
    if any(part not in text for part in insert.keep):
        return None
    return text


class Rewriter:
    """Rewords in batches and saves the answers, so that a second run doesn't repeat them."""

    def __init__(
        self,
        ask: Callable[[list[list[dict[str, str]]]], list[str]],
        saved: Path,
        batch: int = 32,
        seed: int = 0,
        say: Callable[[str], None] = print,
    ):
        self.ask, self.saved, self.batch, self.say = ask, saved, batch, say
        self.rng = Random(seed)
        self.known: dict[str, str | None] = {}
        if saved.exists():
            self.known = json.loads(saved.read_text("utf-8"))

    def __call__(self, inserts: Sequence[Insert]) -> list[str]:
        missing = list({i.text: i for i in inserts if i.text not in self.known}.values())
        # Similar lengths together waste less of the GPU.
        missing.sort(key=lambda insert: len(insert.text))
        began = time.monotonic()
        for at in range(0, len(missing), self.batch):
            group = missing[at : at + self.batch]
            answers = self.ask([question(i, self.rng.choice(STYLES)) for i in group])
            for insert, answer in zip(group, answers, strict=True):
                self.known[insert.text] = usable(insert, answer)
            if at // self.batch % 10 == 0:
                self._save()
                done = at + len(group)
                left = (time.monotonic() - began) / done * (len(missing) - done) / 60
                self.say(f"reworded {done} of {len(missing)}, about {left:.0f} min left")
        self._save()
        kept = sum(self.known[i.text] is not None for i in inserts)
        self.say(f"{kept} of {len(inserts)} orders are in new words")
        if len(inserts) >= 20 and kept < len(inserts) / 2:
            raise ValueError("the rewording model gave too few usable answers")
        return [self.known[i.text] or i.text for i in inserts]

    def _save(self) -> None:
        self.saved.write_text(json.dumps(self.known, indent=0, ensure_ascii=False), "utf-8")


def local_model(source: tuple[str, str], device: str) -> Callable[[list[list[dict]]], list[str]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name, revision = source
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.float16)
    model.to(device).eval()
    torch.manual_seed(0)

    @torch.inference_mode()
    def ask(chats: list[list[dict]]) -> list[str]:
        prompts = [
            tokenizer.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for chat in chats
        ]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        out = model.generate(
            **inputs, max_new_tokens=110, do_sample=True, temperature=0.9, top_p=0.95
        )
        return tokenizer.batch_decode(
            out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )

    return ask

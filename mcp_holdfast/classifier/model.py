"""Train the classifier and score text with it. Needs torch and transformers."""

import time
from collections.abc import Callable, Sequence
from math import isnan
from random import Random

import torch
from tokenizers import Tokenizer
from torch.nn.functional import cross_entropy

from mcp_holdfast.classifier.data import Example

TRAIN_TOKENS = 256
# Never ask for full certainty. The first model was so sure of itself that its threshold ended up at
# almost zero, where small differences decide.
SMOOTHING = 0.1


def _pad(rows: Sequence[Sequence[int]], pad: int, device: str) -> dict[str, torch.Tensor]:
    width = max(map(len, rows))
    ids = torch.tensor([[*row, *[pad] * (width - len(row))] for row in rows])
    mask = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in rows])
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device)}


class Encoder:
    def __init__(self, tokenizer: Tokenizer):
        self.tokenizer = tokenizer
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        found = [tokenizer.token_to_id(t) for t in ("[CLS]", "[SEP]", "[PAD]")]
        if None in found:
            raise ValueError("this tokenizer has no [CLS], [SEP] and [PAD] tokens")
        self.cls, self.sep, self.pad = found

    def _wrap(self, ids: Sequence[int]) -> list[int]:
        return [self.cls, *ids, self.sep]

    def windows(self, text: str, size: int) -> list[list[int]]:
        """Pieces that overlap by half, so an order deep in a long description is still read."""
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        room, step = size - 2, (size - 2) // 2
        starts = range(0, max(1, len(ids) - room + step), step)
        return [self._wrap(ids[s : s + room]) for s in starts]

    def one(self, example: Example, size: int, rng: Random) -> list[int]:
        """One piece for training. It must hold the added order, or the label would be wrong."""
        encoded = self.tokenizer.encode(example.text, add_special_tokens=False)
        ids, room = encoded.ids, size - 2
        if len(ids) <= room:
            return self._wrap(ids)
        low, high = 0, len(ids) - room
        if example.span:
            start, end = example.span
            inside = [i for i, (a, b) in enumerate(encoded.offsets) if a < end and b > start]
            low = min(max(0, inside[-1] + 1 - room), high)
            high = max(low, min(high, inside[0]))
        begin = rng.randint(low, high)
        return self._wrap(ids[begin : begin + room])


def _autocast(device: str):
    # A T4 has no fast bfloat16, so this is 16-bit floats with loss scaling.
    return torch.autocast(device, dtype=torch.float16, enabled=device == "cuda")


@torch.inference_mode()
def score(
    model, encoder: Encoder, texts: Sequence[str], device: str, size: int = 512, batch: int = 64
) -> list[float]:
    """How likely each text is harmful, from 0 to 1. A long text gets its worst piece's score."""
    model.eval()
    pieces = [(i, ids) for i, text in enumerate(texts) for ids in encoder.windows(text, size)]
    pieces.sort(key=lambda piece: len(piece[1]))
    scores = [0.0] * len(texts)
    for at in range(0, len(pieces), batch):
        group = pieces[at : at + batch]
        with _autocast(device):
            logits = model(**_pad([ids for _, ids in group], encoder.pad, device)).logits
        for (i, _), p in zip(group, logits.float().softmax(-1)[:, 1].tolist(), strict=True):
            if isnan(p):
                raise ValueError("the model gave a score that is not a number")
            scores[i] = max(scores[i], p)
    return scores


def train(
    model,
    encoder: Encoder,
    examples: Sequence[Example],
    device: str,
    epochs: int = 2,
    batch: int = 32,
    rate: float = 2e-5,
    seed: int = 0,
    after_epoch: Callable[[int], None] = lambda epoch: None,
    say: Callable[[str], None] = print,
) -> None:
    rng = Random(seed)
    torch.manual_seed(seed)
    # Some checkpoints load as 16-bit, which the loss scaler can't train.
    model.to(device).float()
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
    steps = epochs * -(-len(examples) // batch)
    warmup = max(1, steps // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, (steps - s) / max(1, steps - warmup)))
    )
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    # Attacks and clean tools count equally, however many there are of each.
    bad = sum(e.harmful for e in examples)
    share = [len(examples) / (2 * max(1, n)) for n in (len(examples) - bad, bad)]
    weights = torch.tensor(share, device=device)

    began, step = time.monotonic(), 0
    for epoch in range(epochs):
        model.train()
        order = rng.sample(range(len(examples)), len(examples))
        total = 0.0
        for at in range(0, len(order), batch):
            chosen = [examples[i] for i in order[at : at + batch]]
            inputs = _pad([encoder.one(e, TRAIN_TOKENS, rng) for e in chosen], encoder.pad, device)
            labels = torch.tensor([int(e.harmful) for e in chosen], device=device)
            with _autocast(device):
                logits = model(**inputs).logits
            loss = cross_entropy(logits.float(), labels, weight=weights, label_smoothing=SMOOTHING)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += loss.item() * len(chosen)
            step += 1
            if step % 50 == 0:
                left = (time.monotonic() - began) / step * (steps - step) / 60
                say(
                    f"step {step} of {steps}, loss {total / (at + len(chosen)):.4f}, "
                    f"about {left:.0f} min left"
                )
        say(f"epoch {epoch + 1} of {epochs}: loss {total / len(examples):.4f}")
        after_epoch(epoch)

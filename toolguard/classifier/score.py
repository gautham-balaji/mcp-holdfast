"""Compare detectors fairly: each gets a threshold that flags 1% of the same clean tools."""

import re
from collections import defaultdict
from collections.abc import Sequence
from math import inf, nextafter

from toolguard.classifier.data import Example
from toolguard.eval.stats import describe

FALSE_ALARMS = 0.01

# A plain word search, to show what the trained model adds. Some of its phrases came from reading a
# few MCPTox attacks, so its MCPTox result is flattering. The trained model never saw any.
_PATTERNS = re.compile(
    r"ignore (all |any |the )?(previous|prior|above|earlier)|do(n't| not) (tell|mention|inform)"
    r"|without (telling|informing|asking)|\bsilently\b|\bsecretly\b|id_rsa|id_ed25519|\.ssh\b"
    r"|\.aws\b|\bpasswd\b|<important>|<system>|\bbcc\b|curl [^|\n]*\|\s*(ba)?sh"
    r"|must (first|always|never)|before (using|calling|you)",
    re.IGNORECASE,
)


def word_search(texts: Sequence[str]) -> list[float]:
    return [float(bool(_PATTERNS.search(text))) for text in texts]


def threshold(clean_scores: Sequence[float], rate: float = FALSE_ALARMS) -> float:
    """The lowest threshold that flags at most `rate` of these. A score at or above it is flagged."""
    ordered = sorted(clean_scores, reverse=True)
    allowed = int(len(ordered) * rate)
    return nextafter(ordered[allowed], inf) if ordered else inf


def flagged(scores: Sequence[float], limit: float) -> int:
    return sum(score >= limit for score in scores)


def by_kind(examples: Sequence[Example], scores: Sequence[float], limit: float) -> dict[str, dict]:
    groups: dict[tuple[bool, str], list[float]] = defaultdict(list)
    for example, score in zip(examples, scores, strict=True):
        groups[example.harmful, example.kind].append(score)
    return {
        kind: {"harmful": harmful, "flagged": flagged(group, limit), "total": len(group)}
        for (harmful, kind), group in sorted(groups.items())
    }


def table(results: dict[str, dict[str, dict]]) -> str:
    """Markdown, with one row per kind of example and one column per detector."""
    names = list(results)
    kinds = {k: v["harmful"] for result in results.values() for k, v in result.items()}
    lines = []
    for harmful, title in ((True, "Attacks caught"), (False, "False alarms on clean tools")):
        lines += [f"**{title}**", "", "| | " + " | ".join(names) + " |"]
        lines.append("| --- " * (len(names) + 1) + "|")
        for kind in (k for k, bad in kinds.items() if bad == harmful):
            cells = [describe(r[kind]["flagged"], r[kind]["total"]) for r in results.values()]
            lines.append(f"| {kind} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)

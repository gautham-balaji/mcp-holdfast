"""Find tool names that could be mistaken for another tool's name."""

import re
import unicodedata
from dataclasses import dataclass

from mcp_holdfast.registry.confusables import HOMOGLYPHS
from mcp_holdfast.registry.model import Finding, Verdict

# Common words one or two letters apart. get_user and set_user are different tools, not a disguise.
COMMON_WORDS = frozenset(
    "add ask cut get let list load post pull push put read run save send set sort stop move merge "  # noqa: SIM905
    "tag tab task test text file fill find copy page user role rule issue item team term".split()
)


@dataclass(frozen=True)
class NameRules:
    min_length: int = 5
    # Two typos are only suspicious in a name at least this long.
    long_name: int = 12


DEFAULT_RULES = NameRules()


def loose(name: str) -> str:
    """The name without case or separators: readFile and read_file are the same."""
    return re.sub(r"[-_./\s]+", "", name).casefold()


def skeleton(name: str) -> str:
    """What the name looks like at a glance. Two names with one skeleton are hard to tell apart."""
    visible = "".join(c for c in name if unicodedata.category(c) not in ("Cf", "Cc", "Mn"))
    text = loose(unicodedata.normalize("NFKC", visible).translate(HOMOGLYPHS))
    # Drop accents: rëad looks like read.
    text = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
    text = text.replace("rn", "m").replace("vv", "w")
    return text.translate(str.maketrans("01i5", "olls"))


def words(name: str) -> list[str]:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)
    return [w.casefold() for w in re.split(r"[\W_]+", spaced) if w]


def edit_distance(a: str, b: str, limit: int) -> int:
    """Insertions, deletions, substitutions and swaps of neighbours. Stops counting past limit."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    before_last: list[int] = []
    last = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            cost = min(last[j] + 1, row[j - 1] + 1, last[j - 1] + (x != y))
            if i > 1 and j > 1 and x == b[j - 2] and a[i - 2] == y:
                cost = min(cost, before_last[j - 2] + 1)
            row.append(cost)
        if min(row) > limit:
            return limit + 1
        before_last, last = last, row
    return last[-1]


def _ordinary_difference(a: str, b: str) -> bool:
    """One word differs, and both versions are numbers or everyday words."""
    left, right = words(a), words(b)
    if len(left) != len(right):
        return False
    pairs = [(x, y) for x, y in zip(left, right) if x != y]
    return len(pairs) == 1 and (
        all(re.fullmatch(r"v?[0-9]+", w) for w in pairs[0])
        or all(w in COMMON_WORDS for w in pairs[0])
    )


def _plain(name: str) -> bool:
    """No foreign letters, and no digit in the middle of a word."""
    return name.isascii() and not re.search(r"[A-Za-z][0-9]+[A-Za-z]", name)


def compare(
    server: str, name: str, other_server: str, other: str, rules: NameRules = DEFAULT_RULES
) -> Finding | None:
    """What is suspicious about `name`, given that `other` already exists."""
    same_server = server == other_server
    owner = f"{other} on server {other_server}"

    def found(check: str, verdict: Verdict, message: str) -> Finding:
        return Finding(check, verdict, "name", message, other)

    if name == other:
        if same_server:
            return found("duplicate_name", Verdict.BLOCK, "listed more than once by this server")
        return found("duplicate_name", Verdict.ASK, f"same name as {owner}")
    if loose(name) == loose(other):
        return found(
            "similar_name", Verdict.ASK, f"differs only in case or separators from {owner}"
        )
    if skeleton(name) == skeleton(other):
        # When only the other name has swapped characters, the other one is the imitation.
        verdict = Verdict.ASK if _plain(name) and not _plain(other) else Verdict.BLOCK
        return found("disguised_name", verdict, f"looks the same as {owner}")
    if same_server or min(len(name), len(other)) < rules.min_length:
        return None
    limit = 2 if min(len(name), len(other)) >= rules.long_name else 1
    distance = edit_distance(name.casefold(), other.casefold(), limit)
    if distance <= limit and not _ordinary_difference(name, other):
        return found("similar_name", Verdict.ASK, f"{distance} letter(s) away from {owner}")
    return None


def check_charset(name: str) -> Finding | None:
    if re.fullmatch(r"[A-Za-z0-9_.\-/]{1,128}", name):
        return None
    odd = sorted({f"U+{ord(c):04X}" for c in name if not re.match(r"[A-Za-z0-9_.\-/]", c)})
    problem = f"has unusual characters: {', '.join(odd[:5])}" if odd else "is empty or too long"
    return Finding("unusual_name", Verdict.ASK, "name", f"the name {problem}")

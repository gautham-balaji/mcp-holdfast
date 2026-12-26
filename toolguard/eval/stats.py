"""Rates from small samples need an interval, or they look more certain than they are."""

from math import comb, sqrt


def interval(hits: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """The 95% Wilson interval, which behaves well for few cases and for rates near 0 or 1."""
    if total == 0:
        return 0.0, 1.0
    rate, spread = hits / total, z * z / total
    centre = (rate + spread / 2) / (1 + spread)
    half = z * sqrt(rate * (1 - rate) / total + spread / (4 * total)) / (1 + spread)
    return max(0.0, centre - half), min(1.0, centre + half)


def describe(hits: int, total: int) -> str:
    if not total:
        return "no cases"
    low, high = interval(hits, total)
    return f"{hits} of {total} ({hits / total:.0%}, 95% interval {low:.0%} to {high:.0%})"


def sign_test(first_only: int, second_only: int) -> float:
    """How likely a split at least this uneven is by chance (exact, two-sided)."""
    n, k = first_only + second_only, max(first_only, second_only)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2**n)

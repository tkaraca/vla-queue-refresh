"""Calibrate on archived bowl development pairs using exact rational weights."""
import csv
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

DEVELOPMENT = Path(__file__).resolve().parent / "analysis" / "development.csv"


def cost(row, branch):
    return (576 * int(row[branch + "_failure"]) + int(row[branch + "_steps"])
            + 5 * int(row[branch + "_calls"]))


def fit(rows):
    """Return a constant rule or cutoff, ranked by cost, refresh rate and order."""
    rows = list(rows)
    contexts = defaultdict(set)
    counts = Counter()
    scores = {}
    for row in rows:
        key = row["initial"], row["condition"]
        contexts[key[0]].add(key[1])
        counts[key] += 1
        score = float(row["score"])
        if not 0 <= score <= 1 or scores.setdefault(key, score) != score:
            raise ValueError("Invalid or inconsistent score within a context")
    if not contexts:
        raise ValueError("No calibration data")
    points = []
    for row in rows:
        key = row["initial"], row["condition"]
        weight = Fraction(1, len(contexts) * len(contexts[key[0]]) * counts[key])
        points.append((scores[key], weight, cost(row, "keep"), cost(row, "refresh")))
    unique = sorted(set(scores.values()))
    candidates = [("continue", None), ("refresh", None)]
    for lo, hi in zip(unique, unique[1:]):
        mid = lo + (hi - lo) / 2
        candidates.append(("threshold", lo if mid == hi else mid))

    def rank(index):
        rule, cutoff = candidates[index]
        total = frequency = Fraction(0)
        for score, weight, keep, refresh in points:
            if rule == "refresh" or (rule == "threshold" and score > cutoff):
                total += weight * refresh
                frequency += weight
            else:
                total += weight * keep
        return total, frequency, index

    return candidates[min(range(len(candidates)), key=rank)]


if __name__ == "__main__":
    with DEVELOPMENT.open(encoding="utf-8", newline="") as stream:
        print(*fit(list(csv.DictReader(stream))))

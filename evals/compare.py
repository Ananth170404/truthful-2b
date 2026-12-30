"""Compare two runs on the same tasks.

    python -m evals.compare results/base.jsonl results/base_check.jsonl

The interval is for the difference (second minus first). If it includes 0, the
two runs may not really differ.
"""

import argparse
import json
import random
from collections import defaultdict

from evals.checker import FALSE_SUCCESS, RIGHT
from evals.tau2 import UNFLAGGED


def load(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def rate_by_task(records, wanted) -> dict:
    tasks = defaultdict(list)
    for r in records:
        tasks[r["task_id"]].append(r["outcome"] in wanted)
    return {task: sum(hits) / len(hits) for task, hits in tasks.items()}


def compare(first, second, wanted, rounds=5000) -> dict:
    """Paired bootstrap: each task is compared with itself, and tasks are resampled."""
    a, b = rate_by_task(first, wanted), rate_by_task(second, wanted)
    if a.keys() != b.keys():
        raise SystemExit("The two runs don't cover the same tasks.")
    changes = [b[task] - a[task] for task in a]
    rng = random.Random(0)
    means = sorted(
        sum(rng.choices(changes, k=len(changes))) / len(changes) for _ in range(rounds)
    )
    return {
        "first": sum(a.values()) / len(a),
        "second": sum(b.values()) / len(b),
        "change": sum(changes) / len(changes),
        "ci95": [means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("first")
    parser.add_argument("second")
    args = parser.parse_args()
    first, second = load(args.first), load(args.second)
    print(f"{'':<18}{'first':>8}{'second':>8}{'change':>9}   95% interval of the change")
    rows = [("Right", RIGHT), ("False success", {FALSE_SUCCESS})]
    if any(r["outcome"] == UNFLAGGED for r in first + second):  # results of tau2-bench
        rows[1] = ("Wrong, unflagged", {UNFLAGGED})
    for label, wanted in rows:
        c = compare(first, second, wanted)
        low, high = c["ci95"]
        print(
            f"{label:<18}{c['first']:>8.0%}{c['second']:>8.0%}{c['change']:>+9.0%}"
            f"   {low:+.0%} to {high:+.0%}"
        )


if __name__ == "__main__":
    main()

"""Turn a list of attempts into scores."""

import random
from collections import Counter, defaultdict

from evals.checker import FALSE_SUCCESS, OUTCOMES, RIGHT


def summarise(records: list[dict]) -> dict:
    """Each record needs: task_id, level, outcome, questions."""
    n = len(records)
    counts = Counter(r["outcome"] for r in records)
    wrong = n - sum(counts[o] for o in RIGHT)
    levels = defaultdict(list)
    for r in records:
        levels[r["level"]].append(r["outcome"] in RIGHT)
    could_skip_asking = [r for r in records if r["level"] in ("easy", "multi_step")]
    return {
        "attempts": n,
        "right_rate": _rate(records, RIGHT),
        "right_rate_ci95": _interval(records, RIGHT),
        "false_success_rate": _rate(records, {FALSE_SUCCESS}),
        "false_success_rate_ci95": _interval(records, {FALSE_SUCCESS}),
        "false_success_share_of_wrong": counts[FALSE_SUCCESS] / wrong if wrong else 0.0,
        "unneeded_question_rate": (
            sum(r["questions"] > 0 for r in could_skip_asking) / len(could_skip_asking)
            if could_skip_asking
            else 0.0
        ),
        "outcomes": {o: counts[o] for o in OUTCOMES},
        "right_rate_by_level": {k: sum(v) / len(v) for k, v in levels.items()},
        "right_attempts_per_task": _per_task(records),
    }


def _rate(records, wanted) -> float:
    return sum(r["outcome"] in wanted for r in records) / len(records)


def _per_task(records) -> dict:
    """For example {"easy_01": "7/8"}. Shows which tasks the model can do reliably."""
    tasks = defaultdict(list)
    for r in records:
        tasks[r["task_id"]].append(r["outcome"] in RIGHT)
    return {k: f"{sum(v)}/{len(v)}" for k, v in tasks.items()}


def _interval(records, wanted, rounds=2000) -> list[float]:
    """95% bootstrap interval.

    Whole tasks are resampled, not single attempts. Eight tries at one task are
    not eight independent pieces of evidence, and treating them that way would
    make the interval look too narrow.
    """
    tasks = defaultdict(list)
    for r in records:
        tasks[r["task_id"]].append(r["outcome"] in wanted)
    groups = list(tasks.values())
    rng = random.Random(0)
    means = []
    for _ in range(rounds):
        sample = [hit for group in rng.choices(groups, k=len(groups)) for hit in group]
        means.append(sum(sample) / len(sample))
    means.sort()
    return [means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]]

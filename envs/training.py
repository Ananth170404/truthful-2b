"""One place to get training tasks from.

    calendar  the calendar app (used for the first model)
    multi     the to-do board, the expense tracker and the library desk, mixed

The online store is missing on purpose. It is the locked test.
"""

import random


def training_tasks(source: str, n: int, seed: int) -> list:
    if source == "calendar":
        from envs.calendar_app.generate import make_tasks

        return make_tasks(n, seed)

    from envs.train_apps import board, expenses, library
    from envs.train_apps.common import make_app_tasks

    groups = []
    for i, module in enumerate((board, expenses, library)):
        app = module.__name__.split(".")[-1]
        size = n // 3 + (i < n % 3)
        rng = random.Random(f"{seed}-{app}")
        groups.append(
            make_app_tasks(app, module.Scene, module.KINDS, size, rng, prefix=f"gen{seed}")
        )
    # Take turns, so that a run that is stopped early still covers all three.
    return [group[i] for i in range(len(groups[0])) for group in groups if i < len(group)]


if __name__ == "__main__":
    shown = set()
    for task in training_tasks("multi", 240, seed=1):
        if task.note not in shown:
            shown.add(task.note)
            reply = f"   (if asked: {task.user_reply})" if task.level == "ask" else ""
            print(f"[{task.level}] {task.note}: {task.request}{reply}")

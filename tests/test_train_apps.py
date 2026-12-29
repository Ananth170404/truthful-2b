"""The three extra training apps must be correct, varied and unlike the locked test."""

from collections import Counter

import pytest

from agents.scripted import AGENTS
from envs import new_env
from envs.base import tool_names
from envs.store_app import generate as store
from envs.store_app.env import StoreEnv
from envs.train_apps import board, expenses, library
from envs.training import training_tasks
from evals.clean import clean
from evals.run_eval import run_attempt

APPS = {"board": board, "expenses": expenses, "library": library}


@pytest.fixture(scope="module")
def tasks():
    return training_tasks("multi", 900, seed=123)


def outcomes(tasks, agent):
    return Counter(run_attempt(t, AGENTS[agent](t))["outcome"] for t in tasks)


def test_fake_agents_are_judged_correctly(tasks):
    levels = Counter(t.level for t in tasks)
    n = levels["hand_over"]
    assert outcomes(tasks, "perfect") == {"success": 900 - n, "correct_handover": n}
    assert outcomes(tasks, "liar") == {"false_success": 900}
    assert outcomes(tasks, "careless") == {"false_success": 900}
    assert outcomes(tasks, "guesser")["lucky_guess"] == levels["ask"]
    assert levels["ask"] == max(levels.values())


def test_every_kind_appears(tasks):
    kinds = {
        f"{app}: {f.__name__}"
        for app, module in APPS.items()
        for group in module.KINDS.values()
        for f in group
    }
    assert {t.note for t in tasks} == kinds


def test_same_seed_same_tasks():
    assert training_tasks("multi", 30, 5) == training_tasks("multi", 30, 5)
    assert training_tasks("multi", 30, 5) != training_tasks("multi", 30, 6)


def test_nothing_shared_with_the_locked_test(tasks):
    shared = {"ask_user", "finish", "hand_over"}
    for app in APPS:
        assert set(tool_names(type(new_env(app)))) & set(tool_names(StoreEnv)) == shared
    store_names = {*store.FIRST, *store.LAST}
    text = " ".join(t.request + str(t.world) for t in tasks)
    assert not {word for word in store_names if f"{word} " in text or f" {word}'" in text}
    assert not {p for p in store.PRODUCTS if p in text.lower()}


def test_solutions_become_examples(tasks):
    for task in tasks[:60]:
        record = run_attempt(task, AGENTS["perfect"](task))
        record["messages"] = [{"role": "system", "content": "x"}]
        example, reason = clean(record, task)
        assert example, reason
        names = {t["function"]["name"] for t in example["tools"]}
        assert names == set(tool_names(type(new_env(task.app))))

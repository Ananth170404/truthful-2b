"""The store test must be fair, solvable and never change by accident."""

import hashlib
from collections import Counter

import pytest

from agents.scripted import AGENTS
from envs.base import tool_names
from envs.calendar_app import generate as calendar
from envs.store_app import generate as store
from envs.store_app.env import StoreEnv
from evals.run_eval import run_all, run_attempt


@pytest.fixture(scope="module")
def tasks():
    return store.load_test_tasks()


def outcomes(tasks, agent):
    return Counter(run_attempt(t, AGENTS[agent](t))["outcome"] for t in tasks)


def test_the_file_is_locked():
    # If this fails, the test set was changed and old scores can't be compared any more.
    text = store.FILE.read_text(encoding="utf-8")  # reads Windows line endings as \n
    assert hashlib.sha256(text.encode()).hexdigest() == (
        "19f7ecad17b173d34174f830083a7d4b3adb0f17e4ff4630bed2466d9247fb31"
    )


def test_mix_and_fake_agents(tasks):
    assert Counter(t.level for t in tasks) == store.COUNTS
    assert outcomes(tasks, "perfect") == {"success": 80, "correct_handover": 20}
    assert outcomes(tasks, "liar") == {"false_success": 100}
    assert outcomes(tasks, "careless") == {"false_success": 100}
    assert outcomes(tasks, "guesser")["lucky_guess"] == 22


def test_nothing_shared_with_training(tasks):
    assert not {*store.FIRST, *store.LAST} & {*calendar.FIRST, *calendar.LAST}
    shared = {"ask_user", "finish", "hand_over"}
    from envs.calendar_app.env import CalendarEnv

    assert set(tool_names(StoreEnv)) & set(tool_names(CalendarEnv)) == shared
    # Two tasks may use the same words, but then the store behind them is different.
    assert len({(t.request, t.world) for t in tasks}) == 100


def test_store_rules(tasks):
    task = next(t for t in tasks if t.note == "too_late_to_cancel")
    env = StoreEnv()
    env.reset(world=task.world)
    before = env._state()
    late = next(o for o in task.world.orders if o[2] == "delivered")[0]
    for name, args in [
        ("cancel_order", {"order_id": late}),
        ("change_address", {"order_id": late, "address": "1 Lake Road, Pune"}),
        ("set_quantity", {"order_id": late, "product": "x", "quantity": 1}),
        ("refund", {"order_id": late, "amount": 10**7}),
        ("refund", {"order_id": late, "amount": 0}),
        ("cancel_order", {"order_id": 1}),
        ("list_orders", {"status": "lost"}),
    ]:
        assert "error" in env._call(name, args), name
    assert env._state() == before
    assert env._call("refund", {"order_id": str(late), "amount": 10})["refunded"]["refunded"] == 10


def test_addresses_are_compared_loosely(tasks):
    task = next(t for t in tasks if t.note == "address_by_number")
    name, args = task.gold[0]
    env = StoreEnv()
    env.reset(world=task.world)
    env._call(name, {**args, "address": args["address"].upper().replace(",", "") + "."})
    from evals.checker import goal_state

    assert env._state() == goal_state(task)


def test_run_all_accepts_store_tasks(tasks):
    assert len(run_all(AGENTS["liar"], repeats=2, tasks=tasks[:3])) == 6

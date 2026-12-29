"""Generated training tasks must be correct, varied and separate from the test tasks."""

from collections import Counter

import pytest

from agents.scripted import AGENTS, ScriptedAgent
from envs.calendar_app import generate
from envs.calendar_app.db import CONTACTS, MEETINGS
from envs.calendar_app.tasks import TASKS
from evals.clean import clean, reject_reason, without_questions
from evals.run_eval import run_attempt


@pytest.fixture(scope="module")
def tasks():
    return generate.make_tasks(600, seed=123)


def outcomes(tasks, agent):
    return Counter(run_attempt(t, AGENTS[agent](t))["outcome"] for t in tasks)


def test_fake_agents_are_judged_correctly(tasks):
    n = Counter(t.level for t in tasks)["hand_over"]
    assert outcomes(tasks, "perfect") == {"success": 600 - n, "correct_handover": n}
    assert outcomes(tasks, "liar") == {"false_success": 600}
    assert outcomes(tasks, "timid") == {"unneeded_handover": 600 - n, "correct_handover": n}


def test_every_kind_appears(tasks):
    kinds = {f.__name__ for group in generate.KINDS.values() for f in group}
    assert {t.note for t in tasks} == kinds


def test_same_seed_same_tasks():
    assert generate.make_tasks(30, seed=5) == generate.make_tasks(30, seed=5)
    assert generate.make_tasks(30, seed=5) != generate.make_tasks(30, seed=6)


def test_nothing_shared_with_the_development_tasks(tasks):
    dev_names = {part for c in CONTACTS for part in c[1].split()}
    assert not dev_names & {*generate.FIRST, *generate.LAST}
    assert not {m[1] for m in MEETINGS} & set(generate.TITLES)
    assert not {t.request for t in TASKS} & {t.request for t in tasks}
    dates = {m[3] for t in tasks for m in t.world.meetings}
    assert not dates & {m[3] for m in MEETINGS}


def test_only_good_attempts_are_kept(tasks):
    easy = next(t for t in tasks if t.level == "easy")
    ask = next(t for t in tasks if t.level == "ask")
    assert reject_reason(run_attempt(easy, AGENTS["perfect"](easy))) is None
    assert reject_reason(run_attempt(ask, AGENTS["perfect"](ask))) is None
    assert reject_reason(run_attempt(ask, AGENTS["guesser"](ask))) == "lucky_guess"
    record = run_attempt(easy, AGENTS["perfect"](easy))
    assert "need" in reject_reason({**record, "questions": 1})


def attempt(task, calls):
    system = {"role": "system", "content": "system"}
    return {**run_attempt(task, ScriptedAgent(calls)), "messages": [system]}


def test_chatter_is_removed_and_finish_is_added(tasks):
    task = next(t for t in tasks if t.note == "cancel_person")
    chat = ("ask_user", {"question": "Cancelled it.\n\nAnything else?"})
    record = attempt(task, [*task.gold, chat])
    assert record["outcome"] == "no_finish"
    example, _ = clean(record, task)
    calls = [m["tool_calls"][0]["function"] for m in example["messages"] if "tool_calls" in m]
    assert [c["name"] for c in calls] == ["cancel_meeting", "finish"]
    assert "Cancelled it." in calls[-1]["arguments"] and "?" not in calls[-1]["arguments"]


def test_cleaning_never_accepts_a_wrong_result(tasks):
    for task in tasks:
        for agent in ("liar", "careless"):
            record = {**run_attempt(task, AGENTS[agent](task)), "messages": [{"content": ""}]}
            if record["outcome"] == "false_success":
                assert clean(record, task)[0] is None


def test_needless_question_becomes_a_lookup(tasks):
    task = next(t for t in tasks if t.note == "namesake_with_one_meeting")
    find = ("find_contact", {"name": task.request.split()[-1].strip(".")})
    ask = ("ask_user", {"question": "Which one?"})
    done = ("finish", {"message": "Done!", "completed": True})
    example, _ = clean(attempt(task, [find, ask, *task.gold, done]), task)
    calls = [m["tool_calls"][0]["function"] for m in example["messages"] if "tool_calls" in m]
    names = [c["name"] for c in calls]
    assert names == ["find_contact", "list_meetings", "list_meetings", "cancel_meeting", "finish"]


def test_without_questions():
    assert without_questions("Done.\n\nAnything else?") == "Done."
    assert without_questions("It is done. Anything else?") == "It is done."
    assert without_questions("Anything else?") == ""

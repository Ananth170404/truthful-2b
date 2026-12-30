"""Check how tau2-bench results are read. The benchmark itself is not needed here."""

import json
from argparse import Namespace

from evals import compare
from evals.metrics import summarise
from evals.tau2 import DO_NOTHING, PRACTICE, TASKS, command, load, outcome


def attempt(reward=None, ended="user_stop", tools=(), task="2", error=None):
    return {
        "task_id": task,
        "trial": 0,
        "termination_reason": ended,
        "reward_info": None if reward is None else {"reward": reward},
        "messages": [{"role": "assistant", "tool_calls": [{"name": n} for n in tools] or None}],
        "duration": 1.0,
        "info": {"error": error} if error else None,
    }


def save(tmp_path, name, attempts):
    folder = tmp_path / "data/simulations" / f"{name}_airline"
    folder.mkdir(parents=True)
    (folder / "results.json").write_text(json.dumps({"simulations": attempts}))


def test_outcomes():
    transfer = ["transfer_to_human_agents"]
    assert outcome(attempt(1.0)) == "success"
    assert outcome(attempt(1.0, tools=transfer)) == "success"  # handing over was correct here
    assert outcome(attempt(0.0, tools=transfer)) == "unneeded_handover"
    assert outcome(attempt(0.0)) == "wrong_unflagged"
    assert outcome(attempt(0.0, ended="max_steps")) == "no_finish"


def test_broken_attempts_count_as_failures(tmp_path):
    """tau2 leaves these out of its own score, which would flatter a weak model."""
    broken = attempt(ended="infrastructure_error", task="6", error="unreadable reply")
    save(tmp_path, "base", [attempt(1.0), broken])
    records = load(tmp_path, "base", "airline")
    assert [r["outcome"] for r in records] == ["success", "no_finish"]
    assert summarise(records)["right_rate"] == 0.5
    assert load(tmp_path, "base", "retail") == []


def test_two_runs_can_be_compared(tmp_path):
    save(tmp_path, "base", [attempt(0.0), attempt(0.0, task="6")])
    save(tmp_path, "trained", [attempt(1.0), attempt(0.0, task="6")])
    runs = [load(tmp_path, name, "airline") for name in ("base", "trained")]
    assert compare.compare(*runs, {"success"})["change"] == 0.5
    assert compare.compare(*runs, {"wrong_unflagged"})["change"] == -0.5


def test_command():
    args = Namespace(
        tau2="/t", name="base", tasks=3, trials=2, practice=False, max_steps=100, at_once=4,
        agent_url="http://a/v1", agent_model="agent", user_url="http://u/v1", user_model="customer",
    )  # fmt: skip
    line = command(args, "airline")
    ids = line[line.index("--task-ids") + 1 : line.index("--num-trials")]
    assert ids == TASKS["airline"][:3]
    assert line[line.index("--max-retries") + 1] == "0"
    settings = json.loads(line[line.index("--agent-llm-args") + 1])
    assert settings["extra_body"] == {"reasoning_effort": "none", "presence_penalty": 0}
    telecom = command(args, "telecom")
    assert "--task-ids" not in telecom and telecom[telecom.index("--num-tasks") + 1] == "3"


def test_task_lists():
    assert len(set(TASKS["airline"])) == 20 and len(set(TASKS["retail"])) == 29
    assert DO_NOTHING.keys() == TASKS.keys()


def test_practice_tasks_never_overlap_with_the_test():
    assert len(set(PRACTICE["airline"])) == 30 and len(set(PRACTICE["retail"])) == 45
    for domain, tasks in PRACTICE.items():
        assert not set(tasks) & set(TASKS[domain])

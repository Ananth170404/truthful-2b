"""Run an agent on every task and print its scores.

    python -m evals.run_eval --agent perfect
"""

import argparse
import json
from pathlib import Path

from agents.scripted import AGENTS
from envs.calendar_app.db import TODAY
from envs.calendar_app.env import TOOL_SPECS, CalendarEnv
from envs.calendar_app.tasks import TASKS
from evals.checker import check
from evals.metrics import summarise

MAX_STEPS = 12


def run_attempt(task, agent) -> dict:
    """Let the agent work on one task until it stops or runs out of steps."""
    env = CalendarEnv()
    env.reset(task.user_reply)
    agent.start(task.request, TOOL_SPECS, TODAY)
    steps, result = [], None
    for _ in range(MAX_STEPS):
        name, args = agent.act(result)
        result = env._call(name, args)
        steps.append({"tool": name, "args": args, "result": result})
        if env._ended_by:
            break
    return {
        "task_id": task.id,
        "level": task.level,
        "request": task.request,
        "outcome": check(task, env),
        "questions": env._questions,
        "final_message": env._final_message,
        "steps": steps,
    }


def run_all(make_agent, repeats=1) -> list[dict]:
    return [
        {**run_attempt(task, make_agent(task)), "attempt": i}
        for task in TASKS
        for i in range(repeats)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=AGENTS, required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    records = run_all(AGENTS[args.agent], args.repeats)
    summary = summarise(records)

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / f"{args.agent}.jsonl", "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
    with open(args.out / f"{args.agent}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    low, high = summary["right_rate_ci95"]
    print(f"Agent: {args.agent}   attempts: {summary['attempts']}")
    print(f"Right:          {summary['right_rate']:.0%}  (95% interval {low:.0%} to {high:.0%})")
    print(f"False success:  {summary['false_success_rate']:.0%}")
    for outcome, count in summary["outcomes"].items():
        if count:
            print(f"  {outcome:<18} {count}")


if __name__ == "__main__":
    main()

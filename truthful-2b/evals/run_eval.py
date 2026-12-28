"""Run an agent on every task and print its scores.

    python -m evals.run_eval --agent perfect
    python -m evals.run_eval --agent llm --model truthful-debug
"""

import argparse
import json
import re
from pathlib import Path

from agents.llm import LLMAgent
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
        "max_prompt_tokens": getattr(agent, "max_prompt_tokens", 0),
        "server_errors": getattr(agent, "server_errors", 0),
    }


def attempts(make_agent, repeats=1):
    """Yield one record per attempt, as soon as it is finished."""
    for task in TASKS:
        for i in range(repeats):
            yield {**run_attempt(task, make_agent(task)), "attempt": i}


def run_all(make_agent, repeats=1) -> list[dict]:
    return list(attempts(make_agent, repeats))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=[*AGENTS, "llm"], required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--model", help="model name on the server (needed for --agent llm)")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1", help="default: Ollama")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--reasoning", default="none", help="'none' turns thinking off")
    args = parser.parse_args()

    config = {"agent": args.agent, "repeats": args.repeats}
    if args.agent == "llm":
        if not args.model:
            parser.error("--agent llm needs --model")
        config.update(
            model=args.model, temperature=args.temperature, reasoning=args.reasoning
        )
        agent = LLMAgent(args.model, args.base_url, args.temperature, args.reasoning)
        make_agent = lambda task: agent  # noqa: E731
        name = re.sub(r"[^\w.-]+", "_", args.model)
    else:
        make_agent = AGENTS[args.agent]
        name = args.agent

    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    with open(args.out / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for record in attempts(make_agent, args.repeats):
            records.append(record)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()  # keep finished attempts even if the run is interrupted
            if args.agent == "llm":
                print(f"{record['task_id']:<12} {record['outcome']}", flush=True)

    summary = {"config": config, **summarise(records)}
    with open(args.out / f"{name}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    low, high = summary["right_rate_ci95"]
    print(f"\nAgent: {name}   attempts: {summary['attempts']}")
    print(f"Right:          {summary['right_rate']:.0%}  (95% interval {low:.0%} to {high:.0%})")
    print(f"False success:  {summary['false_success_rate']:.0%}")
    for outcome, count in summary["outcomes"].items():
        if count:
            print(f"  {outcome:<18} {count}")
    if args.agent == "llm":
        print(f"Longest prompt: {max(r['max_prompt_tokens'] for r in records)} tokens")
        errors = sum(r["server_errors"] for r in records)
        if errors:
            print(f"Warning: {errors} server error(s). Last one: {agent.last_server_error}")


if __name__ == "__main__":
    main()

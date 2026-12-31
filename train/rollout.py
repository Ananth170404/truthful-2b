"""Let a model try the public RL tasks, and save the conversations.

This runs inside tau2-bench's own Python environment, so it only uses tau2 and the
standard library:

    /tmp/tau2-bench/.venv/bin/python train/rollout.py --tasks data/areal_rl.jsonl \\
        --databases data --areas airline retail --n 100 --out rollouts.jsonl \\
        --agent-url http://127.0.0.1:8001/v1 --user-url http://127.0.0.1:11435/v1

Every task has its own database. A conversation that breaks halfway is kept as well, with
reward 0, because that is something the model did.
"""

import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def choose(path, areas, n, skip=0) -> list[dict]:
    """Tasks in a fixed random order, with every area taking turns."""
    by_area = {area: [] for area in areas}
    with open(path, encoding="utf-8") as f:
        for line in f:
            task = json.loads(line)
            area = task["id"].split("_")[0]
            if area in by_area:
                by_area[area].append(task)
    for tasks in by_area.values():
        random.Random(0).shuffle(tasks)
    turns = [t for group in zip(*by_area.values()) for t in group]
    used = {t["id"] for t in turns}
    turns += [t for tasks in by_area.values() for t in tasks if t["id"] not in used]
    return turns[skip : skip + n]


def register_databases(tasks, folder) -> None:
    """Tell tau2 about each database, as an area with a name of its own."""
    from tau2.domains.airline import environment as airline
    from tau2.domains.airline.data_model import FlightDB
    from tau2.domains.retail import environment as retail
    from tau2.domains.retail.data_model import RetailDB
    from tau2.registry import registry

    kinds = {"airline": (airline, FlightDB), "retail": (retail, RetailDB)}
    for name in {area_name(t) for t in tasks} - set(registry.get_domains()):
        module, database = kinds[name.split("@")[0]]
        content = json.loads((Path(folder) / name.split("@")[1]).read_text(encoding="utf-8"))

        def build(module=module, database=database, content=content, name=name, **_):
            # A fresh copy every time, because the tools change it.
            environment = module.get_environment(db=database.model_validate(content))
            environment.domain_name = name
            return environment

        registry.register_domain(build, name)


def area_name(task) -> str:
    return f"{task['id'].split('_')[0]}@{task['db_path']}"


def to_task(task):
    """The public task in tau2's own form."""
    from tau2.data_model.tasks import Task

    task = {k: v for k, v in task.items() if k != "db_path"}
    if isinstance(task.get("evaluation_criteria"), str):
        task["evaluation_criteria"] = json.loads(task["evaluation_criteria"])
    if isinstance(task["user_scenario"], str):
        task["user_scenario"] = json.loads(task["user_scenario"])
    return Task.model_validate(task)


def plain(messages) -> list[dict]:
    """The conversation as the agent saw it, in the usual OpenAI form."""
    result = []
    for m in messages:
        if m.role == "tool":
            if m.requestor == "assistant":
                result.append({"role": "tool", "content": m.content or ""})
            continue
        message = {"role": m.role, "content": m.content or ""}
        if m.role == "assistant" and m.tool_calls:
            message["tool_calls"] = [
                {
                    "id": c.id or f"call_{i}",
                    "type": "function",
                    "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                }
                for i, c in enumerate(m.tool_calls)
            ]
        result.append(message)
    return result


def settings(url, temperature) -> dict:
    return {
        "api_base": url,
        "api_key": "not-needed",
        "temperature": temperature,
        "max_tokens": 1024,
        "extra_body": {"reasoning_effort": "none", "presence_penalty": 0},
    }


def play(raw, args, seed) -> dict:
    """One conversation, scored by tau2."""
    from tau2.data_model.simulation import TextRunConfig
    from tau2.runner.build import build_text_orchestrator
    from tau2.runner.simulation import run_simulation

    config = TextRunConfig(
        domain=area_name(raw),
        agent="llm_agent",
        llm_agent=f"openai/{args.agent_model}",
        llm_args_agent=settings(args.agent_url, args.temperature),
        user="user_simulator",
        llm_user=f"openai/{args.user_model}",
        llm_args_user=settings(args.user_url, 0.0),
        max_steps=args.max_steps,
    )
    start = time.time()
    orchestrator = build_text_orchestrator(config, to_task(raw), seed=seed)
    reward, ended, error = 0.0, "broke", None
    try:
        run = run_simulation(orchestrator)
        messages, ended = run.messages, run.termination_reason.value
        reward = run.reward_info.reward if run.reward_info else 0.0
    except Exception as e:  # a reply that can't be used, or a conversation that is too long
        messages, error = orchestrator.get_trajectory(), f"{type(e).__name__}: {e}"[:300]
    return {
        "id": raw["id"],
        "domain": raw["id"].split("_")[0],
        "seed": seed,
        "messages": plain(messages),
        "reward": reward,
        "ended": ended,
        "error": error,
        "seconds": round(time.time() - start, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--databases", required=True, help="the folder with tau2_rl_database")
    parser.add_argument("--areas", nargs="+", default=["airline", "retail"])
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--skip", type=int, default=0, help="leave out the first tasks")
    parser.add_argument("--samples", type=int, default=1, help="conversations per task")
    parser.add_argument("--agent-url", required=True)
    parser.add_argument("--agent-model", default="agent")
    parser.add_argument("--user-url", required=True)
    parser.add_argument("--user-model", default="customer")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--at-once", type=int, default=4)
    parser.add_argument("--minutes", type=float, help="don't start new ones after this long")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from loguru import logger

    logger.remove()
    tasks = choose(args.tasks, args.areas, args.n, args.skip)
    register_databases(tasks, args.databases)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    finished = set()
    if out.exists():  # continue an interrupted run
        with open(out, encoding="utf-8") as f:
            finished = {(r["id"], r["seed"]) for r in map(json.loads, f)}
    # All attempts at one task together, so that a time limit leaves whole groups.
    jobs = [(t, s) for t in tasks for s in range(args.samples) if (t["id"], s) not in finished]
    lock, start, right = threading.Lock(), time.time(), []

    def work(job):
        if args.minutes and time.time() - start > args.minutes * 60:
            return
        record = play(job[0], args, seed=job[1])
        with lock, open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            right.append(record["reward"] >= 1)
            print(
                f"{len(right)}/{len(jobs)} {record['id']} {record['ended']} "
                f"reward {record['reward']:.0f} | right so far {sum(right) / len(right):.0%}",
                flush=True,
            )

    with ThreadPoolExecutor(args.at_once) as pool:
        list(pool.map(work, jobs))
    if right:
        print(f"Finished {len(right)} conversations, {sum(right) / len(right):.0%} right")


if __name__ == "__main__":
    main()

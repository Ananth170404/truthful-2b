"""Let a teacher model solve generated tasks and save every attempt.

    python -m evals.collect --model truthful-teacher-9b --n 600 --seed 1

Run it again to continue an interrupted run. Afterwards, evals.clean picks the attempts
that are good enough to learn from.
Use --shard 0/2 and --shard 1/2 to split the work over two servers.
"""

import argparse
import json
from pathlib import Path

from agents.llm import LLMAgent
from envs.training import training_tasks
from evals.checker import RIGHT
from evals.run_eval import run_attempt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--source", choices=["calendar", "multi"], default="calendar")
    parser.add_argument("--n", type=int, default=600, help="tasks in total, over all shards")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()

    shard, shards = map(int, args.shard.split("/"))
    tasks = training_tasks(args.source, args.n, args.seed)[shard::shards]
    args.out.mkdir(parents=True, exist_ok=True)
    name = "" if args.source == "calendar" else f"{args.source}_"
    name += f"seed{args.seed}_shard{shard}of{shards}"
    log = args.out / f"attempts_{name}.jsonl"
    records = []
    if log.exists():
        with open(log, encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.endswith("\n")]
        with open(log, "w", encoding="utf-8") as f:  # drop a half-written last line
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    done = {r["task_id"] for r in records}

    with open(log, "a", encoding="utf-8") as f:
        for i, task in enumerate(tasks):
            if task.id in done:
                continue
            # The seed depends on the task, so continuing a run changes nothing.
            agent = LLMAgent(args.model, args.base_url, args.temperature, seed=1000 * i)
            record = run_attempt(task, agent)
            record.update(kind=task.note, messages=agent.messages)
            records.append(record)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            if len(records) % 20 == 0:
                good = sum(r["outcome"] in RIGHT for r in records)
                print(f"shard {shard}: {len(records)}/{len(tasks)} done, {good} right", flush=True)


if __name__ == "__main__":
    main()

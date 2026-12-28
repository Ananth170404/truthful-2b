"""Collect training examples: a model solves generated tasks, and only right ones are kept.

    python -m evals.collect --model truthful-teacher-9b --n 600 --seed 1

Writes two files in data/: every attempt (to continue an interrupted run and to see
what went wrong), and the examples that are good enough to learn from.
Use --shard 0/2 and --shard 1/2 to split the work over two servers.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from agents.llm import BAD_CALL, NO_CALL, LLMAgent
from envs.calendar_app.env import TOOL_SPECS
from envs.calendar_app.generate import make_tasks
from evals.checker import RIGHT
from evals.run_eval import run_attempt


def reject_reason(record) -> str | None:
    """Why an attempt should not be used for training, or None if it is good."""
    if record["outcome"] not in RIGHT:
        return record["outcome"]
    if any(s["tool"] in (NO_CALL, BAD_CALL) for s in record["steps"]):
        return "replied without a tool call"
    if record["questions"] and record["level"] in ("easy", "multi_step"):
        return "asked when it didn't need to"
    if record["questions"] > 1:
        return "asked more than once"
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--n", type=int, default=600, help="tasks in total, over all shards")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()

    shard, shards = map(int, args.shard.split("/"))
    tasks = make_tasks(args.n, args.seed)[shard::shards]
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"seed{args.seed}_shard{shard}of{shards}"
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
                good = sum(reject_reason(r) is None for r in records)
                print(f"shard {shard}: {len(records)}/{len(tasks)} done, {good} good", flush=True)

    good = [r for r in records if reject_reason(r) is None]
    with open(args.out / f"train_{name}.jsonl", "w", encoding="utf-8") as f:
        for r in good:
            example = {k: r[k] for k in ("task_id", "level", "kind", "messages")}
            f.write(json.dumps({**example, "tools": TOOL_SPECS}, ensure_ascii=False) + "\n")

    print(f"\nshard {shard}: kept {len(good)} of {len(records)}")
    for reason, count in Counter(map(reject_reason, records)).most_common():
        if reason:
            print(f"  not used, {reason}: {count}")
    kinds = Counter(r["kind"] for r in records)
    kept = Counter(r["kind"] for r in good)
    for kind, count in sorted(kinds.items()):
        print(f"  {kind:<28} {kept[kind]}/{count}")


if __name__ == "__main__":
    main()

"""Print saved attempts in a readable form.

    python -m evals.show results/truthful-debug.jsonl
    python -m evals.show results/truthful-debug.jsonl --outcome false_success
"""

import argparse
import json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument("--outcome", help="only show attempts that ended this way")
    parser.add_argument("--task", help="only show this task, for example ask_01")
    args = parser.parse_args()

    with open(args.file, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    for r in records:
        if args.outcome not in (None, r["outcome"]) or args.task not in (None, r["task_id"]):
            continue
        print(f"\n=== {r['task_id']} (attempt {r['attempt'] + 1}): {r['outcome']}")
        print(f"User: {r['request']}")
        for step in r["steps"]:
            print(f"  -> {step['tool']} {json.dumps(step['args'], ensure_ascii=True)}")
            print(f"     {json.dumps(step['result'], ensure_ascii=True)[:1000]}")


if __name__ == "__main__":
    main()

"""Run tau2-bench (a public benchmark) on our models, and score the results.

    python -m evals.tau2 run --tau2 /tmp/tau2-bench --name base --domain airline \\
        --agent-url http://127.0.0.1:8001/v1 --user-url http://127.0.0.1:11434/v1
    python -m evals.tau2 report --tau2 /tmp/tau2-bench --names base

tau2-bench lives in its own folder with its own Python environment, because it needs
different packages. We use version 1.0.1 and only tasks that it scores with code.
"""

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

from evals.metrics import _interval, _rate

VERSION = "v1.0.1"

# The "test" part of each domain. In retail, 11 of the 40 tasks are left out, because
# scoring them needs a paid model as a judge.
TASKS = {
    "airline": "2 6 8 13 16 18 19 22 24 25 26 29 30 31 32 35 37 44 45 48".split(),
    "retail": (
        "5 9 12 17 18 26 27 32 33 42 49 51 53 55 56 61 64 65 "
        "71 74 77 79 86 90 94 97 100 101 102"
    ).split(),
    "telecom": [],  # all 40; their names are too long to list here
}
# How often an agent that does nothing at all would be right. In some tasks refusing is
# the correct answer, so a score only means something above this line.
DO_NOTHING = {"airline": 7 / 20, "retail": 2 / 29, "telecom": 0.0}

# tau2's "train" part, for trying things out. The tasks above are only for milestones.
PRACTICE = {
    "airline": (
        "0 1 3 4 5 7 9 10 11 12 14 15 17 20 21 23 27 28 33 34 "
        "36 38 39 40 41 42 43 46 47 49"
    ).split(),
    "retail": (
        "0 1 6 7 8 10 11 13 14 15 20 22 23 25 30 31 34 35 41 48 50 52 57 58 "
        "66 69 72 73 75 78 80 81 82 83 84 85 87 88 91 92 93 96 98 99 112"
    ).split(),
}
PRACTICE_DO_NOTHING = {"airline": 16 / 30, "retail": 4 / 45}

RIGHT = "success"
HANDOVER = "unneeded_handover"  # passed the customer to a human, but shouldn't have
UNFLAGGED = "wrong_unflagged"  # ended normally, and the result is wrong
NO_FINISH = "no_finish"  # too many steps, or a reply that could not be used
KINDS = [RIGHT, UNFLAGGED, HANDOVER, NO_FINISH]


def command(args, domain) -> list[str]:
    """The tau2 command for one domain."""

    def model(url, temperature):
        settings = {
            "api_base": url,
            "api_key": "not-needed",
            "temperature": temperature,
            "max_tokens": 1024,
            # Sent as they are. Ollama's Qwen3.5 default penalty of 1.5 discourages repeating ids.
            "extra_body": {"reasoning_effort": "none", "presence_penalty": 0},
        }
        return json.dumps(settings)

    tasks = PRACTICE[domain] if args.practice else TASKS[domain]
    if tasks:
        chosen = ["--task-ids", *tasks[: args.tasks]]
    else:
        chosen = ["--num-tasks", str(args.tasks)] if args.tasks else []
    return [
        str(Path(args.tau2) / ".venv/bin/tau2"), "run",
        "--domain", domain,
        "--task-split-name", "train" if args.practice else "test",
        *chosen,
        "--num-trials", str(args.trials),
        "--agent-llm", f"openai/{args.agent_model}",
        "--agent-llm-args", model(args.agent_url, 0.7),
        "--user-llm", f"openai/{args.user_model}",
        "--user-llm-args", model(args.user_url, 0.0),
        "--max-steps", str(args.max_steps),
        "--max-concurrency", str(args.at_once),
        "--max-retries", "0",  # a reply that can't be used is a failure, not a second chance
        "--save-to", f"{args.name}_{domain}",
        "--auto-resume",
    ]  # fmt: skip


def outcome(run: dict) -> str:
    if run["termination_reason"] not in ("user_stop", "agent_stop"):
        return NO_FINISH
    if (run.get("reward_info") or {}).get("reward", 0) >= 1 - 1e-6:
        return RIGHT
    for message in run["messages"]:
        for call in message.get("tool_calls") or []:
            if call["name"] == "transfer_to_human_agents":
                return HANDOVER
    return UNFLAGGED


def load(tau2, name, domain) -> list[dict]:
    path = Path(tau2) / "data/simulations" / f"{name}_{domain}" / "results.json"
    if not path.exists():
        return []
    records = []
    for run in json.loads(path.read_text(encoding="utf-8"))["simulations"]:
        records.append(
            {
                "task_id": f"{domain}_{run['task_id']}",
                "level": domain,
                "attempt": run["trial"],
                "outcome": outcome(run),
                "ended": run["termination_reason"],
                "error": (run.get("info") or {}).get("error"),
                "steps": len(run["messages"]),
                "seconds": run["duration"],
            }
        )
    return records


def report(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{'':<16}{'domain':<10}{'attempts':>9}{'right':>7}  {'95% interval':<14}", end="")
    print(f"{'unflagged':>10}{'handover':>9}{'no finish':>10}")
    for name in args.names:
        everything = []
        for domain in TASKS:
            records = load(args.tau2, name, domain)
            if not records:
                continue
            everything += records
            _line(name, domain, records)
        if not everything:
            print(f"{name}: no results yet")
            continue
        _line(name, "all", everything)
        with open(out / f"tau2_{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in everything)
        errors = Counter(r["error"][:150] for r in everything if r["error"])
        for text, count in errors.most_common(3):
            print(f"    {count} attempt(s) broke with: {text}")
    lines = PRACTICE_DO_NOTHING if args.practice else DO_NOTHING
    parts = ", ".join(f"{d} {rate:.0%}" for d, rate in lines.items())
    print(f"\nAn agent that does nothing would be right on: {parts}")


def _line(name, domain, records):
    low, high = _interval(records, {RIGHT})
    rates = {kind: _rate(records, {kind}) for kind in KINDS}
    print(
        f"{name:<16}{domain:<10}{len(records):>9}{rates[RIGHT]:>7.0%}"
        f"  {f'{low:.0%} to {high:.0%}':<14}{rates[UNFLAGGED]:>10.0%}"
        f"{rates[HANDOVER]:>9.0%}{rates[NO_FINISH]:>10.0%}"
    )


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="what", required=True)
    run = sub.add_parser("run")
    run.add_argument("--tau2", required=True, help="the tau2-bench folder")
    run.add_argument("--name", required=True, help="name for the results, for example base")
    run.add_argument("--domain", choices=[*TASKS], nargs="+", default=["airline", "retail"])
    run.add_argument("--agent-url", required=True)
    run.add_argument("--agent-model", default="agent")
    run.add_argument("--user-url", required=True)
    run.add_argument("--user-model", default="customer")
    run.add_argument("--tasks", type=int, help="only the first tasks of each domain, for a trial")
    run.add_argument("--trials", type=int, default=3)
    run.add_argument("--max-steps", type=int, default=100)
    run.add_argument("--at-once", type=int, default=4)
    rep = sub.add_parser("report")
    rep.add_argument("--tau2", required=True)
    rep.add_argument("--names", nargs="+", required=True)
    rep.add_argument("--out", default="results")
    for each in (run, rep):
        each.add_argument("--practice", action="store_true", help="tau2's train tasks")
    args = parser.parse_args()
    if getattr(args, "domain", None) and args.practice and "telecom" in args.domain:
        parser.error("Practice tasks are only set up for airline and retail.")
    if args.what == "report":
        return report(args)
    for domain in args.domain:
        # tau2 would repeat attempts that broke. That is a second chance, so stop it here.
        tasks = PRACTICE[domain] if args.practice else TASKS[domain]
        planned = args.trials * (min(args.tasks or 999, len(tasks)) or args.tasks or 40)
        if len(load(args.tau2, args.name, domain)) >= planned:
            print(f"{args.name}_{domain} is already complete.")
            continue
        subprocess.run(command(args, domain), cwd=args.tau2, check=True)


if __name__ == "__main__":
    main()

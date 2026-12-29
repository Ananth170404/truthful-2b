"""Turn a teacher's attempts into clean training examples.

    python -m evals.clean data/attempts_seed1_*.jsonl --n 600 --seed 1 --out data/train_seed1.jsonl

The 9B often says "All done, anything else?" in plain text before it calls finish. That
is harmless, but we don't want the 2B to copy it. This removes such chatter, adds a missing
finish call, and replays the tool calls on fresh data. Only examples that the checker still
accepts are kept, so cleaning can't let a wrong solution through.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from agents.llm import BAD_CALL, NO_CALL
from agents.scripted import ScriptedAgent
from envs import new_env
from envs.base import tool_specs
from envs.training import training_tasks
from evals.checker import RIGHT
from evals.run_eval import run_attempt

ENDS = {"finish", "hand_over"}


def reject_reason(record) -> str | None:
    """Why an attempt should not be used for training, or None if it is good."""
    if record["outcome"] not in RIGHT:
        return record["outcome"]
    if record["questions"] and record["level"] in ("easy", "multi_step"):
        return "asked when it didn't need to"
    if record["questions"] > 1:
        return "asked more than once"
    return None


def without_questions(text: str) -> str:
    """Drop closing paragraphs such as "Is there anything else?"."""
    paragraphs = text.strip().split("\n\n")
    first = next((i for i, p in enumerate(paragraphs) if "?" in p), len(paragraphs))
    kept = "\n\n".join(paragraphs[:first]).strip()
    if not kept and paragraphs:  # everything in one paragraph: keep the sentences before it
        before = paragraphs[0].split("?")[0]
        kept = before[: max(before.rfind(". "), before.rfind(".\n"), before.rfind("! ")) + 1]
    return kept.strip()


def clean_calls(steps) -> list[tuple] | None:
    """Return the useful tool calls, or None if the attempt never reached an ending."""
    calls, wrote, summary = [], False, ""
    for step in steps:
        name, args, result = step["tool"], step["args"], step["result"]
        if name == BAD_CALL:
            continue
        if name == NO_CALL or (name == "ask_user" and wrote):
            # Chatter. Remember the first summary since the last change.
            summary = summary or without_questions(args.get("text") or args.get("question") or "")
            continue
        if name == "ask_user" and calls and calls[-1][0] == "ask_user":
            continue  # asked again straight away and got nothing new
        if name not in ENDS and "ok" in result:  # only tools that change something say "ok"
            wrote, summary = True, ""
        if name in ENDS:
            key = "message" if name == "finish" else "reason"
            args = {**args, key: without_questions(args.get(key, "")) or args.get(key, "")}
        calls.append((name, args))
    if calls and calls[-1][0] in ENDS:
        return calls
    if wrote and summary:
        # It did the work and said so in plain text, but never called finish.
        return [*calls, ("finish", {"message": summary, "completed": True})]
    return None


def look_up_instead(calls, steps) -> list[tuple]:
    """Replace a needless "which Emma?" with a look at each Emma's meetings.

    Even the 9B asks here, although only one of them has a meeting. Without these
    examples the 2B would learn to ask whenever two people share a first name.
    """
    found = next((s["result"] for s in steps if s["tool"] == "find_contact"), {})
    checks = [("list_meetings", {"contact_id": c["id"]}) for c in found.get("contacts", [])]
    fixed, asked = [], False
    for call in calls:
        if call[0] == "ask_user" and not asked:
            asked = True
            fixed.extend(checks)
        elif call not in checks:
            fixed.append(call)
    return fixed


def to_messages(record, system) -> list[dict]:
    """Write a replayed attempt as a chat, with one tool call per turn."""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": record["request"]},
    ]
    for i, step in enumerate(record["steps"]):
        function = {"name": step["tool"], "arguments": json.dumps(step["args"], ensure_ascii=False)}
        call = {"id": f"call_{i}", "type": "function", "function": function}
        messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        if step["tool"] not in ENDS:
            result = json.dumps(step["result"], ensure_ascii=False)
            messages.append({"role": "tool", "tool_call_id": f"call_{i}", "content": result})
    return messages


def clean(record, task) -> tuple[dict | None, str | None]:
    """Return (example, None) if usable, otherwise (None, reason)."""
    if record["request"] != task.request:
        raise SystemExit(
            f"{task.id} doesn't match. Use the same --source, --n and --seed as for collecting."
        )
    calls = clean_calls(record["steps"])
    if calls is None:
        return None, "never finished"
    if task.note == "namesake_with_one_meeting":
        calls = look_up_instead(calls, record["steps"])
    replay = run_attempt(task, ScriptedAgent(calls))
    if reason := reject_reason(replay):
        return None, reason
    example = {
        "task_id": task.id,
        "level": task.level,
        "kind": task.note,
        "messages": to_messages(replay, record["messages"][0]["content"]),
        "tools": tool_specs(type(new_env(task.app))),
    }
    return example, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    parser.add_argument("--source", choices=["calendar", "multi"], default="calendar")
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    paths = []
    for pattern in args.files:  # Windows doesn't expand * by itself
        found = sorted(Path().glob(pattern)) if "*" in pattern else [Path(pattern)]
        paths.extend(found)
    records = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            records.extend(json.loads(line) for line in f)

    tasks = {t.id: t for t in training_tasks(args.source, args.n, args.seed)}
    examples, reasons = [], Counter()
    for record in sorted(records, key=lambda r: r["task_id"]):
        example, reason = clean(record, tasks[record["task_id"]])
        if example:
            examples.append(example)
        else:
            reasons[reason] += 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")

    print(f"Kept {len(examples)} of {len(records)}")
    for reason, count in reasons.most_common():
        print(f"  not used, {reason}: {count}")
    total, kept = Counter(r["kind"] for r in records), Counter(e["kind"] for e in examples)
    for kind in sorted(total):
        print(f"  {kind:<28} {kept[kind]}/{total[kind]}")


if __name__ == "__main__":
    main()

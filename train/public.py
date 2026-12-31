"""Prepare the public AReaL-tau2-data for training.

    python -m train.public --sft tau2_sft_train.jsonl --rl tau2_rl_train.jsonl --out data

Every line of the public file is a single reply of the agent, with the chat before it. This
puts the chats back together, drops the bad ones, removes everything that resembles a task of
tau2-bench itself, and splits the rest 80/20 by task.
"""

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
GREETING = "Hi! How can I help you today?"  # tau2 always opens the chat with this
KEYS = ("task_id", "seed_pattern_task_id", "scenario_id")  # which task a chat was made from


def load_tau2() -> tuple[dict, dict]:
    """The prompts and tools of tau2-bench, and its tasks."""
    folder = HERE / "configs/tau2"
    prompts = json.loads((folder / "prompts.json").read_text(encoding="utf-8"))["domains"]
    tasks = json.loads((folder / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    return prompts, tasks


def find_domain(system: str, prompts) -> str | None:
    match = re.search(r"#\s*(airline|retail|telecom)\b.*policy", system, re.IGNORECASE)
    if match:
        return match[1].lower()
    counts = Counter({name: len(re.findall(name, system, re.IGNORECASE)) for name in prompts})
    name, count = counts.most_common(1)[0]
    return name if count else None


def plain_calls(calls) -> list[dict]:
    """Tool calls in the usual OpenAI form."""
    result = []
    for i, call in enumerate(calls or []):
        function = call.get("function") or call
        arguments = function.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments or {}, ensure_ascii=False)
        function = {"name": function["name"], "arguments": arguments}
        name = call.get("id") or f"call_{i}"
        result.append({"id": name, "type": "function", "function": function})
    return result


def reply(message) -> dict:
    """An assistant message without its private thinking."""
    text = re.sub(r"<think>.*?</think>", "", message.get("content") or "", flags=re.DOTALL)
    result = {"role": "assistant", "content": text.strip()}
    if message.get("tool_calls"):
        result["tool_calls"] = plain_calls(message["tool_calls"])
    return result


class Chat:
    """Collects the lines that belong to one conversation."""

    def __init__(self, domain, meta):
        self.domain = domain
        self.meta = {k: v for k, v in meta.items() if k not in ("turn_index", "correct", "reward")}
        self.longest = []
        self.answers = {}  # position in the chat -> the agent's reply there
        self.good = True

    def add(self, row):
        messages = [m for m in row["messages"] if m["role"] != "system"]
        if len(messages) >= len(self.longest):
            self.longest = messages
        self.answers[len(messages)] = row["answer"]
        meta = row.get("metadata") or {}
        self.good &= meta.get("correct", 1) == 1 and (meta.get("reward") or 0) >= 1

    def messages(self) -> list[dict]:
        """The whole chat, ending with the agent's last reply."""
        result = []
        for i, message in enumerate([*self.longest, self.answers[len(self.longest)]]):
            if message["role"] == "assistant":
                known = self.answers.get(i)
                # Earlier replies may be stored without their tool calls.
                if known and not message.get("tool_calls"):
                    message = known
                result.append(reply(message))
            else:
                content = str(message.get("content") or "")
                result.append({"role": message["role"], "content": content})
        if result[0]["role"] == "user":
            result.insert(0, {"role": "assistant", "content": GREETING})
        return result


def problem(messages, tools) -> str | None:
    """Why a chat can't be used, or None."""
    known = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    if not any(m["role"] == "user" for m in messages):
        return "no customer message"
    waiting = 0
    for message in messages:
        if message["role"] == "tool":
            if not waiting:
                return "tool result without a call"
            waiting -= 1
            continue
        if waiting:
            return "call without a result"
        if message["role"] != "assistant":
            continue
        calls = message.get("tool_calls") or []
        if not calls and not message["content"]:
            return "empty reply"
        for call in calls:
            name = call["function"]["name"]
            if name not in known:
                return f"unknown tool {name}"
            try:
                arguments = json.loads(call["function"]["arguments"])
            except ValueError:
                return "unreadable arguments"
            if not isinstance(arguments, dict):
                return "unreadable arguments"
            if set(known[name].get("required", [])) - set(arguments):
                return "missing arguments"
            if set(arguments) - set(known[name].get("properties", {})):
                return "unknown arguments"
        waiting = len(calls)
    return None


def signature(changes) -> frozenset:
    """A set of changes to the database, ignoring order."""
    return frozenset(
        c["name"] + json.dumps(c["arguments"], sort_keys=True, ensure_ascii=False) for c in changes
    )


def changes_made(messages, changing) -> list[dict]:
    calls = [c["function"] for m in messages for c in m.get("tool_calls") or []]
    return [
        {"name": c["name"], "arguments": json.loads(c["arguments"])}
        for c in calls
        if c["name"] in changing
    ]


def phrases(text, size=6) -> set:
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


def without_persona(task_id) -> str:
    return re.sub(r"\[PERSONA:.*?\]", "", str(task_id))


class Overlap:
    """Finds chats and tasks that are too close to a task of tau2-bench."""

    def __init__(self, domain, tasks):
        self.domain = domain
        self.changes = defaultdict(list)
        self.texts = [(t["part"], phrases(t["text"])) for t in tasks if t["text"]]
        self.ids = {without_persona(t["id"]): t["part"] for t in tasks}
        for t in tasks:
            if t["changes"]:
                self.changes[signature(t["changes"])].append(t["part"])

    def check(self, text, changes, ids) -> tuple[str, str] | None:
        """(why, which part of tau2), or None if it is clearly something else."""
        found = []
        if self.domain == "telecom":  # these ids say which faults a task is made of
            bare = [without_persona(i) for i in ids]
            found = [("same faults", self.ids[i]) for i in bare if i in self.ids]
        else:
            same = self.changes.get(signature(changes)) if changes else None
            found = [("same changes", part) for part in same or []]
            mine = phrases(text)
            for part, theirs in self.texts:
                if mine and len(mine & theirs) >= 0.4 * min(len(mine), len(theirs)) > 0:
                    found.append(("same wording", part))
        found.sort(key=lambda f: f[1] != "test")  # a test task matters most
        return found[0] if found else None


def groups(records) -> dict:
    """Give chats about the same task the same label, so that a split can't separate them."""
    parent = {}

    def root(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for i, record in enumerate(records):
        parent[root(("chat", i))] = root(("reason", record["domain"], record["reason"]))
        if record["task"]:
            parent[root(("chat", i))] = root(("task", record["domain"], record["task"]))
    return {i: str(root(("chat", i))) for i in range(len(records))}


def is_check(label, share) -> bool:
    return int(hashlib.md5(label.encode()).hexdigest(), 16) % 1000 < share * 1000


def read_chats(path, prompts) -> list[Chat]:
    chats = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            meta = row.get("metadata") or {}
            first = row["messages"][0] if row["messages"] else {}
            system = first.get("content") or "" if first.get("role") == "system" else ""
            domain = find_domain(system, prompts)
            if domain is None:
                continue
            opening = next((m["content"] for m in row["messages"] if m["role"] == "user"), "")
            key = (domain, str(meta.get("source_dialog_id")), str(meta.get("task_id")), opening)
            chats.setdefault(key, Chat(domain, meta)).add(row)
    return list(chats.values())


def prepare(chats, prompts, tasks, share=0.2) -> tuple[list, list, dict]:
    """Return the training chats, the checking chats, and counts for the report."""
    overlap = {d: Overlap(d, tasks[d]) for d in prompts}
    counts = {d: Counter() for d in prompts}
    records, seen = [], set()
    for chat in chats:
        count = counts[chat.domain]
        count["chats"] += 1
        if not chat.good:
            count["dropped: marked as wrong"] += 1
            continue
        messages = chat.messages()
        reason = problem(messages, prompts[chat.domain]["tools"])
        if reason:
            count[f"dropped: {reason}"] += 1
            continue
        text = str(chat.meta.get("reason_for_call") or "")
        ids = [str(chat.meta[k]) for k in KEYS if chat.meta.get(k) is not None]
        made = changes_made(messages, prompts[chat.domain]["changing_tools"])
        close = overlap[chat.domain].check(text, made, ids)
        if close:
            count[f"dropped: like a tau2 {close[1]} task ({close[0]})"] += 1
            continue
        fingerprint = json.dumps(messages, sort_keys=True)
        if fingerprint in seen:
            count["dropped: exact copy"] += 1
            continue
        seen.add(fingerprint)
        task = str(chat.meta["task_id"]) if chat.meta.get("task_id") is not None else None
        reason = " ".join(text.lower().split()) or messages[1]["content"]
        records.append(
            {"domain": chat.domain, "task": task, "reason": reason, "messages": messages}
        )
    labels = groups(records)
    train, check = [], []
    for i, record in enumerate(records):
        part = check if is_check(labels[i], share) else train
        counts[record["domain"]]["kept: checking" if part is check else "kept: training"] += 1
        part.append(record)
    return train, check, counts


def with_prompt(record, prompts) -> dict:
    """A training example: tau2's own system prompt and tools, then the chat."""
    domain = prompts[record["domain"]]
    system = {"role": "system", "content": domain["system"]}
    return {"messages": [system, *record["messages"]], "tools": domain["tools"]}


def prepare_rl(path, tasks) -> tuple[list, dict]:
    """Keep the RL tasks that don't resemble a tau2 task."""
    overlap = {d: Overlap(d, tasks[d]) for d in tasks}
    counts = {d: Counter() for d in tasks}
    kept = []
    for line in open(path, encoding="utf-8"):
        task = json.loads(line)
        domain = str(task["id"]).split("_")[0]
        rules = task.get("evaluation_criteria") or {}
        rules = json.loads(rules) if isinstance(rules, str) else rules
        scenario = task.get("user_scenario") or {}
        scenario = json.loads(scenario) if isinstance(scenario, str) else scenario
        told = scenario.get("instructions") or {}
        text = told if isinstance(told, str) else str(told.get("reason_for_call") or "")
        writes = {n["name"] for t in tasks[domain] for n in t["changes"]}
        actions = [a for a in rules.get("actions") or [] if a["name"] in writes]
        ids = [str(task["id"]), str(task["id"]).split("_", 1)[-1]]
        counts[domain]["tasks"] += 1
        close = overlap[domain].check(text, actions, ids)
        if close:
            counts[domain][f"dropped: like a tau2 {close[1]} task ({close[0]})"] += 1
        else:
            kept.append(task)
            counts[domain]["kept"] += 1
    return kept, counts


def show(title, counts):
    print(f"\n{title}")
    names = list(counts)
    print(f"  {'':<52}" + "".join(f"{n:>9}" for n in names))
    for key in sorted({k for c in counts.values() for k in c}):
        print(f"  {key:<52}" + "".join(f"{counts[n][key]:>9}" for n in names))


def style(records):
    """Does the data contain normal talk, and how long are the chats?"""
    print("\nWhat the agent's replies look like (training part)")
    for domain in sorted({r["domain"] for r in records}):
        turns = [m for r in records if r["domain"] == domain for m in r["messages"][1:]]
        said = [m for m in turns if m["role"] == "assistant"]
        calls = [m for m in said if m.get("tool_calls")]
        both = sum(bool(m["content"]) for m in calls)
        chats = sum(r["domain"] == domain for r in records)
        users = sum(m["role"] == "user" for m in turns)
        print(
            f"  {domain:<8} {len(said) / chats:5.1f} replies per chat, "
            f"{1 - len(calls) / len(said):.0%} plain text, {len(calls) / len(said):.0%} tool calls "
            f"({both / len(said):.0%} with both), {users / chats:.1f} customer messages"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft", required=True)
    parser.add_argument("--rl", required=True)
    parser.add_argument("--out", default="data")
    parser.add_argument("--check-share", type=float, default=0.2)
    args = parser.parse_args()
    prompts, tasks = load_tau2()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    chats = read_chats(args.sft, prompts)
    train, check, counts = prepare(chats, prompts, tasks, args.check_share)
    show("Conversations", counts)
    if not train:
        raise SystemExit("Nothing was kept. Send the table above.")
    known = {d: {without_persona(t["id"]): t["part"] for t in tasks[d]} for d in tasks}
    seeds = {d: Counter() for d in tasks}
    for chat in chats:
        for key in KEYS:
            value = chat.meta.get(key)
            if value is not None:
                part = known[chat.domain].get(without_persona(value), "no")
                seeds[chat.domain][f"{key} is the id of a tau2 task: {part}"] += 1
    show("Ids in the data that also exist in tau2 (all chats)", seeds)
    style(train)
    random.Random(0).shuffle(train)
    for name, records in (("train", train), ("check", check)):
        with open(out / f"areal_{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    kept, counts = prepare_rl(args.rl, tasks)
    show("RL tasks", counts)
    with open(out / "areal_rl.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(t, ensure_ascii=False) + "\n" for t in kept)


if __name__ == "__main__":
    main()

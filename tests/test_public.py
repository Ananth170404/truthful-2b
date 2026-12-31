"""Check how the public AReaL data is rebuilt, cleaned and split. Uses small made-up lines."""

import json

from train.public import GREETING, load_tau2, main, prepare, prepare_rl, read_chats, with_prompt

PROMPTS, TASKS = load_tau2()
USER = "emma_kim_9957"


def lines(turns, dialog="d1", domain="airline", task="t1", reason="", correct=1, reward=1.0):
    """The public format: one line for each reply of the agent."""
    history = [{"role": "system", "content": PROMPTS[domain]["system"]}]
    result = []
    for i, turn in enumerate(turns):
        if turn["role"] == "assistant":
            meta = {"source_dialog_id": dialog, "turn_index": i, "task_id": task}
            meta |= {"reason_for_call": reason or f"Reason {task}", "correct": correct}
            answer = {**turn, "thinking": "secret"}
            result.append(
                {"messages": list(history), "answer": answer, "metadata": meta | {"reward": reward}}
            )
            # Older replies are stored without their tool calls.
            turn = {"role": "assistant", "content": turn["content"]}
        history.append(turn)
    return result


def say(text):
    return {"role": "assistant", "content": text, "tool_calls": []}


def call(tool, /, **arguments):
    calls = [{"name": tool, "arguments": arguments, "id": "c1"}]
    return {"role": "assistant", "content": "", "tool_calls": calls}


def user(text):
    return {"role": "user", "content": text}


def tool(text):
    return {"role": "tool", "content": text}


def chat(reservation="ZZZ999", opening="Please cancel my flight"):
    return [
        user(opening),
        call("get_reservation_details", reservation_id=reservation),
        tool("{}"),
        say("Shall I cancel it?"),
        user("Yes"),
        call("cancel_reservation", reservation_id=reservation),
        tool("ok"),
        say("It is cancelled."),
    ]


def run(tmp_path, *rows, share=0.0):
    path = tmp_path / "sft.jsonl"
    path.write_text("\n".join(json.dumps(r) for part in rows for r in part))
    return prepare(read_chats(path, PROMPTS), PROMPTS, TASKS, share)


def test_single_replies_become_one_chat(tmp_path):
    train, check, counts = run(tmp_path, lines(chat()))
    assert len(train) == 1 and not check and counts["airline"]["chats"] == 1
    messages = train[0]["messages"]
    assert messages[0] == {"role": "assistant", "content": GREETING}
    assert [m["role"] for m in messages[1:]] == [t["role"] for t in chat()]
    names = [c["function"]["name"] for m in messages for c in m.get("tool_calls") or []]
    assert names == ["get_reservation_details", "cancel_reservation"]  # put back from the lines
    assert messages[-1]["content"] == "It is cancelled."
    assert "secret" not in json.dumps(train)
    example = with_prompt(train[0], PROMPTS)
    assert example["messages"][0]["content"] == PROMPTS["airline"]["system"]


def test_bad_chats_are_dropped(tmp_path):
    odd = [user("a"), call("think", thought="x"), tool(""), say("b")]
    missing = [user("c"), call("cancel_reservation"), tool(""), say("d")]
    rows = [
        lines(chat(opening="1"), dialog="1", correct=0),
        lines(chat(opening="2"), dialog="2", reward=0.0),
        lines(odd, dialog="3"),
        lines(missing, dialog="4"),
        lines(chat(), dialog="5"),
        lines(chat(), dialog="6"),
    ]
    train, _, counts = run(tmp_path, *rows)
    count = counts["airline"]
    assert len(train) == 1
    assert count["dropped: marked as wrong"] == 2
    assert count["dropped: unknown tool think"] == 1
    assert count["dropped: missing arguments"] == 1
    assert count["dropped: exact copy"] == 1


def test_tau2_tasks_are_removed(tmp_path):
    task = next(t for t in TASKS["airline"] if t["part"] == "test" and len(t["text"]) > 200)
    target = next(
        t for t in TASKS["airline"]
        if t["part"] == "test" and [c["name"] for c in t["changes"]] == ["cancel_reservation"]
    )  # fmt: skip
    same = target["changes"][0]["arguments"]["reservation_id"]
    rows = [
        lines(chat(opening="a"), dialog="1", task="1", reason=task["text"]),
        lines(chat(same, opening="b"), dialog="2", task="2"),
        lines(chat(opening="c"), dialog="3", task="3"),
    ]
    train, _, counts = run(tmp_path, *rows)
    assert [r["task"] for r in train] == ["3"]
    assert counts["airline"]["dropped: like a tau2 test task (same wording)"] == 1
    assert counts["airline"]["dropped: like a tau2 test task (same changes)"] == 1


def test_chats_about_one_task_stay_together(tmp_path):
    rows = []
    for t in range(200):
        for copy in range(3):
            opening = f"Hello {t} {copy}"
            rows.append(lines(chat(opening=opening), dialog=f"{t}-{copy}", task=str(t)))
    train, check, _ = run(tmp_path, *rows, share=0.2)
    assert not {r["task"] for r in train} & {r["task"] for r in check}
    assert 60 < len(check) < 180 and len(train) + len(check) == 600


def test_rl_tasks(tmp_path):
    test = next(t for t in TASKS["retail"] if t["part"] == "test" and t["changes"])
    told = {"instructions": {"reason_for_call": "Something new", "domain": "retail"}}

    def task(name, actions):
        rules = json.dumps({"actions": actions})
        return {"id": f"retail_{name}", "user_scenario": told, "evaluation_criteria": rules}

    fresh = {"name": "cancel_pending_order", "arguments": {"order_id": "#W1", "reason": "x"}}
    path = tmp_path / "rl.jsonl"
    path.write_text("\n".join(map(json.dumps, [task("a", test["changes"]), task("b", [fresh])])))
    kept, counts = prepare_rl(path, TASKS)
    assert [t["id"] for t in kept] == ["retail_b"]
    assert counts["retail"]["kept"] == 1


def test_whole_program(tmp_path, monkeypatch, capsys):
    rows = [lines(chat(opening=f"{t}"), dialog=str(t), task=str(t + 900)) for t in range(30)]
    (tmp_path / "s").write_text("\n".join(json.dumps(r) for part in rows for r in part))
    (tmp_path / "r").write_text("")
    argv = ["x", "--sft", str(tmp_path / "s"), "--rl", str(tmp_path / "r"), "--out", str(tmp_path)]
    monkeypatch.setattr("sys.argv", argv)
    main()
    assert "plain text" in capsys.readouterr().out
    files = [tmp_path / f"areal_{name}.jsonl" for name in ("train", "check")]
    total = sum(len(f.read_text().splitlines()) for f in files)
    assert total == 30

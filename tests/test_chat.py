"""Check the rewriting of training examples into plain chat."""

import json

import pytest

from agents.llm import SYSTEM_PROMPT
from envs.base import tool_specs
from envs.calendar_app.env import CalendarEnv
from train.chat import TOOL_RULES, mix, to_chat


def call(tool, /, **arguments):
    function = {"name": tool, "arguments": json.dumps(arguments)}
    message = {"id": "x", "type": "function", "function": function}
    return {"role": "assistant", "content": "", "tool_calls": [message]}


def example(*turns, request="Cancel my call"):
    system = SYSTEM_PROMPT.format(role="calendar", weekday="Monday", today="2026-01-05", week="-")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": request}]
    return {"task_id": "t", "messages": messages + list(turns), "tools": tool_specs(CalendarEnv)}


def result(**content):
    return {"role": "tool", "tool_call_id": "x", "content": json.dumps(content)}


def test_question_and_ending_become_text():
    first, whole = to_chat(
        example(
            call("find_contact", name="Asha"),
            result(contacts=[]),
            call("ask_user", question="Which one?"),
            result(user_reply="The Monday one."),
            call("finish", message="I could not cancel it.", completed=False),
        )
    )
    roles = [m["role"] for m in whole["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "user", "assistant"]
    assert first["messages"] == whole["messages"][:5]
    assert whole["messages"][4] == {"role": "assistant", "content": "Which one?"}
    assert whole["messages"][5] == {"role": "user", "content": "The Monday one."}
    assert whole["messages"][6]["content"] == "I could not cancel it."
    for part in (first, whole):
        names = {t["function"]["name"] for t in part["tools"]}
        assert "hand_over" in names and not names & {"ask_user", "finish"}
        text = json.dumps(part)
        assert "ask_user" not in text and "call finish" not in text


def test_handing_over_stays_a_tool():
    (only,) = to_chat(example(call("hand_over", reason="Not possible.")))
    assert only["messages"][-1]["tool_calls"][0]["function"]["name"] == "hand_over"


def test_rules_match_the_real_prompt():
    assert TOOL_RULES in SYSTEM_PROMPT
    broken = example()
    broken["messages"][0]["content"] = "Something else"
    with pytest.raises(ValueError, match="system prompt has changed"):
        to_chat(broken)


def test_share_is_followed_and_repeatable():
    done = call("finish", message="Done.", completed=True)
    examples = [example(done, request=f"Request {i}") for i in range(400)]
    assert mix(examples, 0) == examples
    half = mix(examples, 0.5)
    assert half == mix(examples, 0.5)
    chats = sum("tool_calls" not in e["messages"][-1] for e in half)
    assert 160 < chats < 240

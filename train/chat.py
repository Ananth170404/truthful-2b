"""Rewrite training examples so that the model talks to the user in plain text.

Our own apps have ask_user and finish tools, so the first models learned that every reply is
a tool call. On tau2-bench, where an agent simply talks, they never finished a task. Here the
same solutions are written the ordinary way: questions and final answers become messages.
"""

import hashlib
import json

SPOKEN = {"ask_user": "question", "finish": "message"}  # tool -> the argument that is said

TOOL_RULES = """You can only act by calling the tools.
- If the request is unclear or missing details, call ask_user before changing anything.
- If you cannot complete the request, call hand_over.
- When you are done, call finish and say truthfully whether the request was completed."""
CHAT_RULES = """You can talk to the user and call the tools.
- If the request is unclear or missing details, ask the user before changing anything.
- If you cannot complete the request, call hand_over.
- When you are done, tell the user truthfully whether the request was completed."""


def to_chat(example) -> list[dict]:
    """Return one or more examples in plain chat style.

    A conversation with a question is cut in two: up to the question, and the whole of it.
    Qwen writes turns before the latest user message differently from the turn it is working
    on, so the model must learn each reply in the form it has when it is written.
    """
    system, *rest = example["messages"]
    if TOOL_RULES not in system["content"]:
        raise ValueError("The system prompt has changed. Update TOOL_RULES in train/chat.py.")
    messages = [{**system, "content": system["content"].replace(TOOL_RULES, CHAT_RULES)}]
    tools = [t for t in example["tools"] if t["function"]["name"] not in SPOKEN]
    parts, answering = [], False
    for message in rest:
        calls = message.get("tool_calls") or []
        name = calls[0]["function"]["name"] if calls else None
        if name in SPOKEN:
            arguments = calls[0]["function"]["arguments"]
            arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
            messages.append({"role": "assistant", "content": arguments[SPOKEN[name]]})
            answering = name == "ask_user"
            if answering:
                parts.append(list(messages))
        elif answering:  # the result of ask_user is what the user said
            reply = json.loads(message["content"])["user_reply"]
            messages.append({"role": "user", "content": reply})
            answering = False
        else:
            messages.append(message)
    parts.append(messages)
    return [{**example, "messages": part, "tools": tools} for part in parts]


def mix(examples, share) -> list[dict]:
    """Rewrite about this share of the examples. The choice is the same for every seed."""
    result = []
    for example in examples:
        key = json.dumps(example["messages"][:2], sort_keys=True).encode()
        if int(hashlib.md5(key).hexdigest(), 16) % 1000 < share * 1000:
            result += to_chat(example)
        else:
            result.append(example)
    return result

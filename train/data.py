"""Turn training examples into tokens, with labels only on what the model should say."""

import json
import random

IGNORE = -100  # the loss skips these positions


def render(tokenizer, messages, tools, add_generation_prompt=False) -> str:
    """Write a chat as text, in the model's own format."""
    ready = []
    for message in messages:
        message = dict(message)
        if message.get("tool_calls"):
            message["tool_calls"] = [
                {"type": "function", "function": _plain(call["function"])}
                for call in message["tool_calls"]
            ]
        ready.append(message)
    return tokenizer.apply_chat_template(
        ready, tools=tools, tokenize=False, add_generation_prompt=add_generation_prompt
    )


def _plain(function) -> dict:
    """Arguments as a dict, with true/false in lower case as in JSON."""
    arguments = function["arguments"]
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            arguments = {}
    if not isinstance(arguments, dict):
        arguments = {}
    fixed = {k: str(v).lower() if isinstance(v, bool) else v for k, v in arguments.items()}
    return {"name": function["name"], "arguments": fixed}


def encode(tokenizer, example) -> dict:
    """Tokenize one example. Only the assistant's turns get labels.

    The model must learn to write tool calls, not to imitate the user or the calendar.
    """
    messages, tools = example["messages"], example["tools"]
    text = render(tokenizer, messages, tools)
    # Exactly what the model is given before it starts to write a turn.
    before = render(tokenizer, messages[:2], tools)
    header = render(tokenizer, messages[:2], tools, add_generation_prompt=True)[len(before) :]
    end = "<|im_end|>"

    # Turns before the latest user message are written without the header, so they count as
    # context and get no labels. train/chat.py makes a separate example for those.
    latest = max(i for i, m in enumerate(messages) if m["role"] == "user")
    turns = sum(m["role"] == "assistant" for m in messages[latest:])
    pieces = text.split(header)
    if len(pieces) != turns + 1:
        raise ValueError(
            f"Expected {turns} assistant turns starting with {header!r}, found {len(pieces) - 1}. "
            "The chat template must have changed."
        )
    ids, labels = [], []

    def add(part, learn):
        tokens = tokenizer(part, add_special_tokens=False)["input_ids"]
        ids.extend(tokens)
        labels.extend(tokens if learn else [IGNORE] * len(tokens))

    add(pieces[0], learn=False)
    for piece in pieces[1:]:
        reply, _, rest = piece.partition(end)
        add(header, learn=False)
        add(reply + end, learn=True)
        add(rest, learn=False)
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def load_examples(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def split(examples, held_out=40, seed=0) -> tuple[list, list]:
    """Keep a few examples aside to see whether the model is only memorising."""
    shuffled = random.Random(seed).sample(examples, len(examples))
    return shuffled[held_out:], shuffled[:held_out]

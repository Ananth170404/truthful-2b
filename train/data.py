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


OLDER_TURNS = "loop.index0 > ns.last_query_index"


def write_all_turns_alike(tokenizer):
    """Change Qwen's chat template so that older replies look the same as the newest one.

    Normally the empty think block is only written after the latest user message. Then a chat
    with seven user messages needs seven training examples. With this, one is enough. The
    changed template is saved with the model, so it is also used when the model runs.
    """
    template = tokenizer.chat_template
    if template.count(OLDER_TURNS) != 1:
        raise ValueError("Qwen's chat template has changed. Update OLDER_TURNS in train/data.py.")
    tokenizer.chat_template = template.replace(OLDER_TURNS, "true")


def encode(tokenizer, example, max_tokens=None) -> dict:
    """Tokenize one example. Only the assistant's turns get labels.

    The model must learn to write tool calls, not to imitate the user or the calendar.
    A chat longer than max_tokens is cut after the last reply that still fits.
    """
    messages, tools = example["messages"], example["tools"]
    text = render(tokenizer, messages, tools)
    # Exactly what the model is given before it starts to write a turn.
    user = next(m for m in messages if m["role"] == "user")
    before = render(tokenizer, [messages[0], user], tools)
    header = render(tokenizer, [messages[0], user], tools, add_generation_prompt=True)
    header = header[len(before) :]
    end = "<|im_end|>"

    # Unless write_all_turns_alike was used, turns before the latest user message are written
    # without the header. They count as context and get no labels.
    replies = sum(m["role"] == "assistant" for m in messages)
    latest = 0
    if text.count(header) != replies:
        latest = max(i for i, m in enumerate(messages) if m["role"] == "user")
    turns = sum(m["role"] == "assistant" for m in messages[latest:])
    pieces = text.split(header)
    if len(pieces) != turns + 1:
        raise ValueError(
            f"Expected {turns} assistant turns starting with {header!r}, found {len(pieces) - 1}. "
            "The chat template must have changed."
        )
    ids, labels = [], []
    fits = 0  # where the last reply ends that is within max_tokens

    def add(part, learn):
        tokens = tokenizer(part, add_special_tokens=False)["input_ids"]
        ids.extend(tokens)
        labels.extend(tokens if learn else [IGNORE] * len(tokens))

    add(pieces[0], learn=False)
    for piece in pieces[1:]:
        reply, _, rest = piece.partition(end)
        add(header, learn=False)
        add(reply + end, learn=True)
        if max_tokens is None or len(ids) <= max_tokens:
            fits = len(ids)
        add(rest, learn=False)
    if max_tokens is not None and len(ids) > max_tokens:
        ids, labels = ids[:fits], labels[:fits]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def load_examples(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def split(examples, held_out=40, seed=0) -> tuple[list, list]:
    """Keep a few examples aside to see whether the model is only memorising."""
    shuffled = random.Random(seed).sample(examples, len(examples))
    return shuffled[held_out:], shuffled[:held_out]

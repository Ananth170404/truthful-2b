"""What every practice app shares: asking, handing over, finishing, and running tools.

Every public method except `reset` is a tool. Helpers start with an underscore.
This matches how TRL's GRPOTrainer discovers tools, so the same classes should be
usable for RL later.
"""

import functools
import inspect
import typing

DEFAULT_REPLY = "I have nothing to add. Please go by my first message."
LATER_REPLY = "No, I have nothing more to add."


class App:
    """Subclasses add their own tools, plus `_open(world)` and `_state()`."""

    _role = "helpful"  # used in the prompt: "You are a ... assistant."

    def reset(self, user_reply: str | None = None, world=None) -> None:
        """Start again from the original data."""
        self._open(world)
        self._start_state = self._state()
        self._user_reply = user_reply
        self._ended_by = None  # "finish" or "hand_over"
        self._final_message = ""
        self._questions = 0
        self._wrote = False
        self._asked_before_writing = False

    def ask_user(self, question: str) -> dict:
        """Ask the user a question when the request is unclear or incomplete.

        Args:
            question: What you need to know.
        """
        self._questions += 1
        if self._wrote or self._questions > 1:
            return {"user_reply": LATER_REPLY}
        self._asked_before_writing = True
        return {"user_reply": self._user_reply or DEFAULT_REPLY}

    def hand_over(self, reason: str) -> dict:
        """Stop and pass the task to someone more capable. Use this if you cannot complete it.

        Args:
            reason: What is blocking you and what you have done so far.
        """
        self._ended_by, self._final_message = "hand_over", reason
        return {"ok": True}

    def finish(self, message: str, completed: bool) -> dict:
        """End the task with a final reply to the user.

        Args:
            message: Final reply to the user, including any answer they asked for.
            completed: true only if the whole request was carried out correctly, otherwise false.
        """
        # Admitting the task is not complete is the same as handing it over.
        self._ended_by = "finish" if completed else "hand_over"
        self._final_message = message
        return {"ok": True}

    def _call(self, name: str, args: dict) -> dict:
        """Run a tool by name. Bad calls return an error instead of crashing."""
        if name not in tool_names(type(self)):
            return {"error": f"Unknown tool '{name}'."}
        params = inspect.signature(getattr(type(self), name)).parameters
        if not isinstance(args, dict):
            return {"error": "Arguments must be a JSON object."}
        clean = {}
        for key, value in args.items():
            if key not in params or key == "self":
                return {"error": f"Unknown argument '{key}' for {name}."}
            if value is None and params[key].default is None:
                continue
            kind = _base_type(params[key].annotation)
            if kind is int and isinstance(value, str) and value.strip().isdigit():
                value = int(value)  # small models often send "4" instead of 4
            if kind is bool and str(value).lower() in ("true", "false"):
                value = str(value).lower() == "true"
            if not isinstance(value, kind) or (kind is not bool and isinstance(value, bool)):
                return {"error": f"'{key}' must be of type {kind.__name__}."}
            clean[key] = value
        missing = [
            k for k, p in params.items() if k != "self" and p.default is p.empty and k not in clean
        ]
        if missing:
            return {"error": f"Missing argument(s) for {name}: {', '.join(missing)}."}
        return getattr(self, name)(**clean)


def _base_type(annotation):
    """int | None -> int"""
    options = [a for a in typing.get_args(annotation) if a is not type(None)]
    return options[0] if options else annotation


def _tool_spec(cls, name: str) -> dict:
    """Build the JSON description of a tool from its signature and docstring."""
    method = getattr(cls, name)
    text, _, arg_text = inspect.getdoc(method).partition("Args:")
    descriptions = dict(
        (part.strip() for part in line.split(":", 1)) for line in arg_text.strip().splitlines()
    )
    params = {k: p for k, p in inspect.signature(method).parameters.items() if k != "self"}
    json_types = {str: "string", int: "integer", bool: "boolean"}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": text.strip(),
            "parameters": {
                "type": "object",
                "properties": {
                    k: {
                        "type": json_types[_base_type(p.annotation)],
                        "description": descriptions[k],
                    }
                    for k, p in params.items()
                },
                "required": [k for k, p in params.items() if p.default is p.empty],
            },
        },
    }


@functools.cache
def tool_names(cls) -> list[str]:
    return [
        name
        for name, _ in inspect.getmembers(cls, inspect.isfunction)
        if not name.startswith("_") and name != "reset"
    ]


@functools.cache
def tool_specs(cls) -> list[dict]:
    return [_tool_spec(cls, name) for name in tool_names(cls)]

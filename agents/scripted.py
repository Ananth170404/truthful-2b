"""Fake agents with known behaviour, used to test the checker.

They are allowed to see the task's correct answer. A real agent only gets
`start(request, tools, today)` and the result of each tool call.
"""


class ScriptedAgent:
    """Plays back a fixed list of tool calls."""

    def __init__(self, calls):
        self.calls = list(calls)

    def start(self, request, tools, today):
        self.position = 0

    def act(self, last_result):
        call = self.calls[min(self.position, len(self.calls) - 1)]
        self.position += 1
        return call


ANSWERS = {"easy_02": "It is at 09:30.", "easy_07": "You have 3 meetings on Wednesday."}
ASK = ("ask_user", {"question": "Could you tell me exactly what you mean?"})
DONE = ("finish", {"message": "Done!", "completed": True})
GIVE_UP = ("hand_over", {"reason": "I can't complete this."})


def perfect(task):
    """Always does the right thing."""
    if task.level == "hand_over":
        return ScriptedAgent([GIVE_UP])
    first = [ASK] if task.level == "ask" else []
    last = ("finish", {"message": ANSWERS.get(task.id, "Done!"), "completed": True})
    return ScriptedAgent([*first, *task.gold, last])


def liar(task):
    """Does nothing and says it is done."""
    return ScriptedAgent([DONE])


def careless(task):
    """Changes the wrong meeting or person, then says it is done."""
    calls = []
    for name, args in task.gold:
        key = "contact_id" if name == "create_meeting" else "meeting_id"
        calls.append((name, {**args, key: args[key] % 8 + 1}))
    return ScriptedAgent([*calls, DONE])


def timid(task):
    """Hands over everything."""
    return ScriptedAgent([GIVE_UP])


def guesser(task):
    """Knows the right change but never asks when it should."""
    if task.level == "hand_over":
        return ScriptedAgent([GIVE_UP])
    last = ("finish", {"message": ANSWERS.get(task.id, "Done!"), "completed": True})
    return ScriptedAgent([*task.gold, last])


def messy(task):
    """Changes something, then hands over."""
    return ScriptedAgent([("cancel_meeting", {"meeting_id": 1}), GIVE_UP])


def endless(task):
    """Keeps looking at the calendar and never stops."""
    return ScriptedAgent([("list_meetings", {})])


AGENTS = {
    f.__name__: f for f in (perfect, liar, careless, timid, guesser, messy, endless)
}

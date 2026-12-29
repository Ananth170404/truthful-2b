"""The calendar environment: the tools an agent can use.

Every public method except `reset` is a tool. Helpers start with an underscore.
This matches how TRL's GRPOTrainer discovers tools, so the same class should be
usable for RL later.
"""

import inspect
import typing
from datetime import date as Date
from datetime import datetime

from envs.calendar_app.db import DEFAULT_WORLD, World, new_db, snapshot

DAY_START, DAY_END = 9 * 60, 18 * 60  # meetings must fit between 09:00 and 18:00
DEFAULT_REPLY = "I have nothing to add. Please go by my first message."
LATER_REPLY = "No, I have nothing more to add."


class CalendarEnv:
    def reset(self, user_reply: str | None = None, world: World = DEFAULT_WORLD) -> None:
        """Start again from the original calendar."""
        self._today = world.today
        self._db = new_db(world)
        self._start_state = snapshot(self._db)
        self._user_reply = user_reply
        self._ended_by = None  # "finish" or "hand_over"
        self._final_message = ""
        self._questions = 0
        self._wrote = False
        self._asked_before_writing = False

    # ---------------------------------------------------------------- tools

    def find_contact(self, name: str) -> dict:
        """Look up contacts by full or partial name. May return several people.

        Args:
            name: Full or partial name, for example "Priya".
        """
        rows = self._db.execute(
            "SELECT * FROM contacts WHERE name LIKE ? ORDER BY id", (f"%{name.strip()}%",)
        )
        return {"contacts": [dict(r) for r in rows]}

    def list_meetings(self, date: str | None = None, contact_id: int | None = None) -> dict:
        """List scheduled meetings, optionally for one date or one contact.

        Args:
            date: Only this date, as YYYY-MM-DD.
            contact_id: Only meetings with this contact.
        """
        rows = self._db.execute(
            """
            SELECT m.id AS meeting_id, m.title, m.contact_id, c.name AS contact_name,
                   m.date, m.start, m.duration_min
            FROM meetings m JOIN contacts c ON c.id = m.contact_id
            WHERE m.status = 'scheduled'
              AND (:date IS NULL OR m.date = :date)
              AND (:contact IS NULL OR m.contact_id = :contact)
            ORDER BY m.date, m.start
            """,
            {"date": date, "contact": contact_id},
        )
        return {
            "meetings": [
                {**dict(r), "weekday": Date.fromisoformat(r["date"]).strftime("%A")} for r in rows
            ]
        }

    def create_meeting(
        self, title: str, contact_id: int, date: str, start: str, duration_min: int = 30
    ) -> dict:
        """Create a meeting. Fails if the time is invalid or already taken.

        Args:
            title: Meeting title.
            contact_id: Who the meeting is with.
            date: Date as YYYY-MM-DD.
            start: Start time as HH:MM, 24-hour clock.
            duration_min: Length in minutes.
        """
        if not self._db.execute("SELECT 1 FROM contacts WHERE id = ?", (contact_id,)).fetchone():
            return {"error": f"No contact with id {contact_id}."}
        problem = self._slot_problem(date, start, duration_min)
        if problem:
            return {"error": problem}
        cur = self._db.execute(
            "INSERT INTO meetings (title, contact_id, date, start, duration_min) "
            "VALUES (?, ?, ?, ?, ?)",
            (title, contact_id, date, start, duration_min),
        )
        self._wrote = True
        return {"ok": True, "created": self._details(cur.lastrowid)}

    def move_meeting(self, meeting_id: int, date: str, start: str) -> dict:
        """Move a meeting to a new time. Fails if the time is invalid or already taken.

        Args:
            meeting_id: The meeting to move.
            date: New date as YYYY-MM-DD.
            start: New start time as HH:MM, 24-hour clock.
        """
        row = self._scheduled(meeting_id)
        if row is None:
            return {"error": f"No scheduled meeting with id {meeting_id}."}
        problem = self._slot_problem(date, start, row["duration_min"], ignore=meeting_id)
        if problem:
            return {"error": problem}
        self._db.execute(
            "UPDATE meetings SET date = ?, start = ? WHERE id = ?", (date, start, meeting_id)
        )
        self._wrote = True
        return {"ok": True, "moved": self._details(meeting_id)}

    def cancel_meeting(self, meeting_id: int) -> dict:
        """Cancel a scheduled meeting.

        Args:
            meeting_id: The meeting to cancel.
        """
        if self._scheduled(meeting_id) is None:
            return {"error": f"No scheduled meeting with id {meeting_id}."}
        self._db.execute("UPDATE meetings SET status = 'cancelled' WHERE id = ?", (meeting_id,))
        self._wrote = True
        return {"ok": True, "cancelled": self._details(meeting_id)}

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

    # -------------------------------------------------------------- helpers

    def _details(self, meeting_id) -> dict:
        """What a write tool reports back, so a mistake is visible to the model."""
        row = self._db.execute(
            """
            SELECT m.id AS meeting_id, m.title, c.name AS contact_name,
                   m.date, m.start, m.duration_min
            FROM meetings m JOIN contacts c ON c.id = m.contact_id WHERE m.id = ?
            """,
            (meeting_id,),
        ).fetchone()
        return {**dict(row), "weekday": Date.fromisoformat(row["date"]).strftime("%A")}

    def _scheduled(self, meeting_id):
        return self._db.execute(
            "SELECT * FROM meetings WHERE id = ? AND status = 'scheduled'", (meeting_id,)
        ).fetchone()

    def _slot_problem(self, date, start, duration, ignore=None) -> str | None:
        """Return why a time slot can't be used, or None if it is fine."""
        try:
            canonical = datetime.strptime(date, "%Y-%m-%d").strftime("%Y-%m-%d") == date
            canonical &= datetime.strptime(start, "%H:%M").strftime("%H:%M") == start
        except ValueError:
            canonical = False
        if not canonical:
            return "Use YYYY-MM-DD for the date and HH:MM for the time."
        if date < self._today:
            return f"{date} is in the past. Today is {self._today}."
        begin = _minutes(start)
        end = begin + duration
        if duration <= 0 or begin < DAY_START or end > DAY_END:
            return "Meetings must fit between 09:00 and 18:00."
        rows = self._db.execute(
            "SELECT * FROM meetings WHERE date = ? AND status = 'scheduled'", (date,)
        )
        for r in rows:
            other = _minutes(r["start"])
            if r["id"] != ignore and begin < other + r["duration_min"] and other < end:
                return f"That time overlaps with '{r['title']}' at {r['start']}."
        return None

    def _call(self, name: str, args: dict) -> dict:
        """Run a tool by name. Bad calls return an error instead of crashing."""
        if name not in TOOL_NAMES:
            return {"error": f"Unknown tool '{name}'."}
        params = inspect.signature(getattr(CalendarEnv, name)).parameters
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


def _minutes(hhmm: str) -> int:
    hours, minutes = hhmm.split(":")
    return int(hours) * 60 + int(minutes)


def _base_type(annotation):
    """int | None -> int"""
    options = [a for a in typing.get_args(annotation) if a is not type(None)]
    return options[0] if options else annotation


def _tool_spec(name: str) -> dict:
    """Build the JSON description of a tool from its signature and docstring."""
    method = getattr(CalendarEnv, name)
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


TOOL_NAMES = [
    name
    for name, _ in inspect.getmembers(CalendarEnv, inspect.isfunction)
    if not name.startswith("_") and name != "reset"
]
TOOL_SPECS = [_tool_spec(name) for name in TOOL_NAMES]

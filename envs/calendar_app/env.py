"""The calendar app: the tools an agent can use."""

from datetime import date as Date
from datetime import datetime

from envs.base import App, tool_names, tool_specs
from envs.calendar_app.db import DEFAULT_WORLD, new_db, snapshot

DAY_START, DAY_END = 9 * 60, 18 * 60  # meetings must fit between 09:00 and 18:00


class CalendarEnv(App):
    _role = "calendar"

    def _open(self, world):
        world = world or DEFAULT_WORLD
        self._today = world.today
        self._db = new_db(world)

    def _state(self):
        return snapshot(self._db)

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


def _minutes(hhmm: str) -> int:
    hours, minutes = hhmm.split(":")
    return int(hours) * 60 + int(minutes)


TOOL_NAMES = tool_names(CalendarEnv)
TOOL_SPECS = tool_specs(CalendarEnv)

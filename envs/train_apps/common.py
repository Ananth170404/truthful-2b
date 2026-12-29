"""What the three small training apps share: storage, random names, and task making."""

import random
import sqlite3
from dataclasses import dataclass
from datetime import date as Date
from datetime import timedelta

from envs.base import App
from envs.calendar_app.generate import FIRST, LAST
from envs.calendar_app.tasks import Task


@dataclass(frozen=True)
class World:
    today: str
    tables: tuple  # ((table name, (row, row, ...)), ...)


class TableApp(App):
    """An app whose data is a few tables. The first column of each table is its id."""

    _schema: dict = {}  # table name -> column definitions

    def _open(self, world: World):
        self._today = world.today
        self._db = sqlite3.connect(":memory:")
        self._db.row_factory = sqlite3.Row
        self._known = {}
        for table, rows in world.tables:
            self._db.execute(f"CREATE TABLE {table} ({self._schema[table]})")
            for row in rows:
                marks = ", ".join("?" * len(row))
                self._db.execute(f"INSERT INTO {table} VALUES ({marks})", row)
            self._known[table] = {row[0] for row in rows}

    def _state(self) -> list[tuple]:
        """All rows. New rows get id 0, and text is compared without case."""
        state = []
        for table, known in self._known.items():
            for row in self._db.execute(f"SELECT * FROM {table}"):
                key = row[0] if row[0] in known else 0
                rest = [v.strip().lower() if isinstance(v, str) else v for v in tuple(row)[1:]]
                state.append((table, str(key), *map(str, rest)))
        return sorted(state)

    def _one(self, sql, *values) -> dict | None:
        row = self._db.execute(sql, values).fetchone()
        return dict(row) if row else None

    def _all(self, sql, **values) -> list[dict]:
        return [dict(r) for r in self._db.execute(sql, values)]

    def _change(self, sql, *values) -> int:
        """Run a change and return the id of a new row."""
        self._wrote = True
        return self._db.execute(sql, values).lastrowid


def bad_date(text: str) -> str | None:
    try:
        good = Date.fromisoformat(text).isoformat() == text
    except ValueError:
        good = False
    return None if good else "Use YYYY-MM-DD for the date."


class BaseScene:
    """Random people and dates, plus helpers for choosing and wording."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.today = Date(2026, 1, 1) + timedelta(days=rng.randrange(1000))
        firsts = rng.sample(FIRST, 5)
        firsts += rng.sample(firsts, 2)  # two first names are shared by two people
        ids = rng.sample(range(10, 1000), 7)
        self.names = {i: f"{f} {n}" for i, f, n in zip(ids, firsts, rng.sample(LAST, 7))}

    def pick(self, options):
        options = list(options)
        return self.rng.choice(options) if options else None

    def say(self, *options):
        return self.rng.choice(options)

    def day(self, offset) -> str:
        return (self.today + timedelta(days=offset)).isoformat()

    def first(self, who):
        return self.names[who].split()[0]

    def namesakes(self, who):
        return [i for i in self.names if i != who and self.first(i) == self.first(who)]

    def call(self, who):
        """A name that points at exactly one person."""
        if self.namesakes(who):
            return self.names[who]
        return self.say(self.first(who), self.names[who])

    def stranger(self):
        known = {n.split()[0] for n in self.names.values()}
        return self.pick(f for f in FIRST if f not in known) + " " + self.pick(LAST)


def weekday(iso: str) -> str:
    return f"{Date.fromisoformat(iso):%A}"


def number_pattern(n: int) -> str:
    """Matches 2400 and 2,400."""
    return rf"(?<!\d){n:,}(?!\d)|(?<!\d){n}(?!\d)"


def date_pattern(iso: str) -> str:
    """Matches 2027-01-08, 8 January, January 8 and 8 Jan."""
    d = Date.fromisoformat(iso)
    month = rf"{d:%b}[a-z]*"
    return rf"(?i){iso}|\b0?{d.day}(st|nd|rd|th)?( of)? {month}|\b{month}\.? 0?{d.day}\b"


# More asking than in the calendar tasks, because that is what didn't carry over.
LEVEL_MIX = ["ask", "easy", "multi_step", "ask", "hand_over", "easy", "multi_step", "ask"]
LEVEL_MIX += ["hand_over", "easy", "multi_step", "ask", "hand_over", "easy", "multi_step", "ask"]


def make_app_tasks(app, scene_class, kinds, n, rng, prefix) -> list[Task]:
    """Make n tasks. The kinds within a level take turns, so each appears equally often."""
    from evals.checker import goal_state

    tasks, turn = [], dict.fromkeys(kinds, 0)
    while len(tasks) < n:
        level = LEVEL_MIX[len(tasks) % len(LEVEL_MIX)]
        kind = kinds[level][turn[level] % len(kinds[level])]
        turn[level] += 1
        while (made := kind(scene := scene_class(rng))) is None:
            pass
        request, extras = made
        name = f"{prefix}_{app}_{len(tasks):04d}"
        note = f"{app}: {kind.__name__}"
        task = Task(name, level, request, note=note, world=scene.world, app=app, **extras)
        goal_state(task)  # stops here if a correct action is rejected
        tasks.append(task)
    return tasks

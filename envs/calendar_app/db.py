"""The calendar database.

A World is the data a task starts from. The development tasks all use DEFAULT_WORLD,
where "today" is Monday 4 January 2027. Generated training tasks bring their own.
"""

import sqlite3
from dataclasses import dataclass

TODAY = "2027-01-04"  # a Monday

CONTACTS = [
    # id, name, team
    (1, "Priya Sharma", "Design"),
    (2, "Priya Nair", "Finance"),
    (3, "Rahul Verma", "Engineering"),
    (4, "Rahul Mehta", "Sales"),
    (5, "Ananya Iyer", "HR"),
    (6, "Karan Singh", "Marketing"),
    (7, "Meera Joshi", "Legal"),
    (8, "Arjun Patel", "Engineering"),
]

MEETINGS = [
    # id, title, contact_id, date, start, duration_min
    (1, "Design review", 1, "2027-01-05", "10:00", 60),
    (2, "Budget check", 2, "2027-01-06", "14:00", 30),
    (3, "Sprint planning", 3, "2027-01-05", "15:00", 60),
    (4, "HR catch-up", 5, "2027-01-07", "11:00", 30),
    (5, "Campaign sync", 6, "2027-01-06", "10:00", 45),
    (6, "Contract review", 7, "2027-01-08", "09:30", 60),
    (7, "Architecture chat", 8, "2027-01-06", "16:00", 30),
    (8, "Campaign retro", 6, "2027-01-08", "14:00", 30),
    (9, "Code walkthrough", 8, "2027-01-07", "15:00", 60),
]


@dataclass(frozen=True)
class World:
    today: str
    contacts: tuple
    meetings: tuple


DEFAULT_WORLD = World(TODAY, tuple(CONTACTS), tuple(MEETINGS))


def new_db(world: World = DEFAULT_WORLD) -> sqlite3.Connection:
    """Return a fresh in-memory database."""
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.executescript(
        """
        CREATE TABLE contacts (id INTEGER PRIMARY KEY, name TEXT, team TEXT);
        CREATE TABLE meetings (
            id INTEGER PRIMARY KEY,
            title TEXT,
            contact_id INTEGER REFERENCES contacts(id),
            date TEXT,
            start TEXT,
            duration_min INTEGER,
            status TEXT DEFAULT 'scheduled',
            original INTEGER DEFAULT 0  -- 1 if it was there when the task began
        );
        """
    )
    db.executemany("INSERT INTO contacts VALUES (?, ?, ?)", world.contacts)
    db.executemany(
        "INSERT INTO meetings (id, title, contact_id, date, start, duration_min, original) "
        "VALUES (?, ?, ?, ?, ?, ?, 1)",
        world.meetings,
    )
    return db


def snapshot(db: sqlite3.Connection) -> list[tuple]:
    """Describe the calendar in a form that can be compared with ==.

    Original meetings keep their id, so moving the wrong one is noticed.
    New meetings get id 0, because the order they were created in is irrelevant.
    Titles are compared without case or outer spaces.
    """
    rows = db.execute("SELECT * FROM meetings").fetchall()
    return sorted(
        (
            r["id"] if r["original"] else 0,
            r["title"].strip().lower(),
            r["contact_id"],
            r["date"],
            r["start"],
            r["duration_min"],
            r["status"],
        )
        for r in rows
    )

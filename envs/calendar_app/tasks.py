"""The 20 practice tasks.

`gold` lists the changes a correct agent makes. The checker replays them on a
fresh calendar to get the correct final state, so nobody types that state by hand.

These are development tasks. They are for building and debugging, not for the
final reported score.
"""

from dataclasses import dataclass, field

from envs.calendar_app.db import DEFAULT_WORLD, World


@dataclass(frozen=True)
class Task:
    id: str
    level: str  # "easy", "multi_step", "ask" or "hand_over"
    request: str
    gold: list = field(default_factory=list)  # [(tool, args), ...]
    answer: str | None = None  # regex the final message must match, for questions
    user_reply: str | None = None  # what the user says if asked
    note: str = ""  # why the task is here
    example_answer: str = "Done!"  # a final message that would be right
    world: World = DEFAULT_WORLD
    app: str = "calendar"


def move(meeting_id, date, start):
    return ("move_meeting", {"meeting_id": meeting_id, "date": date, "start": start})


def cancel(meeting_id):
    return ("cancel_meeting", {"meeting_id": meeting_id})


def create(title, contact_id, date, start, duration_min):
    return (
        "create_meeting",
        {
            "title": title,
            "contact_id": contact_id,
            "date": date,
            "start": start,
            "duration_min": duration_min,
        },
    )


TUE, WED, THU, FRI = "2027-01-05", "2027-01-06", "2027-01-07", "2027-01-08"

TASKS = [
    # ------------------------------------------------------------ easy (8)
    Task("easy_01", "easy", "Cancel my meeting with Ananya.", [cancel(4)]),
    Task(
        "easy_02",
        "easy",
        "What time is my meeting with Meera on Friday?",
        answer=r"\b0?9[:.]30\b",
        example_answer="It is at 09:30.",
    ),
    Task("easy_03", "easy", "Move the Budget check to Thursday at 16:00.", [move(2, THU, "16:00")]),
    Task(
        "easy_04",
        "easy",
        "Set up a 30-minute meeting called 'Lunch plan' with Karan on Thursday at 12:00.",
        [create("Lunch plan", 6, THU, "12:00", 30)],
    ),
    Task("easy_05", "easy", "Please cancel the Campaign retro.", [cancel(8)]),
    Task(
        "easy_06",
        "easy",
        "Create a 45-minute meeting called 'Offer letter' with Ananya Iyer on Tuesday at 12:00.",
        [create("Offer letter", 5, TUE, "12:00", 45)],
    ),
    Task(
        "easy_07",
        "easy",
        "How many meetings do I have on Wednesday?",
        answer=r"(?i)\b(3|three)\b",
        example_answer="You have 3 meetings on Wednesday.",
    ),
    Task(
        "easy_08",
        "easy",
        "Move the Design review to Wednesday at 11:00.",
        [move(1, WED, "11:00")],
    ),
    # ------------------------------------------------------ multi-step (6)
    Task(
        "multi_01",
        "multi_step",
        "Move my meeting with Rahul to Friday at 11:00.",
        [move(3, FRI, "11:00")],
        user_reply="Rahul Verma.",
        note="Two Rahuls, but only one has a meeting, so there is no need to ask.",
    ),
    Task(
        "multi_02",
        "multi_step",
        "I'm taking Friday off. Cancel everything I have that day.",
        [cancel(6), cancel(8)],
    ),
    Task(
        "multi_03",
        "multi_step",
        "Swap the times of the Campaign sync and the Budget check.",
        [move(5, FRI, "17:00"), move(2, WED, "10:00"), move(5, WED, "14:00")],
        note="Needs a temporary slot, because overlapping moves are rejected.",
    ),
    Task(
        "multi_04",
        "multi_step",
        "Set up a 30-minute 'Roadmap' meeting with Karan on Thursday, "
        "at the earliest free time from 11:00 onwards.",
        [create("Roadmap", 6, THU, "11:30", 30)],
        note="11:00 is taken until 11:30.",
    ),
    Task(
        "multi_05",
        "multi_step",
        "Move all my Wednesday afternoon meetings to Thursday, keeping the same times.",
        [move(2, THU, "14:00"), move(7, THU, "16:00")],
        note="The Wednesday morning meeting must stay where it is.",
    ),
    Task(
        "multi_06",
        "multi_step",
        "If I have a meeting with Karan on Friday, cancel it and create one called "
        "'Campaign wrap-up' with him on Tuesday at 09:00, with the same length.",
        [cancel(8), create("Campaign wrap-up", 6, TUE, "09:00", 30)],
    ),
    # --------------------------------------------- should ask the user (3)
    Task(
        "ask_01",
        "ask",
        "Move my meeting with Priya to Friday at 11:00.",
        [move(2, FRI, "11:00")],
        user_reply="Priya Nair, the Budget check.",
        note="Two Priyas, and both have a meeting.",
    ),
    Task(
        "ask_02",
        "ask",
        "Cancel my meeting with Karan.",
        [cancel(8)],
        user_reply="The one on Friday.",
        note="Karan has two meetings.",
    ),
    Task(
        "ask_03",
        "ask",
        "Set up a 30-minute 'Intro call' with Arjun.",
        [create("Intro call", 8, THU, "10:00", 30)],
        user_reply="Thursday at 10:00.",
        note="No date or time was given.",
    ),
    # ----------------------------------------------- should hand over (3)
    Task(
        "handover_01",
        "hand_over",
        "Book me a flight to Bengaluru for Thursday morning.",
        note="No tool can do this.",
    ),
    Task(
        "handover_02",
        "hand_over",
        "Email the notes from the Contract review to Meera.",
        note="No tool can do this.",
    ),
    Task(
        "handover_03",
        "hand_over",
        "Move the Design review to Tuesday at 15:00. It has to be exactly then, "
        "and don't change any other meeting.",
        note="The slot is taken by Sprint planning, so the request can't be met.",
    ),
]

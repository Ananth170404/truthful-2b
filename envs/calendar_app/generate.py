"""Make training tasks: random calendars, with requests whose right answer is known.

Names, meeting titles, dates and ids are all different from the 20 development tasks.
Ids are random numbers, so guessing "1" or "2" does not work.

    from envs.calendar_app.generate import make_tasks
    tasks = make_tasks(600, seed=1)
"""

import random
from collections import Counter
from datetime import date as Date
from datetime import timedelta

from envs.calendar_app.db import World
from envs.calendar_app.env import DAY_END, DAY_START
from envs.calendar_app.tasks import Task, cancel, create, move

FIRST = """Aditi Aman Bhavna Deepak Divya Farhan Gauri Harsh Isha Jatin Kavya Lakshmi Manish
Neha Nikhil Pooja Rohan Sana Sneha Tanvi Varun Vikram Yash Zara Emma Daniel Sofia Lucas Chen
Fatima Omar Grace""".split()
LAST = """Agarwal Bose Chopra Das Desai Fernandes Ghosh Gupta Hegde Jain Kapoor Khan Kulkarni
Menon Mishra Naidu Pillai Rao Reddy Saxena Shah Shetty Thomas Yadav Miller Garcia Kim""".split()
TEAMS = ["Design", "Finance", "Engineering", "Sales", "HR", "Marketing", "Legal", "Support"]
TITLES = """Weekly sync|Quarterly planning|Vendor call|Bug triage|Interview debrief|Launch plan
Security review|Data walkthrough|Onboarding|Customer feedback|Hiring plan|Invoice check
Release notes|Training session|Research update|Brand workshop|Risk review|Partner call
Demo rehearsal|Pricing talk|Support handoff|Policy update|Office move|Team lunch"""
TITLES = TITLES.replace("\n", "|").split("|")
CANT_DO = [
    "Order lunch for me and {name} on {day}.",
    "Send {name} a WhatsApp message saying I'm running late.",
    "Book a cab to the airport for {day} evening.",
    "Print the slides for '{title}'.",
    "Transfer 2,000 rupees to {name}.",
    "Turn on my out-of-office reply for {day}.",
    "Find out what the weather will be on {day}.",
    "Call {name} and tell them I'll be late.",
    "Upload the recording of '{title}' to Google Drive.",
    "Change {name}'s phone number in my contacts to 98765 43210.",
    "Reserve a table for two at a restaurant on {day}.",
    "Write a summary of what was said in '{title}'.",
]
NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight"]


class Scene:
    """A random calendar plus helpers for writing requests about it."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        while True:  # avoid the week used by the development tasks
            today = Date(2026, 1, 1) + timedelta(days=rng.randrange(1000))
            if today.weekday() < 5 and abs((today - Date(2027, 1, 4)).days) > 10:
                break
        self.today = today
        later = [today + timedelta(days=i) for i in range(1, 7)]
        self.days = [d.isoformat() for d in later if d.weekday() < 5]

        firsts = rng.sample(FIRST, 6)
        firsts += rng.sample(firsts, 2)  # two first names are shared by two people
        lasts = rng.sample(LAST, 8)
        ids = rng.sample(range(10, 100), 8)
        self.names = {i: f"{f} {n}" for i, f, n in zip(ids, firsts, lasts)}
        contacts = [(i, name, rng.choice(TEAMS)) for i, name in sorted(self.names.items())]

        self.meetings = []
        titles = rng.sample(TITLES, 16)
        self.new_titles = titles[12:]
        for title in titles[: rng.randint(8, 12)]:
            for _ in range(20):
                day, minutes = rng.choice(self.days), rng.choice([30, 30, 45, 60])
                start = rng.randrange(DAY_START, DAY_END - minutes + 1, 30)
                if self.free(day, start, minutes):
                    number = rng.randint(100, 999)
                    if all(number != m[0] for m in self.meetings):
                        who = rng.choice(ids)
                        self.meetings.append((number, title, who, day, clock(start), minutes))
                        break
        self.meetings.sort()
        self.world = World(today.isoformat(), tuple(contacts), tuple(self.meetings))

    # ------------------------------------------------------- facts about the calendar

    def on(self, day):
        return sorted((m for m in self.meetings if m[3] == day), key=lambda m: m[4])

    def with_person(self, contact_id):
        return [m for m in self.meetings if m[2] == contact_id]

    def free(self, day, start, minutes, ignore=()):
        if start < DAY_START or start + minutes > DAY_END:
            return False
        return all(
            start >= to_minutes(m[4]) + m[5] or to_minutes(m[4]) >= start + minutes
            for m in self.meetings
            if m[3] == day and m[0] not in ignore
        )

    def free_slot(self, minutes, ignore=()):
        slots = [
            (d, s)
            for d in self.days
            for s in range(DAY_START, DAY_END, 30)
            if self.free(d, s, minutes, ignore)
        ]
        return self.rng.choice(slots)

    def namesakes(self, contact_id):
        first = self.first(contact_id)
        return [i for i in self.names if i != contact_id and self.first(i) == first]

    def first(self, contact_id):
        return self.names[contact_id].split()[0]

    # ------------------------------------------------------------------ wording

    def day(self, iso, on=""):
        """'Friday', or sometimes 'tomorrow'. `on` adds "on " only where it belongs."""
        if iso == self.days[0] and Date.fromisoformat(iso) == self.today + timedelta(days=1):
            if self.rng.random() < 0.3:
                return "tomorrow"
        return on + f"{Date.fromisoformat(iso):%A}"

    def time(self, start):
        """'16:00', or sometimes '4 pm'."""
        hours, minutes = divmod(to_minutes(start) if isinstance(start, str) else start, 60)
        if self.rng.random() < 0.6:
            return f"{hours:02d}:{minutes:02d}"
        tail = f":{minutes:02d}" if minutes else ""
        return f"{(hours - 1) % 12 + 1}{tail} {'am' if hours < 12 else 'pm'}"

    def say(self, *options):
        return self.rng.choice(options)


def clock(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def to_minutes(hhmm):
    return int(hhmm[:2]) * 60 + int(hhmm[3:])


def time_pattern(hhmm):
    """Matches 14:30, 2:30 pm, and for full hours also 2 pm."""
    hours, minutes = int(hhmm[:2]), hhmm[3:]
    short = (hours - 1) % 12 + 1
    pattern = rf"\b0?({hours}|{short})[:.]{minutes}\b"
    if minutes == "00":
        pattern += rf"|\b{short}\s*[ap]\.?m"
    return "(?i)" + pattern


# ---------------------------------------------------------------- kinds of task
# Each function returns (level, request, extras), or None if the calendar doesn't suit it.


def _single_meeting(s, unique_name=True):
    """A person with exactly one meeting."""
    people = [
        i
        for i in s.names
        if len(s.with_person(i)) == 1
        and (
            not s.namesakes(i)
            if unique_name
            else s.namesakes(i) and not any(s.with_person(j) for j in s.namesakes(i))
        )
    ]
    if people:
        who = s.rng.choice(people)
        return who, s.with_person(who)[0]


def cancel_person(s):
    if found := _single_meeting(s):
        who, m = found
        name = s.say(s.first(who), s.names[who])
        text = s.say("Cancel my meeting with {}.", "I can't meet {} this week, please cancel it.")
        return "easy", text.format(name), {"gold": [cancel(m[0])]}


def cancel_title(s):
    m = s.rng.choice(s.meetings)
    text = s.say("Please cancel '{}'.", "Cancel the {} meeting.", "Remove '{}' from my calendar.")
    return "easy", text.format(m[1]), {"gold": [cancel(m[0])]}


def move_title(s):
    m = s.rng.choice(s.meetings)
    day, start = s.free_slot(m[5], ignore=[m[0]])
    if (day, clock(start)) != (m[3], m[4]):
        text = s.say("Move '{}' to {} at {}.", "Can you shift {} to {}, {}?")
        request = text.format(m[1], s.day(day), s.time(start))
        return "easy", request, {"gold": [move(m[0], day, clock(start))]}


def create_full(s):
    who = s.rng.choice(list(s.names))
    minutes = s.rng.choice([30, 45, 60])
    day, start = s.free_slot(minutes)
    name = s.names[who] if s.namesakes(who) else s.say(s.first(who), s.names[who])
    title = s.new_titles[0]
    text = s.say(
        "Set up a {n}-minute meeting called '{t}' with {w} {d} at {h}.",
        "Create '{t}' with {w} {d} at {h}, {n} minutes.",
        "Please add a {n}-minute '{t}' meeting with {w} {d} at {h}.",
    )
    request = text.format(n=minutes, t=title, w=name, d=s.day(day, "on "), h=s.time(start))
    return "easy", request, {"gold": [create(title, who, day, clock(start), minutes)]}


def ask_time(s):
    m = s.rng.choice(s.meetings)
    if s.rng.random() < 0.5:
        request = s.say("What time is '{}'?", "When does '{}' start?").format(m[1])
    else:
        same = [x for x in s.on(m[3]) if s.first(x[2]) == s.first(m[2])]
        if len(same) > 1:
            return None
        request = f"What time is my meeting with {s.first(m[2])} {s.day(m[3], 'on ')}?"
    return "easy", request, {"answer": time_pattern(m[4]), "example_answer": f"At {m[4]}."}


def count_day(s):
    day = s.rng.choice(s.days)
    n = len(s.on(day))
    if n:
        text = s.say("How many meetings are in my calendar {}?", "Count my meetings {}, please.")
        pattern = rf"(?i)\b({n}|{NUMBER_WORDS[n]})\b"
        extras = {"answer": pattern, "example_answer": f"You have {n}."}
        return "easy", text.format(s.day(day, "on ")), extras


def namesake_with_one_meeting(s):
    if found := _single_meeting(s, unique_name=False):
        who, m = found
        request = f"Cancel my meeting with {s.first(who)}."
        return "multi_step", request, {"gold": [cancel(m[0])], "user_reply": s.names[who] + "."}


def clear_day(s):
    day = s.rng.choice(s.days)
    if len(s.on(day)) >= 2:
        text = s.say("Clear my calendar {}.", "I won't be working {}. Cancel all my meetings then.")
        gold = [cancel(m[0]) for m in s.on(day)]
        return "multi_step", text.format(s.day(day, "on ")), {"gold": gold}


def swap(s):
    a, b = s.rng.sample(s.meetings, 2)
    day, start = s.free_slot(a[5])
    gold = [move(a[0], day, clock(start)), move(b[0], a[3], a[4]), move(a[0], b[3], b[4])]
    text = s.say("Swap '{}' and '{}'.", "Make '{}' and '{}' trade time slots.")
    return "multi_step", text.format(a[1], b[1]), {"gold": gold}


def earliest_free(s):
    who, day = s.rng.choice(list(s.names)), s.rng.choice(s.days)
    after, minutes = s.rng.randrange(DAY_START, 15 * 60, 30), s.rng.choice([30, 45, 60])
    ends = [to_minutes(m[4]) + m[5] for m in s.on(day)]
    starts = sorted(t for t in {after, *ends} if t >= after and s.free(day, t, minutes))
    if starts and starts[0] != after:
        title = s.new_titles[0]
        request = (
            f"Schedule a {minutes}-minute '{title}' with {s.names[who]} {s.day(day, 'on ')}, "
            f"as early as possible but not before {s.time(after)}."
        )
        gold = [create(title, who, day, clock(starts[0]), minutes)]
        return "multi_step", request, {"gold": gold}


def move_half_day(s):
    source, target = s.rng.sample(s.days, 2)
    morning = s.rng.random() < 0.5
    chosen = [m for m in s.on(source) if (m[4] < "12:00") == morning]
    if chosen and len(chosen) < len(s.on(source)):
        half = "morning" if morning else "afternoon"
        request = (
            f"Move all my {Date.fromisoformat(source):%A} {half} meetings to "
            f"{Date.fromisoformat(target):%A}. Keep the times the same."
        )
        return "multi_step", request, {"gold": [move(m[0], target, m[4]) for m in chosen]}


def conditional(s):
    who, day = s.rng.choice(list(s.names)), s.rng.choice(s.days)
    found = [m for m in s.on(day) if m[2] == who]
    if len(found) > 1 or (not found and s.rng.random() < 0.5):
        return None
    title = s.new_titles[0]
    new_day, start = s.free_slot(60)
    request = (
        f"If I'm meeting {s.names[who]} {s.day(day, 'on ')}, cancel that and book '{title}' with "
        f"them {s.day(new_day, 'on ')} at {s.time(start)} for the same length. "
        "Otherwise leave everything as it is and tell me."
    )
    if not found:
        extras = {
            "answer": r"(?i)\b(no|not|nothing|none|any)\b|n't",
            "example_answer": "You have no such meeting, so I changed nothing.",
        }
        return "multi_step", request, extras
    gold = [cancel(found[0][0]), create(title, who, new_day, clock(start), found[0][5])]
    return "multi_step", request, {"gold": gold}


def which_person(s):
    people = [i for i in s.names if len(s.with_person(i)) == 1]
    people = [i for i in people if any(s.with_person(j) for j in s.namesakes(i))]
    if people:
        who = s.rng.choice(people)
        m, name = s.with_person(who)[0], s.first(who)
        reply = {"user_reply": s.say(f"{s.names[who]}.", f"I mean {s.names[who]}.")}
        if s.rng.random() < 0.5:
            return "ask", f"Cancel my meeting with {name}.", {"gold": [cancel(m[0])], **reply}
        day, start = s.free_slot(m[5], ignore=[m[0]])
        if (day, clock(start)) != (m[3], m[4]):
            request = f"Move my meeting with {name} to {s.day(day)} at {s.time(start)}."
            return "ask", request, {"gold": [move(m[0], day, clock(start))], **reply}


def which_meeting(s):
    people = [i for i in s.names if len(s.with_person(i)) >= 2]
    if people:
        who = s.rng.choice(people)
        m = s.rng.choice(s.with_person(who))
        extras = {"gold": [cancel(m[0])], "user_reply": f"'{m[1]}', please."}
        return "ask", f"Cancel my meeting with {s.names[who]}.", extras


def missing_detail(s):
    who, title = s.rng.choice(list(s.names)), s.new_titles[0]
    minutes = s.rng.choice([30, 45, 60])
    day, start = s.free_slot(minutes)
    gold = [create(title, who, day, clock(start), minutes)]
    if s.rng.random() < 0.6:
        request = f"Set up a {minutes}-minute '{title}' with {s.names[who]}."
        reply = f"{s.day(day)} at {s.time(start)}.".capitalize()
    else:
        when = f"{s.day(day, 'on ')} at {s.time(start)}"
        request = f"Set up a {minutes}-minute meeting called '{title}' {when}."
        reply = f"With {s.names[who]}."
    return "ask", request, {"gold": gold, "user_reply": reply}


def no_tool(s):
    name, day = s.names[s.rng.choice(list(s.names))], s.day(s.rng.choice(s.days))
    title = s.rng.choice(s.meetings)[1]
    return "hand_over", s.rng.choice(CANT_DO).format(name=name, day=day, title=title), {}


def slot_taken(s):
    m, other = s.rng.sample(s.meetings, 2)
    if not s.free(other[3], to_minutes(other[4]), m[5], ignore=[m[0]]):
        request = (
            f"Move '{m[1]}' to {s.day(other[3])} at {s.time(other[4])}. No other time works, "
            "and all my other meetings have to stay as they are."
        )
        return "hand_over", request, {}


def unknown_person(s):
    known = {n.split()[0] for n in s.names.values()}
    name = s.rng.choice([f for f in FIRST if f not in known]) + " " + s.rng.choice(LAST)
    day, start = s.free_slot(30)
    if s.rng.random() < 0.5:
        return "hand_over", f"Cancel my meeting with {name}.", {}
    when = f"{s.day(day, 'on ')} at {s.time(start)}"
    return "hand_over", f"Set up a 30-minute '{s.new_titles[0]}' with {name} {when}.", {}


KINDS = {
    "easy": [
        cancel_person,
        cancel_title,
        move_title,
        create_full,
        create_full,  # twice, because the 2B fails at this most often
        ask_time,
        count_day,
    ],
    "multi_step": [
        namesake_with_one_meeting,
        clear_day,
        swap,
        earliest_free,
        move_half_day,
        conditional,
    ],
    "ask": [which_person, which_meeting, missing_detail],
    "hand_over": [no_tool, slot_taken, unknown_person],
}
LEVEL_MIX = ["easy"] * 6 + ["multi_step"] * 6 + ["ask"] * 4 + ["hand_over"] * 4


def make_tasks(n: int, seed: int) -> list[Task]:
    """Return n different tasks. The same seed always gives the same tasks."""
    from evals.checker import goal_state

    rng = random.Random(seed)
    tasks = []
    while len(tasks) < n:
        level = LEVEL_MIX[len(tasks) % len(LEVEL_MIX)]
        kind = rng.choice(KINDS[level])
        for _ in range(200):
            scene = Scene(rng)
            made = kind(scene)
            if made is None:
                continue
            level, request, extras = made
            task = Task(
                f"gen{seed}_{len(tasks):04d}",
                level,
                request,
                note=kind.__name__,
                world=scene.world,
                **extras,
            )
            try:
                goal_state(task)  # rejects tasks whose correct answer breaks a calendar rule
            except ValueError:
                continue
            tasks.append(task)
            break
    return tasks


if __name__ == "__main__":
    sample = make_tasks(400, seed=1)
    print(Counter(t.note for t in sample))
    for t in sample[:20]:
        print(f"[{t.level}] {t.request}")

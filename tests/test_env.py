"""The calendar tools must follow their own rules."""

import json

import pytest

from envs.calendar_app.db import snapshot
from envs.calendar_app.env import TOOL_NAMES, TOOL_SPECS, CalendarEnv


@pytest.fixture
def env():
    e = CalendarEnv()
    e.reset()
    return e


def test_tools_are_exactly_these():
    assert set(TOOL_NAMES) == {
        "find_contact",
        "list_meetings",
        "create_meeting",
        "move_meeting",
        "cancel_meeting",
        "ask_user",
        "hand_over",
        "finish",
    }
    json.dumps(TOOL_SPECS)  # must be valid JSON for an LLM
    spec = next(s["function"] for s in TOOL_SPECS if s["function"]["name"] == "create_meeting")
    assert spec["parameters"]["required"] == ["title", "contact_id", "date", "start"]


def test_two_priyas(env):
    assert len(env.find_contact("priya")["contacts"]) == 2


@pytest.mark.parametrize(
    "date, start, words",
    [
        ("2027-01-05", "15:30", "overlaps"),
        ("2027-01-01", "10:00", "past"),
        ("2027-01-05", "17:30", "between"),  # a 60-minute meeting would end at 18:30
        ("Friday", "10:00", "YYYY-MM-DD"),
        ("2027-01-08", "9:00", "HH:MM"),
        ("2027-1-8", "09:00", "YYYY-MM-DD"),
    ],
)
def test_bad_times_are_rejected(env, date, start, words):
    before = snapshot(env._db)
    assert words in env.move_meeting(1, date, start)["error"]
    assert snapshot(env._db) == before


def test_back_to_back_meetings_are_allowed(env):
    assert env.move_meeting(1, "2027-01-05", "16:00")["ok"]


def test_cancelled_meeting_frees_its_slot(env):
    env.cancel_meeting(3)
    assert env.move_meeting(1, "2027-01-05", "15:00")["ok"]


@pytest.mark.parametrize(
    "name, args",
    [
        ("book_flight", {}),
        ("_scheduled", {"meeting_id": 1}),
        ("reset", {}),
        ("cancel_meeting", {}),
        ("cancel_meeting", {"meeting_id": "four"}),
        ("cancel_meeting", {"meeting_id": True}),
        ("cancel_meeting", {"id": 4}),
        ("cancel_meeting", "4"),
        ("find_contact", {"name": None}),
    ],
)
def test_bad_calls_return_an_error(env, name, args):
    before = snapshot(env._db)
    assert "error" in env._call(name, args)
    assert snapshot(env._db) == before


def test_numbers_sent_as_text_are_accepted(env):
    assert env._call("cancel_meeting", {"meeting_id": "4"})["ok"]


def test_reset_restores_everything(env):
    env.cancel_meeting(1)
    env.finish("Done!", True)
    env.reset()
    assert snapshot(env._db) == env._start_state
    assert env._ended_by is None


def test_changes_report_what_was_changed(env):
    assert env.cancel_meeting(1)["cancelled"]["contact_name"] == "Priya Sharma"
    assert env.move_meeting(2, "2027-01-08", "11:00")["moved"]["weekday"] == "Friday"
    made = env.create_meeting("Chat", 3, "2027-01-08", "12:00")["created"]
    assert made["contact_name"] == "Rahul Verma"

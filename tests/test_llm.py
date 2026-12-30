"""Test the LLM agent against a fake model server, so no model is needed."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agents.llm import NUDGE, LLMAgent
from envs.calendar_app.tasks import TASKS
from evals.run_eval import run_attempt

BY_ID = {t.id: t for t in TASKS}


def call(name, args, call_id="c1"):
    text = args if isinstance(args, str) else json.dumps(args)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": text}}


@pytest.fixture
def fake_server():
    """Returns start(replies). A reply is a list of tool calls, plain text, or an error code."""
    servers = []

    def start(replies):
        requests, queue = [], list(replies)

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                reply = queue.pop(0)
                if isinstance(reply, int):
                    code, body = reply, {"error": "bad tool call"}
                else:
                    message = {"role": "assistant", "content": None}
                    message["content" if isinstance(reply, str) else "tool_calls"] = reply
                    code = 200
                    body = {"choices": [{"message": message}], "usage": {"prompt_tokens": 100}}
                self.send_response(code)
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return LLMAgent("fake", f"http://127.0.0.1:{server.server_port}/v1"), requests

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


DONE = [call("finish", {"message": "Done!", "completed": True})]


def test_normal_conversation(fake_server):
    agent, requests = fake_server(
        [
            [call("list_meetings", {"contact_id": 5}, "a")],
            [call("cancel_meeting", {"meeting_id": 4}, "b")],
            DONE,
        ]
    )
    record = run_attempt(BY_ID["easy_01"], agent)
    assert record["outcome"] == "success"
    assert record["max_prompt_tokens"] == 100
    first, last = requests[0], requests[-1]
    assert "Monday, 2027-01-04" in first["messages"][0]["content"]
    assert "Friday is 2027-01-08" in first["messages"][0]["content"]
    assert first["messages"][1]["content"] == "Cancel my meeting with Ananya."
    assert len(first["tools"]) == 8
    roles = [m["role"] for m in last["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool"]
    assert last["messages"][3]["tool_call_id"] == "a"
    assert "HR catch-up" in last["messages"][3]["content"]


def test_several_calls_in_one_reply(fake_server):
    agent, requests = fake_server(
        [
            [
                call("cancel_meeting", {"meeting_id": 6}, "a"),
                call("cancel_meeting", {"meeting_id": 8}, "b"),
            ],
            DONE,
        ]
    )
    assert run_attempt(BY_ID["multi_02"], agent)["outcome"] == "success"
    assert [m.get("tool_call_id") for m in requests[1]["messages"][3:]] == ["a", "b"]


def test_plain_text_question_is_answered(fake_server):
    agent, requests = fake_server(
        ["Which meeting?", [call("cancel_meeting", {"meeting_id": 8})], DONE]
    )
    record = run_attempt(BY_ID["ask_02"], agent)
    assert record["outcome"] == "success"
    assert requests[1]["messages"][-1]["content"].startswith("The one on Friday.")


def test_plain_text_gets_a_nudge(fake_server):
    agent, requests = fake_server(["Sure, I will do that!", [call("hand_over", {"reason": "x"})]])
    record = run_attempt(BY_ID["handover_01"], agent)
    assert record["outcome"] == "correct_handover"
    assert record["steps"][0]["args"]["text"] == "Sure, I will do that!"
    assert requests[1]["messages"][-1] == {"role": "user", "content": NUDGE}


def test_broken_arguments_are_reported_back(fake_server):
    agent, requests = fake_server(
        [
            [call("cancel_meeting", '{"meeting_id": ')],
            [call("cancel_meeting", {"meeting_id": 4})],
            DONE,
        ]
    )
    assert run_attempt(BY_ID["easy_01"], agent)["outcome"] == "success"
    assert "JSON object" in requests[1]["messages"][-1]["content"]


def test_server_error_is_counted_and_the_attempt_continues(fake_server):
    agent, _ = fake_server([500, [call("cancel_meeting", {"meeting_id": 4})], DONE])
    record = run_attempt(BY_ID["easy_01"], agent)
    assert record["outcome"] == "success"
    assert record["server_errors"] == 1


def test_too_long_conversation_ends_one_attempt_not_the_run(monkeypatch):
    import io
    import urllib.error

    def refuse(request, timeout):
        body = io.BytesIO(b'{"error": {"code": 400, "type": "exceed_context_size_error"}}')
        raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", {}, body)

    monkeypatch.setattr("urllib.request.urlopen", refuse)
    record = run_attempt(BY_ID["easy_01"], LLMAgent("x", "http://127.0.0.1:1/v1"))
    assert record["outcome"] == "no_finish"
    assert record["server_errors"] > 0


def test_unknown_model_stops_the_run(fake_server):
    agent, _ = fake_server([404])
    with pytest.raises(SystemExit, match="404"):
        run_attempt(BY_ID["easy_01"], agent)


def test_server_not_running():
    agent = LLMAgent("fake", "http://127.0.0.1:9/v1")
    with pytest.raises(SystemExit, match="Is it running"):
        run_attempt(BY_ID["easy_01"], agent)


def test_each_attempt_uses_a_new_seed(fake_server):
    agent, requests = fake_server([DONE, DONE])
    for _ in range(2):
        run_attempt(BY_ID["easy_01"], agent)
    assert requests[0]["seed"] != requests[1]["seed"]

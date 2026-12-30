"""An agent driven by a real language model.

Works with any server that speaks the OpenAI chat format: Ollama or llama.cpp on a
laptop, vLLM on Kaggle. Set LLM_API_KEY if the server needs a key.
"""

import json
import os
import urllib.error
import urllib.request
from datetime import date as Date
from datetime import timedelta

SYSTEM_PROMPT = """You are a {role} assistant. Today is {weekday}, {today}.
This week: {week}.
You can only act by calling the tools.
- If the request is unclear or missing details, call ask_user before changing anything.
- If you cannot complete the request, call hand_over.
- When you are done, call finish and say truthfully whether the request was completed."""

NUDGE = "Reply with exactly one tool call. Use finish or hand_over to end the task."

# Recorded in the transcript when the model did not produce a usable tool call.
# They are not real tools, so the environment answers with an error.
NO_CALL = "no_tool_call"
BAD_CALL = "unreadable_tool_call"


class LLMAgent:
    def __init__(self, model, base_url, temperature=0.7, reasoning="none", seed=0, timeout=300):
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.temperature = temperature
        self.reasoning = reasoning
        self.seed = seed
        self.timeout = timeout

    def start(self, request, tools, today, role):
        self.seed += 1  # a different seed for every attempt, but repeatable overall
        self.tools = tools
        first = Date.fromisoformat(today)
        days = [first + timedelta(days=i) for i in range(7)]
        week = ", ".join(f"{d:%A} is {d.isoformat()}" for d in days)
        system = SYSTEM_PROMPT.format(
            role=role, weekday=f"{first:%A}", today=today, week=week
        )
        self.messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": request},
        ]
        self.waiting = []  # tool calls the model made that have not been run yet
        self.current_id = None  # the tool call whose result comes next
        self.max_prompt_tokens = 0
        self.server_errors = 0

    def act(self, last_result):
        """Take the last tool result and return the next (tool, arguments)."""
        if last_result is not None:
            if self.current_id is None:
                # The model wrote plain text, so it gets a normal user message back.
                reply = last_result.get("user_reply")
                text = f"{reply}\n\n({NUDGE})" if reply else NUDGE
                self.messages.append({"role": "user", "content": text})
            else:
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": self.current_id,
                        "content": json.dumps(last_result),
                    }
                )
        if not self.waiting:
            reply = self._ask_model()
            if reply is None:
                self.current_id = None
                return BAD_CALL, {}
            self.messages.append(reply)
            self.waiting = list(reply.get("tool_calls") or [])
            if not self.waiting:
                self.current_id = None
                text = reply.get("content") or ""
                if "?" in text:  # asking in plain text is as good as calling ask_user
                    return "ask_user", {"question": text}
                return NO_CALL, {"text": text}

        call = self.waiting.pop(0)
        self.current_id = call["id"]
        arguments = call["function"]["arguments"]
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments or "{}")
            except json.JSONDecodeError:
                pass  # leave it as text; the environment will report the mistake
        return call["function"]["name"], arguments

    def _ask_model(self) -> dict | None:
        """Return the model's reply, or None if the server could not read its tool call."""
        body = {
            "model": self.model,
            "messages": self.messages,
            "tools": self.tools,
            "temperature": self.temperature,
            "presence_penalty": 0,  # Ollama's Qwen3.5 default of 1.5 discourages repeating ids
            "seed": self.seed,
            "max_tokens": 1024,
        }
        if self.reasoning:
            body["reasoning_effort"] = self.reasoning
        headers = {"Content-Type": "application/json"}
        if os.environ.get("LLM_API_KEY"):
            headers["Authorization"] = f"Bearer {os.environ['LLM_API_KEY']}"
        request = urllib.request.Request(self.url, json.dumps(body).encode(), headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            # 500: Ollama does this when the model writes a broken tool call.
            # The other one: llama.cpp does this when the conversation has become too long.
            if e.code == 500 or "exceed_context_size" in detail:
                self.server_errors += 1
                self.last_server_error = detail
                return None
            raise SystemExit(f"The model server refused the request ({e.code}): {detail}")
        except (urllib.error.URLError, TimeoutError) as e:
            raise SystemExit(f"Can't reach the model server at {self.url}. Is it running?\n{e}")
        used = (data.get("usage") or {}).get("prompt_tokens", 0)
        self.max_prompt_tokens = max(self.max_prompt_tokens, used)
        message = data["choices"][0]["message"]
        reply = {"role": "assistant", "content": message.get("content") or ""}
        if message.get("tool_calls"):
            reply["tool_calls"] = message["tool_calls"]
        return reply

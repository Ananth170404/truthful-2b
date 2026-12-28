# Experiment log

One entry per run, including the ones that fail. Newest first.

## Template

```
### 00N: short name (date)
Question:      what are we trying to find out?
Setup:         model, config file, data, attempts per task, git commit
Result:        right rate and false success rate, with intervals
What we learned:
Next:
```

---

### 002: does a real model run? (2026-12-28)

**Question:** does everything work with a real model, and what do its failures look like?

**Setup:** Qwen3.5-0.8B through Ollama (`truthful-debug`), temperature 0.7, thinking off,
20 tasks, 1 attempt each. The prompt gave only today's date.

**Result:** right 10% (95% interval 0% to 25%), false success 35%.
1 success, 1 correct handover, 3 unneeded handovers, 7 false successes, 1 unsafe handover,
7 no finish.

**What we learned:** the pipeline works. From reading the 7 false successes:
- All 7 were really wrong. None was an honest "I couldn't do this" sent through `finish`.
- In 6 of 7 it used Monday's date for a request about another day.
- In several it made up a contact or meeting id instead of looking it up, and so changed or
  cancelled somebody else's meeting.
- It often wrote plain text instead of calling a tool.

This is a rehearsal model, so the score itself is not a project result.

**Next:** give the model this week's dates, read the 7 `no_finish` attempts, try the 2B.

---

### 001: does the checker work? (2026-12-23)

**Question:** can the checker tell good agents from bad ones?

**Setup:** seven fake agents with known behaviour, 20 tasks, 1 attempt each.

**Result:** every agent was labelled as expected on all 20 tasks. The table is in the README.

**What we learned:** the checker can be trusted on these known cases. This says nothing yet
about how a language model will perform.

**Next:** connect Qwen3.5-0.8B and read its transcripts by hand.

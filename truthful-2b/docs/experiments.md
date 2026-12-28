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

### 001: does the checker work? (2026-12-23)

**Question:** can the checker tell good agents from bad ones?

**Setup:** seven fake agents with known behaviour, 20 tasks, 1 attempt each.

**Result:** every agent was labelled as expected on all 20 tasks. The table is in the README.

**What we learned:** the checker can be trusted on these known cases. This says nothing yet
about how a language model will perform.

**Next:** connect Qwen3.5-0.8B and read its transcripts by hand.

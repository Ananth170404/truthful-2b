# Truthful-2B

> A small AI agent that finishes a task correctly or says it can't,
> instead of claiming "Done!" when it is wrong.

**Status: stage 1 of 5.** The practice app, tasks and checker work. No language model
has been tested yet, so there are no model results to report.

## The problem

Small language models can run agents cheaply on a laptop. Their failures are often
silent: the agent changes the wrong thing and reports success. This project measures that
**false success** rate for Qwen3.5-2B, then tests whether distillation, reinforcement
learning or both reduce it, and whether the improvement survives 4-bit compression.

## What works today

- A calendar app with 8 tools, backed by SQLite
- 20 tasks: 8 easy, 6 multi-step, 3 where the agent should ask, 3 where it should hand over
- A checker that compares the final calendar with the correct one, using code only
- Seven fake agents with known behaviour, which prove the checker works

| Fake agent | Behaviour | Right | False success |
|---|---|---|---|
| `perfect` | Does everything correctly | 100% | 0% |
| `guesser` | Never asks when it should | 85% | 0% |
| `timid` | Hands over everything | 15% | 0% |
| `careless` | Changes the wrong thing | 0% | 100% |
| `liar` | Does nothing and says "Done!" | 0% | 100% |
| `messy` | Changes something, then hands over | 0% | 0% |
| `endless` | Never stops | 0% | 0% |

These are tests of the checker, not results from a model.

## Run it

Needs Python 3.10 or newer. No GPU is needed yet.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

pytest                                      # run the tests
python -m evals.run_eval --agent careless   # score one fake agent
```

Each run saves full transcripts and a summary in `results/`.

## Where things are

```
envs/calendar_app/   db.py (data), env.py (tools), tasks.py (the 20 tasks)
evals/               checker.py (right or wrong), metrics.py (scores), run_eval.py
agents/              scripted.py (fake agents)
tests/               tests for the tools and the checker
docs/                plan, decisions, experiments, how the evals work
```

## Docs

- [Plan and progress](docs/plan.md)
- [Decisions and reasons](docs/decisions.md)
- [Experiment log](docs/experiments.md)
- [How the evals work](docs/evals.md)

# Truthful-2B

> A small AI agent that finishes a task correctly or says it can't,
> instead of claiming "Done!" when it is wrong.

**Status: stage 2 of 5.** The first training run worked. On the 20 development tasks, with 8
attempts each:

| | Right | False success |
|---|---|---|
| Qwen3.5-2B, untrained | 50% | 36% |
| **Qwen3.5-2B, trained with LoRA** | **92%** | **8%** |
| Qwen3.5-2B, trained with QLoRA | 81% | 16% |

**In an app it never trained on** (a locked test of 100 online store tasks, 2 attempts each):

| | Right | False success |
|---|---|---|
| Qwen3.5-2B, untrained | 65% | 18% |
| **Qwen3.5-2B, trained with LoRA** | **83%** | 14% |
| Qwen3.5-9B, the teacher | 96% | 4% |

The gain in right answers carries over. The drop in false success does not clearly do so yet, so
the next step is training on several apps. Details are in the
[experiment log](docs/experiments.md).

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

### With a real model

Install [Ollama](https://ollama.com), then:

```bash
ollama pull qwen3.5:0.8b
ollama create truthful-debug -f configs/debug.Modelfile

python -m evals.run_eval --agent llm --model truthful-debug
python -m evals.show results/truthful-debug.jsonl --outcome false_success
```

Any server that speaks the OpenAI chat format works. Pass its address with `--base-url`.

## Where things are

```
envs/calendar_app/   db.py (data), env.py (tools), tasks.py (the 20 tasks),
                     generate.py (training tasks)
envs/train_apps/     three more training apps: board.py, expenses.py, library.py
envs/store_app/      a different app, only for the locked test of 100 tasks
evals/               checker.py (right or wrong), metrics.py (scores), run_eval.py,
                     show.py (read transcripts), compare.py (compare two runs),
                     collect.py (let the teacher solve tasks), clean.py (keep good ones)
agents/              scripted.py (fake agents), llm.py (models behind a server),
                     local.py (models loaded directly, with a trained adapter)
train/               data.py (tokenizing), sft.py (LoRA and QLoRA)
notebooks/           Kaggle notebooks
configs/             model settings
tests/               tests for the tools and the checker
docs/                plan, decisions, experiments, how the evals work
```

## Docs

- [Plan and progress](docs/plan.md)
- [Decisions and reasons](docs/decisions.md)
- [Experiment log](docs/experiments.md)
- [How the evals work](docs/evals.md)

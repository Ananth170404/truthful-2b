# Truthful-2B

> A small AI agent that finishes a task correctly or says it can't,
> instead of claiming "Done!" when it is wrong.

**Status: stage 2 of 5.** After training, the 2B matches the 9B model that taught it on a test in
an app neither was tuned for: 100 online store tasks, 2 attempts each.

| | Right | False success |
|---|---|---|
| Qwen3.5-2B, untrained | 65% | 18% |
| Qwen3.5-2B, trained on one app | 83% | 14% |
| **Qwen3.5-2B, trained on four apps** | **95%** | **5%** |
| Qwen3.5-9B, the teacher | 96% | 4% |

The four-app result is the average of two training runs (97% and 92% right). We built this test
ourselves. Details are in the [experiment log](docs/experiments.md).

**It did not carry over to a public benchmark at first.** On the public tau2-bench this trained model scores **0%**, against
55% untrained and 73% for the teacher (49 tasks, our own setup, not comparable with the
leaderboard). All its training examples were tool calls, so it forgot how to simply talk to a
customer. The results above only hold for agents that have our `ask_user` and `finish` tools.

Training on normal chat as well fixed the collapse and kept the calendar score. On 75 tau2 practice
tasks it is now level with the untrained model (49% against 45%, which may be luck). Doing better
than that is the next step.

**On a laptop.** Compressed and run on an RTX 3050 (6 GB), on the 20 calendar tasks:

| Version | Right | False success | Speed |
|---|---|---|---|
| **8-bit** | **94%** | **4%** | 72 tokens/s |
| 5-bit | 88% | 4% | 97 tokens/s |
| 4-bit | 81% | 12% | 104 tokens/s |

On the locked store test, the 8-bit version scored 93.5% right and 4.5% false success, a little
below the same model in 16-bit (97% and 2.5%). 4-bit undoes part of the training: it goes back
to guessing.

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

### With our trained model

[Notebook 06](notebooks/06_export_gguf.ipynb) makes the `.gguf` files. Put them in `models/`,
install [llama.cpp](https://github.com/ggml-org/llama.cpp) (Windows: `winget install llama.cpp`),
then start the model in one terminal and test it in another:

```bash
llama-server -m models/truthful-2b-Q8_0.gguf --port 8080 -c 8192 -np 1 --jinja --reasoning off

python -m evals.run_eval --agent llm --model truthful-2b --base-url http://127.0.0.1:8080/v1 --repeats 8 --name q8_dev
```

It also runs in Ollama, with a small [difference in the prompts](docs/evals.md):
`ollama create truthful-2b-q8 -f configs/truthful-2b-q8.Modelfile`

## Where things are

```
envs/calendar_app/   db.py (data), env.py (tools), tasks.py (the 20 tasks),
                     generate.py (training tasks)
envs/train_apps/     three more training apps: board.py, expenses.py, library.py
envs/store_app/      a different app, only for the locked test of 100 tasks
evals/               checker.py (right or wrong), metrics.py (scores), run_eval.py,
                     show.py (read transcripts), compare.py (compare two runs),
                     collect.py (let the teacher solve tasks), clean.py (keep good ones),
                     tau2.py (the public tau2-bench benchmark)
agents/              scripted.py (fake agents), llm.py (models behind a server),
                     local.py (models loaded directly, with a trained adapter)
train/               data.py (tokenizing), sft.py (LoRA and QLoRA), merge.py (adapter into model),
                     chat.py (rewrite examples as plain chat),
                     public.py (prepare the public AReaL data),
                     rollout.py, teacher.py, onpolicy.py (on-policy distillation)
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

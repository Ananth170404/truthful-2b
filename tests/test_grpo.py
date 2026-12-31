"""Check the RL step with tiny models on the CPU."""

import argparse
import json

import pytest

from train.data import IGNORE
from train.grpo import Progress, advantages
from train.rollout import choose

from test_onpolicy import tiny


def test_only_tasks_with_different_results_teach_something():
    rewards = {"a": [1, 0, 0, 1], "b": [1, 1, 1], "c": [0, 0], "d": [0, 0, 0, 1], "e": [1]}
    records = [{"id": k, "reward": r, "n": i} for k, v in rewards.items() for i, r in enumerate(v)]
    chosen, counts = advantages(records)
    assert counts == {"mixed": 2, "all right": 2, "all wrong": 1}
    assert {r["id"] for r, _ in chosen} == {"a", "d"}
    scores = {(r["id"], r["n"]): a for r, a in chosen}
    assert scores["a", 0] == 1 and scores["a", 1] == -1
    assert scores["d", 3] == pytest.approx(3**0.5) and scores["d", 0] == pytest.approx(-(3**-0.5))
    assert len(advantages(records, keep_all=True)[0]) == len(records)


def test_choosing_new_tasks_each_round(tmp_path):
    path = tmp_path / "rl.jsonl"
    names = [f"{area}_{i}" for area in ("airline", "retail") for i in range(40)]
    path.write_text("\n".join(json.dumps({"id": n, "db_path": "x.json"}) for n in names))
    rounds = [choose(path, ["airline", "retail"], 10, skip=10 * i) for i in range(4)]
    assert len({t["id"] for r in rounds for t in r}) == 40


def learn(tmp_path, minutes=None, max_drift=1e9, epochs=10):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from contextlib import nullcontext

    from train.grpo import make_lessons, own_words, stop_when
    from train.sft import LORA, train_with

    torch.manual_seed(0)
    model = peft.get_peft_model(tiny(2), peft.LoraConfig(**LORA)).eval()
    ids = [torch.randint(0, 60, (30,)).tolist() for _ in range(8)]
    tokenized = [(i, [IGNORE] * 10 + i[10:], 1.0 if n % 2 else -1.0) for n, i in enumerate(ids)]
    lessons = make_lessons(model, tokenized, nullcontext)

    # "before" is the probability of the token that was really written, at the 2B's temperature.
    logits = model(input_ids=torch.tensor([ids[0]])).logits[0]
    wanted = (logits[9] / 0.7).log_softmax(-1)[ids[0][10]]
    assert lessons[0]["places"][0] == 9
    assert lessons[0]["before"][0].item() == pytest.approx(wanted.item(), abs=1e-4)

    progress = Progress(20)
    args = argparse.Namespace(out=str(tmp_path / "x"), epochs=epochs, max_steps=-1, seed=0)
    result = train_with(
        model, lessons, lessons, args, {"use_cpu": True}, loss=progress.loss,
        callbacks=[stop_when(progress, minutes, max_drift, window=4)], label_names=["advantage"],
        gradient_accumulation_steps=4, learning_rate=0.003, eval_strategy="no",
        lr_scheduler_type="constant_with_warmup", warmup_steps=2,
    )  # fmt: skip
    model.eval()
    with torch.no_grad():
        change = [
            (own_words(model, x["ids"], x["places"])[0] - x["before"]).mean().item()
            for x in lessons
        ]
    return result, change


def test_right_attempts_become_more_likely(tmp_path):
    result, change = learn(tmp_path)
    assert result["held_out_loss_before"] == pytest.approx(0, abs=1e-5)  # nothing moved yet
    assert result["held_out_loss_after"] > 0
    right, wrong = change[1::2], change[::2]
    assert min(right) > max(wrong)
    assert sum(right) > 0 > sum(wrong)


def test_a_round_ends_on_time_and_before_moving_too_far(tmp_path):
    assert learn(tmp_path, minutes=1e-9)[0]["steps"] == 1
    assert learn(tmp_path, max_drift=1e-4, epochs=100)[0]["steps"] < 100

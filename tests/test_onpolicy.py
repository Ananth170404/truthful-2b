"""Check on-policy distillation with tiny models on the CPU, and the choice of RL tasks."""

import argparse
import json

import pytest

from train.data import IGNORE
from train.rollout import area_name, choose
from train.teacher import usable


def test_areas_take_turns_and_runs_dont_overlap(tmp_path):
    path = tmp_path / "rl.jsonl"
    names = [f"{area}_{i}" for area in ("airline", "retail") for i in range(9)]
    tasks = [{"id": name, "db_path": "x.json"} for name in names]
    tasks.append({"id": "telecom_1", "db_path": "y.toml"})
    path.write_text("\n".join(map(json.dumps, tasks)))
    first = choose(path, ["airline", "retail"], 6)
    second = choose(path, ["airline", "retail"], 6, skip=6)
    assert [t["id"].split("_")[0] for t in first] == ["airline", "retail"] * 3
    assert not {t["id"] for t in first} & {t["id"] for t in second}
    everything = choose(path, ["airline", "retail"], 99)
    assert len({t["id"] for t in everything}) == len(everything) == 18
    assert area_name(first[0]) == "airline@x.json"


def test_only_what_comes_before_the_last_reply_is_used():
    roles = ["assistant", "user", "assistant", "tool", "user"]
    assert len(usable([{"role": r} for r in roles])) == 3


def tiny(seed):
    transformers = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    torch.manual_seed(seed)
    config = transformers.Qwen3_5TextConfig(
        vocab_size=60, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
        tie_word_embeddings=False,
    )  # fmt: skip
    return transformers.Qwen3_5ForCausalLM(config)


def test_reverse_kl_is_the_real_one():
    torch = pytest.importorskip("torch")
    from train.onpolicy import reverse_kl

    torch.manual_seed(0)
    student = torch.randn(6, 40)
    teacher = torch.randn(6, 40).log_softmax(-1)
    mine = student.log_softmax(-1)
    real = (mine.exp() * (mine - teacher)).sum(-1)
    most = teacher.topk(39)
    assert torch.allclose(reverse_kl(student, most.indices, most.values), real, atol=1e-4)
    few = teacher.topk(5)
    assert (reverse_kl(student, few.indices, few.values) <= real + 1e-5).all()
    same = teacher.topk(5)
    assert reverse_kl(teacher, same.indices, same.values).abs().max() < 1e-4


def test_the_student_moves_towards_the_teacher(tmp_path):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from train.onpolicy import lesson_loss, load_start
    from train.sft import LORA, train_with
    from train.teacher import look_up

    def opinionated():
        model = tiny(2)
        model.lm_head.weight.data.mul_(20)
        return model

    teacher = opinionated().eval()  # a changed copy of the student, so it can be imitated
    for name, value in teacher.named_parameters():
        if "layers" in name and value.dim() == 2:
            value.data.add_(torch.randn_like(value) * 0.05)
    ids = [torch.randint(0, 60, (30,)).tolist() for _ in range(8)]
    lessons = [look_up(teacher, i, [IGNORE] * 10 + i[10:], keep=20) for i in ids]
    assert all(len(lesson["places"]) == 20 for lesson in lessons)
    # The scores belong to the token that comes next, so place 9 predicts token 10.
    logits = teacher(input_ids=torch.tensor([ids[0]])).logits[0, 9].log_softmax(-1)
    assert lessons[0]["places"][0] == 9
    assert torch.allclose(lessons[0]["scores"][0], logits.topk(20).values, atol=1e-4)

    def teach(start, name):
        model = peft.get_peft_model(opinionated(), peft.LoraConfig(**LORA))
        if start:
            load_start(model, start)
        args = argparse.Namespace(out=str(tmp_path / name), epochs=30, max_steps=-1, seed=0)
        result = train_with(
            model, lessons, lessons, args, {"use_cpu": True}, loss=lesson_loss,
            label_names=["likely"], gradient_accumulation_steps=4, learning_rate=0.01,
        )  # fmt: skip
        model.save_pretrained(tmp_path / name)
        return result["held_out_loss_before"], result["held_out_loss_after"]

    before, after = teach(None, "one")
    assert after < 0.6 * before
    again, later = teach(tmp_path / "one", "two")
    assert again == pytest.approx(after, abs=0.01)  # it continues where the first round ended
    assert later < again


def test_sliced_attention_gives_the_same_result(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from train import attention

    model = tiny(0).double()  # in 64-bit, only real differences are left
    ids = torch.randint(0, 30, (1, 50))

    def run():
        model.zero_grad()
        logits = model(input_ids=ids, use_cache=False).logits
        logits.square().mean().backward()
        return logits.detach(), [p.grad.clone() for p in model.parameters()]

    normal, normal_grads = run()
    calls = []
    original = attention.sliced_attention
    monkeypatch.setattr(attention, "SLICE", 7)
    monkeypatch.setattr(
        attention, "sliced_attention", lambda *a, **k: calls.append(1) or original(*a, **k)
    )
    attention.use_sliced_attention(model)
    sliced, sliced_grads = run()
    assert calls
    assert torch.allclose(normal, sliced, atol=1e-5)
    for one, other in zip(normal_grads, sliced_grads):
        assert torch.allclose(one, other, atol=1e-5)

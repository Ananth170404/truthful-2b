"""Test the training code with a tiny random Qwen3.5, on the CPU.

Skipped unless torch, transformers and peft are installed.
"""

import argparse
import json

import pytest

from agents.local import LocalAgent, parse_reply
from agents.scripted import AGENTS
from envs.calendar_app.generate import make_tasks
from evals.clean import clean
from evals.run_eval import run_attempt
from train.data import IGNORE, encode, load_examples, split
from train.sft import LORA

# Same shape as Qwen's own template, but much shorter.
TEMPLATE = """{%- for m in messages %}
{%- if m.role == 'tool' %}{{ '<|im_start|>user\\n<tool_response>\\n' + m.content
 + '\\n</tool_response><|im_end|>\\n' }}
{%- elif m.role == 'assistant' %}{{ '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}
{{- m.content }}
{%- for c in m.tool_calls or [] %}{{ '<tool_call>\\n<function=' + c.function.name + '>\\n' }}
{%- for k, v in c.function.arguments | items %}{{ '<parameter=' + k + '>\\n' + v | string
 + '\\n</parameter>\\n' }}{% endfor %}{{ '</function>\\n</tool_call>' }}{% endfor %}
{{- '<|im_end|>\\n' }}
{%- else %}{{ '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{% endif %}
{%- endfor %}
{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}
{%- endif %}"""


@pytest.fixture(scope="module")
def tokenizer():
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    letters = sorted(pre_tokenizers.ByteLevel.alphabet())
    core = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(letters)}, merges=[]))
    core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    core.decoder = decoders.ByteLevel()
    result = transformers.PreTrainedTokenizerFast(
        tokenizer_object=core,
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
    )
    result.chat_template = TEMPLATE
    return result


@pytest.fixture(scope="module")
def examples():
    result = []
    for task in make_tasks(40, seed=7):
        record = run_attempt(task, AGENTS["perfect"](task))
        record["messages"] = [{"role": "system", "content": "You are a calendar assistant."}]
        example, _ = clean(record, task)
        if example:
            result.append(example)
    return result


def test_only_the_assistant_is_learned(tokenizer, examples):
    example = next(e for e in examples if e["kind"] == "clear_day")
    encoded = encode(tokenizer, example)
    ids, labels = encoded["input_ids"], encoded["labels"]
    assert len(ids) == len(labels)
    learned = tokenizer.decode([t for t in labels if t != IGNORE], skip_special_tokens=False)
    turns = [m for m in example["messages"] if m["role"] == "assistant"]
    assert learned.count("<|im_end|>") == learned.count("<tool_call>") == len(turns)
    assert "<parameter=completed>\ntrue\n" in learned
    assert "tool_response" not in learned and example["messages"][1]["content"] not in learned
    # Nothing may be lost or added by cutting the text into pieces.
    from train.data import render

    whole = render(tokenizer, example["messages"], example["tools"])
    assert tokenizer.decode(ids, skip_special_tokens=False) == whole


def test_a_changed_template_is_noticed(tokenizer, examples, monkeypatch):
    old = "{{ '<|im_start|>assistant\\n<think>"
    broken = TEMPLATE.replace(old, old.replace("assistant", "bot"), 1)
    monkeypatch.setattr(tokenizer, "chat_template", broken)
    with pytest.raises(ValueError, match="template"):
        encode(tokenizer, examples[0])


def test_split_is_stable_and_separate(examples):
    train, check = split(examples, held_out=5)
    assert len(check) == 5 and len(train) == len(examples) - 5
    assert not {e["task_id"] for e in train} & {e["task_id"] for e in check}
    assert split(examples, held_out=5) == (train, check)


def test_parse_reply():
    text = (
        "Let me check.\n<tool_call>\n<function=list_meetings>\n<parameter=date>\n2027-01-05\n"
        "</parameter>\n<parameter=contact_id>\nnull\n</parameter>\n</function>\n</tool_call>"
    )
    reply = parse_reply(text)
    assert reply["content"] == "Let me check."
    call = reply["tool_calls"][0]["function"]
    assert call["name"] == "list_meetings"
    assert call["arguments"] == {"date": "2027-01-05", "contact_id": None}
    assert "tool_calls" not in parse_reply("All done!")
    assert parse_reply("<tool_call>\n<function=finish>\n<parameter=mess") is None
    two = parse_reply(text + "\n" + text)
    assert len(two["tool_calls"]) == 2


def test_train_save_load_and_run(tokenizer, examples, tmp_path):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    from train.sft import run_training

    def tiny():
        torch.manual_seed(0)
        config = Qwen3_5TextConfig(
            vocab_size=len(tokenizer),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            max_position_embeddings=8192,
        )
        return Qwen3_5ForCausalLM(config)

    short = sorted(examples, key=lambda e: len(json.dumps(e["messages"])))[:4]
    model = peft.get_peft_model(tiny(), peft.LoraConfig(**{**LORA, "r": 4}))
    args = argparse.Namespace(out=str(tmp_path), epochs=1, max_steps=6, seed=0)
    precision = {"bf16": False, "fp16": False, "use_cpu": True}
    result = run_training(model, tokenizer, short[:3], short[3:], args, precision)
    assert result["steps"] == 6
    assert result["held_out_loss_after"] < result["held_out_loss_before"]

    model.save_pretrained(tmp_path / "adapter")
    loaded = peft.PeftModel.from_pretrained(tiny(), tmp_path / "adapter").eval()
    batch = torch.tensor([encode(tokenizer, short[0])["input_ids"][:50]])
    with torch.no_grad():
        assert torch.allclose(model.eval()(batch).logits, loaded(batch).logits, atol=1e-4)

    # A random model writes nonsense, but the whole loop must survive it.
    generate = loaded.generate
    loaded.generate = lambda **k: generate(**{**k, "max_new_tokens": 5})
    record = run_attempt(make_tasks(1, seed=7)[0], LocalAgent(loaded, tokenizer))
    assert record["outcome"] == "no_finish" and record["max_prompt_tokens"] > 0


def test_examples_file_round_trip(examples, tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in examples) + "\n", encoding="utf-8")
    assert load_examples(path) == examples


def test_turns_before_a_new_user_message_get_no_labels(tokenizer):
    """Qwen writes older turns without the empty think block, so they are only context."""
    think = "<think>\\n\\n</think>\\n\\n"
    old = "{{ '<|im_start|>assistant\\n" + think + "' }}"
    assert old in TEMPLATE
    new = (
        "{{ '<|im_start|>assistant\\n' }}"
        "{%- if ns.seen == ns.users %}{{ '" + think + "' }}{% endif %}"
    )
    user = "{%- if m.role == 'user' %}{%- set ns.NAME = ns.NAME + 1 %}{%- endif %}"
    loop = "{%- for m in messages %}"
    start = "{%- set ns = namespace(users=0, seen=0) %}" + loop
    start += user.replace("NAME", "users") + "{%- endfor %}"
    changed = TEMPLATE.replace(old, new).replace(loop, loop + user.replace("NAME", "seen"), 1)
    original, tokenizer.chat_template = tokenizer.chat_template, start + changed
    try:
        chat = [("user", "Cancel it"), ("assistant", "Which one?"), ("user", "The first")]
        chat += [("assistant", "It is cancelled.")]
        messages = [{"role": "system", "content": "Hi"}]
        messages += [{"role": role, "content": content} for role, content in chat]
        encoded = encode(tokenizer, {"messages": messages, "tools": []})
    finally:
        tokenizer.chat_template = original
    learned = [i for i in encoded["labels"] if i != IGNORE]
    assert tokenizer.decode(learned) == "It is cancelled.<|im_end|>"


def test_reply_loss_is_the_normal_loss():
    """Scoring only the replies, in pieces, must not change the loss or the gradients."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from train.sft import reply_loss

    torch.manual_seed(0)
    config = transformers.Qwen3_5TextConfig(
        vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
    )  # fmt: skip
    model = transformers.Qwen3_5ForCausalLM(config)
    ids = torch.randint(0, 100, (1, 60))
    labels = ids.clone()
    labels[:, :20] = labels[:, 35:45] = IGNORE
    batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}
    results = []
    for way in ("normal", "pieces"):
        model.zero_grad()
        if way == "normal":
            loss = model(**batch).loss
        else:
            total, count = reply_loss(model, batch, piece=7)
            assert count == 30
            loss = total / count
        loss.backward()
        results.append([loss.detach(), *(p.grad.clone() for p in model.parameters())])
    for normal, pieces in zip(*results):
        assert torch.allclose(normal, pieces, atol=1e-5)


def test_long_chats_are_cut_after_a_whole_reply(tokenizer):
    chat = [{"role": "system", "content": "Hi"}, {"role": "user", "content": "Go"}]
    for i in range(6):
        call = {"id": "x", "type": "function", "function": {"name": f"step{i}", "arguments": "{}"}}
        chat.append({"role": "assistant", "content": "", "tool_calls": [call]})
        chat.append({"role": "tool", "content": "ok"})
    chat.append({"role": "assistant", "content": "Done."})
    whole = encode(tokenizer, {"messages": chat, "tools": []})
    size = len(whole["input_ids"])
    part = encode(tokenizer, {"messages": chat, "tools": []}, max_tokens=size // 2)
    assert len(part["input_ids"]) <= size // 2
    assert part["input_ids"] == whole["input_ids"][: len(part["input_ids"])]
    assert tokenizer.decode(part["input_ids"]).endswith("<|im_end|>")
    assert encode(tokenizer, {"messages": chat, "tools": []}, max_tokens=size) == whole

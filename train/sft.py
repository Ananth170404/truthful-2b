"""Fine-tune Qwen3.5-2B on the teacher's solutions, with LoRA or QLoRA.

    python -m train.sft --data data/train_seed1.jsonl --mode lora --out models/lora

LoRA keeps the model in 16-bit and trains small extra layers. QLoRA does the same with
the frozen model squeezed to 4-bit, which saves memory. Everything else is identical, so
the two can be compared fairly.
"""

import argparse
import json
import random
import time
from pathlib import Path

BASE = "Qwen/Qwen3.5-2B"
LORA = {
    "r": 16,
    "lora_alpha": 16,
    "lora_dropout": 0,
    "bias": "none",
    "target_modules": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
}


def text_tokenizer(tokenizer):
    """Qwen3.5 can see images, so loaders may return a processor. We need its tokenizer."""
    inner = getattr(tokenizer, "tokenizer", tokenizer)
    if not getattr(inner, "chat_template", None):
        inner.chat_template = tokenizer.chat_template
    return inner


def load_for_training(mode, seed=0, max_tokens=None):
    from unsloth import FastLanguageModel

    from train.attention import use_sliced_attention

    model, tokenizer = FastLanguageModel.from_pretrained(
        BASE, max_seq_length=max_tokens or 8192, load_in_4bit=mode == "qlora", dtype=None
    )
    model = FastLanguageModel.get_peft_model(
        model, **LORA, use_gradient_checkpointing="unsloth", random_state=seed
    )
    use_sliced_attention(model)  # without it, chats above 8,192 tokens don't fit on a T4
    return model, text_tokenizer(tokenizer)


def reply_loss(model, inputs, piece=256):
    """The summed loss on the agent's replies, and how many tokens that is.

    Scoring every token against the whole vocabulary takes about 1 GB per 1,000 tokens. So
    only the replies are scored, a small piece at a time.
    """
    import torch
    from torch.utils.checkpoint import checkpoint

    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    head = inner.get_output_embeddings()
    states = inner.model(
        input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], use_cache=False
    ).last_hidden_state
    targets = inputs["labels"][:, 1:]
    learn = targets != -100
    states, targets = states[:, :-1][learn], targets[learn]

    def score(part, wanted):
        return torch.nn.functional.cross_entropy(head(part).float(), wanted, reduction="sum")

    total = states.new_zeros((), dtype=torch.float32)
    for part, wanted in zip(states.split(piece), targets.split(piece)):
        total = total + checkpoint(score, part, wanted, use_reentrant=False)
    return total, len(targets)


def run_training(model, tokenizer, train_set, check_set, args, precision) -> dict:
    """Tokenize the examples and train on them."""
    from train.data import IGNORE, encode

    def to_learn(examples):
        return sum(label != IGNORE for e in examples for label in e["labels"])

    limit = getattr(args, "max_tokens", None)
    train_data = [encode(tokenizer, e, limit) for e in train_set]
    check_data = [encode(tokenizer, e, limit) for e in check_set]
    if limit:
        whole = to_learn([encode(tokenizer, e) for e in train_set])
        kept = to_learn(train_data) / whole
        print(f"{kept:.0%} of the agent's words are left after cutting at {limit} tokens.")
    if args.max_steps > 0:  # a trial should use the longest examples, to test the memory
        train_data.sort(key=lambda e: -len(e["input_ids"]))
        train_data = train_data[: args.max_steps * 8]
    result = train_with(model, train_data, check_data, args, precision, loss=reply_loss)
    return {"kept_after_cutting": round(kept, 3), **result} if limit else result


def train_with(
    model, train_data, check_data, args, precision, loss, callbacks=None, **changes
) -> dict:
    """Train with a loss function of our own, and return the numbers worth writing down.

    loss(model, example) returns a sum over tokens, and how many tokens that is.
    """
    import torch
    from transformers import Trainer, TrainingArguments

    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # 16-bit training needs the trained layers in 32-bit

    def collate(batch):
        # One example at a time, so there is no padding to worry about.
        first = batch[0]
        if "input_ids" in first:
            return {k: torch.tensor([v]) for k, v in first.items()}
        return dict(first)

    options = {
        "gradient_accumulation_steps": 8,
        "learning_rate": 2e-4,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 0 if args.max_steps > 0 else 10,
        "eval_strategy": "epoch",
        **changes,
    }
    settings = TrainingArguments(
        output_dir=str(Path(args.out) / "checkpoints"),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        weight_decay=0.01,
        logging_steps=1 if args.max_steps > 0 else 10,
        save_strategy="no",
        prediction_loss_only=True,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
        **options,
        **precision,
    )
    dtype = torch.float16 if precision.get("fp16") else torch.bfloat16
    mixed = bool(precision.get("fp16") or precision.get("bf16"))
    device = next(model.parameters()).device.type

    class OwnLoss(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            with torch.autocast(device, dtype=dtype, enabled=mixed):
                total, count = loss(model, inputs)
            # Trainer divides by the number of examples itself, unless it passes the count.
            if num_items_in_batch is not None and self.model_accepts_loss_kwargs:
                count = num_items_in_batch
            return (total / count, {}) if return_outputs else total / count

    trainer = OwnLoss(
        model=model,
        args=settings,
        train_dataset=train_data,
        eval_dataset=check_data,
        data_collator=collate,
        callbacks=callbacks,
    )
    loss_before = trainer.evaluate()["eval_loss"]
    start = time.time()
    trainer.train()
    minutes = (time.time() - start) / 60
    loss_after = trainer.evaluate()["eval_loss"]
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    return {
        "examples": len(train_data),
        "tokens": sum(len(e["input_ids"] if "input_ids" in e else e["ids"]) for e in train_data),
        "steps": trainer.state.global_step,
        "minutes": round(minutes, 1),
        "peak_memory_gb": round(peak, 1),
        "held_out_loss_before": round(loss_before, 4),
        "held_out_loss_after": round(loss_after, 4),
        "log": trainer.state.log_history,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True, help="one or more files")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", choices=["lora", "qlora"], required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument(
        "--chat-share", type=float, default=0, help="share of examples to rewrite as plain chat"
    )
    parser.add_argument("--check", help="public data only: the file to check on")
    parser.add_argument("--areas", nargs="+", help="public data only: which areas to train on")
    parser.add_argument("--max-tokens", type=int, help="cut longer chats")
    parser.add_argument("--max-steps", type=int, default=-1, help="stop early, for a quick trial")
    args = parser.parse_args()

    model, tokenizer = load_for_training(args.mode, args.seed, args.max_tokens)
    from unsloth import is_bfloat16_supported

    from train.chat import mix
    from train.data import load_examples, split, write_all_turns_alike
    from train.public import load_tau2, with_prompt

    train_set = [e for path in args.data for e in load_examples(path)]
    if args.check:  # the public data comes already split, without prompts and tools
        prompts, _ = load_tau2()
        write_all_turns_alike(tokenizer)
        areas = args.areas or list(prompts)
        train_set = [with_prompt(r, prompts) for r in train_set if r["domain"] in areas]
        check_set = [r for r in load_examples(args.check) if r["domain"] in areas]
        check_set = random.Random(0).sample(check_set, min(40, len(check_set)))
        check_set = [with_prompt(r, prompts) for r in check_set]
    else:
        train_set, check_set = split(train_set)
        train_set, check_set = mix(train_set, args.chat_share), mix(check_set, args.chat_share)
    if args.max_steps > 0:
        check_set = check_set[:4]
    bf16 = is_bfloat16_supported()
    result = run_training(
        model, tokenizer, train_set, check_set, args, {"bf16": bf16, "fp16": not bf16}
    )
    Path(args.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    info = {"mode": args.mode, "seed": args.seed, "base": BASE, "epochs": args.epochs}
    info.update(chat_share=args.chat_share, areas=args.areas, max_tokens=args.max_tokens)
    info.update(lora=LORA, **result)
    with open(Path(args.out) / "training.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print("\n" + json.dumps({k: v for k, v in info.items() if k not in ("log", "lora")}, indent=2))


if __name__ == "__main__":
    main()

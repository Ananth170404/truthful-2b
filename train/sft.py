"""Fine-tune Qwen3.5-2B on the teacher's solutions, with LoRA or QLoRA.

    python -m train.sft --data data/train_seed1.jsonl --mode lora --out models/lora

LoRA keeps the model in 16-bit and trains small extra layers. QLoRA does the same with
the frozen model squeezed to 4-bit, which saves memory. Everything else is identical, so
the two can be compared fairly.
"""

import argparse
import json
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


def load_for_training(mode, seed=0):
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        BASE, max_seq_length=8192, load_in_4bit=mode == "qlora", dtype=None
    )
    model = FastLanguageModel.get_peft_model(
        model, **LORA, use_gradient_checkpointing="unsloth", random_state=seed
    )
    return model, text_tokenizer(tokenizer)


def run_training(model, tokenizer, train_set, check_set, args, precision) -> dict:
    """Train and return the numbers worth writing down."""
    import torch
    from transformers import Trainer, TrainingArguments

    from train.data import encode

    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # 16-bit training needs the trained layers in 32-bit

    def collate(batch):
        # One example at a time, so there is no padding to worry about.
        return {k: torch.tensor([batch[0][k]]) for k in batch[0]}

    settings = TrainingArguments(
        output_dir=str(Path(args.out) / "checkpoints"),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=0 if args.max_steps > 0 else 10,
        weight_decay=0.01,
        logging_steps=1 if args.max_steps > 0 else 10,
        eval_strategy="epoch",
        save_strategy="no",
        prediction_loss_only=True,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
        **precision,
    )
    trainer = Trainer(
        model=model,
        args=settings,
        train_dataset=[encode(tokenizer, e) for e in train_set],
        eval_dataset=[encode(tokenizer, e) for e in check_set],
        data_collator=collate,
    )
    loss_before = trainer.evaluate()["eval_loss"]
    start = time.time()
    trainer.train()
    minutes = (time.time() - start) / 60
    loss_after = trainer.evaluate()["eval_loss"]
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    return {
        "examples": len(train_set),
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
    parser.add_argument("--max-steps", type=int, default=-1, help="stop early, for a quick trial")
    args = parser.parse_args()

    model, tokenizer = load_for_training(args.mode, args.seed)  # Unsloth must be imported first
    from unsloth import is_bfloat16_supported

    from train.chat import mix
    from train.data import load_examples, split

    train_set, check_set = split([e for path in args.data for e in load_examples(path)])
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
    info["chat_share"] = args.chat_share
    info.update(lora=LORA, **result)
    with open(Path(args.out) / "training.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print("\n" + json.dumps({k: v for k, v in info.items() if k not in ("log", "lora")}, indent=2))


if __name__ == "__main__":
    main()

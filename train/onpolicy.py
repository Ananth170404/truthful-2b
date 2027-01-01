"""On-policy distillation: the 2B learns from what the 9B thinks of its own words.

    python -m train.onpolicy --lessons data/round0.pt --out models/onpolicy_round0

In ordinary fine-tuning the model copies finished answers. Here it wrote the conversations
itself, mistakes included, and is pulled towards the teacher's choice at every token. The
measure is the reverse KL divergence: tokens that the 2B likes and the teacher doesn't cost
the most.
"""

import argparse
import json
import time
from pathlib import Path

SMALL = 1e-6  # keeps the logarithm of "all other tokens" finite


def reverse_kl(student_logits, likely, scores):
    """KL(student || teacher) for each token.

    The teacher's top tokens count one by one, and all other tokens together as one. That is
    never more than the true value, and equal to it when "all other tokens" hardly matter.
    """
    import torch

    mine = student_logits.float().log_softmax(-1).gather(-1, likely.long())
    my_rest = (1 - mine.exp().sum(-1)).clamp_min(SMALL)
    their_rest = (1 - scores.exp().sum(-1)).clamp_min(SMALL)
    top = (mine.exp() * (mine - scores)).sum(-1)
    return top + my_rest * (torch.log(my_rest) - torch.log(their_rest))


def lesson_loss(model, lesson, piece=256):
    """The summed divergence over the 2B's own words, and how many there are."""
    import torch
    from torch.utils.checkpoint import checkpoint

    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    head = inner.get_output_embeddings()
    states = inner.model(input_ids=lesson["ids"][None].long(), use_cache=False).last_hidden_state[0]
    states = states[lesson["places"]]

    def score(part, likely, scores):
        return reverse_kl(head(part), likely, scores).sum()

    total = states.new_zeros((), dtype=torch.float32)
    parts = (states, lesson["likely"], lesson["scores"])
    for part in zip(*(p.split(piece) for p in parts)):
        total = total + checkpoint(score, *part, use_reentrant=False)
    return total, len(states)


def load_start(model, folder) -> None:
    """Continue from an adapter that was trained before."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    weights = load_file(Path(folder) / "adapter_model.safetensors")
    result = set_peft_model_state_dict(model, weights)
    missing = [k for k in result.missing_keys if "lora_" in k]
    if result.unexpected_keys or missing:
        raise SystemExit(f"This adapter doesn't fit: {(result.unexpected_keys + missing)[:3]}")


def time_limit(minutes):
    """End the training when the time is up, and keep what was learned."""
    from transformers import TrainerCallback

    start = time.time()

    class Stop(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if time.time() - start > minutes * 60:
                print("Time is up for this round.", flush=True)
                control.should_training_stop = True

    return Stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lessons", nargs="+", required=True, help="files from train.teacher")
    parser.add_argument("--start", help="an adapter to continue from")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-tokens", type=int, default=12288)
    parser.add_argument("--max-steps", type=int, default=-1, help="stop early, for a quick trial")
    parser.add_argument("--minutes", type=float, help="stop training after this long")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from train.sft import BASE, load_for_training, train_with

    model, tokenizer = load_for_training("lora", args.seed, args.max_tokens)
    import torch
    from unsloth import is_bfloat16_supported

    from train.data import write_all_turns_alike

    write_all_turns_alike(tokenizer)
    if args.start:
        load_start(model, args.start)
    lessons = [lesson for path in args.lessons for lesson in torch.load(path)]
    lessons.sort(key=lambda lesson: -len(lesson["ids"]))
    if args.max_steps > 0:
        lessons = lessons[: args.max_steps * 4]
    bf16 = is_bfloat16_supported()
    result = train_with(
        model,
        lessons,
        lessons[:: max(1, len(lessons) // 10)][:10],
        args,
        {"bf16": bf16, "fp16": not bf16},
        loss=lesson_loss,
        callbacks=[time_limit(args.minutes)] if args.minutes else None,
        label_names=["likely"],  # so that Trainer also reports the loss when checking
        gradient_accumulation_steps=4,
        learning_rate=args.learning_rate,
    )
    Path(args.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    info = {"method": "on-policy distillation", "base": BASE, "start": args.start, **result}
    with open(Path(args.out) / "training.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print("\n" + json.dumps({k: v for k, v in info.items() if k != "log"}, indent=2))


if __name__ == "__main__":
    main()

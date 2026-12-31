"""Reinforcement learning (GRPO): the 2B learns from which of its own attempts were right.

    python -m train.grpo --rollouts rollouts/rl0.jsonl --start models/onpolicy_round2 \\
        --out models/grpo_round0

The 2B tries every task several times. tau2 checks the result with code: 1 for right, 0 for
wrong. Attempts that did better than the others at the same task become more likely, and the
rest less likely. A task where all attempts ended the same way teaches nothing, so it is left
out.
"""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

TEMPERATURE = 0.7  # the 2B talks with this setting, so its probabilities are measured with it
# llama-server never picks a token with less than 5% of the best one's probability. If many
# tokens are below this line, we are not looking at the text that the 2B really wrote.
ODD = 0.02


def advantages(records, keep_all=False) -> tuple[list, Counter]:
    """How much better each conversation did than the average for its task."""
    groups = defaultdict(list)
    for record in records:
        groups[record["id"]].append(record)
    result, counts = [], Counter()
    for group in groups.values():
        rewards = [float(r["reward"] >= 1 - 1e-6) for r in group]
        mean = sum(rewards) / len(rewards)
        spread = (sum((r - mean) ** 2 for r in rewards) / len(rewards)) ** 0.5
        kind = "mixed" if spread else ("all right" if mean else "all wrong")
        counts[kind] += 1
        for i, (record, reward) in enumerate(zip(group, rewards)):
            if spread:
                result.append((record, (reward - mean) / spread))
            elif keep_all:  # only for a trial, where nothing has to be learned
                result.append((record, 1.0 if i % 2 else -1.0))
    return result, counts


def own_words(model, ids, places, piece=256):
    """For each token that the 2B wrote: its log-probability, and whether it looks odd."""
    import torch
    from torch.utils.checkpoint import checkpoint

    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    head = inner.get_output_embeddings()
    states = inner.model(input_ids=ids[None].long(), use_cache=False).last_hidden_state[0]
    states, written = states[places], ids[places + 1].long()

    def score(part, wanted):
        logits = head(part).float()
        mine = logits.gather(-1, wanted[:, None])[:, 0]
        odd = (mine - logits.amax(-1)).detach() < torch.log(torch.tensor(ODD)).item()
        return (logits / TEMPERATURE).log_softmax(-1).gather(-1, wanted[:, None])[:, 0], odd

    parts = zip(states.split(piece), written.split(piece))
    if torch.is_grad_enabled():
        scored = [checkpoint(score, *part, use_reentrant=False) for part in parts]
    else:
        scored = [score(*part) for part in parts]
    return torch.cat([s[0] for s in scored]), torch.cat([s[1] for s in scored])


def make_lessons(model, tokenized, autocast) -> list[dict]:
    """Remember how likely each word was before training."""
    import torch

    from train.data import IGNORE

    device = next(model.parameters()).device
    lessons = []
    for ids, labels, advantage in tokenized:
        places = torch.tensor([i for i in range(len(ids) - 1) if labels[i + 1] != IGNORE])
        tensor = torch.tensor(ids)
        with torch.no_grad(), autocast():
            before, odd = own_words(model, tensor.to(device), places.to(device))
        if not torch.isfinite(before).all():
            print("Left out a conversation, because its probabilities are not finite.")
            continue
        lessons.append(
            {
                "ids": tensor,
                "places": places,
                "before": before.float().cpu(),
                "odd": odd.cpu(),
                "advantage": torch.tensor(advantage, dtype=torch.float32),
            }
        )
    return lessons


def show_odd(lessons, tokenizer) -> float:
    """Print where the text looks unlike something the 2B wrote, and return the share."""
    total = sum(len(lesson["odd"]) for lesson in lessons)
    share = sum(int(lesson["odd"].sum()) for lesson in lessons) / total
    print(f"{share:.2%} of {total} tokens look unlike the 2B's own words.")
    spots = Counter()
    for lesson in lessons:
        for place in lesson["places"][lesson["odd"]].tolist():
            before = tokenizer.decode(lesson["ids"][max(0, place - 4) : place + 1].tolist())
            token = tokenizer.decode(lesson["ids"][place + 1 : place + 2].tolist())
            spots[(before, token)] += 1
    for (before, token), count in spots.most_common(5):
        print(f"    {count}x  {before!r} -> {token!r}")
    return share


class Progress:
    """Watches how far the 2B moves away from where it started."""

    def __init__(self, words, clip=0.2):
        self.words, self.clip, self.drift = words, clip, []

    def loss(self, model, lesson):
        import torch

        now, _ = own_words(model, lesson["ids"], lesson["places"])
        change = now - lesson["before"]
        ratio = change.clamp(-10, 10).exp()
        drift = ratio - 1 - change  # an estimate of the KL divergence, never negative
        if not model.training:
            return drift.sum(), len(drift)
        self.drift.append(drift.detach().mean().item())
        better = lesson["advantage"]
        limited = ratio.clamp(1 - self.clip, 1 + self.clip)
        # Divided by the same number for every conversation, so long ones aren't favoured.
        return -torch.minimum(ratio * better, limited * better).sum(), self.words


def stop_when(progress, minutes, max_drift, window):
    """End a round when the time is up, or when the 2B has moved far enough."""
    from transformers import TrainerCallback

    start = time.time()

    class Stop(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            recent = progress.drift[-window:]
            if minutes and time.time() - start > minutes * 60:
                print("Time is up for this round.", flush=True)
                control.should_training_stop = True
            elif sum(recent) / len(recent) > max_drift:
                print("Moved far enough for this round.", flush=True)
                control.should_training_stop = True

    return Stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts", nargs="+", required=True, help="files from train/rollout.py")
    parser.add_argument("--start", required=True, help="the adapter that wrote the conversations")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--minutes", type=float, help="stop training after this long")
    parser.add_argument("--max-drift", type=float, default=0.03)
    parser.add_argument("--max-odd", type=float, help="fail if more tokens than this look odd")
    parser.add_argument("--keep-all", action="store_true", help="for a trial: use every task")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    records = [json.loads(line) for path in args.rollouts for line in open(path, encoding="utf-8")]
    chosen, counts = advantages(records, args.keep_all)
    print(f"{len(records)} conversations. Tasks: {dict(counts)}", flush=True)
    if not chosen:
        raise SystemExit("NOTHING TO LEARN: every task ended the same way each time.")

    from train.sft import BASE, load_for_training, train_with

    model, tokenizer = load_for_training("lora", args.seed, args.max_tokens)
    import torch
    from unsloth import is_bfloat16_supported

    from train.data import write_all_turns_alike
    from train.onpolicy import load_start
    from train.public import load_tau2
    from train.teacher import to_tokens

    write_all_turns_alike(tokenizer)
    load_start(model, args.start)
    prompts, _ = load_tau2()
    tokenized = []
    for record, advantage in chosen:
        found = to_tokens(tokenizer, record, prompts, args.max_tokens)
        if found:
            tokenized.append((*found, advantage))
    longest = max((len(ids) for ids, _, _ in tokenized), default=0)
    print(f"{len(tokenized)} conversations to learn from, up to {longest} tokens", flush=True)

    bf16 = is_bfloat16_supported()
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    device = next(model.parameters()).device.type

    def autocast():
        return torch.autocast(device, dtype=torch.bfloat16 if bf16 else torch.float16)

    model.eval()
    lessons = make_lessons(model, tokenized, autocast)
    if not lessons:
        raise SystemExit("NOTHING TO LEARN: no conversation could be used.")
    odd = show_odd(lessons, tokenizer)
    if args.max_odd is not None and odd > args.max_odd:
        raise SystemExit("WRONG TOKENS: this is not the text that the 2B wrote.")

    progress = Progress(sum(len(lesson["places"]) for lesson in lessons) / len(lessons))
    result = train_with(
        model,
        lessons,
        lessons[:: max(1, len(lessons) // 6)][:6],
        args,
        {"bf16": bf16, "fp16": not bf16},
        loss=progress.loss,
        callbacks=[stop_when(progress, args.minutes, args.max_drift, window=16)],
        label_names=["advantage"],  # so that Trainer also reports the loss when checking
        gradient_accumulation_steps=4,
        learning_rate=args.learning_rate,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=2,
        eval_strategy="no",
    )
    if any(not torch.isfinite(p).all() for p in model.parameters() if p.requires_grad):
        raise SystemExit("BROKEN WEIGHTS: nothing was saved.")
    result["drift_before"] = result.pop("held_out_loss_before")
    result["drift_after"] = result.pop("held_out_loss_after")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    info = {"method": "GRPO", "base": BASE, "start": args.start, "tasks": dict(counts)}
    info.update(odd_tokens=round(odd, 5), longest=longest, **result)
    with open(Path(args.out) / "training.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print("\n" + json.dumps({k: v for k, v in info.items() if k != "log"}, indent=2))


if __name__ == "__main__":
    main()

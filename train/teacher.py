"""Let the 9B judge every word of the 2B's own conversations.

    python -m train.teacher --rollouts data/round0.jsonl --out data/round0.pt

For each token that the 2B wrote, this saves which tokens the teacher finds likely at that
point, and how likely. train/onpolicy.py uses that as the lesson. The 9B runs in 16-bit,
spread over all GPUs, while nothing else is loaded.
"""

import argparse
import json
import time

TEACHER = "Qwen/Qwen3.5-9B"


def usable(messages) -> list[dict]:
    """The conversation up to the agent's last reply."""
    last = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=0)
    return messages[: last + 1]


def to_tokens(tokenizer, record, prompts, max_tokens):
    """Tokens and labels of one conversation, or None if the 2B said nothing in it."""
    from train.data import IGNORE, encode
    from train.public import GREETING, with_prompt

    messages = usable(record["messages"])
    if sum(m["role"] == "assistant" for m in messages) < 2:
        return None
    example = with_prompt({"domain": record["domain"], "messages": messages}, prompts)
    encoded = encode(tokenizer, example, max_tokens)
    ids, labels = encoded["input_ids"], encoded["labels"]
    if messages[0]["role"] == "assistant" and messages[0]["content"].strip() == GREETING:
        # tau2 writes the greeting, not the model, so there is nothing to teach there.
        start = next(i for i, label in enumerate(labels) if label != IGNORE)
        end = next(i for i in range(start, len(labels)) if labels[i] == IGNORE)
        labels = [IGNORE] * end + labels[end:]
    if all(label == IGNORE for label in labels):
        return None
    return ids, labels


def look_up(model, ids, labels, keep=100, piece=256) -> dict:
    """The teacher's most likely tokens at every place where the 2B wrote something."""
    import torch

    from train.data import IGNORE

    device = model.get_input_embeddings().weight.device
    head = model.get_output_embeddings()
    with torch.no_grad():
        inputs = torch.tensor([ids], device=device)
        states = model.model(input_ids=inputs, use_cache=False).last_hidden_state[0]
        # The state at place i predicts token i + 1.
        places = torch.tensor([i for i in range(len(ids) - 1) if labels[i + 1] != IGNORE])
        states = states[places.to(states.device)].to(head.weight.device)
        likely, scores = [], []
        for part in states.split(piece):
            logp = head(part).float().log_softmax(-1)
            top = logp.topk(keep)
            likely.append(top.indices.int().cpu())
            scores.append(top.values.cpu())
    scores = torch.cat(scores)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("The teacher's scores are not finite")
    return {
        "ids": torch.tensor(ids, dtype=torch.int32),
        "places": places,
        "likely": torch.cat(likely),
        "scores": scores,
    }


def load_teacher(name, dtype):
    import torch
    from transformers import AutoModelForImageTextToText

    from train.attention import use_sliced_attention

    model = AutoModelForImageTextToText.from_pretrained(
        name, dtype=getattr(torch, dtype), device_map="auto"
    ).eval()
    use_sliced_attention(model)  # otherwise a long chat doesn't fit
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts", nargs="+", required=True)
    parser.add_argument("--teacher", default=TEACHER)
    parser.add_argument("--tokenizer", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--max-tokens", type=int, default=12288)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    import torch
    from transformers import AutoTokenizer

    from train.data import write_all_turns_alike
    from train.public import load_tau2

    prompts, _ = load_tau2()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    write_all_turns_alike(tokenizer)
    records = [json.loads(line) for path in args.rollouts for line in open(path, encoding="utf-8")]
    chats = [to_tokens(tokenizer, r, prompts, args.max_tokens) for r in records]
    chats = [c for c in chats if c]
    print(f"{len(chats)} of {len(records)} conversations can be used", flush=True)
    if not chats:
        raise SystemExit("There is nothing to score.")

    dtype = "float16"
    model = load_teacher(args.teacher, dtype)
    try:
        look_up(model, *chats[0])
    except FloatingPointError:
        print("16-bit float overflows. Using bfloat16, which is slower on a T4.", flush=True)
        dtype = "bfloat16"
        del model
        torch.cuda.empty_cache()
        model = load_teacher(args.teacher, dtype)
    size = model.get_output_embeddings().weight.shape[0]
    if max(max(ids) for ids, _ in chats) >= size:
        raise SystemExit("The teacher and the student don't share a vocabulary.")

    start, lessons = time.time(), []
    for i, (ids, labels) in enumerate(chats):
        lessons.append(look_up(model, ids, labels))
        if i % 10 == 9:
            print(f"{i + 1}/{len(chats)} scored, {time.time() - start:.0f} s", flush=True)
    torch.save(lessons, args.out)
    words = sum(len(lesson["places"]) for lesson in lessons)
    covered = torch.cat([lesson["scores"].exp().sum(-1) for lesson in lessons]).mean()
    print(f"Scored {words} tokens in {(time.time() - start) / 60:.1f} minutes ({dtype}).")
    peaks = [torch.cuda.max_memory_allocated(i) / 2**30 for i in range(torch.cuda.device_count())]
    print("Peak GPU memory:", ", ".join(f"{peak:.1f} GB" for peak in peaks))
    print(f"The saved tokens hold {covered:.2%} of the teacher's probability.")


if __name__ == "__main__":
    main()

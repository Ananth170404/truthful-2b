"""Build a trained adapter into the base model, so that it becomes one normal model.

    python -m train.merge --base /path/to/Qwen3.5-2B --adapter models/multi_seed0 --out merged

For every trained layer, the new weight is: old weight + (alpha / r) * B x A.
Everything else in the base model is copied unchanged. The tokenizer and chat template come
from the adapter, so that the model sees prompts exactly as in training. Runs on the CPU.
"""

import argparse
import json
import shutil
from pathlib import Path

PREFIX = "base_model.model."
UNSUPPORTED = ("use_dora", "use_rslora", "rank_pattern", "alpha_pattern")
FROM_ADAPTER = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")


def merge(base: Path, adapter: Path, out: Path) -> int:
    """Write the merged model and return how many layers were changed."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    unusual = [key for key in UNSUPPORTED if config.get(key)]
    if config.get("bias", "none") != "none":
        unusual.append("bias")
    if unusual:
        raise SystemExit(f"This adapter uses options that are not supported here: {unusual}")
    scale = config["lora_alpha"] / config["r"]
    lora = load_file(adapter / "adapter_model.safetensors")
    waiting = {key[len(PREFIX) : -len(".lora_A.weight")] for key in lora if ".lora_A." in key}

    out.mkdir(parents=True, exist_ok=True)
    changed = 0
    for path in sorted(base.iterdir()):
        if path.suffix != ".safetensors":
            if path.is_file():
                shutil.copy(path, out / path.name)
            continue
        tensors = {}
        with safe_open(path, "pt") as f:
            metadata = f.metadata()
            for key in f.keys():
                tensor = f.get_tensor(key)
                layer = key.removesuffix(".weight")
                if layer in waiting:
                    a = lora[f"{PREFIX}{layer}.lora_A.weight"].float()
                    b = lora[f"{PREFIX}{layer}.lora_B.weight"].float()
                    merged = tensor.float() + scale * (b @ a)
                    if not torch.isfinite(merged).all():
                        raise SystemExit(f"{layer} has broken numbers after merging.")
                    tensor = merged.to(tensor.dtype)
                    waiting.remove(layer)
                    changed += 1
                tensors[key] = tensor.contiguous()
        save_file(tensors, out / path.name, metadata=metadata)
    if waiting:
        missing = sorted(waiting)[:3]
        raise SystemExit(f"{len(waiting)} trained layers don't exist in the base: {missing}")
    for name in FROM_ADAPTER:
        if (adapter / name).exists():
            shutil.copy(adapter / name, out / name)
    return changed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(f"Merged {merge(args.base, args.adapter, args.out)} layers into {args.out}")


if __name__ == "__main__":
    main()

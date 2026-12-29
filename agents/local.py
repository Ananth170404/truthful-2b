"""Run a model directly on the GPU, with or without a trained LoRA adapter.

Used on Kaggle, where it avoids converting every trained model for Ollama first.
"""

import re

from agents.llm import LLMAgent
from train.data import render

CALL = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAMETER = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.S)


def parse_reply(text: str) -> dict | None:
    """Read Qwen3.5's tool call format. Returns None if a tool call is broken."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    calls = []
    for i, (name, body) in enumerate(CALL.findall(text)):
        arguments = {}
        for key, value in PARAMETER.findall(body):
            value = value.strip("\n")
            arguments[key] = None if value in ("null", "None") else value
        function = {"name": name, "arguments": arguments}
        calls.append({"id": f"call_{i}", "type": "function", "function": function})
    if not calls and "<tool_call>" in text:
        return None
    reply = {"role": "assistant", "content": text.split("<tool_call>")[0].strip()}
    if calls:
        reply["tool_calls"] = calls
    return reply


def load(base, adapter=None):
    from unsloth import FastLanguageModel

    from train.sft import text_tokenizer

    # Both kinds of adapter are tested on the 16-bit model, so only the training differs.
    model, tokenizer = FastLanguageModel.from_pretrained(
        base, max_seq_length=8192, load_in_4bit=False, dtype=None
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    FastLanguageModel.for_inference(model)
    return model, text_tokenizer(tokenizer)


class LocalAgent(LLMAgent):
    def __init__(self, model, tokenizer, temperature=0.7, seed=0):
        super().__init__("local", "", temperature, seed=seed)
        self.net, self.tokenizer = model, tokenizer
        self.last_server_error = "the model wrote a broken tool call"

    def _ask_model(self) -> dict | None:
        import torch

        prompt = render(self.tokenizer, self.messages, self.tools, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        inputs = {k: v.to(self.net.device) for k, v in inputs.items()}
        length = inputs["input_ids"].shape[1]
        self.max_prompt_tokens = max(self.max_prompt_tokens, length)
        torch.manual_seed(self.seed * 1000 + len(self.messages))
        with torch.inference_mode():
            output = self.net.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=True,
                temperature=self.temperature,
                top_p=0.95,  # the same as Ollama uses for this model
                top_k=20,
                eos_token_id=self.tokenizer.convert_tokens_to_ids("<|im_end|>"),
                pad_token_id=self.tokenizer.pad_token_id,
            )
        torch.cuda.empty_cache()  # long and short prompts alternate, which wastes memory
        text = self.tokenizer.decode(output[0][length:], skip_special_tokens=False)
        reply = parse_reply(text.split("<|im_end|>")[0])
        if reply is None:
            self.server_errors += 1
        return reply

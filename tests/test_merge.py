"""Check that merging gives the same model as base + adapter. Skipped without torch and peft."""

import pytest

from train.merge import merge


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    from train.sft import LORA

    root = tmp_path_factory.mktemp("merge")
    torch.manual_seed(0)
    config = transformers.Qwen3_5TextConfig(
        vocab_size=100,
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
    )
    model = transformers.Qwen3_5ForCausalLM(config)
    model.save_pretrained(root / "base")
    (root / "base" / "chat_template.jinja").write_text("from the base")
    trained = peft.get_peft_model(model, peft.LoraConfig(**{**LORA, "r": 4}))
    for name, value in trained.named_parameters():
        if "lora_B" in name:  # these start at zero, which would make the test pass for free
            torch.nn.init.normal_(value, std=0.05)
    trained.save_pretrained(root / "adapter")
    (root / "adapter" / "chat_template.jinja").write_text("from training")
    return root


def test_merged_model_equals_base_plus_adapter(folders):
    import torch
    from peft import PeftModel
    from transformers import Qwen3_5ForCausalLM

    assert merge(folders / "base", folders / "adapter", folders / "out") > 0
    load = Qwen3_5ForCausalLM.from_pretrained
    base = load(folders / "base").eval()
    merged = load(folders / "out").eval()
    tokens = torch.arange(20)[None]
    with torch.no_grad():
        before = base(tokens).logits
        expected = PeftModel.from_pretrained(base, folders / "adapter").eval()(tokens).logits
        result = merged(tokens).logits
    assert torch.allclose(result, expected, atol=1e-4)
    assert not torch.allclose(result, before, atol=1e-2)


def test_chat_template_comes_from_training(folders):
    merge(folders / "base", folders / "adapter", folders / "out2")
    assert (folders / "out2" / "chat_template.jinja").read_text() == "from training"


def test_wrong_base_is_refused(folders):
    from safetensors.torch import load_file, save_file

    (folders / "other").mkdir()
    weights = load_file(folders / "base" / "model.safetensors")
    renamed = {f"other.{name}": value for name, value in weights.items()}
    save_file(renamed, folders / "other" / "model.safetensors")
    with pytest.raises(SystemExit, match="don't exist in the base"):
        merge(folders / "other", folders / "adapter", folders / "out3")

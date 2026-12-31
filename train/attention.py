"""Attention in slices, so that long chats fit on a T4.

Normally a T4 builds the whole table of "every token looks at every earlier token" at once.
For 10,500 tokens and 16 heads that is 3.3 GB, twice. Here it is done for 512 tokens at a
time. The result is the same. While training, each slice is computed again in the backward
pass instead of being kept, or the pieces would add up to the whole table.
"""

NAME = "sliced"
SLICE = 512


def sliced_attention(
    module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs
):
    """Causal attention for one unpadded chat at a time."""
    import torch
    from torch.nn.functional import scaled_dot_product_attention
    from torch.utils.checkpoint import checkpoint

    if query.shape[0] != 1 or query.shape[2] != key.shape[2]:
        raise ValueError("Sliced attention is only for one whole chat at a time.")
    groups = getattr(module, "num_key_value_groups", 1)
    if groups > 1:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)

    def one_slice(start, end, query, key, value):
        # Every token in this slice may look at itself and everything before it.
        allowed = torch.ones(end - start, end, dtype=torch.bool, device=query.device)
        return scaled_dot_product_attention(
            query, key, value, attn_mask=allowed.tril(start), dropout_p=dropout, scale=scaling
        )

    parts = []
    for start in range(0, query.shape[2], SLICE):
        end = min(start + SLICE, query.shape[2])
        inputs = (start, end, query[:, :, start:end], key[:, :, :end], value[:, :, :end])
        if torch.is_grad_enabled() and query.requires_grad:
            parts.append(checkpoint(one_slice, *inputs, use_reentrant=False))
        else:
            parts.append(one_slice(*inputs))
    return torch.cat(parts, dim=2).transpose(1, 2).contiguous(), None


def use_sliced_attention(model) -> None:
    """Switch the text part of a loaded model to sliced attention."""
    from transformers import AttentionInterface

    AttentionInterface.register(NAME, sliced_attention)
    model.config.get_text_config()._attn_implementation = NAME
    for module in model.modules():
        # The picture part of the model has no q_proj, and must keep its own attention.
        if hasattr(module, "q_proj") and hasattr(module, "config"):
            module.config._attn_implementation = NAME

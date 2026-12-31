"""Attention in slices, so that long chats fit on a T4.

Normally a T4 builds the whole table of "every token looks at every earlier token" at once.
For 10,500 tokens and 16 heads that is 3.3 GB, twice. Here it is done for 512 tokens at a
time. The result is the same.
"""

NAME = "sliced"
SLICE = 512


def sliced_attention(
    module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs
):
    """Causal attention for one unpadded chat at a time."""
    import torch
    from torch.nn.functional import scaled_dot_product_attention

    if query.shape[0] != 1 or query.shape[2] != key.shape[2]:
        raise ValueError("Sliced attention is only for one whole chat at a time.")
    groups = getattr(module, "num_key_value_groups", 1)
    if groups > 1:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
    parts = []
    for start in range(0, query.shape[2], SLICE):
        end = min(start + SLICE, query.shape[2])
        # Every token in this slice may look at itself and everything before it.
        allowed = torch.ones(end - start, end, dtype=torch.bool, device=query.device)
        parts.append(
            scaled_dot_product_attention(
                query[:, :, start:end],
                key[:, :, :end],
                value[:, :, :end],
                attn_mask=allowed.tril(start),
                dropout_p=dropout,
                scale=scaling,
            )
        )
    return torch.cat(parts, dim=2).transpose(1, 2).contiguous(), None


def use_sliced_attention(model) -> None:
    """Switch the text part of a loaded model to sliced attention."""
    from transformers import AttentionInterface

    AttentionInterface.register(NAME, sliced_attention)
    model.config.get_text_config()._attn_implementation = NAME

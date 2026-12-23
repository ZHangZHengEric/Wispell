"""Check visibility of every individual group member against a dense mask."""

from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from qwen_grouped_attention import _layer


def test_group_visibility():
    torch.manual_seed(4)
    x = torch.randn(2, 11, 8)
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(
            head_dim=4,
            q_proj=nn.Identity(),
            k_proj=nn.Identity(),
            v_proj=nn.Identity(),
            q_norm=nn.Identity(),
            k_norm=nn.Identity(),
            o_proj=nn.Identity(),
        ),
        input_layernorm=nn.Identity(),
        post_attention_layernorm=nn.Identity(),
        mlp=torch.zeros_like,
    )
    group = torch.tensor([0, 1, 2, 3, 3, 3, 3, 4, 4, 4, 4])
    first = torch.tensor([0, 1, 2, 3, 7])
    full = group[:, None] >= group[None, :]
    local = group[:, None] == group[None, :]
    partial = local.clone()
    partial[first] = full[first]
    ctx = (3, 1.0, 0.0, first, (full, full[first]), None, 0, 0)
    q = x.view(2, 11, 2, 4).transpose(1, 2)
    for i, visibility in enumerate((local, partial, local, full) * 7):
        expected = F.scaled_dot_product_attention(q, q, q, attn_mask=visibility)
        torch.testing.assert_close(
            _layer(x, layer, i, ctx), x + expected.transpose(1, 2).reshape_as(x)
        )

    ctx = (
        3,
        torch.ones(2, 1, 11, 4),
        torch.zeros(2, 1, 11, 4),
        first,
        (full, full[first]),
        None,
        0,
        0,
    )
    # A nonzero FFN exposes accidental updates on K/V-only rows.
    layer.mlp = nn.Identity()
    for i in range(28):
        sparse = i % 2 == 1 and i not in (7, 21)
        mask = full if i % 2 else local
        dense = F.scaled_dot_product_attention(q, q, q, attn_mask=mask)
        expected = 2 * (x + dense.transpose(1, 2).reshape_as(x))
        if sparse:
            expected = x.index_copy(1, first, expected.index_select(1, first))
        actual = _layer(x, layer, i, ctx, kv_only=True)
        torch.testing.assert_close(actual, expected)
    x.requires_grad_()
    _layer(x, layer, 1, ctx, kv_only=True)[:, 7].sum().backward()
    assert torch.all(x.grad[:, 4:7].abs().sum(-1) > 0)


if __name__ == "__main__":
    test_group_visibility()

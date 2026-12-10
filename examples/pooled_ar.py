"""Read summaries of completed chunks from a causal backbone, across two layers."""

import torch
from torch import nn

from asymmetric_group_attention import AsymmetricGroupAttention

torch.manual_seed(0)
CHUNK = 4
layers = nn.ModuleList([AsymmetricGroupAttention(dim=256, heads=4, dim_head=64) for _ in range(2)]).double()


def run(h):
    """h: (batch, T, dim) causal states. Returns per-token outputs, each predicting the next token."""
    b, T, d = h.shape
    n_mem = T // CHUNK  # only completed chunks are summarized
    memory = h[:, : n_mem * CHUNK].reshape(b, n_mem, CHUNK, d).mean(dim=2)
    x = torch.cat((memory, h), dim=1)
    roles = torch.tensor([True] * n_mem + [False] * T)
    # a summary of inputs 1-4 exists at input 4; physical placement first grants nothing
    times = torch.cat((torch.arange(1, n_mem + 1) * CHUNK, torch.arange(1, T + 1)))
    for layer in layers:  # memory rows are carried forward with the same time restrictions
        x = x + layer(x, is_context=roles, available_at=times)
    return x[:, n_mem:]


h = torch.randn(2, 8, 256, dtype=torch.float64)  # stand-in for causal states h1 ... h8
tokens = run(h)
assert tokens.shape == h.shape

# the parallel run agrees with every incremental prefix
for t in range(1, 9):
    torch.testing.assert_close(run(h[:, :t]), tokens[:, :t])

# changing inputs 5-8 (and therefore the second summary) leaves predictions 1-4 untouched
h2 = h.clone()
h2[:, 4:] = torch.randn_like(h2[:, 4:])
assert torch.equal(run(h2)[:, :4], tokens[:, :4])
print("pooled ar ok", tuple(tokens.shape))

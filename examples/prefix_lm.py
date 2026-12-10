"""Read a known prompt while generating an answer (prefix language model)."""

import torch

from asymmetric_group_attention import AsymmetricGroupAttention

torch.manual_seed(0)
attn = AsymmetricGroupAttention(dim=256, heads=4, dim_head=64).double()

x = torch.randn(2, 7, 256, dtype=torch.float64)  # three prompt tokens, four answer inputs
roles = torch.tensor([True] * 3 + [False] * 4)
times = torch.tensor([0, 0, 0, 1, 2, 3, 4])

out = attn(x, is_context=roles, available_at=times)
assert out.shape == x.shape

# the prompt mixes internally; answer input t reads the prompt and answer inputs <= t,
# so every answer prefix reproduces the full run
for t in range(4, 8):
    prefix = attn(x[:, :t], is_context=roles[:t], available_at=times[:t])
    torch.testing.assert_close(prefix, out[:, :t])

# position 2 (final prompt token) predicts answer token 1, position 3 + i predicts answer
# token i + 2: apply the autoregressive loss to these shifted predictions only
predictions = out[:, 2:-1]
print("prefix lm ok", tuple(predictions.shape))

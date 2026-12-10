"""Mix variables at each time-series patch (TiRex-2 variate attention rule)."""

import torch

from asymmetric_group_attention import AsymmetricGroupAttention

attn = AsymmetricGroupAttention(dim=256, heads=4, dim_head=64)

x = torch.randn(2, 12, 5, 256)  # batch, patches, variables, features
roles = torch.tensor([False, False, True, True, True])  # 2 targets, 3 covariates as context

out = attn(x, is_context=roles)
assert out.shape == x.shape

# each (batch, patch) pair is independent: the patch axis is just another leading dim
torch.testing.assert_close(out[1, 3], attn(x[1, 3], is_context=roles))
print("multivariate ok", tuple(out.shape))

"""Pack independent series into one sequence with group IDs."""

import torch

from asymmetric_group_attention import AsymmetricGroupAttention

attn = AsymmetricGroupAttention(dim=256, heads=4, dim_head=64).double()

x = torch.randn(2, 12, 5, 256, dtype=torch.float64)
group_ids = torch.tensor([7, 7, 7, 9, 9])  # series 7 has three variables, series 9 two
roles = torch.tensor([False, False, True, False, True])

packed = attn(x, is_context=roles, group_ids=group_ids)

# identical to two independent calls concatenated in the original order
first = attn(x[..., :3, :], is_context=roles[:3])
second = attn(x[..., 3:, :], is_context=roles[3:])
torch.testing.assert_close(packed, torch.cat((first, second), dim=-2))

# labels need not be adjacent
order = torch.tensor([0, 3, 1, 4, 2])
interleaved = attn(x[..., order, :], is_context=roles[order], group_ids=group_ids[order])
torch.testing.assert_close(interleaved, packed[..., order, :])
print("packed groups ok")

"""Causality of pooled autoregressive memory across two stacked layers."""

import pytest
import torch
from torch import nn

from asymmetric_group_attention import AsymmetricGroupAttention

CHUNK = 4


class TwoLayers(nn.Module):
    """Residual stack. Memory rows are carried forward with the same time restrictions."""

    def __init__(self, dim, backend="torch"):
        super().__init__()
        self.layers = nn.ModuleList(
            [AsymmetricGroupAttention(dim, heads=2, dim_head=8, backend=backend) for _ in range(2)]
        )

    def forward(self, x, **meta):
        for layer in self.layers:
            x = x + layer(x, **meta)
        return x


def pooled_inputs(h, upto, misdate=False):
    """Memory of chunks completed by input ``upto``, followed by tokens 1..upto."""
    b, n, d = h.shape
    n_chunks = upto // CHUNK
    memory = h[:, : n_chunks * CHUNK].reshape(b, n_chunks, CHUNK, d).mean(dim=2)
    x = torch.cat((memory, h[:, :upto]), dim=1)
    roles = torch.tensor([True] * n_chunks + [False] * upto)
    mem_times = [CHUNK * (c + 1) for c in range(n_chunks)]
    if misdate:
        mem_times = [CHUNK for _ in mem_times]  # every summary claims to exist at input 4
    times = torch.tensor(mem_times + list(range(1, upto + 1)))
    return x, roles, times, n_chunks


@pytest.fixture
def model():
    torch.manual_seed(0)
    return TwoLayers(16).double()


def run_tokens(model, h, upto, misdate=False):
    x, roles, times, n_mem = pooled_inputs(h, upto, misdate)
    return model(x, is_context=roles, available_at=times)[:, n_mem:]


def test_full_run_matches_every_incremental_prefix(model):
    torch.manual_seed(1)
    n = 3 * CHUNK + 1  # covers before and after each chunk boundary and a partial tail
    h = torch.randn(2, n, 16, dtype=torch.float64)
    full = run_tokens(model, h, n)
    # only complete chunks of the full sequence exist in a prefix, so a prefix run is the
    # incremental computation the parallel run must reproduce
    for t in range(1, n + 1):
        torch.testing.assert_close(run_tokens(model, h, t), full[:, :t], msg=f"prefix {t}")


def test_future_chunk_cannot_change_earlier_predictions(model):
    torch.manual_seed(2)
    h = torch.randn(2, 2 * CHUNK, 16, dtype=torch.float64)
    base = run_tokens(model, h, 2 * CHUNK)
    h2 = h.clone()
    h2[:, CHUNK:] = torch.randn_like(h2[:, CHUNK:])  # replace inputs 5-8, summaries rebuilt
    out = run_tokens(model, h2, 2 * CHUNK)
    torch.testing.assert_close(out[:, :CHUNK], base[:, :CHUNK], rtol=0, atol=0)
    assert not torch.allclose(out[:, CHUNK:], base[:, CHUNK:])


def test_misdated_pool_leaks(model):
    """Negative control: a later summary labelled as available at input 4 leaks."""
    torch.manual_seed(3)
    h = torch.randn(2, 2 * CHUNK, 16, dtype=torch.float64)
    base = run_tokens(model, h, 2 * CHUNK, misdate=True)
    h2 = h.clone()
    h2[:, CHUNK:] = torch.randn_like(h2[:, CHUNK:])
    out = run_tokens(model, h2, 2 * CHUNK, misdate=True)
    assert not torch.allclose(out[:, CHUNK - 1], base[:, CHUNK - 1])


def test_physical_placement_grants_no_access(model):
    """Moving the summaries after the tokens does not change anything."""
    torch.manual_seed(4)
    h = torch.randn(2, 2 * CHUNK, 16, dtype=torch.float64)
    x, roles, times, n_mem = pooled_inputs(h, 2 * CHUNK)
    front = model(x, is_context=roles, available_at=times)
    order = torch.cat((torch.arange(n_mem, x.shape[1]), torch.arange(n_mem)))
    back = model(x[:, order], is_context=roles[order], available_at=times[order])
    torch.testing.assert_close(back, front[:, order])


def test_visibility_table():
    """Token t reads summary 1-4 iff t >= 4 and summary 5-8 iff t >= 8."""
    from reference import allowed

    roles = [True, True] + [False] * 8
    times = [4, 8, 1, 2, 3, 4, 5, 6, 7, 8]
    grp = [0] * 10
    val = [True] * 10
    for t in range(1, 9):
        i = 1 + t
        assert allowed(i, 0, roles, grp, times, val) == (t >= 4)
        assert allowed(i, 1, roles, grp, times, val) == (t >= 8)
    # the earlier summary never reads the later one; the later one reads the earlier
    assert not allowed(0, 1, roles, grp, times, val)
    assert allowed(1, 0, roles, grp, times, val)

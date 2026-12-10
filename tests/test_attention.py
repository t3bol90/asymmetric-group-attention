"""Behavioural tests for the PyTorch path (CPU, no Triton required)."""

import subprocess
import sys

import pytest
import torch
from reference import allowed as ref_allowed
from reference import reference_attention

from asymmetric_group_attention import AsymmetricGroupAttention, asymmetric_group_attention

aga = asymmetric_group_attention


def values_1_to_n(n, d=4, h=1):
    v = torch.arange(1, n + 1, dtype=torch.float64)[:, None].expand(n, d)
    return (
        torch.zeros(h, n, d, dtype=torch.float64),
        torch.zeros(h, n, d, dtype=torch.float64),
        v.expand(h, n, d).clone(),
    )


HAND_CASES = [
    # roles only: targets read all five, context reads the three context tokens
    (dict(is_context=torch.tensor([False, False, True, True, True])), [3, 3, 4, 4, 4]),
    # interleaved, nonadjacent groups
    (
        dict(is_context=torch.tensor([False, False, True, True, True]), group_ids=torch.tensor([7, 9, 7, 9, 7])),
        [3, 3, 4, 4, 4],
    ),
    # tied times allow mutual reads; prompt context only reads itself
    (
        dict(is_context=torch.tensor([True, False, False, False]), available_at=torch.tensor([0, 1, 1, 2])),
        [1, 2, 2, 2.5],
    ),
    # context time checks: the later summary cannot be read by the earlier one
    (
        dict(is_context=torch.tensor([True, True, False, False]), available_at=torch.tensor([2, 1, 1, 2])),
        [1.5, 2, 2.5, 2.5],
    ),
    # padding: masked token neither reads nor is read, and outputs zero
    (
        dict(is_context=torch.tensor([False, False, True, True]), mask=torch.tensor([True, False, True, True])),
        [8 / 3, 0, 3.5, 3.5],
    ),
]


@pytest.mark.parametrize("kw,expected", HAND_CASES)
def test_hand_computed_means(kw, expected):
    n = len(expected)
    q, k, v = values_1_to_n(n)
    want = torch.tensor(expected, dtype=torch.float64)[None, :, None].expand(1, n, 4)
    torch.testing.assert_close(reference_attention(q, k, v, **kw), want)
    torch.testing.assert_close(aga(q, k, v, backend="torch", **kw), want)


def random_case(lead, h, n, d, *, groups=True, time=True, mask=True, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    q, k, v = (torch.randn(*lead, h, n, d, generator=g, dtype=dtype) for _ in range(3))
    kw = dict(is_context=torch.rand(*lead, n, generator=g) < 0.4)
    if groups:
        kw["group_ids"] = torch.randint(0, 3, (*lead, n), generator=g)
    if time:
        kw["available_at"] = torch.randint(0, 4, (*lead, n), generator=g)
    if mask:
        kw["mask"] = torch.rand(*lead, n, generator=g) < 0.8
    return q, k, v, kw


@pytest.mark.parametrize("lead", [(), (2,), (2, 3)])
@pytest.mark.parametrize(
    "flags",
    [(False, False, False), (True, False, False), (False, True, False), (False, False, True), (True, True, True)],
)
@pytest.mark.parametrize("n", [1, 6, 11])
def test_torch_matches_reference(lead, flags, n):
    q, k, v, kw = random_case(lead, 2, n, 8, groups=flags[0], time=flags[1], mask=flags[2], seed=n)
    torch.testing.assert_close(aga(q, k, v, backend="torch", **kw), reference_attention(q, k, v, **kw))


def test_metadata_broadcasts_over_leading_dims():
    q, k, v, _ = random_case((2, 3), 2, 5, 8)
    kw = dict(
        is_context=torch.tensor([False, True, False, True, True]),
        group_ids=torch.tensor([[0, 0, 1, 1, 1]]).expand(3, 5),
        available_at=torch.tensor([3, 1, 2, 2, 0]),
    )
    torch.testing.assert_close(aga(q, k, v, backend="torch", **kw), reference_attention(q, k, v, **kw))


def test_float32_matches_reference():
    q, k, v, kw = random_case((2,), 3, 9, 16, dtype=torch.float32, seed=3)
    out = aga(q, k, v, backend="torch", **kw)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out.double(), reference_attention(q, k, v, **kw), atol=1e-5, rtol=1e-5)


def test_noncontiguous_inputs():
    base = torch.randn(2, 7, 3, 8, dtype=torch.float64)  # (b, n, h, d) viewed as (b, h, n, d)
    q = base.transpose(1, 2)
    k = base.flip(-1).transpose(1, 2)
    v = (base * 2).transpose(1, 2)
    assert not q.is_contiguous()
    kw = dict(is_context=torch.tensor([True, False, True, False, False, True, False]))
    torch.testing.assert_close(aga(q, k, v, backend="torch", **kw), reference_attention(q, k, v, **kw))


def test_padding_rows_zero_and_zero_grads():
    q, k, v, kw = random_case((2,), 2, 7, 8, seed=5)
    kw["mask"][0, 3] = False
    for t in (q, k, v):
        t.requires_grad_()
    out = aga(q, k, v, backend="torch", **kw)
    invalid = ~kw["mask"]
    assert torch.all(out.detach().transpose(1, 2)[invalid] == 0)
    out.pow(2).sum().backward()
    for t in (q, k, v):
        assert torch.all(t.grad.transpose(1, 2)[invalid] == 0)


def test_all_padding_is_safe():
    q, k, v, kw = random_case((2,), 2, 5, 8, seed=6)
    kw["mask"] = torch.zeros(2, 5, dtype=torch.bool)
    for t in (q, k, v):
        t.requires_grad_()
    out = aga(q, k, v, backend="torch", **kw)
    assert torch.all(out == 0)
    out.sum().backward()
    for t in (q, k, v):
        assert torch.isfinite(t.grad).all() and torch.all(t.grad == 0)


def test_gradcheck():
    q, k, v, kw = random_case((2,), 2, 6, 4, seed=7)
    q, k, v = (t.requires_grad_() for t in (q, k, v))
    assert torch.autograd.gradcheck(lambda a, b, c: aga(a, b, c, backend="torch", **kw), (q, k, v))


def test_forbidden_dependencies_have_zero_gradient_and_allowed_ones_do_not():
    q, k, v, kw = random_case((), 1, 8, 4, seed=8)
    n = 8
    ctx = kw["is_context"].tolist()
    grp = kw["group_ids"].tolist()
    tim = kw["available_at"].tolist()
    val = kw["mask"].tolist()
    k.requires_grad_()
    v.requires_grad_()
    for i in range(n):
        k.grad = v.grad = None
        out = aga(q, k, v, backend="torch", **kw)
        out[0, i].sum().backward()
        for j in range(n):
            touched = bool(v.grad[0, j].abs().sum() > 0)
            if ref_allowed(i, j, ctx, grp, tim, val):
                assert touched, (i, j)
            else:
                assert not touched and torch.all(k.grad[0, j] == 0), (i, j)


def test_changing_one_group_leaves_others_identical():
    q, k, v, kw = random_case((), 2, 9, 8, time=False, mask=False, seed=9)
    kw["group_ids"] = torch.tensor([0, 1, 0, 2, 1, 0, 2, 2, 1])
    base = aga(q, k, v, backend="torch", **kw)
    sel = kw["group_ids"] == 1
    q2, k2, v2 = (t.clone() for t in (q, k, v))
    for t in (q2, k2, v2):
        t[:, sel] = torch.randn_like(t[:, sel])
    out = aga(q2, k2, v2, backend="torch", **kw)
    assert torch.equal(out[:, ~sel], base[:, ~sel])
    assert not torch.allclose(out[:, sel], base[:, sel])


def test_targets_never_change_context_outputs():
    q, k, v, kw = random_case((), 2, 9, 8, groups=False, time=False, mask=False, seed=10)
    ctx = kw["is_context"]
    base = aga(q, k, v, backend="torch", **kw)
    q2, k2, v2 = (t.clone() for t in (q, k, v))
    for t in (q2, k2, v2):
        t[:, ~ctx] = torch.randn_like(t[:, ~ctx])
    out = aga(q2, k2, v2, backend="torch", **kw)
    assert torch.equal(out[:, ctx], base[:, ctx])


def test_context_can_change_targets():
    q, k, v = (torch.randn(1, 4, 8, dtype=torch.float64) for _ in range(3))
    kw = dict(is_context=torch.tensor([False, False, True, True]))
    base = aga(q, k, v, backend="torch", **kw)
    v2 = v.clone()
    v2[:, 3] += 1
    out = aga(q, k, v2, backend="torch", **kw)
    assert not torch.allclose(out[:, :2], base[:, :2])


def test_readme_example():
    attn = AsymmetricGroupAttention(dim=256, heads=4, dim_head=64)
    x = torch.randn(2, 5, 256)
    out = attn(x, is_context=torch.tensor([False, False, True, True, True]))
    assert out.shape == x.shape


def test_inner_dim_may_differ_and_backend_not_in_state_dict():
    attn = AsymmetricGroupAttention(dim=48, heads=3, dim_head=32, backend="torch")
    assert set(attn.state_dict()) == {"to_qkv.weight", "to_out.weight"}
    assert attn.to_qkv.weight.shape == (3 * 96, 48)
    out = attn(torch.randn(2, 4, 48), is_context=torch.tensor([True, False, True, False]))
    assert out.shape == (2, 4, 48)


def test_example_a_variable_mixing():
    attn = AsymmetricGroupAttention(dim=32, heads=2, dim_head=16)
    x = torch.randn(2, 12, 5, 32)
    roles = torch.tensor([False, False, True, True, True])
    out = attn(x, is_context=roles)
    assert out.shape == x.shape
    # each (batch, patch) pair is independent
    out_single = attn(x[1, 4], is_context=roles)
    torch.testing.assert_close(out[1, 4], out_single)


def test_example_a_packed_groups_match_independent_calls():
    attn = AsymmetricGroupAttention(dim=32, heads=2, dim_head=16).double()
    x = torch.randn(2, 12, 5, 32, dtype=torch.float64)
    group_ids = torch.tensor([7, 7, 7, 9, 9])
    roles = torch.tensor([False, False, True, False, True])
    packed = attn(x, is_context=roles, group_ids=group_ids)
    first = attn(x[..., :3, :], is_context=roles[:3])
    second = attn(x[..., 3:, :], is_context=roles[3:])
    torch.testing.assert_close(packed, torch.cat((first, second), dim=-2))


def test_example_a_interleaved_packed_groups():
    attn = AsymmetricGroupAttention(dim=32, heads=2, dim_head=16).double()
    x = torch.randn(3, 6, 32, dtype=torch.float64)
    group_ids = torch.tensor([1, 2, 1, 2, 2, 1])
    roles = torch.tensor([False, True, True, False, True, True])
    packed = attn(x, is_context=roles, group_ids=group_ids)
    for gid in (1, 2):
        sel = group_ids == gid
        torch.testing.assert_close(packed[:, sel], attn(x[:, sel], is_context=roles[sel]))


def test_example_b_prefix_lm():
    attn = AsymmetricGroupAttention(dim=32, heads=2, dim_head=16).double()
    x = torch.randn(2, 7, 32, dtype=torch.float64)
    roles = torch.tensor([True] * 3 + [False] * 4)
    times = torch.tensor([0, 0, 0, 1, 2, 3, 4])
    out = attn(x, is_context=roles, available_at=times)
    assert out.shape == x.shape
    # every answer prefix agrees with the full run
    for t in range(4, 8):
        pre = attn(x[:, :t], is_context=roles[:t], available_at=times[:t])
        torch.testing.assert_close(pre, out[:, :t])


def test_example_c_pooled_memory_shapes():
    attn = AsymmetricGroupAttention(dim=32, heads=2, dim_head=16)
    h = torch.randn(2, 8, 32)
    memory = h.reshape(2, 2, 4, 32).mean(dim=2)
    x = torch.cat((memory, h), dim=1)
    roles = torch.tensor([True, True] + [False] * 8)
    times = torch.tensor([4, 8, 1, 2, 3, 4, 5, 6, 7, 8])
    out = attn(x, is_context=roles, available_at=times)
    assert out[:, 2:].shape == h.shape


def test_invalid_query_rows_zero_after_projection():
    attn = AsymmetricGroupAttention(dim=16, heads=2, dim_head=8)
    x = torch.randn(2, 4, 16)
    mask = torch.tensor([True, True, False, True])
    out = attn(x, is_context=torch.tensor([False, True, True, False]), mask=mask)
    assert torch.all(out[:, 2] == 0)


def qkv(n=4, d=8):
    return [torch.randn(2, 2, n, d) for _ in range(3)]


@pytest.mark.parametrize(
    "kw,err,match",
    [
        (dict(is_context=torch.tensor([1, 0, 1, 0])), TypeError, "is_context must be a boolean"),
        (
            dict(is_context=torch.ones(4, dtype=torch.bool), group_ids=torch.ones(4)),
            TypeError,
            "group_ids must be an integer",
        ),
        (
            dict(is_context=torch.ones(4, dtype=torch.bool), available_at=torch.ones(4, dtype=torch.bool)),
            TypeError,
            "available_at",
        ),
        (
            dict(is_context=torch.ones(4, dtype=torch.bool), mask=torch.ones(4, dtype=torch.long)),
            TypeError,
            "mask must be a boolean",
        ),
        (dict(is_context=torch.ones(5, dtype=torch.bool)), ValueError, "does not broadcast"),
        (dict(is_context=torch.ones(2, 2, 4, dtype=torch.bool)), ValueError, "does not broadcast"),  # head axis
        (dict(is_context=torch.ones(3, 4, dtype=torch.bool)), ValueError, "does not broadcast"),
        (dict(is_context=torch.tensor(True)), ValueError, "scalar"),
        (dict(is_context=torch.ones(4, dtype=torch.bool), backend="cuda"), ValueError, "backend must be"),
    ],
)
def test_validation_errors(kw, err, match):
    with pytest.raises(err, match=match):
        aga(*qkv(), **kw)


def test_missing_is_context_and_shape_mismatch():
    q, k, v = qkv()
    with pytest.raises(TypeError):
        aga(q, k, v)
    with pytest.raises(ValueError, match="same shape"):
        aga(q, k[..., :2, :], v, is_context=torch.ones(4, dtype=torch.bool))


def test_zero_length_token_axis_is_rejected():
    q, k, v = qkv(n=0)
    with pytest.raises(ValueError, match="n == 0"):
        aga(q, k, v, is_context=torch.ones(0, dtype=torch.bool))
    attn = AsymmetricGroupAttention(dim=8, heads=1, dim_head=8)
    with pytest.raises(ValueError, match="n == 0"):
        attn(torch.randn(2, 0, 8), is_context=torch.ones(0, dtype=torch.bool))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a second device")
def test_metadata_on_wrong_device_is_rejected():
    q, k, v = (t.cuda() for t in qkv())
    with pytest.raises(ValueError, match="input device"):
        aga(q, k, v, is_context=torch.ones(4, dtype=torch.bool))


def test_forced_triton_on_cpu_raises_actionable_error(monkeypatch):
    monkeypatch.setenv("TRITON_INTERPRET", "0")
    pytest.importorskip("triton")
    with pytest.raises(RuntimeError, match="backend='torch'"):
        aga(*qkv(d=32), is_context=torch.ones(4, dtype=torch.bool), backend="triton")


def _run(code):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()


def test_import_and_torch_backend_never_import_triton():
    code = (
        "import sys, torch\n"
        "from asymmetric_group_attention import AsymmetricGroupAttention\n"
        "assert 'triton' not in sys.modules\n"
        "attn = AsymmetricGroupAttention(dim=16, heads=2, dim_head=8, backend='torch')\n"
        "attn(torch.randn(1, 3, 16), is_context=torch.tensor([True, False, True]))\n"
        "print('triton' in sys.modules)\n"
    )
    assert _run(code) == "False"


def test_auto_on_cpu_never_imports_triton():
    code = (
        "import sys, torch\n"
        "from asymmetric_group_attention import AsymmetricGroupAttention\n"
        "attn = AsymmetricGroupAttention(dim=16, heads=2, dim_head=8)\n"
        "attn(torch.randn(1, 3, 16), is_context=torch.tensor([True, False, True]))\n"
        "print('triton' in sys.modules)\n"
    )
    assert _run(code) == "False"

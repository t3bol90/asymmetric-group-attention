"""Parity of the Triton backend with the FP64 reference and the PyTorch path.

Runs on a CUDA GPU. Without one, run under Triton's CPU interpreter:

    TRITON_INTERPRET=1 pytest tests/test_triton.py
"""

import contextlib
import os

import pytest
import torch

triton = pytest.importorskip("triton")

from reference import reference_attention

from asymmetric_group_attention import AsymmetricGroupAttention
from asymmetric_group_attention import asymmetric_group_attention as aga
from asymmetric_group_attention import triton_attention as ta

if torch.cuda.is_available():
    DEVICE = "cuda"
elif os.environ.get("TRITON_INTERPRET") == "1":
    DEVICE = "cpu"
else:
    pytest.skip("needs CUDA or TRITON_INTERPRET=1", allow_module_level=True)

INTERPRET = DEVICE == "cpu"
WORST = {}  # worst error per (dtype, quantity), printed at the end with -s


@contextlib.contextmanager
def blocks(bm, bn):
    old = ta._BLOCK_OVERRIDE
    ta._BLOCK_OVERRIDE = (bm, bn)
    try:
        yield
    finally:
        ta._BLOCK_OVERRIDE = old


TOL = {torch.float32: 2e-4, torch.float16: 2e-2, torch.bfloat16: 6e-2}
DTYPES = [torch.float32] if INTERPRET else [torch.float32, torch.float16, torch.bfloat16]


def make_case(lead, h, n, d, dtype, *, groups, time, mask, seed, ctx_frac=0.4, n_groups=3):
    g = torch.Generator().manual_seed(seed)
    q, k, v = (torch.randn(*lead, h, n, d, generator=g).to(DEVICE, dtype) for _ in range(3))
    kw = dict(is_context=(torch.rand(*lead, n, generator=g) < ctx_frac).to(DEVICE))
    if groups:
        kw["group_ids"] = torch.randint(0, n_groups, (*lead, n), generator=g).to(DEVICE) * 5 - 3
    if time:
        kw["available_at"] = torch.randint(0, max(2, n // 3), (*lead, n), generator=g).to(DEVICE)
    if mask:
        kw["mask"] = (torch.rand(*lead, n, generator=g) < 0.8).to(DEVICE)
    return q, k, v, kw


def grads_of(fn, q, k, v, do):
    q, k, v = (t.detach().clone().requires_grad_() for t in (q, k, v))
    out = fn(q, k, v)
    out.backward(do)
    return out.detach(), q.grad, k.grad, v.grad


def check(q, k, v, kw, dtype, label=""):
    do = torch.randn_like(q)
    tri = grads_of(lambda a, b, c: aga(a, b, c, backend="triton", **kw), q, k, v, do)
    # gradients of the exact computation: the PyTorch path in float64
    ref = grads_of(lambda a, b, c: aga(a, b, c, backend="torch", **kw), q.double(), k.double(), v.double(), do.double())
    ref_out = reference_attention(q, k, v, **kw).to(DEVICE)
    torch.testing.assert_close(ref[0], ref_out)  # the torch path agrees with the oracle
    tol = TOL[dtype]
    for name, a, b in zip(("out", "dq", "dk", "dv"), tri, ref, strict=True):
        assert torch.isfinite(a).all(), (label, name)
        err = (a.double() - b).abs().max().item()
        scale = max(1.0, b.abs().max().item())
        WORST[(str(dtype), name)] = max(WORST.get((str(dtype), name), 0.0), err)
        assert err <= tol * scale, f"{label} {name}: max err {err:.3e} > {tol * scale:.3e}"
    if "mask" in kw:
        invalid = ~kw["mask"].expand(q.shape[:-3] + (q.shape[-2],))
        for t in tri:
            assert torch.all(t.movedim(-2, -3)[invalid] == 0)


FLAGS = [
    dict(groups=False, time=False, mask=False),
    dict(groups=True, time=False, mask=False),
    dict(groups=False, time=True, mask=False),
    dict(groups=False, time=False, mask=True),
    dict(groups=True, time=True, mask=True),
]


@pytest.mark.parametrize("flags", FLAGS, ids=lambda f: "-".join(k for k, v in f.items() if v) or "roles")
@pytest.mark.parametrize("n", [1, 15, 16, 17, 33])
def test_small_tiles_match_reference(flags, n):
    """16x16 tiles: size 1, odd lengths and tile boundaries +-1."""
    with blocks(16, 16):
        q, k, v, kw = make_case((2,), 2, n, 32, torch.float32, seed=n, **flags)
        check(q, k, v, kw, torch.float32, f"n={n}")


@pytest.mark.skipif(INTERPRET, reason="default tiles and half precision need a GPU")
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("d", [32, 64, 128])
@pytest.mark.parametrize("n", [63, 64, 65, 130])
@pytest.mark.parametrize("flags", FLAGS, ids=lambda f: "-".join(k for k, v in f.items() if v) or "roles")
def test_default_tiles_match_reference(dtype, d, n, flags):
    q, k, v, kw = make_case((2,), 2, n, d, dtype, seed=d + n, **flags)
    check(q, k, v, kw, dtype, f"{dtype} d={d} n={n}")


@pytest.mark.parametrize(
    "case",
    ["all_context", "all_target", "all_padding", "repeated_ids", "tied_times", "single_group_label", "many_groups"],
)
def test_edge_cases(case):
    n = 21
    with blocks(16, 16):
        q, k, v, kw = make_case((2,), 2, n, 32, torch.float32, seed=11, groups=True, time=True, mask=True)
        if case == "all_context":
            kw["is_context"] = torch.ones_like(kw["is_context"])
        elif case == "all_target":
            kw["is_context"] = torch.zeros_like(kw["is_context"])
        elif case == "all_padding":
            kw["mask"] = torch.zeros_like(kw["mask"])
        elif case == "repeated_ids":
            kw["group_ids"] = torch.tensor([4, 9] * 10 + [4], device=DEVICE)
        elif case == "tied_times":
            kw["available_at"] = torch.zeros_like(kw["available_at"])
        elif case == "single_group_label":
            kw["group_ids"] = torch.full_like(kw["group_ids"], 123)
        elif case == "many_groups":
            kw["group_ids"] = torch.randperm(n, device=DEVICE)
        check(q, k, v, kw, torch.float32, case)


def test_leading_dims_and_broadcast_metadata():
    with blocks(16, 16):
        q, k, v, _ = make_case((2, 3), 2, 19, 32, torch.float32, seed=4, groups=False, time=False, mask=False)
        kw = dict(
            is_context=(torch.arange(19, device=DEVICE) % 3 == 0),
            group_ids=(torch.arange(19, device=DEVICE) % 4).expand(3, 19),
            available_at=torch.arange(19, device=DEVICE) // 2,
        )
        check(q, k, v, kw, torch.float32, "broadcast")


def test_noncontiguous_views():
    with blocks(16, 16):
        base = torch.randn(2, 18, 3, 32, device=DEVICE)  # (b, n, h, d)
        q = base.transpose(1, 2)
        k = base.flip(1).transpose(1, 2)
        v = torch.randn(2, 18, 3, 64, device=DEVICE)[..., ::2].transpose(1, 2)  # strided last dim
        assert not q.is_contiguous() and v.stride(-1) == 2
        kw = dict(is_context=torch.arange(18, device=DEVICE) % 2 == 0, group_ids=torch.arange(18, device=DEVICE) % 3)
        check(q, k, v, kw, torch.float32, "views")


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_module_parity_with_identical_weights(dtype):
    torch.manual_seed(0)
    ref = AsymmetricGroupAttention(64, heads=2, dim_head=32, backend="torch").to(DEVICE, torch.float64)
    tri = AsymmetricGroupAttention(64, heads=2, dim_head=32, backend="triton").to(DEVICE, dtype)
    tri.load_state_dict({k: v.to(dtype) for k, v in ref.state_dict().items()})
    ref.load_state_dict({k: v.to(dtype).double() for k, v in ref.state_dict().items()})
    x = torch.randn(2, 4, 13, 64, device=DEVICE)
    meta = dict(
        is_context=torch.tensor([True, False] * 6 + [True], device=DEVICE),
        group_ids=torch.tensor([0, 1, 2] * 4 + [0], device=DEVICE),
        available_at=torch.arange(13, device=DEVICE) % 5,
        mask=torch.arange(13, device=DEVICE) != 7,
    )
    do = torch.randn(2, 4, 13, 64, device=DEVICE)
    x_ref = x.to(dtype).double().requires_grad_()
    x_tri = x.to(dtype).requires_grad_()
    ctx = blocks(16, 16) if INTERPRET else contextlib.nullcontext()
    with ctx:
        out_tri = tri(x_tri, **meta)
        out_tri.backward(do.to(dtype))
    out_ref = ref(x_ref, **meta)
    out_ref.backward(do.double())
    tol = TOL[dtype] * 2
    pairs = [("out", out_tri, out_ref), ("dx", x_tri.grad, x_ref.grad)]
    pairs += [(f"d{n}", p1.grad, p2.grad) for (n, p1), p2 in zip(tri.named_parameters(), ref.parameters(), strict=True)]
    for name, a, b in pairs:
        err = (a.double() - b).abs().max().item()
        assert err <= tol * max(1.0, b.abs().max().item()), f"{name}: {err:.3e}"
    assert torch.all(out_tri[:, :, 7] == 0)


def _auto_picks_triton(q, kw):
    """Whether auto ran Triton: compare bitwise with both forced backends."""
    out = aga(q, q, q, **kw)
    tri = aga(q, q, q, backend="triton", **kw)
    ref = aga(q, q, q, backend="torch", **kw)
    if torch.equal(out, tri) and not torch.equal(out, ref):
        return True
    assert torch.equal(out, ref)
    return False


@pytest.mark.skipif(
    INTERPRET or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="auto rules were measured on sm90",
)
def test_auto_follows_measured_rules():
    q = torch.randn(4, 8, 300, 64, device=DEVICE, dtype=torch.bfloat16)
    roles = torch.rand(300, device=DEVICE) < 0.5
    groups = torch.randint(0, 20, (300,), device=DEVICE)
    assert _auto_picks_triton(q, dict(is_context=roles, group_ids=groups))  # packed groups
    # unmeasured: padding mask, fp32, a long single group without a clock
    assert not _auto_picks_triton(q, dict(is_context=roles, group_ids=groups, mask=roles | True))
    assert not _auto_picks_triton(q.float(), dict(is_context=roles, group_ids=groups))
    assert not _auto_picks_triton(q, dict(is_context=roles))
    small = torch.randn(512, 8, 8, 64, device=DEVICE, dtype=torch.float16)
    assert _auto_picks_triton(small, dict(is_context=torch.arange(8, device=DEVICE) < 4))


def test_auto_never_selects_triton_off_cuda():
    q, k, v, kw = make_case((2,), 2, 9, 32, torch.float32, seed=1, groups=True, time=False, mask=False)
    if not q.is_cuda:
        assert torch.equal(aga(q, k, v, **kw), aga(q, k, v, backend="torch", **kw))


def test_unsupported_configurations_raise():
    q = torch.randn(1, 1, 4, 48, device=DEVICE)
    with pytest.raises(RuntimeError, match="dim_head 48"):
        aga(q, q, q, is_context=torch.ones(4, dtype=torch.bool, device=DEVICE), backend="triton")


def test_report_worst_errors():
    """Run last (-s shows the table)."""
    for key in sorted(WORST):
        print(f"worst abs error {key[0]:>15} {key[1]:>3}: {WORST[key]:.3e}")

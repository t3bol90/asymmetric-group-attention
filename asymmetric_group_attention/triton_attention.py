"""Fused Triton kernels for asymmetric group attention.

Tokens are stably sorted by group so each group is a contiguous run, and a query tile
scans only the keys of the runs it contains. The kernels follow Triton's fused-attention
tutorial: FP32 online softmax, saved log-sum-exp, and separate dK/dV and dQ backward
kernels without atomics. No ``n x n`` tensor is materialized.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from torch import Tensor

SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
SUPPORTED_HEAD_DIMS = (32, 64, 128)

# Workloads where backend="auto" picks Triton. Every rule below comes from
# benchmarks/results/h100.jsonl (H100 SXM, torch 2.15, Triton 3.9, 3 trials): the slowest
# Triton trial beat the fastest PyTorch trial by at least 1.2x, attention only, including
# group packing. Anything not listed (other GPUs, fp32, padding masks, clocks with groups,
# dim_head 128 on long sequences, ...) stays on PyTorch until it is measured.
AUTO_MIN_SPEEDUP = 1.2
_MEASURED_CAPABILITIES = {(9, 0)}
_MEASURED_DTYPES = (torch.float16, torch.bfloat16)


def _rule_packed_groups(q, meta, training):
    # packed_* workloads: 1.30x-8.7x over all dtypes, head sizes, modes and layouts
    return meta.group_ids is not None and meta.available_at is None and meta.mask is None


def _rule_small_samples(q, meta, training):
    # variables_n* workloads (one small group per sample, no clock)
    if meta.group_ids is not None or meta.available_at is not None or meta.mask is not None:
        return False
    n, d = q.shape[-2], q.shape[-1]
    if not training:
        return n <= 32  # >= 1.25x
    return n <= 8 or (n <= 16 and d <= 64) or (n <= 32 and d == 32)  # >= 1.49x


def _rule_long_clocked_inference(q, meta, training):
    # pooled_ar_T2048/T8192 and prefix_lm: inference with dim_head 32, >= 1.47x
    return (
        not training
        and meta.group_ids is None
        and meta.mask is None
        and meta.available_at is not None
        and q.shape[-1] == 32
        and q.shape[-2] >= 2048
    )


AUTO_RULES = [_rule_packed_groups, _rule_small_samples, _rule_long_clocked_inference]

LOG2E = 1.4426950408889634

# Block sizes can be overridden (tests use small tiles to exercise tile tails cheaply).
_BLOCK_OVERRIDE: tuple | None = None


def _interpret() -> bool:
    return os.environ.get("TRITON_INTERPRET", "0") == "1"


def supports(q: Tensor, meta) -> str | None:
    """None if the Triton kernels support this input, else a human-readable reason."""
    if not (q.is_cuda or _interpret()):
        return f"Triton kernels need a CUDA tensor, got device {q.device}"
    if q.dtype not in SUPPORTED_DTYPES:
        return f"dtype {q.dtype} is not supported (supported: fp16, bf16, fp32)"
    d = q.shape[-1]
    if d not in SUPPORTED_HEAD_DIMS:
        return f"dim_head {d} is not supported (supported: {SUPPORTED_HEAD_DIMS})"
    return None


_capability_cache: dict = {}


def _capability(device: torch.device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _capability_cache:
        _capability_cache[idx] = torch.cuda.get_device_capability(idx)
    return _capability_cache[idx]


def auto_selects(q: Tensor, meta, training: bool) -> bool:
    """True if a measured rule covers this input. Host-side checks only, no device sync."""
    if not q.is_cuda or q.dtype not in _MEASURED_DTYPES or _capability(q.device) not in _MEASURED_CAPABILITIES:
        return False
    return any(rule(q, meta, training) for rule in AUTO_RULES)


@triton.jit
def _tok(offs, TOK, sb, sn):
    """Memory offset of token ``offs``: tokens are numbered ``sample * TOK + position``."""
    return (offs // TOK).to(tl.int64) * sb + (offs % TOK).to(tl.int64) * sn


@triton.jit
def _allowed(
    m_ok,
    n_ok,
    ctx_q,
    ctx_k,
    seg_q,
    seg_k,
    t_q,
    t_k,
    val_q,
    val_k,
    HAS_GROUPS: tl.constexpr,
    HAS_TIME: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    """Permission tile: rows are queries, columns are keys. All inputs are 1-D."""
    ok = m_ok[:, None] & n_ok[None, :]
    ok = ok & ((ctx_q[:, None] == 0) | (ctx_k[None, :] != 0))
    if HAS_GROUPS:
        ok = ok & (seg_q[:, None] == seg_k[None, :])
    if HAS_TIME:
        ok = ok & (t_k[None, :] <= t_q[:, None])
    if HAS_MASK:
        ok = ok & (val_q[:, None] != 0) & (val_k[None, :] != 0)
    return ok


@triton.jit
def _load_meta(
    CTX, SEG, TIME, VALID, base, offs, ok, HAS_GROUPS: tl.constexpr, HAS_TIME: tl.constexpr, HAS_MASK: tl.constexpr
):
    ctx = tl.load(CTX + base + offs, mask=ok, other=0)
    seg = ctx
    t = ctx
    val = ctx
    if HAS_GROUPS:
        seg = tl.load(SEG + base + offs, mask=ok, other=-1)
    if HAS_TIME:
        t = tl.load(TIME + base + offs, mask=ok, other=0)
    if HAS_MASK:
        val = tl.load(VALID + base + offs, mask=ok, other=0)
    return ctx, seg, t, val


@triton.jit
def _fwd_kernel(
    Q,
    K,
    V,
    O,
    LSE,
    CTX,
    SEG_S,
    SEG_E,
    TIME,
    VALID,
    sqb,
    sqh,
    sqn,
    skb,
    skh,
    skn,
    svb,
    svh,
    svn,
    sob,
    soh,
    son,
    H,
    N,
    TOK,
    qk_scale,
    HAS_GROUPS: tl.constexpr,
    HAS_TIME: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PRECISION: tl.constexpr,
):
    pid = tl.program_id(0)
    n_tiles = tl.cdiv(N, BLOCK_M)
    pid_m = pid % n_tiles
    pid_bh = pid // n_tiles
    b = pid_bh // H
    h = pid_bh % H
    mbase = b.to(tl.int64) * N

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    m_ok = offs_m < N

    q_ptr = Q + b.to(tl.int64) * sqb + h.to(tl.int64) * sqh
    k_ptr = K + b.to(tl.int64) * skb + h.to(tl.int64) * skh
    v_ptr = V + b.to(tl.int64) * svb + h.to(tl.int64) * svh
    q = tl.load(q_ptr + _tok(offs_m, TOK, sqb, sqn)[:, None] + offs_d[None, :], mask=m_ok[:, None], other=0.0)

    ctx_q, seg_q, t_q, val_q = _load_meta(CTX, SEG_S, TIME, VALID, mbase, offs_m, m_ok, HAS_GROUPS, HAS_TIME, HAS_MASK)

    if HAS_GROUPS:
        # tokens are sorted by group: the tile's keys lie in [start(first), end(last))
        last = tl.minimum(pid_m * BLOCK_M + BLOCK_M, N) - 1
        lo = tl.load(SEG_S + mbase + pid_m * BLOCK_M)
        hi = tl.load(SEG_E + mbase + last)
    else:
        lo = 0
        hi = N

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    for start_n in range(lo, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        n_ok = offs_n < hi
        kT = tl.load(k_ptr + _tok(offs_n, TOK, skb, skn)[None, :] + offs_d[:, None], mask=n_ok[None, :], other=0.0)
        ctx_k, seg_k, t_k, val_k = _load_meta(
            CTX, SEG_S, TIME, VALID, mbase, offs_n, n_ok, HAS_GROUPS, HAS_TIME, HAS_MASK
        )
        ok = _allowed(m_ok, n_ok, ctx_q, ctx_k, seg_q, seg_k, t_q, t_k, val_q, val_k, HAS_GROUPS, HAS_TIME, HAS_MASK)
        qk = tl.dot(q, kT, input_precision=PRECISION) * qk_scale
        qk = tl.where(ok, qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        # guard rows that have seen no allowed key yet: never compute -inf - -inf
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.math.exp2(qk - m_safe[:, None])
        alpha = tl.math.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(v_ptr + _tok(offs_n, TOK, svb, svn)[:, None] + offs_d[None, :], mask=n_ok[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision=PRECISION)
        m_i = m_new

    has_keys = l_i > 0.0
    l_safe = tl.where(has_keys, l_i, 1.0)
    acc = acc / l_safe[:, None]
    lse = tl.where(has_keys, m_i + tl.math.log2(l_safe), 0.0)

    o_ptr = O + b.to(tl.int64) * sob + h.to(tl.int64) * soh
    tl.store(
        o_ptr + _tok(offs_m, TOK, sob, son)[:, None] + offs_d[None, :], acc.to(O.dtype.element_ty), mask=m_ok[:, None]
    )
    tl.store(LSE + pid_bh.to(tl.int64) * N + offs_m, lse, mask=m_ok)


@triton.jit
def _bwd_dkdv_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    DELTA,
    DK,
    DV,
    CTX,
    SEG_S,
    SEG_E,
    TIME,
    VALID,
    sqb,
    sqh,
    sqn,
    skb,
    skh,
    skn,
    svb,
    svh,
    svn,
    sdob,
    sdoh,
    sdon,
    sgb,
    sgh,
    sgn,
    H,
    N,
    TOK,
    qk_scale,
    sm_scale,
    HAS_GROUPS: tl.constexpr,
    HAS_TIME: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PRECISION: tl.constexpr,
):
    pid = tl.program_id(0)
    n_tiles = tl.cdiv(N, BLOCK_N)
    pid_n = pid % n_tiles
    pid_bh = pid // n_tiles
    b = pid_bh // H
    h = pid_bh % H
    mbase = b.to(tl.int64) * N
    rbase = pid_bh.to(tl.int64) * N

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    n_ok = offs_n < N

    q_ptr = Q + b.to(tl.int64) * sqb + h.to(tl.int64) * sqh
    k_ptr = K + b.to(tl.int64) * skb + h.to(tl.int64) * skh
    v_ptr = V + b.to(tl.int64) * svb + h.to(tl.int64) * svh
    do_ptr = DO + b.to(tl.int64) * sdob + h.to(tl.int64) * sdoh

    k = tl.load(k_ptr + _tok(offs_n, TOK, skb, skn)[:, None] + offs_d[None, :], mask=n_ok[:, None], other=0.0)
    v = tl.load(v_ptr + _tok(offs_n, TOK, svb, svn)[:, None] + offs_d[None, :], mask=n_ok[:, None], other=0.0)
    ctx_k, seg_k, t_k, val_k = _load_meta(CTX, SEG_S, TIME, VALID, mbase, offs_n, n_ok, HAS_GROUPS, HAS_TIME, HAS_MASK)

    if HAS_GROUPS:
        last = tl.minimum(pid_n * BLOCK_N + BLOCK_N, N) - 1
        lo = tl.load(SEG_S + mbase + pid_n * BLOCK_N)
        hi = tl.load(SEG_E + mbase + last)
    else:
        lo = 0
        hi = N

    dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

    for start_m in range(lo, hi, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        m_ok = offs_m < hi
        qT = tl.load(q_ptr + _tok(offs_m, TOK, sqb, sqn)[None, :] + offs_d[:, None], mask=m_ok[None, :], other=0.0)
        do = tl.load(do_ptr + _tok(offs_m, TOK, sdob, sdon)[:, None] + offs_d[None, :], mask=m_ok[:, None], other=0.0)
        lse = tl.load(LSE + rbase + offs_m, mask=m_ok, other=0.0)
        delta = tl.load(DELTA + rbase + offs_m, mask=m_ok, other=0.0)
        ctx_q, seg_q, t_q, val_q = _load_meta(
            CTX, SEG_S, TIME, VALID, mbase, offs_m, m_ok, HAS_GROUPS, HAS_TIME, HAS_MASK
        )
        # transposed tile, rows are keys and columns are queries; the logical rule
        # is evaluated with the original query/key roles, then transposed
        okT = tl.trans(
            _allowed(m_ok, n_ok, ctx_q, ctx_k, seg_q, seg_k, t_q, t_k, val_q, val_k, HAS_GROUPS, HAS_TIME, HAS_MASK)
        )
        qkT = tl.dot(k, qT, input_precision=PRECISION) * qk_scale
        pT = tl.where(okT, tl.math.exp2(qkT - lse[None, :]), 0.0)
        dv += tl.dot(pT.to(do.dtype), do, input_precision=PRECISION)
        dpT = tl.dot(v, tl.trans(do), input_precision=PRECISION)
        dsT = pT * (dpT - delta[None, :])
        dk += tl.dot(dsT.to(qT.dtype), tl.trans(qT), input_precision=PRECISION)

    dk = dk * sm_scale
    # DK and DV share the strides sgb, sgh, sgn
    out_off = b.to(tl.int64) * sgb + h.to(tl.int64) * sgh + _tok(offs_n, TOK, sgb, sgn)[:, None] + offs_d[None, :]
    tl.store(DK + out_off, dk.to(DK.dtype.element_ty), mask=n_ok[:, None])
    tl.store(DV + out_off, dv.to(DV.dtype.element_ty), mask=n_ok[:, None])


@triton.jit
def _bwd_dq_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    DELTA,
    DQ,
    CTX,
    SEG_S,
    SEG_E,
    TIME,
    VALID,
    sqb,
    sqh,
    sqn,
    skb,
    skh,
    skn,
    svb,
    svh,
    svn,
    sdob,
    sdoh,
    sdon,
    sgb,
    sgh,
    sgn,
    H,
    N,
    TOK,
    qk_scale,
    sm_scale,
    HAS_GROUPS: tl.constexpr,
    HAS_TIME: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PRECISION: tl.constexpr,
):
    pid = tl.program_id(0)
    n_tiles = tl.cdiv(N, BLOCK_M)
    pid_m = pid % n_tiles
    pid_bh = pid // n_tiles
    b = pid_bh // H
    h = pid_bh % H
    mbase = b.to(tl.int64) * N
    rbase = pid_bh.to(tl.int64) * N

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    m_ok = offs_m < N

    q_ptr = Q + b.to(tl.int64) * sqb + h.to(tl.int64) * sqh
    k_ptr = K + b.to(tl.int64) * skb + h.to(tl.int64) * skh
    v_ptr = V + b.to(tl.int64) * svb + h.to(tl.int64) * svh
    do_ptr = DO + b.to(tl.int64) * sdob + h.to(tl.int64) * sdoh

    q = tl.load(q_ptr + _tok(offs_m, TOK, sqb, sqn)[:, None] + offs_d[None, :], mask=m_ok[:, None], other=0.0)
    do = tl.load(do_ptr + _tok(offs_m, TOK, sdob, sdon)[:, None] + offs_d[None, :], mask=m_ok[:, None], other=0.0)
    lse = tl.load(LSE + rbase + offs_m, mask=m_ok, other=0.0)
    delta = tl.load(DELTA + rbase + offs_m, mask=m_ok, other=0.0)
    ctx_q, seg_q, t_q, val_q = _load_meta(CTX, SEG_S, TIME, VALID, mbase, offs_m, m_ok, HAS_GROUPS, HAS_TIME, HAS_MASK)

    if HAS_GROUPS:
        last = tl.minimum(pid_m * BLOCK_M + BLOCK_M, N) - 1
        lo = tl.load(SEG_S + mbase + pid_m * BLOCK_M)
        hi = tl.load(SEG_E + mbase + last)
    else:
        lo = 0
        hi = N

    dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    for start_n in range(lo, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        n_ok = offs_n < hi
        k = tl.load(k_ptr + _tok(offs_n, TOK, skb, skn)[:, None] + offs_d[None, :], mask=n_ok[:, None], other=0.0)
        vT = tl.load(v_ptr + _tok(offs_n, TOK, svb, svn)[None, :] + offs_d[:, None], mask=n_ok[None, :], other=0.0)
        ctx_k, seg_k, t_k, val_k = _load_meta(
            CTX, SEG_S, TIME, VALID, mbase, offs_n, n_ok, HAS_GROUPS, HAS_TIME, HAS_MASK
        )
        ok = _allowed(m_ok, n_ok, ctx_q, ctx_k, seg_q, seg_k, t_q, t_k, val_q, val_k, HAS_GROUPS, HAS_TIME, HAS_MASK)
        qk = tl.dot(q, tl.trans(k), input_precision=PRECISION) * qk_scale
        p = tl.where(ok, tl.math.exp2(qk - lse[:, None]), 0.0)
        dp = tl.dot(do, vT, input_precision=PRECISION)
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(k.dtype), k, input_precision=PRECISION)

    dq = dq * sm_scale
    out_off = b.to(tl.int64) * sgb + h.to(tl.int64) * sgh + _tok(offs_m, TOK, sgb, sgn)[:, None] + offs_d[None, :]
    tl.store(DQ + out_off, dq.to(DQ.dtype.element_ty), mask=m_ok[:, None])


def _blocks(d: int, dtype: torch.dtype):
    if _BLOCK_OVERRIDE is not None:
        return _BLOCK_OVERRIDE
    if dtype == torch.float32:
        return (32, 32) if d == 128 else (64, 32)
    return (64, 64) if d <= 64 else (64, 32)


def _launch_cfg(d: int):
    if _interpret():
        return {}
    return {"num_warps": 4 if d <= 64 else 8, "num_stages": 2}


def _last_dim_contiguous(t: Tensor) -> Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


class _Meta4Kernel:
    """Kernel-ready metadata, all ``(B, N)`` contiguous."""

    def __init__(self, ctx, seg_s, seg_e, time, valid):
        self.ctx, self.seg_s, self.seg_e, self.time, self.valid = ctx, seg_s, seg_e, time, valid

    def args(self):
        dummy = self.ctx
        return (
            self.ctx,
            dummy if self.seg_s is None else self.seg_s,
            dummy if self.seg_e is None else self.seg_e,
            dummy if self.time is None else self.time,
            dummy if self.valid is None else self.valid,
        )

    def flags(self):
        return (self.seg_s is not None, self.time is not None, self.valid is not None)


def _token_major(B: int, H: int, N: int, D: int, like: Tensor) -> Tensor:
    """Empty (B, H, N, D) tensor stored as (B, N, H, D), the layout the module produces."""
    return torch.empty((B, N, H, D), dtype=like.dtype, device=like.device).permute(0, 2, 1, 3)


class _AGAFunction(torch.autograd.Function):
    """Attention core on (B, H, N, D) tensors with (B, N) or flattened (1, B * N) metadata.

    With ``flat=True`` all samples are treated as one stream of ``B * N`` tokens whose
    segments come from ``km``; token ``t`` lives at sample ``t // N``, position ``t % N``,
    so any strided layout is read in place.
    """

    @staticmethod
    def forward(ctx_, q, k, v, km: _Meta4Kernel, flat: bool):
        B, H, N, D = q.shape
        q, k, v = (_last_dim_contiguous(t) for t in (q, k, v))
        Bk, Nk = (1, B * N) if flat else (B, N)
        BM, BN = _blocks(D, q.dtype)
        o = _token_major(B, H, N, D, q)
        lse = torch.empty((Bk, H, Nk), dtype=torch.float32, device=q.device)
        sm_scale = D**-0.5
        prec = "ieee" if q.dtype == torch.float32 else "tf32"
        has_g, has_t, has_m = km.flags()
        _fwd_kernel[(triton.cdiv(Nk, BM) * Bk * H,)](
            q,
            k,
            v,
            o,
            lse,
            *km.args(),
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            o.stride(0),
            o.stride(1),
            o.stride(2),
            H,
            Nk,
            N,
            sm_scale * LOG2E,
            HAS_GROUPS=has_g,
            HAS_TIME=has_t,
            HAS_MASK=has_m,
            BLOCK_M=BM,
            BLOCK_N=BN,
            HEAD_DIM=D,
            PRECISION=prec,
            **_launch_cfg(D),
        )
        ctx_.save_for_backward(q, k, v, o, lse)
        ctx_.km = km
        ctx_.flat = flat
        return o

    @staticmethod
    def backward(ctx_, do):
        q, k, v, o, lse = ctx_.saved_tensors
        km, flat = ctx_.km, ctx_.flat
        B, H, N, D = q.shape
        Bk, Nk = (1, B * N) if flat else (B, N)
        do = _last_dim_contiguous(do)
        delta = (o.float() * do.float()).sum(-1)  # (B, H, N)
        delta = (delta.transpose(0, 1) if flat else delta).contiguous()  # rows match lse
        dq = _token_major(B, H, N, D, q)
        dk = _token_major(B, H, N, D, q)
        dv = _token_major(B, H, N, D, q)
        BM, BN = _blocks(D, q.dtype)
        sm_scale = D**-0.5
        prec = "ieee" if q.dtype == torch.float32 else "tf32"
        has_g, has_t, has_m = km.flags()
        common = (
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            do.stride(0),
            do.stride(1),
            do.stride(2),
            dq.stride(0),
            dq.stride(1),
            dq.stride(2),
            H,
            Nk,
            N,
            sm_scale * LOG2E,
            sm_scale,
        )
        consts = dict(
            HAS_GROUPS=has_g,
            HAS_TIME=has_t,
            HAS_MASK=has_m,
            BLOCK_M=BM,
            BLOCK_N=BN,
            HEAD_DIM=D,
            PRECISION=prec,
            **_launch_cfg(D),
        )
        _bwd_dkdv_kernel[(triton.cdiv(Nk, BN) * Bk * H,)](
            q, k, v, do, lse, delta, dk, dv, *km.args(), *common, **consts
        )
        _bwd_dq_kernel[(triton.cdiv(Nk, BM) * Bk * H,)](q, k, v, do, lse, delta, dq, *km.args(), *common, **consts)
        return dq, dk, dv, None, None


def _group_runs(g: Tensor):
    """For sorted labels ``g`` of shape (B, N): start and end index of each token's run."""
    B, N = g.shape
    idx = torch.arange(N, device=g.device, dtype=torch.int64).expand(B, N)
    new = torch.ones_like(g, dtype=torch.bool)
    new[:, 1:] = g[:, 1:] != g[:, :-1]
    start = torch.where(new, idx, torch.zeros_like(idx)).cummax(dim=1).values
    end_marker = torch.ones_like(new)
    end_marker[:, :-1] = new[:, 1:]
    big = torch.full_like(idx, N)
    end = torch.where(end_marker, idx + 1, big).flip(1).cummin(dim=1).values.flip(1)
    return start, end


def _permute_tokens(x: Tensor, flat_index: Tensor) -> Tensor:
    """Gather the tokens of a (B, H, N, D) tensor with a flat (B * N,) token index."""
    B, H, N, D = x.shape
    rows = x.permute(0, 2, 1, 3).reshape(B * N, H * D)
    return rows.index_select(0, flat_index).view(B, N, H, D).permute(0, 2, 1, 3)


def triton_attention(q: Tensor, k: Tensor, v: Tensor, meta) -> Tensor:
    """Run the Triton kernels. ``meta`` holds ``(B, N)`` flattened metadata (see _prepare).

    Three schedules:
      * one large group per sample: grid over (query tile, sample, head), no group metadata;
      * small samples without group IDs: all samples form one token stream in which every
        sample is a segment, so a tile packs many samples (no copies, strided addressing);
      * group IDs: tokens are stably sorted by group inside each sample, then the sorted
        samples form one stream of segments; outputs are restored to the original order.
    """
    *lead, H, N, D = q.shape
    q4, k4, v4 = (t.reshape(-1, H, N, D) for t in (q, k, v))
    B = q4.shape[0]
    dev = q.device
    BM, _ = _blocks(D, q.dtype)

    ctx = meta.is_context.to(torch.int8)
    time = None if meta.available_at is None else meta.available_at.to(torch.int64)
    valid = None if meta.mask is None else meta.mask.to(torch.int8)

    def flat_meta(t):
        return None if t is None else t.reshape(1, B * N).contiguous()

    if meta.group_ids is None and (N > BM or B == 1):
        km = _Meta4Kernel(
            ctx.contiguous(),
            None,
            None,
            None if time is None else time.contiguous(),
            None if valid is None else valid.contiguous(),
        )
        return _AGAFunction.apply(q4, k4, v4, km, False).reshape(*lead, H, N, D)

    offsets = (torch.arange(B, device=dev) * N).unsqueeze(1)  # (B, 1)
    seg_dtype = torch.int32 if B * N < 2**31 - 1 else torch.int64

    if meta.group_ids is None:
        seg_s = offsets.expand(B, N)
        km = _Meta4Kernel(
            flat_meta(ctx),
            flat_meta(seg_s.to(seg_dtype)),
            flat_meta((seg_s + N).to(seg_dtype)),
            flat_meta(time),
            flat_meta(valid),
        )
        return _AGAFunction.apply(q4, k4, v4, km, True).reshape(*lead, H, N, D)

    # packed groups: stable sort by group label within each sample
    perm = torch.argsort(meta.group_ids, dim=1, stable=True)  # (B, N)
    flat_perm = (perm + offsets).reshape(-1)
    inv = torch.empty_like(perm)
    inv.scatter_(1, perm, torch.arange(N, device=dev).expand(B, N))
    flat_inv = (inv + offsets).reshape(-1)

    def take(t):
        return None if t is None else flat_meta(t.gather(1, perm))

    seg_s, seg_e = _group_runs(meta.group_ids.gather(1, perm))
    km = _Meta4Kernel(
        take(ctx),
        flat_meta((seg_s + offsets).to(seg_dtype)),
        flat_meta((seg_e + offsets).to(seg_dtype)),
        take(time),
        take(valid),
    )

    qs, ks, vs = (_permute_tokens(t, flat_perm) for t in (q4, k4, v4))
    out_sorted = _AGAFunction.apply(qs, ks, vs, km, True)
    return _permute_tokens(out_sorted, flat_inv).reshape(*lead, H, N, D)

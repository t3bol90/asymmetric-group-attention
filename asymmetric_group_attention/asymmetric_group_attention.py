"""Asymmetric group attention: the visibility rule, the PyTorch path and backend dispatch.

Query ``i`` may read key ``j`` iff::

    valid[i] and valid[j]
    and group[i] == group[j]
    and (not context[i] or context[j])
    and (time is None or time[j] <= time[i])
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = ["AsymmetricGroupAttention", "asymmetric_group_attention"]

BACKENDS = ("auto", "torch", "triton")


_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def _check_backend(backend: str) -> str:
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    return backend


def _check_qkv(q: Tensor, k: Tensor, v: Tensor) -> None:
    for name, t in (("q", q), ("k", k), ("v", v)):
        if not isinstance(t, Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
        if t.ndim < 3:
            raise ValueError(f"{name} must have shape (..., heads, n, dim_head), got {tuple(t.shape)}")
        if not t.is_floating_point():
            raise TypeError(f"{name} must be a floating point tensor, got {t.dtype}")
    if not (q.shape == k.shape == v.shape):
        raise ValueError(
            f"q, k and v must have the same shape, got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    if not (q.dtype == k.dtype == v.dtype):
        raise TypeError(f"q, k and v must share a dtype, got {q.dtype}, {k.dtype}, {v.dtype}")
    if not (q.device == k.device == v.device):
        raise ValueError(f"q, k and v must be on the same device, got {q.device}, {k.device}, {v.device}")
    if q.shape[-2] == 0:
        raise ValueError("the token axis is empty (n == 0); asymmetric group attention needs at least one token")


def _normalize_meta(
    name: str,
    t: Tensor | None,
    kind: str,
    target_shape: tuple[int, ...],
    device: torch.device,
) -> Tensor | None:
    """Check one metadata tensor and broadcast it to ``(..., n)``. No device syncs."""
    if t is None:
        return None
    if not isinstance(t, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if kind == "bool":
        if t.dtype != torch.bool:
            raise TypeError(f"{name} must be a boolean tensor, got {t.dtype}")
    elif t.dtype not in _INT_DTYPES:
        raise TypeError(f"{name} must be an integer tensor, got {t.dtype}")
    if t.device != device:
        raise ValueError(f"{name} is on {t.device} but the inputs are on {device}; move metadata to the input device")
    if t.ndim == 0:
        raise ValueError(f"{name} must have a token axis of length n = {target_shape[-1]}, got a scalar")
    try:
        out_shape = torch.broadcast_shapes(t.shape, target_shape)
    except RuntimeError:
        out_shape = None
    if out_shape != torch.Size(target_shape):
        raise ValueError(
            f"{name} with shape {tuple(t.shape)} does not broadcast to {tuple(target_shape)} "
            "(leading dims of the input, then the token axis; metadata has no head axis)"
        )
    return t.expand(target_shape)


class _Meta:
    """Metadata flattened to ``(B, n)`` where ``B`` is the product of leading dims."""

    __slots__ = ("is_context", "group_ids", "available_at", "mask")

    def __init__(self, is_context, group_ids, available_at, mask):
        self.is_context = is_context
        self.group_ids = group_ids
        self.available_at = available_at
        self.mask = mask


def _prepare(q, k, v, is_context, group_ids, available_at, mask):
    _check_qkv(q, k, v)
    if is_context is None:
        raise TypeError("is_context is required (boolean, True for context tokens)")
    lead = tuple(q.shape[:-3])
    n = q.shape[-2]
    target = lead + (n,)
    dev = q.device
    ctx = _normalize_meta("is_context", is_context, "bool", target, dev)
    grp = _normalize_meta("group_ids", group_ids, "int", target, dev)
    tim = _normalize_meta("available_at", available_at, "int", target, dev)
    msk = _normalize_meta("mask", mask, "bool", target, dev)

    def flat(t):
        return None if t is None else t.reshape(-1, n)

    return lead, _Meta(flat(ctx), flat(grp), flat(tim), flat(msk))


def build_allowed_mask(meta: _Meta, n: int) -> Tensor:
    """Dense ``(B, n, n)`` boolean permission matrix, rows are queries, columns are keys."""
    ctx = meta.is_context
    allowed = (~ctx).unsqueeze(-1) | ctx.unsqueeze(-2)
    if meta.group_ids is not None:
        g = meta.group_ids
        allowed = allowed & (g.unsqueeze(-1) == g.unsqueeze(-2))
    if meta.available_at is not None:
        t = meta.available_at
        allowed = allowed & (t.unsqueeze(-2) <= t.unsqueeze(-1))
    if meta.mask is not None:
        m = meta.mask
        allowed = allowed & m.unsqueeze(-1) & m.unsqueeze(-2)
    return allowed


def _torch_attention(q: Tensor, k: Tensor, v: Tensor, meta: _Meta) -> Tensor:
    *lead, h, n, d = q.shape
    q3, k3, v3 = (t.reshape(-1, h, n, d) for t in (q, k, v))
    allowed = build_allowed_mask(meta, n)
    if meta.mask is not None:
        # invalid query rows get a safe dummy self-read (never a softmax over only -inf),
        # their outputs are zeroed below
        eye = torch.eye(n, dtype=torch.bool, device=q.device)
        allowed = allowed | (eye & ~meta.mask.unsqueeze(-1))
    out = F.scaled_dot_product_attention(
        q3,
        k3,
        v3,
        attn_mask=allowed.unsqueeze(1),
        dropout_p=0.0,
        is_causal=False,
        scale=d**-0.5,
    )
    if meta.mask is not None:
        out = torch.where(meta.mask[:, None, :, None], out, torch.zeros((), dtype=out.dtype, device=out.device))
    return out.reshape(*lead, h, n, d)


def _interpret_mode() -> bool:
    return os.environ.get("TRITON_INTERPRET", "0") == "1"


def _triton_module():
    """Import the Triton backend lazily, with an actionable error."""
    try:
        from . import triton_attention
    except ImportError as e:  # pragma: no cover - depends on environment
        raise ImportError(
            "backend='triton' needs the optional Triton dependency: "
            "pip install 'asymmetric-group-attention[triton]' (CUDA GPU required). "
            f"Original error: {e}"
        ) from e
    return triton_attention


def _auto_uses_triton(q: Tensor, k: Tensor, v: Tensor, meta: _Meta) -> bool:
    """Conservative automatic selection.

    Triton is chosen only for configurations covered by ``triton_attention.AUTO_RULES``:
    workloads with a measured, repeatable advantage over PyTorch on the measured GPU
    architecture. Everything else stays on PyTorch. Kernel errors are never suppressed.
    """
    if not q.is_cuda:
        return False
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    ta = _triton_module()
    training = torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad)
    return ta.supports(q, meta) is None and ta.auto_selects(q, meta, training)


def asymmetric_group_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    is_context: Tensor,
    group_ids: Tensor | None = None,
    available_at: Tensor | None = None,
    mask: Tensor | None = None,
    backend: str = "auto",
) -> Tensor:
    """Asymmetric group attention over already projected tensors.

    Args:
        q, k, v: ``(..., heads, n, dim_head)`` tensors of the same shape.
        is_context: bool, broadcastable to ``(..., n)``. True for context, False for targets.
            Targets read targets and context of their group; context reads only context.
        group_ids: int, broadcastable to ``(..., n)``. Equal labels within a leading sample
            share a group (adjacency not required). Default: one group per sample.
        available_at: int, broadcastable to ``(..., n)``. A query may read a key only if
            ``available_at[key] <= available_at[query]``. Default: no time restriction.
        mask: bool, broadcastable to ``(..., n)``. True keeps a token as query and source.
            Masked queries return exactly zero.
        backend: ``"auto"``, ``"torch"`` or ``"triton"``.

    Returns:
        Tensor of shape ``(..., heads, n, dim_head)``.
    """
    _check_backend(backend)
    lead, meta = _prepare(q, k, v, is_context, group_ids, available_at, mask)

    if backend == "torch":
        return _torch_attention(q, k, v, meta)
    if backend == "triton":
        ta = _triton_module()
        reason = ta.supports(q, meta)
        if reason is not None:
            raise RuntimeError(f"backend='triton' does not support this input: {reason}. Use backend='torch'.")
        return ta.triton_attention(q, k, v, meta)
    # auto
    if _auto_uses_triton(q, k, v, meta):
        return _triton_module().triton_attention(q, k, v, meta)
    return _torch_attention(q, k, v, meta)


class AsymmetricGroupAttention(nn.Module):
    """Bias-free QKV projection, asymmetric group attention and bias-free output projection.

    Input and output shape ``(..., n, dim)``. Residuals, normalization, positional encoding,
    pooling and prediction heads belong to the caller.
    """

    def __init__(self, dim: int, *, heads: int = 8, dim_head: int = 64, backend: str = "auto"):
        super().__init__()
        _check_backend(backend)
        if backend == "triton":
            _triton_module()  # fail early with an actionable message
        self.dim = dim
        self.heads = heads
        self.dim_head = dim_head
        self.backend = backend  # plain attribute: never part of the state dict
        inner = heads * dim_head
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Linear(inner, dim, bias=False)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, heads={self.heads}, dim_head={self.dim_head}, backend={self.backend!r}"

    def forward(
        self,
        x: Tensor,
        *,
        is_context: Tensor,
        group_ids: Tensor | None = None,
        available_at: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> Tensor:
        if x.ndim < 2 or x.shape[-1] != self.dim:
            raise ValueError(f"x must have shape (..., n, {self.dim}), got {tuple(x.shape)}")
        h, d = self.heads, self.dim_head
        qkv = self.to_qkv(x).unflatten(-1, (3, h, d))  # (..., n, 3, h, d)
        q, k, v = qkv.movedim(-3, 0).movedim(-2, -3).unbind(0)  # (..., h, n, d)
        out = asymmetric_group_attention(
            q,
            k,
            v,
            is_context=is_context,
            group_ids=group_ids,
            available_at=available_at,
            mask=mask,
            backend=self.backend,
        )
        out = out.movedim(-3, -2).flatten(-2)  # (..., n, h * d)
        return self.to_out(out)

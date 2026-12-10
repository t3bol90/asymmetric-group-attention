"""Independent FP64 oracle: enumerates allowed keys one query at a time. Shares no code with the package."""

import math

import torch


def allowed(i, j, ctx, grp, tim, val):
    return (
        bool(val[i])
        and bool(val[j])
        and grp[i] == grp[j]
        and (not ctx[i] or ctx[j])
        and (tim is None or tim[j] <= tim[i])
    )


def reference_attention(q, k, v, *, is_context, group_ids=None, available_at=None, mask=None):
    """q, k, v: (..., h, n, d). Metadata broadcastable to (..., n). Returns float64."""
    q, k, v = (t.detach().double().cpu() for t in (q, k, v))
    *lead, h, n, d = q.shape
    lead = tuple(lead)
    shape = lead + (n,)

    def meta(t, default):
        if t is None:
            return torch.full(shape, default).reshape(-1, n).tolist()
        return t.detach().cpu().expand(shape).reshape(-1, n).tolist()

    ctx = meta(is_context, False)
    grp = meta(group_ids, 0)
    val = meta(mask, True)
    tim = None if available_at is None else meta(available_at, 0)

    qf, kf, vf = (t.reshape(-1, h, n, d) for t in (q, k, v))
    out = torch.zeros_like(qf)
    scale = d**-0.5
    for b in range(qf.shape[0]):
        tb = None if tim is None else tim[b]
        for i in range(n):
            keys = [j for j in range(n) if allowed(i, j, ctx[b], grp[b], tb, val[b])]
            if not keys:
                continue  # invalid query: exact zero
            for hh in range(h):
                logits = [float(qf[b, hh, i] @ kf[b, hh, j]) * scale for j in keys]
                mx = max(logits)
                w = [math.exp(x - mx) for x in logits]
                z = sum(w)
                acc = torch.zeros(d, dtype=torch.float64)
                for wj, j in zip(w, keys, strict=True):
                    acc += (wj / z) * vf[b, hh, j]
                out[b, hh, i] = acc
    return out.reshape(*lead, h, n, d)

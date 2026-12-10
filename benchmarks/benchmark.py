"""Latency and memory of the PyTorch and Triton backends, one JSON line per measurement.

python benchmarks/benchmark.py --out benchmarks/results/h100.jsonl
python benchmarks/benchmark.py --workloads pooled_ar --dtypes bf16 --quick
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time

import torch

from asymmetric_group_attention import AsymmetricGroupAttention, asymmetric_group_attention

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def wl_variables(dev, quick):
    """TiRex-style variate mixing: many tiny independent groups (one per batch x patch)."""
    samples = 2048 if quick else 16384
    for n_var in (4, 8, 16, 32):
        g = torch.Generator().manual_seed(n_var)
        n_ctx = n_var // 2
        roles = torch.tensor([False] * (n_var - n_ctx) + [True] * n_ctx)
        roles = roles[torch.randperm(n_var, generator=g)]
        yield f"variables_n{n_var}", dict(samples=samples, n=n_var), (samples, n_var), dict(is_context=roles.to(dev))


def _uneven_groups(total, lo, hi, gen):
    sizes = []
    while sum(sizes) < total:
        sizes.append(int(torch.randint(lo, hi + 1, (1,), generator=gen)))
    sizes[-1] -= sum(sizes) - total
    sizes = [s for s in sizes if s > 0]
    return torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes)), len(sizes)


def wl_packed(dev, quick):
    """Fixed total tokens, many uneven packed groups, contiguous and interleaved layouts."""
    total = 4096 if quick else 8192
    batch = 4
    for lo, hi in ((16, 128), (64, 512), (256, 2048)):
        gen = torch.Generator().manual_seed(lo)
        gids, count = _uneven_groups(total, lo, hi, gen)
        roles = torch.rand(total, generator=gen) < 0.5
        for layout in ("contiguous", "interleaved"):
            ids = gids if layout == "contiguous" else gids[torch.randperm(total, generator=gen)]
            meta = dict(is_context=roles.to(dev), group_ids=ids.to(dev))
            desc = dict(batch=batch, n=total, groups=count, group_size=f"{lo}-{hi}", layout=layout)
            yield f"packed_{lo}-{hi}_{layout}", desc, (batch, total), meta


def wl_pooled_ar(dev, quick):
    """Causal tokens plus one summary per 32 inputs, summaries placed first."""
    lengths = (512, 2048) if quick else (512, 2048, 8192)
    for T in lengths:
        m = T // 32
        roles = torch.tensor([True] * m + [False] * T)
        times = torch.cat((torch.arange(1, m + 1) * 32, torch.arange(1, T + 1)))
        batch = max(1, 16384 // T)
        meta = dict(is_context=roles.to(dev), available_at=times.to(dev))
        yield f"pooled_ar_T{T}", dict(batch=batch, n=T + m, summaries=m), (batch, T + m), meta


def wl_prefix_lm(dev, quick):
    """Known prompt as context, answer targets with a clock; vary the context fraction."""
    n = 2048
    for frac in (0.25, 0.5, 0.75):
        p = int(n * frac)
        roles = torch.tensor([True] * p + [False] * (n - p))
        times = torch.cat((torch.zeros(p, dtype=torch.long), torch.arange(1, n - p + 1)))
        meta = dict(is_context=roles.to(dev), available_at=times.to(dev))
        yield f"prefix_lm_ctx{frac}", dict(batch=8, n=n, context_fraction=frac), (8, n), meta


WORKLOADS = {"variables": wl_variables, "packed": wl_packed, "pooled_ar": wl_pooled_ar, "prefix_lm": wl_prefix_lm}


def measure(fn, warmup, iters):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    first = time.perf_counter() - t0
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    times = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return dict(
        first_call_ms=first * 1e3,
        median_ms=times[len(times) // 2],
        p95_ms=times[min(len(times) - 1, int(0.95 * len(times)))],
        peak_mem_mb=(torch.cuda.max_memory_allocated() - base_mem) / 2**20,
    )


def run_case(scope, backend, mode, lead, meta, heads, dim_head, dtype, warmup, iters):
    dev = "cuda"
    b, n = lead
    if scope == "layer":
        dim = heads * dim_head
        layer = AsymmetricGroupAttention(dim, heads=heads, dim_head=dim_head, backend=backend).to(dev, dtype)
        x = torch.randn(b, n, dim, device=dev, dtype=dtype, requires_grad=mode == "fwd_bwd")
        call = lambda: layer(x, **meta)  # noqa: E731
        params = [x, *layer.parameters()]
    else:
        q, k, v = (
            torch.randn(b, heads, n, dim_head, device=dev, dtype=dtype, requires_grad=mode == "fwd_bwd")
            for _ in range(3)
        )
        call = lambda: asymmetric_group_attention(q, k, v, backend=backend, **meta)  # noqa: E731
        params = [q, k, v]

    if mode == "fwd":

        def fn():
            with torch.no_grad():
                call()
    else:
        do = None

        def fn():
            nonlocal do
            out = call()
            if do is None:
                do = torch.randn_like(out)
            out.backward(do)
            for p in params:
                p.grad = None

    return measure(fn, warmup, iters)


def environment():
    import importlib.util

    env = dict(
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        python=platform.python_version(),
    )
    if importlib.util.find_spec("triton"):
        import triton

        env["triton"] = triton.__version__
    return env


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workloads", nargs="+", default=list(WORKLOADS), choices=list(WORKLOADS))
    p.add_argument("--backends", nargs="+", default=["torch", "triton"], choices=["torch", "triton"])
    p.add_argument("--dtypes", nargs="+", default=["bf16"], choices=list(DTYPES))
    p.add_argument("--dim-heads", nargs="+", type=int, default=[64])
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--modes", nargs="+", default=["fwd", "fwd_bwd"], choices=["fwd", "fwd_bwd"])
    p.add_argument("--scopes", nargs="+", default=["attention"], choices=["attention", "layer"])
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--trials", type=int, default=1, help="repeat each case to check stability")
    p.add_argument("--quick", action="store_true", help="smaller shapes")
    p.add_argument("--out", help="append JSON lines to this file")
    args = p.parse_args(argv)

    if not torch.cuda.is_available():
        sys.exit("benchmarks need a CUDA GPU")
    env = environment()
    print(json.dumps({"environment": env, "args": vars(args)}), file=sys.stderr)
    sink = open(args.out, "a") if args.out else None

    for wname in args.workloads:
        for case, desc, lead, meta in WORKLOADS[wname]("cuda", args.quick):
            for dname in args.dtypes:
                for d in args.dim_heads:
                    for mode in args.modes:
                        for scope in args.scopes:
                            for backend in args.backends:
                                for trial in range(args.trials):
                                    row = dict(
                                        workload=case,
                                        **desc,
                                        heads=args.heads,
                                        dim_head=d,
                                        dtype=dname,
                                        mode=mode,
                                        scope=scope,
                                        backend=backend,
                                        trial=trial,
                                        **env,
                                    )
                                    try:
                                        r = run_case(
                                            scope,
                                            backend,
                                            mode,
                                            lead,
                                            meta,
                                            args.heads,
                                            d,
                                            DTYPES[dname],
                                            args.warmup,
                                            args.iters,
                                        )
                                        tokens = lead[0] * lead[1]
                                        row.update(status="ok", **r, tokens_per_s=tokens / (r["median_ms"] / 1e3))
                                    except torch.cuda.OutOfMemoryError:
                                        row.update(status="oom")
                                    except RuntimeError as e:
                                        if "does not support" not in str(e):
                                            raise
                                        row.update(status="unsupported", reason=str(e))
                                    torch.cuda.empty_cache()
                                    line = json.dumps(row)
                                    print(line, flush=True)
                                    if sink:
                                        sink.write(line + "\n")
                                        sink.flush()


if __name__ == "__main__":
    main()

# Asymmetric Group Attention

[![tests](https://github.com/t3bol90/asymmetric-group-attention/actions/workflows/test.yml/badge.svg)](https://github.com/t3bol90/asymmetric-group-attention/actions/workflows/test.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-lightgrey)

An attention layer where **targets read context, but context never reads targets**. Tokens can be split into groups, and an optional clock says when each token becomes available. One masking rule covers cross-variable mixing in time series, packed examples, prefix LMs and chunk summaries. It ships a readable PyTorch backend and a fused Triton kernel (forward and backward) with identical weights, outputs and gradients.

<img src="assets/permissions.png" alt="Permission matrices for one group, packed groups, and summaries with a clock" width="100%">

**Context updates never depend on target inputs.** Red cells are the keys a query may read. **Left:** targets read their whole group, and context reads only context. **Middle:** groups packed in one row stay isolated, even when interleaved. **Right:** with `available_at`, a token reads a chunk summary only once that chunk has finished, and summaries obey the clock too.

---

## Install

```bash
pip install asymmetric-group-attention            # PyTorch backend
pip install "asymmetric-group-attention[triton]"  # plus the fused CUDA kernel
```

## Usage

```python
import torch
from asymmetric_group_attention import AsymmetricGroupAttention

attn = AsymmetricGroupAttention(dim=512, heads=8, dim_head=64)

x = torch.randn(2, 5, 512)
is_context = torch.tensor([False, False, True, True, True])

out = attn(x, is_context=is_context)  # same shape as x
```

Already have `q, k, v` of shape `(..., heads, n, dim_head)`? Use the functional form:

```python
from asymmetric_group_attention import asymmetric_group_attention

out = asymmetric_group_attention(
    q, k, v,
    is_context=is_context,        # bool (..., n), required
    group_ids=group_ids,          # int  (..., n), optional
    available_at=available_at,    # int  (..., n), optional clock
    mask=mask,                    # bool (..., n), optional padding
    backend="auto",               # "auto" | "torch" | "triton"
)
```

Query `i` may read key `j` when both are valid, they share a group, `i` is a target or `j` is context, and `available_at[j] <= available_at[i]`. Full semantics, worked examples (multivariate, packed groups, prefix LM, pooled AR) and backend details are in [`docs/semantics.md`](docs/semantics.md). Runnable versions are in [`examples/`](examples).

## Speed

<img src="assets/benchmark.png" alt="H100 speedup and memory of the Triton kernel over PyTorch" width="100%">

**The fused kernel is up to 10× faster than masked SDPA when groups are small or packed.** One H100, bf16, `dim_head = 64`, 8 heads. Bars are the median over 3 trials; whiskers span the slowest to fastest trial pairing. **Left / Middle:** Triton (red) relative to PyTorch (dotted gray line). **Right:** peak memory, PyTorch (gray, hatched) vs. Triton (red). With one long clocked group, the kernel saves memory but trains slightly slower. `backend="auto"` picks Triton only where it measured ≥ 1.2× faster. Full tables and the selection rules are in [`benchmarks/`](benchmarks/README.md).

## Development

```bash
pip install -e ".[test,triton]"
pytest                                          # CPU tests; GPU parity runs if CUDA is present
TRITON_INTERPRET=1 pytest tests/test_triton.py  # kernel logic on CPU
python assets/make_figures.py                   # regenerate the README figures
```

Contributions should pass `ruff check` and `ruff format`. Run `pip install -e ".[dev]" && pre-commit install` to check every commit automatically.

The tests check both backends against an independent FP64 oracle, plus `gradcheck`, group and role isolation, zero gradients on forbidden paths, and causality across two stacked layers.

Not yet supported: arbitrary role matrices, cross-attention with unequal lengths, dropout and KV caching.

## Acknowledgments

The variate attention rule follows [TiRex-2, Appendix C.1](https://arxiv.org/html/2607.01204v2#A3.SS1). The kernel follows the structure of [Triton's fused-attention tutorial](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html).

## Cite

```bibtex
@software{asymmetric_group_attention,
  author = {Doan, Toan},
  title  = {Asymmetric Group Attention},
  year   = {2026},
  url    = {https://github.com/t3bol90/asymmetric-group-attention}
}
```

## License

MIT

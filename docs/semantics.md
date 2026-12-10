# Semantics, examples and backends

Reference for [`asymmetric-group-attention`](../README.md).

## Who can read whom

All metadata broadcasts to `(..., n)` (the input's leading dims, then tokens; there is no head axis). It must be on the input's device. Every head uses the same permissions.

| Argument | Meaning | Default |
| --- | --- | --- |
| `is_context` | bool. True for context, False for a target. | required |
| `group_ids` | int. Equal labels in a sample share a group. The tokens of a group need not be adjacent. | one group per sample |
| `available_at` | int. The input position through which a token's representation may depend on the sequence. | no time restriction |
| `mask` | bool. True keeps a token as both a query and a source. | all valid |

Within one group, before time and padding restrictions:

| query reads source | target | context |
| --- | :---: | :---: |
| **target** | ✓ | ✓ |
| **context** | — | ✓ |

The complete rule for query `i` and key `j`:

```python
allowed = (
    valid[i]
    and valid[j]
    and group[i] == group[j]
    and (not context[i] or context[j])
    and (time is None or time[j] <= time[i])
)
```

Each query takes one softmax over all its allowed keys, with scale `dim_head ** -0.5`. Masked queries return exactly zero and receive zero gradients. A valid token can always read itself. An empty token axis raises an error. Inputs that are entirely padding are safe.

Two consequences:

- **Without a clock, targets in a group see each other fully.** For autoregressive sequences, give successive answer tokens different times. Storage order is never used as time.
- **Time checks apply to context-to-context reads too.** Without them, a later summary could reach an earlier one in layer one and leak into an earlier token in layer two.

## Examples

Each example below has a runnable script in [`examples/`](../examples) that checks its claims.

**Mix variables at each time-series patch** ([`multivariate.py`](../examples/multivariate.py), [`packed_groups.py`](../examples/packed_groups.py))

```python
x = torch.randn(2, 12, 5, 256)  # batch, patches, variables, features
out = attn(x, is_context=torch.tensor([False, False, True, True, True]))
```

Only the five variables interact. Each (batch, patch) pair is independent. To pack two series into one row, pass `group_ids=torch.tensor([7, 7, 7, 9, 9])`. The result equals two independent calls concatenated in the original order.

**Read a known prompt while generating an answer** ([`prefix_lm.py`](../examples/prefix_lm.py))

```python
x = torch.randn(2, 7, 256)  # three prompt tokens, four answer inputs
out = attn(
    x,
    is_context=torch.tensor([True] * 3 + [False] * 4),
    available_at=torch.tensor([0, 0, 0, 1, 2, 3, 4]),
)
```

The prompt mixes internally. An answer input reads the prompt and every answer input observed so far.

**Read summaries from a causal backbone** ([`pooled_ar.py`](../examples/pooled_ar.py))

```python
h = torch.randn(2, 8, 256)  # causal states h1 ... h8
memory = h.reshape(2, 2, 4, 256).mean(dim=2)  # summaries of inputs 1-4 and 5-8
x = torch.cat((memory, h), dim=1)

out = attn(
    x,
    is_context=torch.tensor([True, True] + [False] * 8),
    available_at=torch.tensor([4, 8, 1, 2, 3, 4, 5, 6, 7, 8]),
)
tokens = out[:, 2:]  # token t predicts token t + 1
```

| query | summary 1–4 | summary 5–8 |
| --- | :---: | :---: |
| tokens 1–3 | — | — |
| tokens 4–7 | ✓ | — |
| token 8 | ✓ | ✓ |

Placing the summaries before the tokens grants them no earlier access. The tests check this across two stacked layers: the full parallel run matches every incremental prefix, including both sides of each chunk boundary. The layer cannot detect wrong timestamps. A deliberately misdated summary leaks, and the tests use one as a negative control. To keep summaries fixed across layers, feed the original memory to every layer and discard its output rows. To update them, carry the output rows forward with the same times.

## Backends

| `backend` | behaviour |
| --- | --- |
| `"torch"` | Masked `scaled_dot_product_attention` with one broadcast boolean mask. Runs on any device and dtype, and never imports Triton. |
| `"triton"` | Fused kernel. Raises an actionable error if Triton is missing or the input is unsupported. |
| `"auto"` (default) | Triton only for supported workloads that a benchmark has shown to be faster. Otherwise PyTorch. Never hides kernel errors. |

The module fixes its backend at construction. The backend is not stored in the state dict.

The Triton kernel supports CUDA tensors in fp16, bf16 and fp32, with `dim_head` of 32, 64 or 128. It never materializes an `n × n` score or mask tensor. It uses an online softmax with FP32 accumulation, saves the row log-sum-exp, and runs separate dK/dV and dQ backward kernels without atomics. It follows the structure of [Triton's fused-attention tutorial](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html).

Groups are scheduled as contiguous segments, and a query tile scans only the keys of the groups it contains. With `group_ids`, tokens are stably sorted by group inside each sample. The sort, gather and inverse permutation run outside the kernel, and the benchmarks include their cost. Small samples without `group_ids` are concatenated so one tile serves many samples. Per head, work is bounded by the sum of squared group sizes, rounded up to tiles. A single large group stays quadratic.


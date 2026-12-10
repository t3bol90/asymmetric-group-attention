# Benchmarks

Measured on one NVIDIA H100 80GB HBM3 with torch 2.15.0+cu132, Triton 3.9.0 and CUDA 13.2. Each cell had 3 trials of 20 timed iterations after warmup, timed with synchronized CUDA events. The timings cover attention only, including group packing and restoration, with 8 heads. **Speedup** divides the fastest PyTorch trial by the slowest Triton trial. Memory is peak allocation above the inputs. `fwd` is inference and `fwd_bwd` is a forward plus backward pass. Raw rows are in [`results/h100.jsonl`](results/h100.jsonl), and the full table (fp16 and bf16, `dim_head` 32/64/128, interleaved layouts) is in [`h100_summary.md`](results/h100_summary.md).

bf16, `dim_head = 64`:

| workload | mode | torch ms | triton ms | speedup | torch MB | triton MB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 16384 samples × 4 variables | fwd | 3.230 | 0.327 | 9.87× | 65 | 67 |
| | fwd_bwd | 7.861 | 1.389 | 5.66× | 389 | 451 |
| 16384 samples × 16 variables | fwd | 3.184 | 0.701 | 4.54× | 268 | 266 |
| | fwd_bwd | 8.411 | 4.656 | 1.81× | 1560 | 1802 |
| 16384 samples × 32 variables | fwd | 3.230 | 1.266 | 2.55× | 560 | 533 |
| | fwd_bwd | 9.772 | 9.098 | 1.07× | 3136 | 3604 |
| 4 × 8192 tokens, packed groups of 16–128 | fwd | 4.242 | 0.739 | 5.74× | 800 | 162 |
| | fwd_bwd | 10.291 | 1.662 | 6.19× | 801 | 386 |
| 4 × 8192 tokens, packed groups of 256–2048 | fwd | 4.220 | 1.402 | 3.01× | 800 | 162 |
| | fwd_bwd | 10.333 | 3.389 | 3.05× | 801 | 386 |
| pooled AR, 2 × 8192 tokens + 256 summaries | fwd | 2.309 | 1.820 | 1.27× | 425 | 17 |
| | fwd_bwd | 5.434 | 6.004 | 0.90× | 425 | 119 |
| prefix LM, 8 × 2048 tokens, half prompt | fwd | 0.616 | 0.525 | 1.17× | 112 | 17 |
| | fwd_bwd | 1.360 | 1.741 | 0.78× | 161 | 113 |

Packed groups gain the most, because the PyTorch path scores all `n²` pairs while the kernel scans only within groups. Including the sort, interleaved group IDs take 0.86–1.21× the time of contiguous ones. Small per-sample groups are also much faster, since one kernel tile serves many samples. For one long group with a clock, the kernel saves memory but is not faster to train. At `dim_head = 128` it is 2.5–4× *slower* than PyTorch on long sequences. Those configurations still need tuning.

**What `backend="auto"` selects.** Triton is used only when the slowest Triton trial beat the fastest PyTorch trial by at least 1.2×, on sm90 (H100) in fp16 or bf16:

- packed `group_ids` with no clock and no padding mask, at any measured head size and in both modes
- no `group_ids`, clock or mask, and up to 32 tokens per sample for inference. For training the limit is 8 tokens per sample, or 16 when `dim_head ≤ 64`, or 32 when `dim_head = 32`.
- inference with a clock, no groups and no mask, at `dim_head = 32` and at least 2048 tokens

Every other case runs on PyTorch, including other GPUs, fp32, padding masks and clocks combined with groups. To add a rule, measure it with `benchmarks/benchmark.py`, summarize it with `benchmarks/summarize.py`, and extend `AUTO_RULES` in `triton_attention.py`. `backend="triton"` forces the kernel for any supported input.


## Reproduce

```bash
python benchmarks/benchmark.py --out results.jsonl
python benchmarks/summarize.py results.jsonl   # Markdown table
python assets/make_figures.py                  # README figures from results/h100.jsonl
```

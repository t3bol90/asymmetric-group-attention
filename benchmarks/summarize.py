"""Summarize benchmark JSON lines as a Markdown table (slowest Triton vs. fastest PyTorch trial).

python benchmarks/summarize.py benchmarks/results/*.jsonl
"""

import json
import sys
from collections import defaultdict


def main(paths):
    rows = [json.loads(line) for p in paths for line in open(p) if line.strip()]
    cases = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["workload"], r["dtype"], r["dim_head"], r["mode"], r["scope"])
        cases[key][r["backend"]].append(r)
    if rows:
        r = rows[0]
        print(f"GPU {r['gpu']}, torch {r['torch']}, triton {r.get('triton', '-')}, CUDA {r['cuda']}\n")
    print("| workload | dtype | dim_head | mode | torch ms | triton ms | speedup | torch MB | triton MB |")
    print("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for key in sorted(cases):
        by = cases[key]
        t = [r for r in by.get("torch", []) if r["status"] == "ok"]
        k = [r for r in by.get("triton", []) if r["status"] == "ok"]
        if not t or not k:
            status = (by.get("triton") or [{}])[0].get("status", "missing")
            print(f"| {' | '.join(map(str, key[:4]))} | - | {status} | - | - | - |")
            continue
        tm = min(r["median_ms"] for r in t)
        km = max(r["median_ms"] for r in k)
        print(
            f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {tm:.3f} | {km:.3f} | {tm / km:.2f}x "
            f"| {max(r['peak_mem_mb'] for r in t):.0f} | {max(r['peak_mem_mb'] for r in k):.0f} |"
        )


if __name__ == "__main__":
    main(sys.argv[1:])

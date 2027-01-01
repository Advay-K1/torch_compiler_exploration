"""Correctness check, then peak GPU memory of one MLP-block call, per variant and prompt length.

    python -m cuda_mlp.memory [--out results/h200/memory.json]

Reported: bytes allocated by the call above what was already resident (weights + the input x), i.e. the output
plus every temporary alive at the worst moment. torch.cuda.max_memory_allocated counts live tensors, not the
caching allocator's reserved pool, so this is the working set the call really needs.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cuda_mlp.bench import check, make_block, make_x, log  # noqa: E402
from cuda_mlp.qwen3_mlp import FusedMLPBlock  # noqa: E402

MB = 1 << 20


@torch.no_grad()
def peak_extra(fn, x):
    fn(x.clone())                          # warm-up: compile, autotune, lazily allocated scratch
    torch.cuda.synchronize()
    xi = x.clone()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    y = fn(xi)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del y, xi
    return peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "h200" / "memory.json"))
    a = ap.parse_args()
    block, src = make_block()
    log(f"weights: {src}")
    check(block)                           # correctness of every variant first (recorded with the numbers)
    variants = {
        "eager": block,
        "compile": torch.compile(block, dynamic=False),
        "custom": FusedMLPBlock.from_block(block, fold_norm=True),
        "custom_inplace": FusedMLPBlock.from_block(block, fold_norm=True, inplace=True),
        "custom_nofold": FusedMLPBlock.from_block(block, fold_norm=False),
    }
    auto = torch.compile(block, dynamic=False, mode="max-autotune-no-cudagraphs")
    res = {}
    log("\n== peak memory above weights + input, MiB")
    for S in [1024, 4096, 8192, 16384]:
        x = make_x(S)
        row = {}
        vs = dict(variants)
        if S in (4096, 8192):
            vs["autotune"] = auto
        for k, f in vs.items():
            row[k] = peak_extra(f, x) / MB
        res[S] = row
        log(f"  S={S:<6d} " + "  ".join(f"{k} {v:8.1f}" for k, v in row.items()))
    Path(a.out).write_text(json.dumps(res, indent=1))
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()

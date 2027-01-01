"""Correctness + prefill benchmarks for the Qwen3-8B MLP block on one H200.

    python -m cuda_mlp.bench check            # correctness only (~1 min)
    python -m cuda_mlp.bench all  [--out DIR] # check + timing + kernel tables + diagnostics

Variants:
    eager          mlp.MLPBlock (hand-written SiLU / RMSNorm), plain PyTorch
    compile        torch.compile(block)                              (Inductor, default mode)
    autotune       torch.compile(block, mode="max-autotune-no-cudagraphs")
    cublas_gemms   only the three matmuls via cuBLAS (torch.mm into preallocated outputs): a cuBLAS floor
    custom         custom kernels, RMSNorm weight folded into gate/up (rms_scale + gate/up + down), out of place
                   (copies x once for the residual buffer the down kernel reduce-adds into)
    custom_inplace same, updating x in place (residual stream), no copy
    custom_nofold  custom kernels with a separate RMSNorm kernel      (rmsnorm + gate/up + down)
"""
import argparse
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mlp import MLPBlock  # noqa: E402  (the user's block)
from cuda_mlp.qwen3_mlp import FusedMLPBlock, ext  # noqa: E402

HIDDEN, INTER = 4096, 12288
DEV, BF = "cuda", torch.bfloat16
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------- weights
def qwen3_dir():
    import glob
    for pat in [os.environ.get("QWEN3_DIR", ""),
                os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*"),
                "/work/hdd/bcjw/zwang33/hub/models--Qwen--Qwen3-8B/snapshots/*"]:
        hits = sorted(glob.glob(pat)) if pat else []
        if hits:
            return Path(hits[0])
    return None


def load_tensor(d, name):
    """Read one bf16 tensor from whichever safetensors shard has it (no safetensors dependency)."""
    for f in sorted(d.glob("model-*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
            if name in hdr:
                a, b = hdr[name]["data_offsets"]
                fh.seek(8 + n + a)
                buf = bytearray(fh.read(b - a))
                return torch.frombuffer(buf, dtype=torch.bfloat16).reshape(hdr[name]["shape"]).clone()
    raise KeyError(name)


def make_block(layer=0):
    block = MLPBlock().to(DEV, BF).eval()
    d = qwen3_dir()
    if d is None:
        log("!! Qwen3-8B weights not found: using random weights")
        return block, "random"
    p = f"model.layers.{layer}."
    with torch.no_grad():
        block.post_attention_layernorm.weight.copy_(load_tensor(d, p + "post_attention_layernorm.weight"))
        block.mlp.gate_proj.weight.copy_(load_tensor(d, p + "mlp.gate_proj.weight"))
        block.mlp.up_proj.weight.copy_(load_tensor(d, p + "mlp.up_proj.weight"))
        block.mlp.down_proj.weight.copy_(load_tensor(d, p + "mlp.down_proj.weight"))
    return block, f"Qwen3-8B layer {layer}"


def make_x(S, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return torch.randn(1, S, HIDDEN, device=DEV, dtype=BF, generator=g)


@torch.no_grad()
def fp32_reference(block, x):
    """The same block in FP32 (no TF32), Hugging Face semantics."""
    w = block.post_attention_layernorm.weight.float()
    xf = x.float()
    n = w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + block.post_attention_layernorm.eps))
    m = block.mlp
    g = n @ m.gate_proj.weight.float().T
    u = n @ m.up_proj.weight.float().T
    return xf + (torch.nn.functional.silu(g) * u) @ m.down_proj.weight.float().T


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


# ------------------------------------------------------------ correctness
@torch.no_grad()
def check(block):
    log("\n== correctness vs FP32 reference (rel. Frobenius error; 'mlp' = y - x, the block's own contribution)")
    fused = FusedMLPBlock.from_block(block, fold_norm=True)
    nofold = FusedMLPBlock.from_block(block, fold_norm=False)
    ok = True
    # 4096: main path; 1000: partial last row tile; 200 / 96: K-split paths; 8192: long prompt
    for S in [4096, 1000, 200, 96, 8192]:
        x = make_x(S, seed=S)
        ref = fp32_reference(block, x)
        inpl = FusedMLPBlock.from_block(block, fold_norm=True, inplace=True)
        xc = x.clone()
        y_in = inpl(xc)
        res = {"eager": block(x), "custom": fused(x), "custom_nofold": nofold(x), "custom_inplace": y_in}
        if not (torch.equal(y_in, xc) and torch.equal(x, make_x(S, seed=S))):
            ok = False
            log(f"  S={S}: in-place semantics wrong (output must alias the input; out-of-place must not modify x)  FAIL")
        line = []
        errs = {}
        for k, y in res.items():
            finite = torch.isfinite(y).all().item()
            e_y, e_m = rel(y, ref), rel(y.float() - x.float(), ref - x.float())
            errs[k] = e_m if finite else float("inf")
            line.append(f"{k} y {e_y:.2e} mlp {e_m:.2e}" + ("" if finite else " NONFINITE"))
        tol = max(1.5 * errs["eager"], 5e-3)
        bad = [k for k in ("custom", "custom_nofold", "custom_inplace") if not errs[k] <= tol]
        ok &= not bad
        log(f"  S={S:<5d} " + " | ".join(line) + ("   FAIL: " + ",".join(bad) if bad else "   ok"))
        # repeat the custom call: catches races / stale K-split counters
        y2 = fused(x)
        if not torch.equal(y2, res["custom"]):
            ok = False
            log(f"  S={S}: custom output differs between two identical calls (max {(y2.float()-res['custom'].float()).abs().max().item():.3e})  FAIL")
    log("correctness: " + ("PASS" if ok else "FAIL"))
    return ok


# ----------------------------------------------------------------- timing
def bench_ms(fn, seconds=1.0):
    """Back-to-back calls at steady clocks (the H200 is power-capped on this workload)."""
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    one = max(time.perf_counter() - t0, 1e-5)
    n = max(5, int(seconds / one))
    for _ in range(max(2, n // 3)):
        fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n


def make_variants(block, S, which):
    x = make_x(S)
    v = {}
    if "eager" in which:
        v["eager"] = lambda: block(x)
    if "compile" in which:
        c = torch.compile(block, dynamic=False)
        v["compile"] = lambda: c(x)
    if "autotune" in which:
        a = torch.compile(block, mode="max-autotune-no-cudagraphs", dynamic=False)
        v["autotune"] = lambda: a(x)
    if "cublas_gemms" in which:
        m = block.mlp
        x2 = x.view(S, HIDDEN)
        g = torch.empty(S, INTER, device=DEV, dtype=BF)
        u = torch.empty_like(g)
        y = torch.empty(S, HIDDEN, device=DEV, dtype=BF)
        wg, wu, wd = m.gate_proj.weight.T, m.up_proj.weight.T, m.down_proj.weight.T

        def gemms():
            torch.mm(x2, wg, out=g)
            torch.mm(x2, wu, out=u)
            torch.mm(g, wd, out=y)
        v["cublas_gemms"] = gemms
    if "custom" in which:
        f = FusedMLPBlock.from_block(block, fold_norm=True)
        v["custom"] = lambda: f(x)
    if "custom_nofold" in which:
        f2 = FusedMLPBlock.from_block(block, fold_norm=False)
        v["custom_nofold"] = lambda: f2(x)
    if "custom_inplace" in which:
        f3 = FusedMLPBlock.from_block(block, fold_norm=True, inplace=True)
        xs = x.clone()                  # its own residual stream: repeated calls keep adding to it
        v["custom_inplace"] = lambda: f3(xs)
    return v


@torch.no_grad()
def timing(block, seq_lens, autotune_lens, rounds=3):
    log("\n== timing: ms per block call, back-to-back, median of rounds (TFLOP/s counts the 3 GEMMs: 6*S*4096*12288)")
    names = ["eager", "compile", "autotune", "cublas_gemms", "custom", "custom_inplace", "custom_nofold"]
    results = {}
    for S in seq_lens:
        which = [n for n in names if n != "autotune" or S in autotune_lens]
        t = time.time()
        v = make_variants(block, S, which)
        for fn in v.values():       # compile / autotune / JIT before timing
            fn()
        torch.cuda.synchronize()
        log(f"  S={S}: setup+compile {time.time() - t:.0f} s")
        ms = {k: [] for k in v}
        for _ in range(rounds):
            for k, fn in v.items():
                ms[k].append(bench_ms(fn))
        fl = 6 * S * HIDDEN * INTER
        row = {}
        for k in v:
            med = sorted(ms[k])[len(ms[k]) // 2]
            row[k] = med
            spread = (max(ms[k]) - min(ms[k])) / med * 100
            log(f"    {k:14s} {med:8.3f} ms  {fl / med / 1e9:6.1f} TFLOP/s   (spread {spread:.1f}%)")
        results[S] = row
        del v
        torch._dynamo.reset()
        torch.cuda.empty_cache()
    log("\n  summary (ms):  S | " + " | ".join(names))
    for S, row in results.items():
        log(f"  {S:6d} | " + " | ".join(f"{row[n]:.3f}" if n in row else "-" for n in names))
    return results


# ---------------------------------------------------------- kernel tables
@torch.no_grad()
def kernel_tables(block, S, out_dir):
    from torch.profiler import profile, ProfilerActivity
    log(f"\n== kernels launched per block call (S={S})")
    v = make_variants(block, S, ["eager", "compile", "autotune", "custom", "custom_inplace", "custom_nofold"])
    for name, fn in v.items():
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
        path = out_dir / f"trace_{name}_S{S}.json"
        prof.export_chrome_trace(str(path))
        ev = json.loads(path.read_text())["traceEvents"]
        rows = {}
        for e in ev:
            if e.get("cat") != "kernel":
                continue
            r = rows.setdefault(e["name"], [0, 0.0, e["args"].get("grid"), e["args"].get("block"),
                                            e["args"].get("registers per thread"), e["args"].get("shared memory")])
            r[0] += 1
            r[1] += e["dur"]
        lines = [f"--- {name}",
                 f"{'calls':>5} {'avg us':>9} {'grid':>14} {'block':>13} {'regs':>4} {'smem':>6}  kernel"]
        for k, (n, us, g, b, rg, sm) in sorted(rows.items(), key=lambda kv: -kv[1][1]):
            lines.append(f"{n / 5:>5.0f} {us / n:>9.1f} {str(g):>14} {str(b):>13} {str(rg):>4} {str(sm):>6}  {k[:150]}")
        lines.append(f"launches/call {sum(r[0] for r in rows.values()) / 5:.0f}   "
                     f"GPU busy/call {sum(r[1] for r in rows.values()) / 5 / 1000:.3f} ms")
        txt = "\n".join(lines)
        (out_dir / f"kernels_{name}_S{S}.txt").write_text(txt + "\n")
        log(txt)
    del v
    torch._dynamo.reset()


# ------------------------------------------------------------ diagnostics
@torch.no_grad()
def diagnostics(block, seq_lens):
    log("\n== custom kernel cycle counters (per warpgroup, averaged): tile efficiency, time waiting on loads, epilogue")
    f = FusedMLPBlock.from_block(block, fold_norm=True)
    for S in seq_lens:
        x = make_x(S)
        for _ in range(3):
            f(x)
        _, (d1, d2, info) = f(x, diag=True)
        torch.cuda.synchronize()
        ks1, g1, ks2, g2 = info.tolist()
        rows = math.ceil(S / 128)
        for what, d, ks, g, fl in [("gate+up", d1, ks1, g1, 2 * S * HIDDEN * INTER * 2),
                                   ("down", d2, ks2, g2, 2 * S * HIDDEN * INTER)]:
            d = d.double().cpu()
            tot, wait, epi = d[:, 0].mean().item(), d[:, 1].mean().item(), d[:, 2].mean().item()
            ideal = fl / 132 / 4096                               # cycles at 4096 dense FLOP/clk/SM on all 132 SMs
            log(f"  S={S:<6d} {what:8s} split {ks} on {g:3d} SMs: avg {tot:9.0f} max {d[:, 0].max().item():9.0f} clk"
                f" | ideal {ideal:9.0f} = {100 * ideal / d[:, 0].max().item():4.1f}% of max"
                f" | load wait {100 * wait / tot:4.1f}% | epilogue {100 * epi / tot:4.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["check", "all", "timing", "kernels", "diag"])
    ap.add_argument("--out", default=str(ROOT / "results" / "h200"))
    ap.add_argument("--seq", type=int, nargs="*", default=[1024, 2048, 4096, 8192, 16384])
    ap.add_argument("--autotune-seq", type=int, nargs="*", default=[4096, 8192])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    log(f"torch {torch.__version__} cuda {torch.version.cuda} | {torch.cuda.get_device_name()} | "
        f"SMs {torch.cuda.get_device_properties(0).multi_processor_count}")
    t = time.time()
    ext()
    log(f"extension loaded in {time.time() - t:.1f} s")
    block, src = make_block()
    log(f"weights: {src}")

    ok = True
    if args.what in ("check", "all"):
        ok = check(block)
        if not ok and args.what == "all":
            log("correctness failed: skipping timing")
            sys.exit(1)
    if args.what in ("all", "timing"):
        timing(block, args.seq, args.autotune_seq)
    if args.what in ("all", "kernels"):
        kernel_tables(block, 4096, out)
    if args.what in ("all", "diag"):
        diagnostics(block, [1024, 4096, 16384])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

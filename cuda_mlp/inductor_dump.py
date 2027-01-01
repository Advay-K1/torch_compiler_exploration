"""Dump what Inductor generates for mlp.MLPBlock on this GPU (for the blog's first half).

    python -m cuda_mlp.inductor_dump default      results/h200/inductor_default
    python -m cuda_mlp.inductor_dump max-autotune-no-cudagraphs results/h200/inductor_autotune

Writes output_code.py (wrapper + Triton kernels), the FX graphs and the scheduler IR before/after fusion,
plus TORCH_LOGS output (graph_code, post_grad_graphs, fusion, autotuning) split into files.
"""
import os
import shutil
import sys
from pathlib import Path

MODE, OUT = sys.argv[1], Path(sys.argv[2]).resolve()
S = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
os.environ["TORCH_COMPILE_DEBUG"] = "1"
os.environ["TORCH_COMPILE_DEBUG_DIR"] = str(OUT / "debug")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(OUT / "cache")
os.environ["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] = "1"
os.environ["TORCH_LOGS"] = "graph_code,post_grad_graphs,fusion,autotuning"
os.environ["TORCH_LOGS_OUT"] = str(OUT / "torch_logs.txt")

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cuda_mlp.bench import make_block, make_x  # noqa: E402

block, src = make_block()
x = make_x(S)
c = torch.compile(block, mode=MODE, dynamic=False)
with torch.no_grad():
    y = c(x)
    err = (y.float() - block(x).float()).abs().max().item()
torch.cuda.synchronize()
for p in (OUT / "debug").rglob("output_code.py"):
    shutil.copy(p, OUT / "output_code.py")
for name in ["fx_graph_readable.py", "fx_graph_transformed.py", "ir_pre_fusion.txt", "ir_post_fusion.txt"]:
    for p in (OUT / "debug").rglob(name):
        shutil.copy(p, OUT / name)
print(f"{MODE}: {torch.cuda.get_device_name()} weights={src} S={S} max|compiled-eager|={err:.3e} -> {OUT}")

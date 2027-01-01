"""Custom H200 CUDA kernel for the Qwen3-8B MLP block, as a drop-in for mlp.MLPBlock.

    from cuda_mlp.qwen3_mlp import FusedMLPBlock
    fused = FusedMLPBlock.from_block(block)      # block: mlp.MLPBlock in bf16 on an H200
    y = fused(x)                                 # x: [..., 4096] bf16

The extension is JIT-built with torch.utils.cpp_extension; building needs no GPU, so run
`python -m cuda_mlp.qwen3_mlp` on a login node first and GPU jobs only load the cached build.
"""
import os
from pathlib import Path

import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
_CUDA_HOME = "/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/cuda/13.2"
_ext = None


def ext(verbose=False):
    global _ext
    if _ext is None:
        os.environ.setdefault("CUDA_HOME", _CUDA_HOME)
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"     # wgmma / setmaxnreg need sm_90a
        from torch.utils.cpp_extension import load
        build = _HERE / "build"
        build.mkdir(exist_ok=True)
        _ext = load(
            name="qwen3_mlp_prefill",
            sources=[str(_HERE / "csrc" / "mlp_prefill.cu")],
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-lineinfo", "--expt-relaxed-constexpr",
                               "-Xptxas=-v", "-Xcompiler", "-Wno-psabi"],
            extra_ldflags=["-ldl"],
            build_directory=str(build),
            verbose=verbose,
        )
    return _ext


class FusedMLPBlock(nn.Module):
    """y = x + down(silu(gate(n)) * up(n)), n = RMSNorm(x), in two (fold) or three (no fold) custom kernels.

    fold_norm=True : RMSNorm weight folded into gate/up at construction; kernels: rms_scale, gate/up, down.
    fold_norm=False: separate RMSNorm kernel writes n (HF rounding); kernels: rmsnorm, gate/up, down.
    Both variants add the residual in the down kernel's TMA store (reduce-add). inplace=True updates x
    itself and saves a copy of x per call.
    """

    def __init__(self, gate, up, down, norm_w, eps, fold_norm=True, inplace=False):
        super().__init__()
        self.eps, self.fold, self.inplace = eps, fold_norm, inplace
        if fold_norm:
            w = norm_w.float()[None, :]
            gate = (gate.float() * w).to(torch.bfloat16)
            up = (up.float() * w).to(torch.bfloat16)
        self.register_buffer("gate", gate.contiguous())
        self.register_buffer("up", up.contiguous())
        self.register_buffer("down", down.contiguous())
        self.register_buffer("norm_w", norm_w.contiguous())

    @classmethod
    @torch.no_grad()
    def from_block(cls, block, fold_norm=True, inplace=False):
        m = block.mlp
        return cls(m.gate_proj.weight, m.up_proj.weight, m.down_proj.weight,
                   block.post_attention_layernorm.weight, block.post_attention_layernorm.eps, fold_norm, inplace)

    def forward(self, x, diag=False):
        E = ext()
        x2 = x.reshape(-1, x.shape[-1]).contiguous()
        # The down kernel reduce-adds into the residual buffer: in place updates x itself (like an inference
        # engine's residual stream); otherwise it works on a copy of x.
        res = x2 if self.inplace else x2.clone()
        if self.fold:
            r = E.rms_scale(x2, self.eps)
            out = E.mlp_forward(x2, self.gate, self.up, self.down, r, res, diag)
        else:
            n = E.rmsnorm(x2, self.norm_w, self.eps)
            out = E.mlp_forward(n, self.gate, self.up, self.down, None, res, diag)
        y = out[0].view_as(x)
        return (y, out[1:]) if diag else y


if __name__ == "__main__":
    import time
    t = time.time()
    ext(verbose=True)
    print(f"built in {time.time() - t:.0f} s -> {_HERE / 'build'}")

---
title: "From `torch.compile` to a Hand-Written Hopper Kernel"
subtitle: "What Inductor launches for the Qwen3-8B MLP block, and what it takes to beat it on an H200"
date: January 2027
abstract: |
  We take the MLP block of Qwen3-8B (RMSNorm, gate and up projections, SiLU, down projection, residual) and follow it
  through the PyTorch compiler stack on one NVIDIA H200: the FX graph TorchDynamo captures, the ATen graph AOTAutograd
  produces, the kernels Inductor fuses and generates, and the Triton, PTX and SASS they compile to. Eager PyTorch
  launches 20 kernels per call; `torch.compile` launches 6 and is 1.35× faster. We then write the block as a custom
  CUDA kernel for Hopper (WGMMA, TMA, a producer-less shared-memory ring, fused SiLU, a folded RMSNorm and a residual
  added by the TMA engine) that runs in 3 launches, needs 2.7× less memory than compiled PyTorch, and is 4–8% faster
  than `torch.compile` across prefill lengths of 1K to 16K tokens, at 650–660 TFLOP/s. The last section explains why
  the GPU's 700 W power cap, not its tensor cores, sets the ceiling.
---

# Introduction

Large-language-model prefill is a matrix-multiplication problem: a long prompt is pushed through every layer at once,
so each weight matrix is multiplied by thousands of token vectors. In Qwen3-8B, 78% of the weight-matmul FLOPs of each
layer are in its MLP block. This post follows that block from a dozen lines of PyTorch all the way down to machine code, twice.

The first time, we let the compiler do the work. We look at what `torch.compile` does at each layer of its stack, what
it produces, and which GPU kernels it finally launches. The second time, we write the block ourselves as a CUDA kernel
for the H200's Hopper architecture, and go through each design decision and the measurements behind it. The structure
follows Simon Boehm's [*How to Optimize a CUDA Matmul Kernel*](https://siboehm.com/articles/22/CUDA-MMM): start from
the simple version, then add one idea at a time, each justified by a number.

All measurements are on one NVIDIA H200 (132 SMs, 141 GB HBM3e, 700 W power limit) with the real layer-0 weights of
Qwen3-8B in bf16, PyTorch 2.16 (CUDA 13.2, Triton 3.9). Times are for back-to-back calls, median of three rounds of about
a second each.

| S = 4096 tokens | ms / call | TFLOP/s | kernel launches | peak extra memory | vs eager |
|---|---:|---:|---:|---:|---:|
| eager PyTorch | 2.690 | 460 | 20 | 704 MiB | 1.00× |
| `torch.compile` (default) | 1.994 | 620 | 6 | 256 MiB | 1.35× |
| `torch.compile` (max-autotune) | 1.998 | 619 | 5 | 256 MiB | 1.35× |
| cuBLAS, the three matmuls only | 1.897 | 652 | 3 | – | 1.42× |
| **custom kernel (in place)** | **1.874** | **660** | **3** | **96 MiB** | **1.44×** |

The cuBLAS row is not a complete implementation: it runs only the three matrix multiplications, with no RMSNorm, SiLU or
residual. It is there as a yardstick for what NVIDIA's own GEMMs achieve on the same work. "Peak extra memory" is
what one call allocates on top of the weights and the input.

# The MLP block in PyTorch

Each Qwen3 decoder layer ends with a gated MLP, wrapped in a pre-norm and a residual connection. This is the whole
block, written without `F.silu` or `F.rms_norm`, as if the library did not provide them:

```python
def silu(x):
    xf = x.float()
    return (xf / (1.0 + torch.exp(-xf))).to(x.dtype)

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        mean_squared_x = (x * x).sum(dim=-1, keepdim=True) / x.shape[-1]
        x = x / torch.sqrt(mean_squared_x + self.eps)
        return self.weight * x.to(dtype)

class MLP(nn.Module):
    def __init__(self, d=4096, I=12288):
        super().__init__()
        self.up_proj   = nn.Linear(d, I, bias=False)
        self.gate_proj = nn.Linear(d, I, bias=False)
        self.down_proj = nn.Linear(I, d, bias=False)

    def forward(self, x):
        return self.down_proj(silu(self.gate_proj(x)) * self.up_proj(x))

class MLPBlock(nn.Module):
    def __init__(self, d=4096, I=12288, eps=1e-6):
        super().__init__()
        self.post_attention_layernorm = RMSNorm(d, eps)
        self.mlp = MLP(d, I)

    def forward(self, x):
        return x + self.mlp(self.post_attention_layernorm(x))
```

RMSNorm and SiLU upcast to FP32 internally and round back to bf16, the same way as the Hugging Face implementation.

## Operations and shapes

With hidden size $d = 4096$, intermediate size $I = 12288$ and a prompt of $S$ tokens, the block computes

$$
\begin{aligned}
n &= w \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_j x_j^2 + \epsilon}} && x, n \in \mathbb{R}^{S \times 4096} \\
g &= n\,W_g^\top, \quad u = n\,W_u^\top && W_g, W_u \in \mathbb{R}^{12288 \times 4096},\; g, u \in \mathbb{R}^{S \times 12288} \\
h &= \mathrm{SiLU}(g) \odot u, \quad \mathrm{SiLU}(z) = \frac{z}{1 + e^{-z}} && h \in \mathbb{R}^{S \times 12288} \\
y &= x + h\,W_d^\top && W_d \in \mathbb{R}^{4096 \times 12288},\; y \in \mathbb{R}^{S \times 4096}
\end{aligned}
$$

![Dataflow of the Qwen3-8B MLP block. Blue boxes are matrix multiplications; the other colors are the
elementwise and reduction steps, and the same colors are used for them throughout the post.](figures/block){width=100%}

`nn.Linear` stores its weight as `[out_features, in_features]`, so each projection multiplies by the transpose. All
three weight matrices have $4096 \times 12288 \approx 50.3$ M elements, or 96 MiB each in bf16, 302 MB for the block.

The work is dominated by the three matmuls: each costs $2 \cdot S \cdot 4096 \cdot 12288$ FLOPs, so the block costs

$$ \text{FLOPs} = 6 \cdot S \cdot d \cdot I \approx 302 \text{ MFLOP per token}, \qquad 1.24 \text{ TFLOP at } S = 4096. $$

RMSNorm, SiLU and the residual add are $O(S \cdot I)$: about 0.1% of the FLOPs. But they are not free, because they move
data: at $S = 4096$, $g$, $u$ and $h$ are 96 MiB each, and every elementwise kernel reads and writes them in full.

## Prefill is compute-bound

Whether a kernel is limited by the tensor cores or by memory depends on its *arithmetic intensity*, FLOPs per byte
moved to or from HBM. The weights (302 MB) have to be read at least once per call whatever $S$ is, while the FLOPs grow
with $S$. So the intensity is roughly $S$ FLOPs per byte, and the block becomes compute-bound once $S$ exceeds the
H200's ridge point of about $850 \text{ TFLOP/s} / 4.3 \text{ TB/s} \approx 200$ tokens (both numbers measured, see
below). Decoding one token at a time sits far to the left of that ridge, and prefill sits far to the right.

![Attainable throughput versus prompt length: the minimum of the measured tensor-core ceiling and the HBM ceiling for
the block's compulsory traffic. Points are the measured implementations. Every prefill length we target is
compute-bound, so a good implementation should be judged in TFLOP/s.](figures/roofline){width=80%}

The tensor-core ceiling in that plot is not the datasheet's 989 TFLOP/s. That figure assumes the boost clock of
1.83 GHz. Under sustained tensor-core load the H200 reaches its 700 W power limit and lowers its clock, and a synthetic
benchmark with all operands already in shared memory peaks at about 850 TFLOP/s. We return to power at the end,
because it turns out to be the real limit.

# Eager PyTorch: 20 kernels

Run eagerly, every PyTorch operation is its own CUDA kernel. At $S = 4096$ one call launches 20:

| kernels | avg µs | what |
|---:|---:|---|
| 3 | 515 | cuBLAS GEMMs for gate, up, down (`nvjet_sm90_tst_256x128_64x4_…`) |
| 9 | 1–140 | RMSNorm: `to(float)`, `x*x`, `sum`, `/4096`, `+eps`, `sqrt`, divide, `to(bf16)`, `*w` |
| 7 | 34–140 | SiLU and multiply: `to(float)`, `neg`, `exp`, `+1`, divide, `to(bf16)`, `*up` |
| 1 | 22 | residual add |

The three GEMMs take 1.55 ms. The other 17 kernels take 0.87 ms, more than half as long again, for 0.1% of the FLOPs.
SiLU alone writes four FP32 temporaries of $S \times 12288$ elements (192 MiB each at $S = 4096$), and each is read back
by the next kernel. In total the eager block moves about 4.1 GB through HBM per call; 2.7 GB of that is the SiLU chain.

![One call at S = 4096, kernel by kernel, taken from the PyTorch profiler. The profiler records only a few calls,
before the power limit lowers the clock, so its durations are about 15% shorter than the sustained timings in the
tables.](figures/timeline){width=100%}

# What `torch.compile` does

`torch.compile(block)` returns a module that, on its first call, captures the Python code, optimizes it, and generates
new kernels. Its stack has several layers, and each one leaves an artifact you can read. The environment variables
used to dump them here were `TORCH_LOGS="graph_code,post_grad_graphs,fusion,output_code"` and
`TORCH_COMPILE_DEBUG=1`; all of the outputs are in the repository under `results/h200/inductor_default/`.

![The `torch.compile` stack and the artifact each layer leaves behind.](figures/compile_stack){width=95%}

## TorchDynamo: from Python bytecode to an FX graph

Dynamo hooks into CPython's frame evaluation (PEP 523) and, instead of running `forward`, runs its bytecode
*symbolically*. It records every tensor operation into an FX graph and turns every Python-level fact it relied on into
a *guard*: the input is a bf16 CUDA tensor of shape `[1, 4096, 4096]`, the module's weights are these objects, and so
on. Later calls check the guards and jump straight to the compiled code. With `dynamic=False` a new sequence length
fails the guards and triggers a recompile, which is why each prompt length is compiled once before timing.

The captured graph is still at the level of the Python source, one line per operation, with the source line
attached:

```python
# File: mlp.py:19 in forward, code: mean_squared_x = (x*x).sum(dim = -1, keepdim = True) / x.shape[-1]
mul: "f32[1, 4096, 4096]" = x * x
sum_1: "f32[1, 4096, 1]" = mul.sum(dim = -1, keepdim = True)
mean_squared_x: "f32[1, 4096, 1]" = sum_1 / 4096
...
# File: mlp.py:32 in forward, code: return self.down_proj(silu(self.gate_proj(x)) * self.up_proj(x))
linear: "bf16[1, 4096, 12288]" = torch._C._nn.linear(mul_1, l_self_modules_mlp_modules_gate_proj_parameters_weight_)
```

The whole block became one graph with no graph breaks, because it contains nothing Dynamo cannot trace: no data-dependent
Python control flow, no calls into unsupported libraries.

## AOTAutograd: functionalize and decompose

AOTAutograd traces the FX graph again, this time through PyTorch's dispatcher, down to ATen and `prims` operators. Under
`torch.no_grad()` it produces a forward-only graph. On the way it *functionalizes* the graph, replacing in-place
operations and aliasing views with pure ones, and *decomposes* composite operators into simpler ones. `nn.Linear` becomes
an explicit `permute` of the weight and a 2-D `mm`; `.float()` becomes `prims.convert_element_type`:

```python
permute: "bf16[4096, 12288]" = torch.ops.aten.permute.default(arg2_1, [1, 0])
view: "bf16[4096, 4096]" = torch.ops.aten.view.default(mul_1, [4096, 4096])
mm: "bf16[4096, 12288]" = torch.ops.aten.mm.default(view, permute)
convert_element_type_4: "f32[1, 4096, 12288]" = torch.ops.prims.convert_element_type.default(view_1, torch.float32)
neg: "f32[1, 4096, 12288]" = torch.ops.aten.neg.default(convert_element_type_4)
exp: "f32[1, 4096, 12288]" = torch.ops.aten.exp.default(neg)
```

Every node now has a fixed dtype and shape, and there are no side effects: the form Inductor needs to reorder and fuse
freely. Inductor then runs its own graph passes on it (the "post-grad" graph in the logs), which for this block change
nothing of note.

## Inductor: lowering, fusion, and code generation

Inductor *lowers* each ATen node into its own loop-level IR. Elementwise ops become `Pointwise` nodes, described by an
indexing function and an inner function per element; `sum` becomes a `Reduction`; `mm` becomes an `ExternKernel`, a
call into a library, because by default Inductor leaves matrix multiplication to cuBLAS.

The *scheduler* then fuses nodes. Two nodes can share a kernel if the consumer reads the producer's output at the same
index it writes, or in a compatible way for reductions. Fusing them means the intermediate value stays in registers and
never goes to memory. The rules are greedy and based on a memory-traffic score, and they produce this:

![How the 20 ATen nodes are grouped into kernels. Each colored cell is one node, in graph order; a color is one
kernel. Left: default mode, 3 Triton kernels and 3 cuBLAS calls. Right: max-autotune, where the residual add moves into
the epilogue of a Triton matmul for `down_proj`.](figures/fusion){width=95%}

- **RMSNorm → one reduction kernel** (`triton_red_fused_..._0`). The sum of squares and the normalization fuse
  because they read the same row, which gives a two-pass loop over each row of 4096 elements.
- **SiLU and the multiply → one pointwise kernel** (`triton_poi_fused_..._1`), even though the `up` matmul sits
  between them in the graph. The scheduler does not need the graph's order, only its dependencies.
- **Residual → one pointwise kernel** (`triton_poi_fused_..._2`), which cannot fuse into the cuBLAS call before it.

*Memory planning* then assigns buffers. The SiLU kernel writes its result into the buffer of `gate_proj`'s output,
which is dead afterwards (`buf4 = reinterpret_tensor(buf2, ...); del buf2  # reuse`), and the residual add likewise
reuses the buffer of `down_proj`'s output.

Finally, *code generation* writes a Python module, `output_code.py`, with the Triton kernels as source and a `call`
function that launches everything in order. This is the entire compiled block with comments removed:

```python
def call(self, args):
    arg0_1, arg1_1, arg2_1, arg3_1, arg4_1 = args      # x, norm weight, W_gate, W_up, W_down
    buf1 = empty_strided_cuda((1, 4096, 4096), (16777216, 4096, 1), torch.bfloat16)
    triton_red_fused__to_copy_add_div_mul_sqrt_sum_0.run(arg0_1, arg1_1, buf1, 4096, 4096, stream=raw_stream0)
    buf2 = empty_strided_cuda((4096, 12288), (12288, 1), torch.bfloat16)
    extern_kernels.mm(reinterpret_tensor(buf1, (4096, 4096), (4096, 1), 0),
                      reinterpret_tensor(arg2_1, (4096, 12288), (1, 4096), 0), out=buf2)
    buf3 = empty_strided_cuda((4096, 12288), (12288, 1), torch.bfloat16)
    extern_kernels.mm(reinterpret_tensor(buf1, (4096, 4096), (4096, 1), 0),
                      reinterpret_tensor(arg3_1, (4096, 12288), (1, 4096), 0), out=buf3)
    del buf1
    buf4 = reinterpret_tensor(buf2, (1, 4096, 12288), (50331648, 12288, 1), 0); del buf2  # reuse
    triton_poi_fused__to_copy__unsafe_view_add_div_exp_mul_neg_1.run(buf4, buf3, 50331648, stream=raw_stream0)
    del buf3
    buf5 = empty_strided_cuda((4096, 4096), (4096, 1), torch.bfloat16)
    extern_kernels.mm(reinterpret_tensor(buf4, (4096, 12288), (12288, 1), 0),
                      reinterpret_tensor(arg4_1, (12288, 4096), (1, 12288), 0), out=buf5)
    del buf4
    buf6 = reinterpret_tensor(buf5, (1, 4096, 4096), (16777216, 4096, 1), 0); del buf5  # reuse
    triton_poi_fused__unsafe_view_add_2.run(buf6, arg0_1, 16777216, stream=raw_stream0)
    return (buf6, )
```

The transposes from AOTAutograd have disappeared: they are folded into strides (`(1, 4096)`), and cuBLAS is asked for
a "TN" product, so no data is moved. The generated SiLU kernel is short:

```python
@triton.jit
def triton_poi_fused__to_copy__unsafe_view_add_div_exp_mul_neg_1(in_out_ptr0, in_ptr0, xnumel, XBLOCK: tl.constexpr):
    xnumel = 50331648
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), None).to(tl.float32)     # gate
    tmp8 = tl.load(in_ptr0 + (x0), None).to(tl.float32)         # up
    tmp3 = libdevice.exp(-tmp0)
    tmp6 = tmp0 / (tmp3 + 1.0)
    tmp9 = tmp6 * tmp8
    tl.store(in_out_ptr0 + (x0), tmp9, None)
```

The FP32 intermediates that eager PyTorch wrote to memory are now registers. The kernel reads `gate` and `up` once and
writes `h` once: 302 MB in 67 µs, about 4.5 TB/s, which is as fast as HBM allows.

## Triton: from Python to SASS

`XBLOCK` is left open in the source. Inductor's pointwise autotuner compiles a few configurations, times them on the
first call, and keeps the fastest. Both candidates are in the cache: `XBLOCK=512` with 8 warps, and the winner,
`XBLOCK=1024` with 4 warps. Then each one goes through Triton's compiler:

1. **TTIR**, Triton's MLIR dialect: the kernel as operations on whole blocks, `tensor<1024xbf16>`, with no notion of
   threads. `libdevice.exp` becomes a call to `__nv_expf`.
2. **TTGIR**, the GPU dialect: every tensor gets a *layout* that maps its elements to threads. Here that is
   `#ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [4]}>`, so each of 128 threads owns
   8 consecutive bf16 values, 16 bytes. This is where memory coalescing and vector width are decided.
3. **LLVM IR** with NVVM intrinsics, then **PTX** through LLVM's NVPTX backend. Eight contiguous bf16 values per
   thread become one 128-bit load: `ld.global.v4.b32 { %r1, %r2, %r3, %r4 }, [ %rd1 + 0 ];`. The division becomes
   `div.full.f32`, a fast approximate division, and `expf` becomes a scaled `ex2.approx.ftz.f32`.
4. **SASS**, from `ptxas`, in the `.cubin` file: `LDG.E.128` for the loads, `MUFU.EX2` (the special-function
   unit's base-2 exponential) 8 times, `MUFU.RCP` for the reciprocals, and `FFMA`s for the range reduction.

```text
LDG.E.128 R8, desc[UR4][R2.64] ;        // 8 x bf16 of gate
LDG.E.128 R4, desc[UR4][R4.64] ;        // 8 x bf16 of up
...
MUFU.EX2  R23, R28 ;                    // exp(-g) as 2^(-g * log2 e), one per element
...
MUFU.RCP  R25, R16 ;                    // 1 / (1 + exp(-g))
```

The rejected 512-wide configuration had only 2 elements per thread and compiled to 32-bit `LDG.E` loads. The autotuner
found the difference empirically; nothing in the source asked for vectorization.

## What runs: 6 kernels

| kernel | avg µs | grid × block | |
|---|---:|---|---|
| `nvjet_sm90_tst_256x128_…` × 3 | 516 | 2×66 × 384 | cuBLAS, gate / up / down |
| `triton_poi_fused_..._neg_1` | 67.1 | 49152 × 128 | SiLU × up |
| `triton_red_fused_..._sum_0` | 22.0 | 4096 × 512 | RMSNorm |
| `triton_poi_fused_…_add_2` | 21.5 | 16384 × 128 | residual add |

The GPU time outside the GEMMs falls from 870 µs to 111 µs, and HBM traffic from 4.1 GB to 1.2 GB. The call is 1.35×
faster than eager at every length we measured. What is left is 93% matmul, and the matmuls are cuBLAS's.

![Compulsory HBM traffic per call at S = 4096 (each kernel reading its inputs and writing its outputs once; a GEMM's
re-reads of its operands from L2 are not counted). Compilation removes the FP32 temporaries; the custom kernel also
removes `n`, `g` and `u`.](figures/traffic){width=85%}

## max-autotune: Inductor tries to write the matmuls itself

`mode="max-autotune-no-cudagraphs"` lets Inductor replace `extern_kernels.mm` with Triton matmul *templates*, and
chooses by benchmarking every candidate during compilation. For the gate and up shapes:

```text
AUTOTUNE mm(4096x4096, 4096x12288)
  mm            0.5236 ms 100.0%
  triton_mm_41  0.5581 ms  93.8%  BLOCK_M=128, BLOCK_N=256, BLOCK_K=64, GROUP_M=8, num_stages=4, num_warps=8
  triton_mm_38  0.5992 ms  87.4%  BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, GROUP_M=8, num_stages=3, num_warps=4
  ...
SingleProcess AUTOTUNE benchmarking takes 1.1769 seconds and 1.8649 seconds precompiling for 22 choices
```

cuBLAS wins for gate and up. For `down_proj` the best Triton template reaches 95.6% of cuBLAS, but a template has an
advantage cuBLAS does not: Inductor can fuse the following pointwise op into its epilogue. The scheduler benchmarks the
fused version and accepts it ("`fusing buf5 with buf6 cause 1.000x speedup`"), and the residual add disappears into
`triton_tem_fused_..._2`: 5 kernels. It also benchmarks fusing SiLU × up into the epilogue of the gate or the up matmul,
reading the other GEMM's result from memory, and rejects both ("`1.005x slowdown`"). Even accepted, that fusion would
remove the round trip of only one of the two intermediates: removing both needs one kernel that computes both GEMMs.

The end result is a tie with default mode: 1.998 ms against 1.994 ms. Fusing the residual saved a 21 µs kernel but cost
about as much in a slower matmul. Interestingly, the tile shape Inductor settled on, 128 × 256 × 64 with 4 stages and
8 warps, is exactly the tile of the custom kernel below.

## What the compiler could not do

After compilation, 93% of the time is in three GEMMs that are as good as cuBLAS can make them. The remaining 7%, and
the 1.2 GB of traffic, come from decisions that no general-purpose graph compiler makes today:

- `gate_proj` and `up_proj` are separate GEMMs that both write `[S, 12288]` to memory, only for the next kernel to
  read them back and combine them. Fusing SiLU × up into the matmul needs *one kernel that computes both products for
  the same output tile*.
- RMSNorm writes a normalized copy of $x$ that is read only by the gate and up GEMMs.
- The residual add reads $y$ again after the GEMM wrote it.

These are the targets for a custom kernel. They are worth at most about 7%; the rest has to come from a matmul at least
as fast as cuBLAS.

# A custom kernel for Hopper

The custom implementation runs the block in three launches:

1. `rms_scale`: one FP32 scale per row, $r_i = 1/\sqrt{\tfrac{1}{d}\sum_j x_{ij}^2 + \epsilon}$. It reads $x$ once,
   takes 9 µs, and writes 16 KB.
2. **gate/up**: for each output tile, $h = \mathrm{SiLU}(r \cdot x W_g'^\top) \odot (r \cdot x W_u'^\top)$, with both
   GEMMs, the norm scale and the SiLU in one kernel. It writes only $h$.
3. **down**: $y = x + h W_d^\top$, with the residual added by the TMA engine as the tile is stored.

Both big kernels are the same template, specialized for the two phases. It targets Hopper (`sm_90a`) and is built on
features that earlier GPUs do not have. We go through it in the order the data flows.

## Hopper in one paragraph

An H200 has 132 streaming multiprocessors (SMs). Each has 228 KB of shared memory and 64K 32-bit registers, and four
tensor cores that together do 4096 bf16 FLOPs per clock. The kernel relies on four Hopper features:

- **WGMMA** (`wgmma.mma_async`): a *warpgroup*, 4 warps or 128 threads, issues one asynchronous matrix-multiply
  instruction of up to $64 \times 256 \times 16$. Its operands are read directly from shared memory through
  *descriptors*, and the accumulator lives in the registers of the 128 threads.
- **TMA**, the Tensor Memory Accelerator: a copy engine that moves a whole 2-D tile between global and shared memory
  from a single instruction issued by a single thread, with address generation, bounds handling and swizzling done in
  hardware.
- **Transaction-count barriers**: Hopper's shared-memory `mbarrier`s can count bytes, so a TMA copy can signal "these 48 KB have arrived"
  and threads can wait on that.
- **TMA reduce**: the same engine can *add* a shared-memory tile into global memory instead of overwriting it.

## Tiling: one 128 × 256 output tile per CTA step

A matmul kernel divides the output $C = A B^\top$ into tiles and gives each tile to one thread block (CTA). The CTA
walks along the shared dimension $K$ in steps, multiplying a slice of $A$'s rows by a slice of $B$'s rows and
accumulating. Its tile size sets the arithmetic intensity: every step loads $(M_t + N_t) \cdot K_t$ elements and does
$2 M_t N_t K_t$ FLOPs.

We use $M_t \times N_t \times K_t = 128 \times 256 \times 64$. One step loads a $128 \times 64$ slice of $x$ (16 KB) and
a $256 \times 64$ slice of the weight (32 KB), and does 4.2 MFLOP with them: 85 FLOPs per byte loaded into shared
memory. At 4096 FLOP/clock the tensor cores need 1024 cycles for that step, so the SM must receive 47 bytes per cycle
to keep them busy. All 132 SMs together need about 9 TB/s at the clock they actually run at. That is twice what HBM
delivers (4.3 TB/s measured) and close to what L2 does (9.1 TB/s measured), so the operands must come mostly from L2,
and the loads must be started well ahead of use.

![Tiling of the gate (or up) GEMM. One CTA computes a 128 × 256 tile of the output; for each of the 64 steps along K it
loads one slot: 128 × 64 of x and 256 × 64 of the weight. Drawn not to scale.](figures/tiling){width=80%}

Why not larger? The accumulator has to fit in registers, and with 128 × 256 FP32 values over 256 threads it already
takes 128 registers per thread (more below). A 192 × 256 tile was tried in the earlier kernel: it leaves shared memory
for only 2–3 pipeline slots, and the tensor cores starve.

At $S = 4096$ the gate/up phase has $32 \times 48 = 1536$ tiles and the down phase $32 \times 16 = 512$, about 11.6 and
3.9 tiles per SM. The kernel is *persistent*: it launches exactly 132 CTAs, one per SM, and each loops over tiles
`b, b + 132, b + 264, …`. This avoids paying a CTA's setup cost per tile, and lets the pipeline keep running from one
tile into the next.

## The pipeline: a 4-slot ring with no producer warp

A matmul is fast only if the next operands are already in shared memory when the tensor cores finish with the current
ones. A 48 KB load takes hundreds of nanoseconds to over a microsecond to arrive, so the kernel must keep several
loads in flight. Shared memory
is split into a *ring* of 4 slots of 48 KB each (192 KB in total), and the loads run up to 3 slots ahead of the math.

```cpp
constexpr int BK = 64, BN = 256, WG = 2, STAGES = 4;
constexpr int TM = WG * 64;                                     // 128 rows per tile
constexpr int A_BYTES = TM * BK * 2, B_BYTES = BN * BK * 2;     // 16 KB of x, 32 KB of weight
constexpr int SLOT = A_BYTES + B_BYTES;                         // 48 KB per ring slot
```

The usual Hopper design, as in CUTLASS, gives loading to a dedicated *producer* warpgroup and the math to *consumer*
warpgroups. This kernel has no producer. Only two things are needed to issue a load: one thread, and the knowledge
that the slot is free. So whichever warp finishes with a slot *last* issues that slot's next load:

```cpp
auto release = [&](int i) {                  // called once per warp when it is done with iteration i
    int *q = done + i % STAGES;
    if (atomicAdd(q, 1) == WG * 4 - 1) {     // the last of the 8 warps to finish with this slot...
        *q = 0;
        issue(i + STAGES);                   // ...issues the TMA loads that refill it
    }
};
auto issue = [&](int i) {                    // loads of ring iteration i: its tile, pass and k follow from i
    ...
    mbar_arrive_expect_tx(full + s, SLOT);   // this barrier completes when 48 KB have landed
    tma_load_2d(p, w, full + s, k, col);                // 256 x 64 of the weight
    tma_load_2d(p + B_BYTES, in, full + s, k, row);     // 128 x 64 of x
};
```

No registers or threads go to a producer, so all 256 threads do math. The atomic counter is in shared memory and costs
a few cycles per slot, against 1024 cycles of math per slot.

![The ring in steady state (illustrative timing). While the warpgroups run WGMMAs on slot k, the loads of slots k+1 to
k+3 are in flight. When the last warp finishes slot k, it issues the load of slot k+4 into the same buffer.](figures/pipeline){width=100%}

The number of slots was measured: with 2 slots the tensor cores were busy 55% of the time, with 3 slots 86%, and with
4 slots 98%. Four slots plus the epilogue buffers fill 224 KB of the 227 KB a CTA can use.

## The main loop: two warpgroups, one WGMMA each

The CTA's 256 threads form two warpgroups, and each owns 64 rows of the 128-row tile. For each slot, each warpgroup
issues four `m64n256k16` WGMMAs, one per 16 of the 64 values of K, reading its half of the $x$ slice and the whole
weight slice straight from shared memory:

```cpp
for (int k = 0; k < NK; ++k, ++it) {
    const int s = it % STAGES;
    mbar_wait(full + s, (it / STAGES) & 1);                       // slot s has arrived
    const uint64_t db = wgmma_desc(sm + s * SLOT);                 // weight slice, 256 x 64
    const uint64_t da = wgmma_desc(sm + s * SLOT + B_BYTES + wg * 64 * BK * 2);   // this WG's 64 rows of x
    wgmma_fence();
    for (int j = 0; j < 4; ++j)                                    // 4 x (64 x 256 x 16)
        wgmma_m64n256k16(d, da + j * 2, db + j * 2, j ? 1 : k != 0);
    wgmma_commit();
    if (k) {
        wgmma_wait<1>();                                           // the previous slot's WGMMAs are done...
        if (lane == 0) release(it - 1);                            // ...so it can be refilled
    }
}
```

`wgmma_wait<1>` waits until at most one group of WGMMAs is still running. So the tensor cores always have the current
slot's work queued while the warp releases the previous slot: issuing and computing overlap.

![Left: the 128 × 256 tile is split between the two warpgroups, 64 rows each. Right: the register budget of one thread.
The gate/up kernel uses all 255 registers the hardware allows, with no spills.](figures/registers){width=100%}

The accumulator of a $64 \times 256$ FP32 tile spread over 128 threads is 128 registers per thread. That is half the
register file before any address is computed, and it is why 256 is the widest tile a warpgroup can hold.

## Gate and up in one tile, SiLU in registers

This is the fusion the compiler could not do. The gate/up kernel computes *both* GEMMs for the same 128 × 256 output
tile, one after the other: 64 steps for `gate`, then 64 steps for `up`, using the same ring. Between the two passes
the gate accumulator is turned into $\mathrm{SiLU}(g)$, rounded to bf16, and packed two values per register:

```cpp
if (op == 0) {                                   // after the gate pass: keep silu(r * g) in registers
    for (int e = 0; e < 64; ++e) {
        const float sc = rs[e & 1];              // RMSNorm scale of this thread's row
        g[e] = pack_bf16(silu(d[2 * e] * sc), silu(d[2 * e + 1] * sc));
    }
    continue;                                    // start the up pass; the accumulator d is reused
}
```

After the up pass, the epilogue multiplies the two and writes only $h$:

![The life of one gate/up tile. The gate values never leave the SM, and neither does up.](figures/gateup){width=100%}

Keeping `g` in registers costs 64 more registers per thread, which is why the kernel ends up at exactly 255. The
alternative, parking it in shared memory, takes 64 KB, more than one ring slot, and the ring would drop to 3 slots.
An earlier version did exactly that, and it was slower.

Both passes read the same 128 rows of $x$. On the second pass those rows come from L2, because the gate pass has just
loaded them.

## A cheaper SiLU

An epilogue should be short compared with the 64 k-steps before it. In an earlier version the gate/up epilogue took
12,900 cycles against 1,800 for down. Cycle counters placed inside the kernel traced the difference to SiLU's division:
`x / (1 + exp(-x))` in CUDA C++ compiles to an IEEE-correct division, a multi-instruction sequence with a slow path.
The kernel uses the single-instruction approximations instead:

```cpp
// SiLU with single-instruction approximations (~1e-7 relative, far below bf16 precision).
__device__ __forceinline__ float silu(float v) {
    float e, r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(v * -1.44269504f));   // 2^(-v log2 e) = e^-v
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));            // 1 / (1 + e^-v)
    return v * r;
}
```

This is the same choice Triton made for its own SiLU kernel above (`MUFU.EX2`, `MUFU.RCP`). The result is rounded to bf16
immediately, so the approximation error (about $10^{-7}$ relative) is invisible. With this change the gate/up epilogue takes
4.4% of the kernel's time, and the down epilogue 1%.

## Writing the tile: swizzled shared memory and TMA stores

At the end of a tile, each thread holds 128 FP32 values spread across rows in the WGMMA's accumulator layout. The kernel
converts them to bf16, writes them into a $64 \times 64$ staging box in shared memory, and has one thread issue a TMA
store of the box to global memory. Four boxes make up the 256 columns, and they go through a two-entry buffer so that
writing the next box overlaps the store of the previous one.

Shared memory has 32 banks of 4 bytes. If every row of a tile started at bank 0, the eight threads writing the same
column of eight rows would all hit the same banks and be serialized. TMA and WGMMA both support a *128-byte swizzle*:
the 16-byte chunk $i$ of row $r$ is stored at position $i \oplus (r \bmod 8)$. The epilogue writes with the same
formula, `(i ^ (r & 7)) * 16`, so neither the writes nor the TMA reads conflict:

![Left: without swizzling, chunk i of every row sits in the same bank group. Right: with the 128-byte swizzle, the
eight rows of any column are spread over all eight bank groups.](figures/swizzle){width=85%}

The same swizzle is set in the tensor maps for the operand loads, so WGMMA reads its operands without conflicts too.

## Scheduling tiles for L2 reuse

132 CTAs work on 132 tiles at a time. Which 132 matters. In row-major order, the first wave covers about 3 rows of tiles
across all 48 column tiles, so it reads *all* of $W_g$ and $W_u$ from HBM at once. Every later wave does the same, and
the 192 MB of gate and up weights cannot stay in the 50 MB L2.

The kernel instead walks the tiles in groups of 16 row tiles, going down a column of 16 before moving right. A wave
then covers 16 token rows and about 9 weight tiles, so each weight tile read from HBM is used by 16 SMs while it is in
L2.

![Which tiles the first 132 CTAs work on, at S = 4096 (gate/up, 32 × 48 tiles). Row-major order reads every weight tile
in the first wave; grouping by 16 rows reads 9.](figures/raster){width=100%}

Measured at $S = 4096$, this cut the gate/up phase's HBM reads from 1.05 GB to 0.78 GB. Groups of 8 rows were worse
(1.06 GB): too many columns per wave.

```cpp
auto locate = [&](int t, int &row, int &col) {        // tile index -> first output row / column
    const int g = t / (args.group * COLS), in = t - g * args.group * COLS;
    const int n = min(args.group, rows - g * args.group);
    row = (g * args.group + in % n) * TM;             // down a column of `group` row tiles...
    col = in / n * BN;                                // ...then the next column
};
```

## Short prompts: K-split

At $S = 1024$ the down phase has only $8 \times 16 = 128$ tiles for 132 SMs, and at $S = 512$ only 64. The kernel can
split each tile's K loop over 2 or 4 CTAs, which write FP32 partial sums to a scratch buffer and signal a counter; the
last one adds them up and runs the epilogue. A small cost model (tile count, waves, and the measured overhead of
combining) picks the split per phase. At the lengths in this post, the model only chooses a split below about 1K tokens.

## Fusing RMSNorm: fold the weight, scale in the epilogue

RMSNorm multiplies row $i$ by a scalar $r_i$ and column $j$ by a weight $w_j$. Both commute with the matmul:

$$ n\,W^\top = \operatorname{diag}(r)\; x \,\operatorname{diag}(w)\, W^\top = \operatorname{diag}(r)\,\bigl(x\, W'^\top\bigr),
\qquad W' = W \operatorname{diag}(w). $$

So the norm weight is folded into $W_g$ and $W_u$ once, when the model is loaded ($W'_{kj} = W_{kj}\, w_j$, rounded
to bf16), and the gate/up kernel reads $x$ directly. The per-row scale $r$ comes from a 9 µs kernel and is applied to
the accumulator in the epilogue, *before* SiLU, as in the SiLU code above. The normalized tensor $n$ is never
written or read.

This is not bit-identical to the reference: Hugging Face rounds $x \cdot r$ to bf16 and then multiplies by $w$, while
the folded version rounds $W \cdot w$ once and applies $r$ in FP32. Measured against an FP32 reference, the folded
version is as accurate as the reference rounding order (see Correctness). It costs about 0.5% of gate/up throughput for the extra
multiply, and loads two floats per thread per tile.

## Fusing the residual: let the TMA engine add

The last piece is $y = x + h W_d^\top$. It took three attempts, measured with cycle counters inside the down kernel:

1. **Load $x$ in the epilogue.** Each thread reads the residual values for its 128 outputs from global memory and
   adds them before rounding. The loads are scattered in the WGMMA accumulator layout and the epilogue waits for them:
   the tensor cores' share of the down kernel's time fell from 94% to 81%.
2. **Start the accumulator at $x$.** Load the residual into the accumulator registers before the first k-step, so
   the WGMMAs add onto it. Worse still: every tile now starts with a dependent global load before its first WGMMA, and
   the pipeline stalls at the start of each tile: 57%.
3. **TMA reduce-add.** The store of each $64 \times 64$ box becomes a *reduction* into the residual tensor:

```cpp
if constexpr (V == DOWN && FUSE) tma_reduce_add_2d(&args.ybox, buf, col + c * 64, row);  // y += box
else tma_store_2d(V == DOWN ? &args.ybox : &args.hbox, buf, col + c * 64, row);          // y  = box

// ptx.h
asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%2, %3}], [%1];"
             :: "l"(map), "r"(smem_addr(src)), "r"(c0), "r"(c1) : "memory");
```

The copy engine reads the residual, adds the tile in bf16, and writes it back, asynchronously and without any thread
waiting. The epilogue's instructions are identical to the store version. Efficiency: 93.9% against 94.0% with no
residual at all. The residual is free.

![Down-kernel efficiency (the share of each tile's time that the tensor cores are busy) for the three ways of adding
the residual.](figures/residual){width=80%}

The catch is that the result lands *in* the residual tensor: $y$ overwrites $x$. An inference engine wants exactly
that, since the residual stream is updated in place layer after layer, and it is what the "in place" variant does. For
an out-of-place call the wrapper first copies $x$ to a new tensor, which costs 58 µs at $S = 4096$ (3%). The rounding
matches Hugging Face: $\mathrm{bf16}(x + \mathrm{bf16}(\text{mlp}))$.

The ablation confirms that both fusions are nearly free. At $S = 4096$:

| fused | block ms | gate/up efficiency | down efficiency |
|---|---:|---:|---:|
| neither (the earlier kernel) | 1.889 | 91.1% | 94.0% |
| residual only | 1.888 | 91.2% | 93.9% |
| norm scale only | 1.899 | 90.0% | 94.0% |
| both (shipped) | 1.901 | 90.0% | 93.9% |

Here "efficiency" is the ideal tensor-core time for a CTA's tiles divided by its measured time. It includes waiting for
loads, epilogues, and the imbalance of 11.6 tiles per SM. This table and the cycle counters were measured in their own
runs, so their absolute times differ slightly from the benchmark tables.

## The host side

The Python wrapper is small. Folding happens once in the constructor:

```python
class FusedMLPBlock(nn.Module):
    def __init__(self, gate, up, down, norm_w, eps, fold_norm=True, inplace=False):
        ...
        if fold_norm:
            w = norm_w.float()[None, :]
            gate = (gate.float() * w).to(torch.bfloat16)      # W' = W diag(w), once at load time
            up = (up.float() * w).to(torch.bfloat16)

    def forward(self, x):
        x2 = x.reshape(-1, x.shape[-1]).contiguous()
        res = x2 if self.inplace else x2.clone()              # the down kernel reduce-adds into res
        r = E.rms_scale(x2, self.eps)                         # [S] float32
        return E.mlp_forward(x2, self.gate, self.up, self.down, r, res)[0].view_as(x)
```

`mlp_forward` builds the TMA descriptors (`cuTensorMapEncodeTiled`) for $x$, the three weights, $h$ and $y$, chooses
the K-split, and launches the two phases on the current stream. The extension is JIT-compiled with
`torch.utils.cpp_extension.load` for `sm_90a`. Both kernels compile with no register spills.

# Results

## Latency and throughput

| S | eager | compile | max-autotune | cuBLAS, 3 GEMMs | custom | **custom, in place** | custom, unfused norm |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 0.699 | 0.512 | – | 0.484 | 0.481 | **0.469** | 0.488 |
| 2048 | 1.363 | 1.005 | – | 0.954 | 0.956 | **0.933** | 0.960 |
| 4096 | 2.690 | 1.994 | 1.998 | 1.897 | 1.932 | **1.874** | 1.933 |
| 8192 | 5.324 | 3.965 | 3.956 | 3.767 | 3.877 | **3.799** | 3.876 |
| 16384 | 10.643 | 7.951 | – | 7.574 | 7.664 | **7.606** | 7.683 |

Milliseconds per call. max-autotune was compiled only at 4096 and 8192, because each length takes a minute of
autotuning.

![Throughput, counting only the matmul FLOPs (6 · S · 4096 · 12288).](figures/tflops){width=85%}

![Speed-up over eager PyTorch.](figures/speedup){width=90%}

- The custom block in place is **4–8% faster than `torch.compile`** at every length, and **1.40–1.49× faster than
  eager**.
- It is **faster than cuBLAS doing only the three matmuls** by 1–3% up to $S = 4096$, while also doing the norm, SiLU
  and residual. At 8K and 16K tokens cuBLAS is ahead by 0.5–0.8%, inside the run-to-run spread of 1–2.4% for those runs.
- The out-of-place version pays for the copy of $x$, and the unfused-norm version pays for a 22 µs RMSNorm kernel.
  Both still beat `torch.compile` by 3–6%.

## Peak memory

Peak memory is measured with `torch.cuda.max_memory_allocated` around one call, after a warm-up call, and reported
above what was already allocated (the weights and the input). It counts live tensors, not the caching allocator's
reserve, so it is the working set the call really needs. All variants scale linearly with $S$:

| MiB | S = 1024 | 4096 | 8192 | 16384 |
|---|---:|---:|---:|---:|
| eager | 176 | 704 | 1408 | 2816 |
| `torch.compile` | 88 | 256 | 480 | 928 |
| max-autotune | – | 256 | 480 | – |
| custom, unfused norm | 40 | 160 | 320 | 640 |
| custom (out of place) | 32 | 128 | 256 | 512 |
| **custom (in place)** | **24** | **96** | **192** | **384** |

![Peak memory of one call above weights and input.](figures/memory){width=90%}

Each number can be accounted for from the code, tensor by tensor (sizes at $S = 4096$):

- **Eager, 704 MiB**, is reached inside `silu`. At the division, the gate output (96 MiB), its FP32 copy (192), the
  denominator $1 + e^{-g}$ (192) and the quotient (192) are all alive, together with the normalized input $n$ (32).
- **`torch.compile`, 256 MiB**: after both GEMMs, $n$ (32), $g$ (96) and $u$ (96) are alive at once, 224 MiB. The
  memory planner reuses buffers after that, so this is the peak. The remaining 32 MiB is the same at every length, so it
  is not an activation; it appears only in the compiled variants, and we did not track down which allocation it is.
- **Custom, in place, 96 MiB**: only $h$ (96 MiB) and the row scales (16 KB). $n$, $g$ and $u$ never exist, and $y$ is
  written into $x$.
- **Custom, out of place, 128 MiB**: $h$ plus the copy of $x$ that becomes $y$. The unfused-norm version adds $n$ (32).

So the in-place kernel needs 2.7× less working memory than `torch.compile` and 7.3× less than eager. During a long
prefill that memory is otherwise available to the KV cache.

## Correctness

Each variant is compared with the same block computed in FP32 (no TF32), on real weights and random inputs, at
$S$ = 96, 200, 1000, 4096 and 8192 (covering the K-split paths and a partial last tile). The error is the relative
Frobenius norm, for $y$ and for the MLP's contribution $y - x$ alone:

| S = 4096 | $y$ | $y - x$ |
|---|---:|---:|
| eager PyTorch | 1.71e-3 | 1.67e-2 |
| custom (folded norm, out of place) | 1.69e-3 | 1.66e-2 |
| custom (folded norm, in place) | 1.69e-3 | 1.66e-2 |
| custom (unfused norm) | 1.70e-3 | 1.67e-2 |

The numbers are the same to two digits at every length tested. The error of $y - x$ is dominated by the rounding of the
MLP output and of $y$ to bf16, which every implementation has to do. The folded norm is, if anything, marginally more
accurate than the reference rounding order. The test also checks that the in-place variant really updates its input,
that the out-of-place variant leaves it untouched, and that repeated calls are bitwise identical.

# Why it stops at 660 TFLOP/s

The tensor cores are busy 90–94% of each kernel's run time, and the whole call reaches 660 TFLOP/s. That is only 78%
of the 850 TFLOP/s that the same GPU reaches with operands already in shared memory. So where does the rest go?

Not into waiting. The H200 is limited by power:

![Power and SM clock during the benchmark job. Under load the GPU sits at its 700 W cap, and the clock drops from
1980 MHz to about 1470 MHz.](figures/power){width=95%}

While the benchmarks ran, the GPU drew 695 W on average against a 700 W limit, and `nvidia-smi` reported the
software power cap as the active throttle reason in 741 of 745 samples. The SM clock averaged 1468 MHz, with a maximum
of 1980 MHz.

When power is the limit, time is energy divided by 700 W, and energy is spent on arithmetic *and* on moving data.
Microbenchmarks on this GPU give about 0.82 pJ per tensor-core FLOP, about 17 J per TB moved from L2 to the SMs, and
about 79 J per TB of HBM traffic. At $S = 4096$ the block does 1.24 TFLOP (1.01 J), moves 14.5 GB from L2 into shared
memory (0.25 J), and reads about 1.3 GB from HBM (0.1 J). That is about 1.35 J, or 1.9 ms at 700 W: the time we
measure. Each byte that crosses from L2 into shared memory costs energy, and that energy comes out of the tensor cores'
clock.

This changes what "optimization" means at this point. Better scheduling cannot help: the cycles are nearly all
used. What could help is moving fewer bytes for the same FLOPs. The ideas that were tried did not pay:

- **Larger tiles** (192 × 256) need less L2 traffic per FLOP but leave room for only 2–3 ring slots, and the tensor
  cores starve.
- **Multicast** (pairs of SMs sharing one copy of each weight slice, over Hopper's thread-block clusters) would cut L2
  reads of the weights by half. In the implementation that was tried, multicast delivery saturated at 4–5 TB/s and
  throughput halved.
- **Better rasterization** already cut HBM reads by a quarter; the energy model says the rest is worth at most about 3%.

# Summary

| | eager | `torch.compile` | custom |
|---|---|---|---|
| kernels per call | 20 | 6 | 3 |
| GPU time outside matmuls (S = 4096) | 870 µs | 111 µs | 9 µs |
| compulsory HBM traffic (S = 4096) | 4.1 GB | 1.2 GB | 0.64 GB |
| peak extra memory (S = 4096) | 704 MiB | 256 MiB | 96 MiB |
| ms per call (S = 4096) | 2.690 | 1.994 | 1.874 |

`torch.compile` does most of what a person would do: it fuses every chain of elementwise ops into one kernel, runs it
at memory bandwidth, reuses buffers, and picks the fastest matmul available, either cuBLAS or its own Triton template.
For this block that is 1.35× faster than eager, for one line of code.

The remaining 4–8% needs knowledge the compiler does not use: that two GEMMs share their input and their output tile,
that a per-row scale commutes with a matmul, and that Hopper's copy engine can do an add. Getting there also required a
matmul as fast as cuBLAS, built from WGMMA, TMA and a carefully sized pipeline. And after all that, the ceiling is
set by the power supply: the last few percent are in the bytes, not in the FLOPs.

A remaining idea: launch the 9 µs row-scale kernel with programmatic dependent launch, so it overlaps the start of the
gate/up kernel. That is worth about 0.5%, the size of the measurement noise.

# Reproducing

All code and logs are in the repository.

```bash
# environment: PyTorch 2.16 (CUDA 13.2), one H100/H200, Qwen3-8B weights in the Hugging Face cache
python -m cuda_mlp.qwen3_mlp                      # JIT-build the extension (sm_90a)
python -m cuda_mlp.bench check                    # correctness vs FP32
python -m cuda_mlp.bench all --out results/h200   # timing, kernel tables, cycle counters
python -m cuda_mlp.memory                         # correctness + peak memory
python -m cuda_mlp.inductor_dump default results/h200/inductor_default 4096
python blog/figures.py && blog/build.sh           # figures, HTML and LaTeX
```

| file | contents |
|---|---|
| `mlp.py` | the PyTorch block |
| `cuda_mlp/csrc/mlp_prefill.cu` | the kernels |
| `cuda_mlp/qwen3_mlp.py` | `FusedMLPBlock` and the extension build |
| `results/h200/inductor_*/` | Inductor's graphs, IR and generated code |
| `results/h200/triton_stages_silu_mul/` | TTIR, TTGIR, LLVM IR, PTX and SASS of the SiLU kernel |

# Further reading

- Simon Boehm, [How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance](https://siboehm.com/articles/22/CUDA-MMM).
- PyTorch, [`torch.compile` documentation](https://pytorch.org/docs/stable/torch.compiler.html) and the
  [TorchInductor design posts](https://dev-discuss.pytorch.org/t/torchinductor-a-pytorch-native-compiler-with-define-by-run-ir-and-symbolic-shapes/747).
- NVIDIA, [PTX ISA: asynchronous warpgroup matrix multiply (`wgmma`)](https://docs.nvidia.com/cuda/parallel-thread-execution/)
  and the tensor copy instructions (`cp.async.bulk.tensor`, `cp.reduce.async.bulk.tensor`).
- NVIDIA, [CUTLASS](https://github.com/NVIDIA/cutlass): the Hopper warp-specialized GEMM designs.
- Tri Dao et al., FlashAttention-3, for another use of WGMMA, TMA and asynchrony on Hopper.

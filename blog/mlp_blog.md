---
title: "From `torch.compile` to a Hand-Written Hopper Kernel"
subtitle: "What Inductor launches for the Qwen3-8B MLP block, and what it takes to beat it on an H200"
date: January 2027
---

# Introduction

When a language model processes a long prompt (the *prefill*), every layer sees thousands of tokens at once, and almost
all of the work turns into big matrix multiplications. In Qwen3-8B most of that work sits in one place: the MLP block at
the end of each layer, which accounts for 78% of the layer's weight-matmul FLOPs. So if you want prefill to be fast,
this is the block to care about.

In this post I'll take that block, written as a dozen lines of PyTorch, and follow it all the way down to GPU machine
code. Twice, actually. The first time I let `torch.compile` do the work, and open up each layer of the compiler to see
what it produces and which kernels it finally launches. The second time I write the block myself as a CUDA kernel
for the H200, adding one idea at a time and measuring each one, in the spirit of Simon Boehm's excellent
[matmul worklog](https://siboehm.com/articles/22/CUDA-MMM).

Here's where I end up, at a prompt length of 4096 tokens:

| S = 4096 tokens | ms / call | TFLOP/s | launches | extra memory | vs eager |
|---|---:|---:|---:|---:|---:|
| eager PyTorch | 2.690 | 460 | 20 | 704 MiB | 1.00× |
| `torch.compile` | 1.994 | 620 | 6 | 256 MiB | 1.35× |
| max-autotune | 1.998 | 619 | 5 | 256 MiB | 1.35× |
| cuBLAS, 3 matmuls only | 1.897 | 652 | 3 | – | 1.42× |
| **custom kernel (in place)** | **1.874** | **660** | **3** | **96 MiB** | **1.44×** |

Two things jump out. `torch.compile` gets most of the way there, 1.35× over eager for one line of code. And the last
stretch is small but real: the custom kernel is another 6% faster and needs 2.7× less memory. It even beats cuBLAS
running just the three matmuls, which is a little unfair to cuBLAS, since that row skips the RMSNorm, the SiLU and the
residual entirely. I include it as a yardstick for what NVIDIA's own GEMMs do with the same FLOPs.

All numbers are from one NVIDIA H200 (132 SMs, 141 GB of HBM3e, a 700 W power limit) running the real layer-0 weights of
Qwen3-8B in bf16, with PyTorch 2.16, CUDA 13.2 and Triton 3.9. Times are for back-to-back calls, taking the median of
three rounds of about a second each.[^noise]

[^noise]: Run-to-run spread was 0.1–0.9% for most variants and up to 2.4% for a few. Differences of 1% between two
    rows should be read as "about the same".

# The block I'm optimizing

Here is the whole block. I wrote SiLU and RMSNorm by hand, pretending the library doesn't have them, which also keeps
every operation visible to the compiler:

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

Both helpers upcast to FP32 internally and round back to bf16, just like the Hugging Face implementation, so my
numerics match what people actually run.

## What it computes

With hidden size $d = 4096$, intermediate size $I = 12288$ and a prompt of $S$ tokens, the block does four things:

$$
\begin{aligned}
n &= w \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_j x_j^2 + \epsilon}} && x, n \in \mathbb{R}^{S \times 4096} \\
g &= n\,W_g^\top, \quad u = n\,W_u^\top && W_g, W_u \in \mathbb{R}^{12288 \times 4096},\; g, u \in \mathbb{R}^{S \times 12288} \\
h &= \mathrm{SiLU}(g) \odot u, \quad \mathrm{SiLU}(z) = \frac{z}{1 + e^{-z}} && h \in \mathbb{R}^{S \times 12288} \\
y &= x + h\,W_d^\top && W_d \in \mathbb{R}^{4096 \times 12288},\; y \in \mathbb{R}^{S \times 4096}
\end{aligned}
$$

Or, as a picture:

![Dataflow of the MLP block.](figures/block){width=100%}

I'll keep these colors for the rest of the post: blue for matmuls, orange for RMSNorm, green for SiLU, yellow for the
residual. (`nn.Linear` stores its weight as `[out_features, in_features]`, which is why every projection multiplies by a
transpose.) Each of the three weight matrices holds $4096 \times 12288 \approx 50$ M values, so that's 96 MiB each in
bf16 and 302 MB for the block.

How much work is this? Each matmul costs $2 \cdot S \cdot 4096 \cdot 12288$ FLOPs, so the block costs

$$ \text{FLOPs} = 6 \cdot S \cdot d \cdot I \approx 302 \text{ MFLOP per token}, \qquad 1.24 \text{ TFLOP at } S = 4096. $$

RMSNorm, SiLU and the residual add barely register on that scale, about 0.1% of the FLOPs. But keep an eye on them
anyway. They don't compute much, but they *move* a lot: at $S = 4096$, $g$, $u$ and $h$ are 96 MiB each, and every
elementwise kernel has to read and write them in full. That will matter more than you'd expect.

## Prefill is compute-bound

Before optimizing anything, it's worth asking what the speed limit is. Is this block limited by the tensor cores or by
memory bandwidth?

The weights have to come in from HBM at least once per call no matter how long the prompt is, while the FLOPs grow with
$S$. That makes the arithmetic intensity roughly $S$ FLOPs per byte. The H200's ridge point, where compute starts to
dominate, is at about $850 \text{ TFLOP/s} / 4.3 \text{ TB/s} \approx 200$ tokens. Decoding one token at a time lives
far to the left of that point. Prefill lives far to the right:

![Attainable throughput versus prompt length, with my measured implementations.](figures/roofline){width=80%}

So for every prompt length I care about, the question is simply how close I get to peak TFLOP/s. I'll come
back to the roofline in the results, kernel by kernel, to answer exactly that.

You might have noticed that the ceiling in that plot is 850 TFLOP/s rather than the datasheet's 989. That's not a typo.
The datasheet number assumes a 1.83 GHz clock, but under sustained tensor-core load the H200 hits its 700 W power limit
and slows down. Even a synthetic benchmark with all operands already sitting in shared memory tops out around
850 TFLOP/s. Hold on to that thought, because power comes back at the end, and it turns out to be the real ceiling.

# Eager PyTorch: twenty kernels for four lines

Let's start with the baseline. In eager mode, every PyTorch operation becomes its own CUDA kernel, so one call at
$S = 4096$ launches 20 of them:

| kernels | avg µs | what |
|---:|---:|---|
| 3 | 515 | cuBLAS GEMMs for gate, up, down |
| 9 | 1–140 | RMSNorm: `to(float)`, `x*x`, `sum`, `/4096`, `+eps`, `sqrt`, divide, `to(bf16)`, `*w` |
| 7 | 34–140 | SiLU and multiply: `to(float)`, `neg`, `exp`, `+1`, divide, `to(bf16)`, `*up` |
| 1 | 22 | residual add |

The three GEMMs (cuBLAS's `nvjet_sm90` kernels) take 1.55 ms, which is fine. The other 17 kernels take another 0.87 ms for 0.1% of the FLOPs, which is
not. The culprit is mostly SiLU: every step of it writes an FP32 tensor of $S \times 12288$ values (192 MiB each) that
the next kernel reads right back. All told, one eager call pushes about 4.1 GB through HBM, and 2.7 GB of that is the
SiLU chain. Here's what one call looks like on the GPU:

![One call at S = 4096, kernel by kernel.](figures/timeline){width=100%}

The orange and green slivers in the eager row are all those little elementwise kernels, and together they take up a
third of the call. The compiled rows squeeze them down to almost nothing. Let's see how.

(One caveat about these
timelines: the profiler captures only a few calls, which is too short for the power limit to pull the clock down, so
the kernels in them run about 15% faster than in the sustained benchmarks.)

# Peeling back `torch.compile`

`torch.compile(block)` doesn't do anything when you call it. It returns a wrapper, and on the first real call that wrapper
captures your Python code, optimizes it, and generates brand-new kernels. There are several layers involved, and the nice
thing is that every one of them leaves behind an artifact you can read:

![The `torch.compile` stack and what each layer leaves behind.](figures/compile_stack){width=95%}

To dump all of these I set `TORCH_LOGS="graph_code,post_grad_graphs,fusion,output_code"` and `TORCH_COMPILE_DEBUG=1`.
Everything below is copied from those dumps, which live in the repo under `results/h200/inductor_default/`.

## Dynamo: catching the graph

The first layer, TorchDynamo, hooks into CPython's frame evaluation (via PEP 523). Instead of letting Python run
`forward`, it runs the bytecode *symbolically*, writing every tensor operation into an FX graph as it goes. Whenever it
relies on a Python-level fact, such as "the input is a bf16 CUDA tensor of shape `[1, 4096, 4096]`", it records a
*guard*. On later calls, if all the guards pass, it skips straight to the compiled code. If one fails, it recompiles.
(This is why, with `dynamic=False`, every new sequence length triggers a fresh compile, and why I warm up each length
before timing it.)

At this stage the graph still looks a lot like my source, one line per operation, with the source line attached:

```python
# File: mlp.py:19 in forward, code: mean_squared_x = (x*x).sum(dim = -1, keepdim = True) / x.shape[-1]
mul: "f32[1, 4096, 4096]" = x * x
sum_1: "f32[1, 4096, 1]" = mul.sum(dim = -1, keepdim = True)
mean_squared_x: "f32[1, 4096, 1]" = sum_1 / 4096
...
# File: mlp.py:32 in forward, code: return self.down_proj(silu(self.gate_proj(x)) * self.up_proj(x))
linear: "bf16[1, 4096, 12288]" = torch._C._nn.linear(mul_1, l_self_modules_mlp_modules_gate_proj_parameters_weight_)
```

Good news: the whole block came out as a single graph with no graph breaks. There's no data-dependent control flow and
no call into a library Dynamo can't trace, so it got everything.

## AOTAutograd: making the graph boring (in a good way)

Next, AOTAutograd traces that graph again, this time through PyTorch's dispatcher, all the way down to ATen and `prims`
operators. Since the block runs under `torch.no_grad()`, there's only a forward graph. Along the way two important things happen.
It *functionalizes* the graph, replacing in-place operations and aliasing views with pure ones. And it *decomposes*
composite operators into simpler pieces. `nn.Linear` turns into a `permute` of the weight plus a plain 2-D `mm`, and
`.float()` turns into `prims.convert_element_type`:

```python
permute: "bf16[4096, 12288]" = torch.ops.aten.permute.default(arg2_1, [1, 0])
view: "bf16[4096, 4096]" = torch.ops.aten.view.default(mul_1, [4096, 4096])
mm: "bf16[4096, 12288]" = torch.ops.aten.mm.default(view, permute)
convert_element_type_4: "f32[1, 4096, 12288]" = torch.ops.prims.convert_element_type.default(view_1, torch.float32)
neg: "f32[1, 4096, 12288]" = torch.ops.aten.neg.default(convert_element_type_4)
exp: "f32[1, 4096, 12288]" = torch.ops.aten.exp.default(neg)
```

The result is a deliberately boring graph: every node has a fixed dtype and shape, and nothing has side effects. That's
exactly what the next layer needs in order to reorder and fuse freely. (Inductor also runs a few graph passes of its own
here, the "post-grad" graph in the logs, but for this block they don't change anything interesting.)

## Inductor: where the fusion happens

Inductor is where the real decisions get made. First it *lowers* every ATen node into its own loop-level IR.
Elementwise ops become `Pointwise` nodes (an indexing function plus a little function per element), `sum` becomes a
`Reduction`, and `mm` becomes an `ExternKernel`, which is a polite way of saying "call cuBLAS". By default, Inductor
doesn't try to write matmuls itself.

Then the *scheduler* decides what to fuse. Two nodes can share a kernel when the consumer reads the producer's output at
the same index the producer writes it (or in a compatible way, for reductions). Fusing them means the intermediate
value stays in registers and never touches memory. The scheduler is greedy and scores candidates by how much memory
traffic they save, and for my block it lands here:

![How the 20 ATen nodes end up in kernels. Each color is one kernel.](figures/fusion){width=95%}

The left column is the ATen graph in order. The middle column shows default mode, with three Triton kernels and three
cuBLAS calls:

- **All of RMSNorm becomes one reduction kernel** (`triton_red_fused_..._0`). The sum of squares and the normalization
  read the same row, so they fuse into a two-pass loop over each row's 4096 elements.
- **SiLU and the multiply become one pointwise kernel** (`triton_poi_fused_..._1`). Notice that this works even though
  the `up` matmul sits *between* them in the graph. The scheduler only cares about dependencies, not the order I wrote
  things in.
- **The residual add gets its own pointwise kernel** (`triton_poi_fused_..._2`), since there's no way to fuse it into
  the cuBLAS call before it.

Next comes *memory planning*. Once the SiLU kernel has read the output of `gate_proj`, that buffer is dead, so Inductor
reuses it for the SiLU result. You can see it right there in the generated code:
`buf4 = reinterpret_tensor(buf2, ...); del buf2  # reuse`. The residual add pulls the same trick with `down_proj`'s
output.

Finally, *code generation* writes out a Python module, `output_code.py`, containing the Triton kernels as source code
and a `call` function that launches everything in order. Here is the entire compiled block, minus comments:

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

Notice that the transposes from AOTAutograd are gone. They've been folded into strides (that `(1, 4096)`), so no data
ever moves; cuBLAS just reads the weight in the other order. And the generated SiLU kernel is refreshingly short:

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

All those FP32 temporaries that eager mode wrote to memory are now just registers. The kernel reads `gate` and `up`
once and writes `h` once, which is 302 MB in 67 µs, or about 4.5 TB/s. That's HBM running flat out, so there's nothing
left to gain here.

## Triton: all the way down to SASS

You might have noticed that `XBLOCK` isn't pinned down in the source. That's on purpose. Inductor's pointwise autotuner
compiles a few configurations, times them on the first call, and keeps the winner. I found both candidates in the
cache: `XBLOCK=512` with 8 warps, and the one that won, `XBLOCK=1024` with 4 warps. Each went through Triton's own
compiler pipeline:

1. **TTIR**, Triton's MLIR dialect. Here the kernel is written as operations on whole blocks (`tensor<1024xbf16>`),
   with no notion of threads yet. `libdevice.exp` becomes a call to `__nv_expf`.
2. **TTGIR**, the GPU dialect, which is where threads show up. Every tensor gets a *layout* that says which thread owns
   which elements. Ours is `#ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [4]}>`, so each
   of the 128 threads owns 8 consecutive bf16 values, or 16 bytes. Coalescing and vector width are decided right here.
3. **LLVM IR**, and then **PTX** through LLVM's NVPTX backend. Those 8 contiguous values per thread turn into a single
   128-bit load, `ld.global.v4.b32 { %r1, %r2, %r3, %r4 }, [ %rd1 + 0 ];`. The division becomes `div.full.f32`, a fast
   approximate divide, and `expf` becomes a scaled `ex2.approx.ftz.f32`.
4. **SASS**, produced by `ptxas` and stored in the `.cubin`. This is the actual machine code: two `LDG.E.128` loads,
   eight `MUFU.EX2` instructions (the special-function unit's base-2 exponential), eight `MUFU.RCP` reciprocals, and a
   handful of `FFMA`s for range reduction:

```text
LDG.E.128 R8, desc[UR4][R2.64] ;        // 8 x bf16 of gate
LDG.E.128 R4, desc[UR4][R4.64] ;        // 8 x bf16 of up
...
MUFU.EX2  R23, R28 ;                    // exp(-g) as 2^(-g * log2 e), one per element
...
MUFU.RCP  R25, R16 ;                    // 1 / (1 + exp(-g))
```

What about the losing configuration? With only 2 elements per thread, it compiled to 32-bit `LDG.E` loads instead.
Nobody asked for vectorization anywhere; the autotuner simply found the faster option by trying both.

## The result: six kernels

Here's what actually runs on the GPU for one compiled call:

| kernel | avg µs | grid × block | |
|---|---:|---|---|
| `nvjet_sm90_…` × 3 | 516 | 2×66 × 384 | cuBLAS, gate / up / down |
| `triton_poi_fused_..._neg_1` | 67.1 | 49152 × 128 | SiLU × up |
| `triton_red_fused_..._sum_0` | 22.0 | 4096 × 512 | RMSNorm |
| `triton_poi_fused_…_add_2` | 21.5 | 16384 × 128 | residual add |

The time spent outside the GEMMs drops from 870 µs to 111 µs, and HBM traffic falls from 4.1 GB to 1.2 GB. That's how
`torch.compile` gets 1.35× over eager at every prompt length I tried. It's worth pausing on what's left, though: 93%
of the time is now matmul, and those matmuls are cuBLAS.

![Compulsory HBM traffic per call at S = 4096.](figures/traffic){width=85%}

This plot counts the bytes each kernel must read and write at a minimum (GEMM operand re-reads from L2 aren't counted).
Compilation wipes out the FP32 temporaries. My custom kernel, as you'll see, also gets rid of $n$, $g$ and $u$.

## Can max-autotune beat cuBLAS?

With `mode="max-autotune-no-cudagraphs"`, Inductor is allowed to replace those `extern_kernels.mm` calls with its own
Triton matmul *templates*, picking whichever candidate benchmarks fastest during compilation. So does it win? Here's
what it measured for the gate and up shapes:

```text
AUTOTUNE mm(4096x4096, 4096x12288)
  mm            0.5236 ms 100.0%
  triton_mm_41  0.5581 ms  93.8%  BLOCK_M=128, BLOCK_N=256, BLOCK_K=64, GROUP_M=8, num_stages=4, num_warps=8
  triton_mm_38  0.5992 ms  87.4%  BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, GROUP_M=8, num_stages=3, num_warps=4
  ...
SingleProcess AUTOTUNE benchmarking takes 1.1769 seconds and 1.8649 seconds precompiling for 22 choices
```

Nope, cuBLAS keeps gate and up. But `down_proj` gets interesting. The best Triton template there reaches 95.6% of
cuBLAS, and a template has one trick cuBLAS doesn't: Inductor can fuse the *next* pointwise op into its epilogue. The
scheduler benchmarks the fused version, finds it's a wash ("`fusing buf5 with buf6 cause 1.000x speedup`"), and takes
it. So the residual add disappears into `triton_tem_fused_..._2`, and I'm down to 5 kernels.

It also tries fusing SiLU × up into the epilogue of the gate or the up matmul, reading the other GEMM's output from
memory, and turns both down ("`1.005x slowdown`"). Even if that had worked, it would only have saved the round trip of
one of the two intermediates. To save both, you need a single kernel that computes both GEMMs, and that isn't something
a one-GEMM template can express.

In the end, max-autotune ties default mode, 1.998 ms against 1.994 ms. It saved a 21 µs kernel and paid about the same
for a slightly slower matmul. One fun detail: the tile shape Inductor settled on, 128 × 256 × 64 with 4 stages and
8 warps, is exactly the tile my custom kernel uses. Great minds, apparently.

## What's left on the table

So after compilation, 93% of the time is spent in three GEMMs that are as good as cuBLAS makes them. The remaining 7%,
and that 1.2 GB of traffic, come from things no general-purpose graph compiler does today:

- `gate_proj` and `up_proj` are separate GEMMs that each write `[S, 12288]` to memory, only for the next kernel to read
  both back and combine them. Fusing SiLU × up into the matmul needs *one kernel that computes both products for the
  same output tile*.
- RMSNorm writes out a normalized copy of $x$ that nothing but the gate and up GEMMs ever reads.
- The residual add reads $y$ back in right after the GEMM wrote it.

Those are my targets. Be honest with yourself about the size of the prize, though: together they're worth about 7%.
Everything else has to come from writing a matmul that's at least as fast as cuBLAS, which is the hard part.

# Writing my own kernel

My version runs the block in three launches instead of six:

1. **`rms_scale`** computes one FP32 scale per row, $r_i = 1/\sqrt{\tfrac{1}{d}\sum_j x_{ij}^2 + \epsilon}$. It reads
   $x$ once, writes 16 KB, and takes 9 µs.
2. **gate/up** computes $h = \mathrm{SiLU}(r \cdot x W_g'^\top) \odot (r \cdot x W_u'^\top)$ for each output tile,
   with both GEMMs, the norm scale and the SiLU all in one kernel. The only thing it writes is $h$.
3. **down** computes $y = x + h W_d^\top$, and lets the TMA engine add the residual while it stores the tile.

(The primes on $W_g'$ and $W_u'$ are a hint about where the RMSNorm weight went. I'll get to that.)

Both big kernels come from the same template, specialized for the two phases. The template builds on the matmul kernel
from an earlier worklog of mine, which already beat cuBLAS on the bare MLP; here I extend it to the whole block. It
only runs on Hopper (`sm_90a`), because it leans on hardware that older GPUs don't have. I'll walk through it in the
order the data flows.

## A quick tour of Hopper

An H200 has 132 streaming multiprocessors (SMs). Each one has 228 KB of shared memory, 64K 32-bit registers, and four
tensor cores that together do 4096 bf16 FLOPs per clock. Four Hopper features matter here:

- **WGMMA** (`wgmma.mma_async`). A *warpgroup* of 4 warps (128 threads) issues a single asynchronous matrix-multiply
  instruction as large as $64 \times 256 \times 16$. It reads its operands straight out of shared memory through
  *descriptors*, and keeps the accumulator in the registers of the 128 threads.
- **TMA**, the Tensor Memory Accelerator. This is a copy engine: one thread issues one instruction, and a whole 2-D tile
  moves between global and shared memory. Address generation, bounds checks and swizzling all happen in hardware.
- **Transaction-count barriers.** Hopper's shared-memory `mbarrier`s can count bytes, so a TMA copy can announce
  "these 48 KB have arrived" and threads can simply wait for that.
- **TMA reduce.** The same copy engine can *add* a shared-memory tile into global memory instead of overwriting it.
  This one will save me later.

## Tiling: one 128 × 256 tile at a time

Like every fast matmul, I split the output $C = A B^\top$ into tiles and give each tile to one thread block (a CTA).
The CTA walks along the shared dimension $K$ in steps, multiplying a slice of $A$'s rows by a slice of $B$'s rows and
adding the result into its accumulator. How big should a tile be? Bigger is better for arithmetic intensity, since each
step loads $(M_t + N_t) \cdot K_t$ elements and does $2 M_t N_t K_t$ FLOPs with them.

I use $M_t \times N_t \times K_t = 128 \times 256 \times 64$. Each step loads a $128 \times 64$ slice of $x$ (16 KB) and
a $256 \times 64$ slice of the weight (32 KB), then does 4.2 MFLOP with them. That's 85 FLOPs per byte. Let's do the
napkin math on whether that's enough. At 4096 FLOP/clock, the tensor cores chew through one step in 1024 cycles, so the
SM has to receive 47 bytes every cycle just to keep up. Across all 132 SMs, at the clock they actually run at, that's
about 9 TB/s. HBM only delivers 4.3 TB/s (I measured it), and L2 delivers 9.1 TB/s, so the operands had better come
mostly from L2, and I'd better start loading them well before I need them. Both of those will shape the design.

![Tiling of the gate (or up) GEMM, not to scale.](figures/tiling){width=80%}

The orange strips are one *ring slot*: everything one k-step needs. The blue tile in $C$ collects 64 of those steps.

Why not an even bigger tile? Registers. With 128 × 256 FP32 values spread over 256 threads, the accumulator alone
already takes 128 registers per thread (more on that below). I did try 192 × 256 in the earlier kernel, and it left
shared memory for only 2–3 pipeline slots. The tensor cores starved.

At $S = 4096$ the gate/up phase has $32 \times 48 = 1536$ tiles, and the down phase has $32 \times 16 = 512$. That's
about 11.6 and 3.9 tiles per SM. The kernel is *persistent*: I launch exactly 132 CTAs, one per SM, and each one
loops over tiles `b, b + 132, b + 264, …`. That way I pay each CTA's setup cost only once, and the pipeline can keep
flowing from one tile straight into the next.

## Feeding the tensor cores: a ring without a producer

A matmul is only fast if the next operands are already sitting in shared memory when the tensor cores finish the current
ones. A 48 KB load can take anywhere from hundreds of nanoseconds to over a microsecond to arrive, so I need several
loads in flight at all times. I split shared memory into a *ring* of 4 slots, 48 KB each (192 KB total), and let the
loads run up to 3 slots ahead of the math:

```cpp
constexpr int BK = 64, BN = 256, WG = 2, STAGES = 4;
constexpr int TM = WG * 64;                                     // 128 rows per tile
constexpr int A_BYTES = TM * BK * 2, B_BYTES = BN * BK * 2;     // 16 KB of x, 32 KB of weight
constexpr int SLOT = A_BYTES + B_BYTES;                         // 48 KB per ring slot
```

Who issues the loads? The standard Hopper answer (used in CUTLASS, for example) is a dedicated *producer* warpgroup
that does nothing but load, feeding *consumer* warpgroups that do the math. I don't have a producer at all. When you
think about it, issuing a TMA load takes just two things: one thread, and the knowledge that the slot is free. So
whichever warp finishes with a slot *last* issues that slot's next load:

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

No threads or registers are spent on a producer, so all 256 threads do math. The cost is one shared-memory atomic per
warp per slot, a few cycles against the 1024 cycles of math in each slot. In steady state it looks like this:

![The ring in steady state (timing is illustrative).](figures/pipeline){width=100%}

While both warpgroups work on slot $k$, the loads for slots $k+1$ through $k+3$ are in flight. As soon as the last warp
is done with slot $k$, it refills that buffer with slot $k+4$.

How many slots do I need? I measured it. With 2 slots the tensor cores were busy 55% of the time. With 3 slots, 86%.
With 4 slots, 98%. Four it is, and four slots plus the epilogue buffers use up 224 KB of the 227 KB a CTA can get. So
there's no room for a fifth anyway.

## The main loop

Each CTA's 256 threads form two warpgroups, and each warpgroup owns 64 rows of the 128-row tile. For every slot, each
warpgroup fires off four `m64n256k16` WGMMAs, one per 16 values of $K$. They read that warpgroup's half of the $x$ slice
and the whole weight slice directly from shared memory:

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

The key line is `wgmma_wait<1>`. It waits until at most *one* group of WGMMAs is still running, rather than zero. So
while a warp releases the previous slot, the tensor cores already have the current slot's work queued up, and issuing
overlaps with computing.

![The tile split between the two warpgroups (left), and one thread's register budget (right).](figures/registers){width=100%}

Here's the register math. A $64 \times 256$ FP32 accumulator spread over 128 threads is 128 registers per thread. That's
half the register file gone before I've computed a single address, and it's why 256 columns is as wide as a warpgroup
can go. The gate/up kernel ends up at exactly 255 registers per thread, the hardware maximum, with no spills. The
next section explains where the other 64 went.

## Fusing gate and up into one tile

This is the fusion the compiler couldn't do. My gate/up kernel computes *both* GEMMs for the same 128 × 256 output tile,
one after the other: 64 k-steps for `gate`, then 64 k-steps for `up`, all through the same ring. In between, I turn the
gate accumulator into $\mathrm{SiLU}(g)$, round it to bf16, and pack two values into each register:

```cpp
if (op == 0) {                                   // after the gate pass: keep silu(r * g) in registers
    for (int e = 0; e < 64; ++e) {
        const float sc = rs[e & 1];              // RMSNorm scale of this thread's row
        g[e] = pack_bf16(silu(d[2 * e] * sc), silu(d[2 * e + 1] * sc));
    }
    continue;                                    // start the up pass; the accumulator d is reused
}
```

After the up pass, the epilogue multiplies the two and writes out $h$, and that's the only thing that leaves the SM:

![The life of one gate/up tile.](figures/gateup){width=100%}

Those packed gate values are where the extra 64 registers per thread went. Couldn't I park them in shared memory
instead? I could, and an earlier version did exactly that. But it takes 64 KB, more than a whole ring slot, so the ring
drops to 3 slots, and it turned out slower. Registers it is.

There's a nice bonus, too. Both passes read the same 128 rows of $x$, so on the up pass those rows come straight out of
L2, because the gate pass just loaded them.

## SiLU, the cheap way

An epilogue should be quick next to the 64 k-steps before it. In an earlier version, though, the gate/up epilogue took
12,900 cycles while the down epilogue took 1,800. That's a big gap for what should be a few multiplies. I put cycle
counters inside the kernel and traced it to SiLU's division. It turns out that `x / (1 + exp(-x))` in CUDA C++ compiles
to an IEEE-correct division, which is a multi-instruction sequence with a slow path. So I swapped in the
single-instruction approximations:

```cpp
// SiLU with single-instruction approximations (~1e-7 relative, far below bf16 precision).
__device__ __forceinline__ float silu(float v) {
    float e, r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(v * -1.44269504f));   // 2^(-v log2 e) = e^-v
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));            // 1 / (1 + e^-v)
    return v * r;
}
```

If this looks familiar, it should: it's the same choice Triton made for its SiLU kernel earlier (`MUFU.EX2` and
`MUFU.RCP`). The result gets rounded to bf16 right away, so an error of about $10^{-7}$ is invisible. With this change
the gate/up epilogue shrinks to 4.4% of the kernel's time, and the down epilogue is at 1%.

## Getting the tile out: swizzles and TMA stores

When a tile is finished, each thread holds 128 FP32 values, scattered across rows in the WGMMA accumulator layout. I
convert them to bf16, write them into a $64 \times 64$ staging box in shared memory, and have one thread issue a TMA
store of the box out to global memory. Four boxes cover the 256 columns. They go through a two-entry buffer, so I can
fill the next box while the previous one is being stored.

There's one trap here. Shared memory is split into 32 banks of 4 bytes, and if every row of a tile started at bank 0,
the eight threads writing the same column of eight rows would all hit the same banks and queue up behind each other.
TMA and WGMMA both support a *128-byte swizzle* to avoid this: 16-byte chunk $i$ of row $r$ is stored at position
$i \oplus (r \bmod 8)$. My epilogue writes using the same formula, `(i ^ (r & 7)) * 16`, so neither the writes nor the
TMA reads conflict:

![Without swizzling (left) and with the 128-byte swizzle (right).](figures/swizzle){width=85%}

On the left, chunk 0 of every row lands in the same bank group. On the right, the eight rows of any column are spread
across all eight. I set the same swizzle on the tensor maps for the operand loads, so WGMMA reads its operands without
conflicts too.

## Which tiles run together matters

With 132 CTAs, 132 tiles are in flight at once. It's tempting to think it doesn't matter *which* 132, but it really does.
In plain row-major order, the first wave covers about 3 rows of tiles across all 48 column tiles, which means it pulls
*all* of $W_g$ and $W_u$ out of HBM at once. So does every wave after it, and 192 MB of gate and up weights has no chance
of staying in a 50 MB L2.

Instead, I walk the tiles in groups of 16 row tiles, going down a column of 16 before stepping right. Now a wave covers
16 token rows and only about 9 weight tiles, so each weight tile I read from HBM gets used by 16 SMs while it's still in
L2:

![The first 132 tiles in flight, in row-major order (left) and grouped by 16 rows (right), for gate/up at S = 4096.](figures/raster){width=100%}

At $S = 4096$ this cut the gate/up phase's HBM reads from 1.05 GB to 0.78 GB. I also tried groups of 8, which came out
worse (1.06 GB), because each wave then spans too many columns. The scheduling itself is just a few lines:

```cpp
auto locate = [&](int t, int &row, int &col) {        // tile index -> first output row / column
    const int g = t / (args.group * COLS), in = t - g * args.group * COLS;
    const int n = min(args.group, rows - g * args.group);
    row = (g * args.group + in % n) * TM;             // down a column of `group` row tiles...
    col = in / n * BN;                                // ...then the next column
};
```

## Short prompts: splitting K

What happens when there aren't enough tiles to go around? At $S = 1024$ the down phase has only $8 \times 16 = 128$
tiles for 132 SMs, and at $S = 512$ only 64. For those cases the kernel can split each tile's K loop across 2 or 4 CTAs.
Each writes its FP32 partial sums to a scratch buffer and bumps a counter, and the last one to finish adds everything up
and runs the epilogue. A small cost model (tile count, waves, and the measured cost of combining) picks the split for
each phase. At the lengths in this post it only kicks in below about 1K tokens, so you won't see it in my numbers.

## Folding RMSNorm into the weights

Now for those primes. RMSNorm scales row $i$ by a scalar $r_i$ and column $j$ by a weight $w_j$. Here's the neat part:
both of those commute with the matmul,

$$ n\,W^\top = \operatorname{diag}(r)\; x \,\operatorname{diag}(w)\, W^\top = \operatorname{diag}(r)\,\bigl(x\, W'^\top\bigr),
\qquad W' = W \operatorname{diag}(w). $$

So I fold the norm weight into $W_g$ and $W_u$ once, when the model is loaded ($W'_{kj} = W_{kj}\, w_j$, rounded to
bf16), and the gate/up kernel reads $x$ directly. The per-row scale $r$ comes from the little 9 µs kernel and gets
applied to the accumulator in the epilogue, right *before* SiLU; you saw it as `sc` in the code above. The normalized
tensor $n$ never exists.

This isn't bit-identical to the reference. Hugging Face rounds $x \cdot r$ to bf16 and then multiplies by $w$, while
I round $W \cdot w$ once and apply $r$ in FP32. Against an FP32 reference, though, the folded version is just as
accurate (see Correctness below). It costs about 0.5% of gate/up throughput for the extra multiply and the two floats
each thread loads per tile.

## The residual, three ways

The last piece is $y = x + h W_d^\top$. This sounds like the easiest part. It took me three tries, and I measured each
one with cycle counters inside the down kernel.

**Attempt 1: load $x$ in the epilogue.** Each thread reads the residual values for its 128 outputs from global memory
and adds them before rounding. Simple enough, but those loads are scattered in the WGMMA accumulator layout, and the
epilogue has to wait for them. The share of time the tensor cores were busy dropped from 94% to 81%. Ouch.

**Attempt 2: start the accumulator at $x$.** What if I load the residual into the accumulator registers before the
first k-step, so the WGMMAs just add onto it? This was even worse. Every tile now begins with a global load that the
first WGMMA depends on, so the pipeline stalls at the start of every tile. Efficiency fell to 57%.

**Attempt 3: let the TMA engine do the add.** Remember TMA reduce? I change the store of each $64 \times 64$ box into a
*reduction* into the residual tensor:

```cpp
if constexpr (V == DOWN && FUSE) tma_reduce_add_2d(&args.ybox, buf, col + c * 64, row);  // y += box
else tma_store_2d(V == DOWN ? &args.ybox : &args.hbox, buf, col + c * 64, row);          // y  = box

// ptx.h
asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%2, %3}], [%1];"
             :: "l"(map), "r"(smem_addr(src)), "r"(c0), "r"(c1) : "memory");
```

Now the copy engine reads the residual, adds my tile in bf16, and writes it back, asynchronously, with no thread
waiting on anything. The epilogue's instructions are identical to the plain store. Efficiency: 93.9%, against 94.0%
with no residual at all. The residual is free.

![Down-kernel efficiency for the three ways of adding the residual.](figures/residual){width=80%}

There is one catch. The result lands *in* the residual tensor, so $y$ overwrites $x$. For an inference engine that's
exactly what you want, since the residual stream gets updated in place layer after layer anyway, and it's what my
"in place" variant does. For an out-of-place call, the wrapper first copies $x$ into a fresh tensor, which costs 58 µs
at $S = 4096$ (3%). The rounding still matches Hugging Face: $\mathrm{bf16}(x + \mathrm{bf16}(\text{mlp}))$.

So are the two fusions really free? Here's the ablation at $S = 4096$:

| fused | block ms | gate/up efficiency | down efficiency |
|---|---:|---:|---:|
| neither (the earlier kernel) | 1.889 | 91.1% | 94.0% |
| residual only | 1.888 | 91.2% | 93.9% |
| norm scale only | 1.899 | 90.0% | 94.0% |
| both (shipped) | 1.901 | 90.0% | 93.9% |

The residual costs nothing, and the norm scale costs about a point of gate/up efficiency. "Efficiency" here is the
ideal tensor-core time for a CTA's tiles divided by the time it actually took, so it includes waiting on loads,
epilogues, and the imbalance of 11.6 tiles per SM.[^ablation]

[^ablation]: The ablation and the cycle counters come from separate runs, so their absolute times differ a little from
    the benchmark tables.

## The host side

The Python side is pleasantly small. Folding happens once, in the constructor:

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

`mlp_forward` builds the TMA descriptors (`cuTensorMapEncodeTiled`) for $x$, the three weights, $h$ and $y$, picks the
K-split, and launches both phases on the current stream. The extension is JIT-compiled for `sm_90a` with
`torch.utils.cpp_extension.load`, and both kernels compile without a single register spill.

# Results

## Latency and throughput

So how did I do? Here are the full timings, in milliseconds per call:

| S | eager | compile | max-autotune | cuBLAS, 3 GEMMs | custom | **custom, in place** | custom, unfused norm |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 0.699 | 0.512 | – | 0.484 | 0.481 | **0.469** | 0.488 |
| 2048 | 1.363 | 1.005 | – | 0.954 | 0.956 | **0.933** | 0.960 |
| 4096 | 2.690 | 1.994 | 1.998 | 1.897 | 1.932 | **1.874** | 1.933 |
| 8192 | 5.324 | 3.965 | 3.956 | 3.767 | 3.877 | **3.799** | 3.876 |
| 16384 | 10.643 | 7.951 | – | 7.574 | 7.664 | **7.606** | 7.683 |

(I only compiled max-autotune at 4096 and 8192, since each length costs a minute of autotuning.) The same data as
throughput, counting only the matmul FLOPs ($6 \cdot S \cdot 4096 \cdot 12288$):

![Throughput versus prompt length.](figures/tflops){width=85%}

And as speed-up over eager:

![Speed-up over eager PyTorch.](figures/speedup){width=90%}

A few things stand out:

- The in-place custom block is **4–8% faster than `torch.compile`** at every length, and **1.40–1.49× faster than
  eager**.
- Up to $S = 4096$ it even **beats cuBLAS running only the three matmuls**, by 1–3%, while also doing the norm, the SiLU
  and the residual. At 8K and 16K tokens cuBLAS pulls ahead by 0.5–0.8%, which is within the run-to-run spread for those
  runs. Call it a tie.
- The out-of-place version pays for copying $x$, and the unfused-norm version pays for a separate 22 µs RMSNorm kernel.
  Both still beat `torch.compile` by 3–6%.

## How close to the roofline?

Faster than the alternatives is nice, but how far from the hardware's limit is this? The roofline gives two limits: a
kernel can't move data faster than HBM allows, and it can't compute faster than the tensor cores allow. Which one
applies depends on its arithmetic intensity. For the whole call at $S = 4096$:

| S = 4096 | TFLOP/s | % of datasheet peak (989) | % of measured ceiling (850) |
|---|---:|---:|---:|
| eager | 460 | 47% | 54% |
| `torch.compile` | 620 | 63% | 73% |
| max-autotune | 619 | 63% | 73% |
| cuBLAS, 3 matmuls only | 652 | 66% | 77% |
| **custom (in place)** | **660** | **67%** | **78%** |

So the best version reaches two thirds of the datasheet number and 78% of what the chip delivers when nothing but
tensor-core math is running. To see where the gap comes from, it helps to put every kernel on the roofline
individually:

![Every kernel of one call on the roofline (left), and a close-up of the compute-bound ones (right).](figures/roofline_kernels){width=100%}

The kernels fall into two clean groups, about four orders of magnitude apart in intensity.

The **elementwise and norm kernels** sit at 0.1–1 FLOP per byte, right on the bandwidth roof. Compiled SiLU × up moves
data at 4.5 TB/s and the residual add at 4.7 TB/s, 94% and 97% of the 4.8 TB/s datasheet bandwidth. Even eager's
individual `neg` and divide kernels reach 87–90%. The stragglers are Inductor's RMSNorm at 3.1 TB/s (it reads each row
twice, and I count it only once) and my 9 µs `rms_scale` at 3.7 TB/s, which is so short that ramp-up and tail effects
matter. In other words, none of these kernels is badly written. Eager is slow because it runs 17 of them, not because
any one is slow, and the only way to beat the bandwidth roof is to not launch the kernel at all. That's what fusion
does.

The **matmuls** sit at 1500–2500 FLOP per byte, far to the right of the ridge, under the compute roof. In the profiled
burst (where the clock hasn't dropped yet), cuBLAS reaches 798 TFLOP/s and my down kernel 802, both 81% of the
datasheet peak. My gate/up kernel is at 776, a little lower per FLOP than cuBLAS, because it also runs the SiLU epilogue
and switches between two GEMMs per tile. It still wins overall because it deletes the 67 µs SiLU kernel and the
traffic of $g$ and $u$.

There's one more way to look at the gap. The datasheet's 989 TFLOP/s is 4096 FLOPs per clock per SM, times 132 SMs, at
1.83 GHz. During the benchmarks `nvidia-smi` reported an average SM clock of 1468 MHz, and at that clock the peak is
794 TFLOP/s, so 660 is 83% of it. It's probably closer than that. An earlier in-kernel measurement (cycle counter
against the global timer) found the true clock under sustained load to be about 1330–1370 MHz, lower than NVML
reports. At 1350 MHz the peak is 730 TFLOP/s, and 660 is 90% of it, which matches the 90–94% tensor-core efficiency
the cycle counters show. So per clock cycle the kernel is close to the roof. What it's missing is clock cycles, and
that's a story about power, which I'll get to below.

## Peak memory

Speed isn't the only thing fusion buys. To measure memory, I wrap one call (after a warm-up call) with
`torch.cuda.max_memory_allocated` and subtract what was already allocated, the weights and the input. This counts live
tensors rather than the caching allocator's reserve, so it's the working set a call really needs. Everything scales
linearly with $S$:

| MiB | S = 1024 | 4096 | 8192 | 16384 |
|---|---:|---:|---:|---:|
| eager | 176 | 704 | 1408 | 2816 |
| `torch.compile` | 88 | 256 | 480 | 928 |
| max-autotune | – | 256 | 480 | – |
| custom, unfused norm | 40 | 160 | 320 | 640 |
| custom (out of place) | 32 | 128 | 256 | 512 |
| **custom (in place)** | **24** | **96** | **192** | **384** |

![Peak memory of one call above weights and input.](figures/memory){width=90%}

What's satisfying is that every one of these numbers can be accounted for tensor by tensor (sizes at $S = 4096$):

- **Eager, 704 MiB.** The peak hits inside `silu`, at the division. At that moment the gate output (96 MiB), its FP32
  copy (192), the denominator $1 + e^{-g}$ (192) and the quotient (192) are all alive at once, along with the
  normalized input $n$ (32).
- **`torch.compile`, 256 MiB.** Right after both GEMMs, $n$ (32), $g$ (96) and $u$ (96) are alive together, which is
  224 MiB, and buffer reuse keeps it from going higher. The other 32 MiB shows up at every length, so it isn't an
  activation. It appears only in the compiled variants, and I haven't tracked down which allocation it is.
- **Custom, in place, 96 MiB.** That's just $h$ (96 MiB) plus the row scales (16 KB). $n$, $g$ and $u$ never exist,
  and $y$ is written into $x$.
- **Custom, out of place, 128 MiB.** $h$ plus the copy of $x$ that becomes $y$. The unfused-norm version adds $n$ on
  top (32).

So the in-place kernel needs 2.7× less working memory than `torch.compile`, and 7.3× less than eager. During a long
prefill, that's memory the KV cache gets to keep.

## Correctness

Fast is no good if it's wrong, so I check every variant against the same block computed in FP32 (no TF32), using real
weights and random inputs. I test at $S$ = 96, 200, 1000, 4096 and 8192, which covers the K-split paths and a partial
last tile. The error is the relative Frobenius norm, both for $y$ and for the MLP's own contribution $y - x$:

| S = 4096 | $y$ | $y - x$ |
|---|---:|---:|
| eager PyTorch | 1.71e-3 | 1.67e-2 |
| custom (folded norm, out of place) | 1.69e-3 | 1.66e-2 |
| custom (folded norm, in place) | 1.69e-3 | 1.66e-2 |
| custom (unfused norm) | 1.70e-3 | 1.67e-2 |

They agree to two digits at every length I tested. Most of the error in $y - x$ comes from rounding the MLP output and
$y$ to bf16, which no implementation can avoid, and the folded norm is, if anything, a hair more accurate than the
reference rounding order. The test also checks that the in-place variant really does update its input, that the
out-of-place variant leaves it alone, and that repeated calls are bitwise identical.

# Why I stop at 660 TFLOP/s

So the tensor cores are busy 90–94% of each kernel's run time, and the whole call hits 660 TFLOP/s. But that's only 78%
of the 850 TFLOP/s the same GPU reaches when its operands are already in shared memory. Where does the rest go?

Not into waiting, it turns out. The H200 is running out of *power*:

![Power and SM clock over the whole benchmark job.](figures/power){width=95%}

While the benchmarks ran, the GPU drew 695 W on average against a 700 W limit. `nvidia-smi` listed the software power
cap as the active throttle reason in 741 of 745 samples. The SM clock averaged 1468 MHz, against a maximum of 1980 MHz.

When power is the limit, the math changes. Time becomes energy divided by 700 W, and energy goes into arithmetic *and*
into moving data. Microbenchmarks on this GPU give about 0.82 pJ per tensor-core FLOP, about 17 J per TB moved from L2
into the SMs, and about 79 J per TB of HBM traffic. At $S = 4096$ the block does 1.24 TFLOP (1.01 J), moves 14.5 GB from
L2 into shared memory (0.25 J), and reads about 1.3 GB from HBM (0.1 J). That adds up to about 1.35 J, or 1.9 ms at
700 W, which is pretty much exactly the time I measure. Every byte that crosses from L2 into shared memory costs
energy, and that energy comes straight out of the tensor cores' clock.

This also changes what "optimizing" means from here on. Better scheduling won't help, because the cycles are nearly all
used. What would help is moving fewer bytes for the same FLOPs. I tried three ways, and none of them paid off:

- **Bigger tiles** (192 × 256) need less L2 traffic per FLOP, but they leave room for only 2–3 ring slots, and the
  tensor cores starve.
- **Multicast**, where pairs of SMs share one copy of each weight slice through Hopper's thread-block clusters, would
  halve the L2 reads of the weights. In my implementation, multicast delivery topped out at 4–5 TB/s and throughput
  halved. I suspect this can be done better, but I didn't find how.
- **Smarter rasterization** already cut HBM reads by a quarter, and by the energy model what's left is worth at most
  about 3%.

# Discussion

`torch.compile` does most of what a person would do by hand. It fuses every chain of elementwise ops into a single
kernel that runs at full memory bandwidth, reuses buffers, and picks the fastest matmul it can find, whether that's
cuBLAS or its own Triton template. For this block, that's 1.35× over eager for one line of code, which is a hard deal
to beat.

The last 4–8% needed knowledge the compiler doesn't use: that two GEMMs share both their input and their output tile,
that a per-row scale commutes with a matmul, and that Hopper's copy engine can do an add on the way out. Getting there
also meant writing a matmul as fast as cuBLAS, out of WGMMA, TMA and a carefully sized pipeline. And after all of that,
the ceiling turned out to be the power supply. At this point the last few percent are hiding in the bytes, not the FLOPs.

There's one idea I haven't tried yet: launching the 9 µs row-scale kernel with programmatic dependent launch, so it
overlaps the start of the gate/up kernel. That should be worth about 0.5%, which is about the size of my measurement
noise. If you try it, let me know.

# Reproducing

All the code and logs are in the repository:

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
- Tri Dao, [FlashAttention-3](https://tridao.me/blog/2024/flash3/), for another tour of WGMMA, TMA and asynchrony on
  Hopper.
- PyTorch, [`torch.compile` documentation](https://pytorch.org/docs/stable/torch.compiler.html) and the
  [TorchInductor design post](https://dev-discuss.pytorch.org/t/torchinductor-a-pytorch-native-compiler-with-define-by-run-ir-and-symbolic-shapes/747).
- NVIDIA, [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/), the sections on `wgmma` and on the
  tensor copy instructions (`cp.async.bulk.tensor`, `cp.reduce.async.bulk.tensor`).
- NVIDIA, [CUTLASS](https://github.com/NVIDIA/cutlass), for the producer/consumer Hopper GEMM designs.

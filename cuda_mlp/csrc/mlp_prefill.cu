/*
Qwen3-8B MLP block, prefill, one H200:  y = x + down( silu(gate(n)) * up(n) ),  n = RMSNorm(x).

Based on the final prefill kernel in ~/CUDA-Work/mlp (v4 design, v6 split choice), which computes only
down(silu(gate(x)) * up(x)). This version adds the rest of the block so it matches the PyTorch module:

  RMSNorm  n = w * (x * r),  r = rsqrt(mean(x^2) + eps) per row.
           The per-column weight w is folded into the gate/up weights once at load time (W' = W diag(w)), and
           the per-row scale r commutes with the matmul:  n W^T = r * (x W'^T).  So gate/up read x directly,
           and r (one float per row, from rms_scale_kernel) is applied in the epilogue before SiLU.
           No normalized copy of x is ever written or read.
  Residual the down phase stores its tile with a TMA reduce-add (cp.reduce.async.bulk.tensor .add) into the
           residual buffer, so y = x + down(h) is done by the copy engine: no extra loads, epilogue unchanged.
           The result lands in the residual tensor (in place, as inference engines update the residual stream);
           the Python wrapper clones x first for an out-of-place call. Rounding matches Hugging Face:
           bf16(x + bf16(mlp)). Tried and dropped: adding x in the epilogue with per-thread loads (down tile
           efficiency 94% -> 81%) and starting the accumulator at x (94% -> 57%, tiles stall on the loads).

Kernel structure (unchanged from the original):
  - Tiles of both operands stream through a 4-slot shared-memory ring with TMA. There is no producer warp: the
    last warp to finish with a ring slot (shared-memory atomic) issues that slot's next load.
  - Each of two warpgroups owns a 64x256 FP32 accumulator in registers and drives m64n256k16 WGMMAs.
  - Phase 1 runs gate then up for the same output tile. silu(g) waits in registers as bf16 (64 per thread)
    during the up pass, so shared memory is left entirely to the ring.
  - SiLU uses single-instruction ex2/rcp approximations instead of an IEEE division.
  - K-split when the tiles would not fill the GPU evenly (short prompts).
  - Tiles run in groups of 16 token-row tiles: SMs working side by side share each weight tile's HBM read.
*/
#include "ptx.h"
#include <dlfcn.h>
#include <unordered_set>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace {

constexpr int HIDDEN = 4096;                      // Qwen3-8B hidden_size
constexpr int INTER = 12288;                      // Qwen3-8B intermediate_size
constexpr int BK = 64;                            // K per ring slot
constexpr int BN = 256;                           // weight rows per ring slot: output columns of a tile
constexpr int CHUNK = 64 * 64 * 2;                // one 64x64 bf16 epilogue box (8 KB)
constexpr int NUM_SMS = 132;

struct Args {
    CUtensorMap x, gate, up, down, h, hbox, ybox; // hbox/ybox: 64x64 boxes used by the epilogue
    int S;
    float *partial;                               // K-split partial sums
    int *ready;                                   // K-split partials available, per warpgroup
    unsigned long long *diag;
    int group;                                    // token-row tiles per scheduling group
    const float *rscale;                          // [S] RMSNorm row scale (gate/up, FUSE)
    const bf16 *res;                              // unused: the residual is ybox's buffer (reduce-add)
};
enum Phase { GATE_UP, DOWN };
constexpr int WG = 2, STAGES = 4;                  // warpgroups per block, ring slots
constexpr int TM = WG * 64;
constexpr int A_BYTES = TM * BK * 2, B_BYTES = BN * BK * 2, SLOT = A_BYTES + B_BYTES;
constexpr int EPI_OFF = STAGES * SLOT;             // two 64x64 output boxes per warpgroup
constexpr int BAR_OFF = EPI_OFF + WG * 2 * CHUNK;
constexpr int SMEM = BAR_OFF + STAGES * 12;
constexpr int THREADS = WG * 128;

__device__ __forceinline__ void wg_sync(int id) { asm volatile("bar.sync %0, 128;" ::"r"(id) : "memory"); }

// FUSE: GATE_UP applies the RMSNorm row scale, DOWN reduce-adds its tile into the residual buffer.
template <Phase V, int KS, bool FUSE, bool DIAG>
__global__ __maxnreg__((255)) void mlp_kernel(const __grid_constant__ Args args) {
    extern __shared__ __align__(1024) uint8_t sm[];
    uint64_t *full = (uint64_t *)(sm + BAR_OFF);
    int *done = (int *)(full + STAGES);                        // warps finished with each ring slot

    constexpr int OPS = V == GATE_UP ? 2 : 1;                  // gate pass, then up pass
    constexpr int COLS = (V == DOWN ? HIDDEN : INTER) / BN;
    constexpr int NK = (V == DOWN ? INTER : HIDDEN) / BK / KS;
    const int G = gridDim.x, b = blockIdx.x;
    const int rows = (args.S + TM - 1) / TM;
    const int units = rows * COLS * KS;                        // unit = tile * KS + part
    const int part = b % KS;                                   // G % KS == 0, so fixed per block

    auto locate = [&](int t, int &row, int &col) {             // tile index -> first output row / column
        const int g = t / (args.group * COLS), in = t - g * args.group * COLS;
        const int n = min(args.group, rows - g * args.group);
        row = (g * args.group + in % n) * TM;
        col = in / n * BN;
    };
    // Issue the loads of ring iteration `i` (its tile, pass and k all follow from it).
    auto issue = [&](int i) {
        const int unit = b + i / (NK * OPS) * G;
        if (unit >= units) return;
        int row, col;
        locate(unit / KS, row, col);
        const int k = (i % NK + part * NK) * BK, s = i % STAGES;
        uint8_t *p = sm + s * SLOT;
        const CUtensorMap *w = V == DOWN ? &args.down : i / NK % 2 ? &args.up : &args.gate;
        const CUtensorMap *in = V == DOWN ? &args.h : &args.x;
        mbar_arrive_expect_tx(full + s, SLOT);
        tma_load_2d(p, w, full + s, k, col);
        tma_load_2d(p + B_BYTES, in, full + s, k, row);
    };
    auto release = [&](int i) {                                // called once per warp per iteration
        int *q = done + i % STAGES;
        if (atomicAdd(q, 1) == WG * 4 - 1) {
            *q = 0;
            issue(i + STAGES);
        }
    };

    const int tid = threadIdx.x;
    if (tid == 0) {
        for (int i = 0; i < STAGES; ++i) { mbar_init(full + i, 1); done[i] = 0; }
        mbar_init_fence();
    }
    __syncthreads();
    if (tid == 0)
        for (int i = 0; i < STAGES; ++i) issue(i);

    const int wg = tid / 128, wtid = tid % 128, lane = tid % 32, warp = wtid / 32;
    const bool leader = wtid == 0;
    const int r_lo = warp * 16 + lane / 4;                     // this thread's accumulator rows: r_lo, r_lo + 8
    uint8_t *epi = sm + EPI_OFF + wg * 2 * CHUNK;
    int it = 0;
    float d[128];
    uint32_t g[V == GATE_UP ? 64 : 1];                         // this thread's share of silu(gate), packed bf16 pairs
    uint64_t c_wait = 0, c_epi = 0, c0 = clock64(), c1;
    for (auto &v : d) v = 0;

    for (int unit = b; unit < units; unit += G) {
        int row, col;
        locate(unit / KS, row, col);
        row += wg * 64;
        float rs[2] = {1.f, 1.f};                              // RMSNorm scale of rows r_lo, r_lo + 8
        if constexpr (V == GATE_UP && FUSE) {
            if (KS == 1 || part == 0) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int rr = row + r_lo + h * 8;
                    rs[h] = rr < args.S ? args.rscale[rr] : 0.f;
                }
            }
        }
#pragma unroll
        for (int op = 0; op < OPS; ++op) {
            for (int k = 0; k < NK; ++k, ++it) {
                const int s = it % STAGES;
                if (DIAG) c1 = clock64();
                mbar_wait(full + s, (it / STAGES) & 1);
                if (DIAG) c_wait += clock64() - c1;
                const uint64_t db = wgmma_desc(sm + s * SLOT);
                const uint64_t da = wgmma_desc(sm + s * SLOT + B_BYTES + wg * 64 * BK * 2);
                wgmma_fence();
#pragma unroll
                for (int j = 0; j < 4; ++j) wgmma_m64n256k16(d, da + j * 2, db + j * 2, j ? 1 : k != 0);
                wgmma_commit();
                if (k) {
                    wgmma_wait<1>();                           // this warp is done with the previous slot
                    if (lane == 0) release(it - 1);
                }
            }
            wgmma_wait<0>();
            if (lane == 0) release(it - 1);
            if (DIAG) c1 = clock64();

            if constexpr (KS > 1) {                            // combine the K-split partial sums
                const size_t slot = (size_t)(unit / KS) * OPS + op;
                int *ready = args.ready + slot * WG + wg;
                float *q = args.partial + (slot * (KS - 1) * WG + wg) * 128 * 128 + wtid;
                if (part) {
                    q += (size_t)(part - 1) * WG * 128 * 128;
#pragma unroll
                    for (int e = 0; e < 128; ++e) q[e * 128] = d[e];
                    __threadfence();
                    wg_sync(wg + 1);
                    if (leader) atomicAdd(ready, 1);
                    if (DIAG) c_epi += clock64() - c1;
                    continue;
                }
                if (leader) {
                    while (atomicAdd(ready, 0) != KS - 1) {}
                    *ready = 0;
                    __threadfence();
                }
                wg_sync(wg + 1);
                for (int p = 1; p < KS; ++p, q += WG * 128 * 128)
#pragma unroll
                    for (int e = 0; e < 128; ++e) d[e] += q[e * 128];
            }

            if constexpr (V == GATE_UP) {
                if (op == 0) {                                 // keep silu(r * g) in registers for the up pass
#pragma unroll
                    for (int e = 0; e < 64; ++e) {
                        const float sc = rs[e & 1];            // pair e belongs to row r_lo + (e & 1) * 8
                        g[e] = pack_bf16(silu(d[2 * e] * sc), silu(d[2 * e + 1] * sc));
                    }
                    if (DIAG) c_epi += clock64() - c1;
                    continue;
                }
            }
            // Write the tile: four 64x64 boxes through a two-entry ring, stored by TMA.
#pragma unroll
            for (int c = 0; c < BN / 64; ++c) {
                uint8_t *buf = epi + c % 2 * CHUNK;
                if (c % 2 == 0) {                              // both entries free again
                    if (leader) tma_store_wait_read();
                    wg_sync(wg + 1);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {                  // 8 columns per i
#pragma unroll
                    for (int half = 0; half < 2; ++half) {     // rows r and r + 8
                        const int r = r_lo + half * 8;
                        const int off = r * 128 + ((i ^ (r & 7)) * 16) + (lane & 3) * 4;
                        const int e = (c * 8 + i) * 2 + half;
                        float v0 = d[2 * e], v1 = d[2 * e + 1];
                        if constexpr (V == GATE_UP) {
                            if constexpr (FUSE) { v0 *= rs[half]; v1 *= rs[half]; }
                            v0 *= __uint_as_float(g[e] << 16);
                            v1 *= __uint_as_float(g[e] & 0xFFFF0000u);
                        }
                        *(uint32_t *)(buf + off) = pack_bf16(v0, v1);
                    }
                }
                fence_async_smem();
                wg_sync(wg + 1);
                if (leader) {
                    if constexpr (V == DOWN && FUSE) tma_reduce_add_2d(&args.ybox, buf, col + c * 64, row);
                    else tma_store_2d(V == DOWN ? &args.ybox : &args.hbox, buf, col + c * 64, row);
                    tma_store_commit();
                }
            }
            if (DIAG) c_epi += clock64() - c1;
        }
    }
    if (DIAG && leader) {
        unsigned long long *q = args.diag + (blockIdx.x * WG + wg) * 3;
        q[0] = clock64() - c0; q[1] = c_wait; q[2] = c_epi;
    }
    if (leader) tma_store_wait();
}

// ------------------------------------------------------------ RMSNorm pieces
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// r[row] = rsqrt(mean(x[row]^2) + eps). One warp per row, 16-byte loads.
__global__ void rms_scale_kernel(const bf16 *__restrict__ x, float *__restrict__ r, int S, float eps) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= S) return;
    const uint4 *p = (const uint4 *)(x + (size_t)row * HIDDEN);
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < HIDDEN / 8 / 32; ++i) {
        const uint4 u = p[i * 32 + lane];
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = __uint_as_float(w[j] << 16), c = __uint_as_float(w[j] & 0xFFFF0000u);
            s += a * a + c * c;
        }
    }
    s = warp_sum(s);
    if (lane == 0) r[row] = rsqrtf(s / HIDDEN + eps);
}

// Unfused RMSNorm with Hugging Face rounding: n = bf16(w * bf16(x * r)). Used for the "no fold" comparison.
// Second pass re-reads the row (an L1/L2 hit) instead of holding it in registers, to keep occupancy up.
__global__ void __launch_bounds__(256) rmsnorm_kernel(const bf16 *__restrict__ x, const bf16 *__restrict__ w,
                                                      bf16 *__restrict__ n, int S, float eps) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= S) return;
    const uint4 *p = (const uint4 *)(x + (size_t)row * HIDDEN);
    float s = 0.f;
#pragma unroll 4
    for (int i = 0; i < HIDDEN / 8 / 32; ++i) {
        const uint4 u = p[i * 32 + lane];
        const uint32_t q[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = __uint_as_float(q[j] << 16), c = __uint_as_float(q[j] & 0xFFFF0000u);
            s += a * a + c * c;
        }
    }
    const float r = rsqrtf(warp_sum(s) / HIDDEN + eps);
    uint4 *o = (uint4 *)(n + (size_t)row * HIDDEN);
    const uint4 *wp = (const uint4 *)w;
#pragma unroll 4
    for (int i = 0; i < HIDDEN / 8 / 32; ++i) {
        const uint4 u = p[i * 32 + lane], wv = wp[i * 32 + lane];
        const uint32_t q[4] = {u.x, u.y, u.z, u.w}, ww[4] = {wv.x, wv.y, wv.z, wv.w};
        uint32_t out[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = __bfloat162float(__float2bfloat16(__uint_as_float(q[j] << 16) * r));
            const float c = __bfloat162float(__float2bfloat16(__uint_as_float(q[j] & 0xFFFF0000u) * r));
            out[j] = pack_bf16(a * __uint_as_float(ww[j] << 16), c * __uint_as_float(ww[j] & 0xFFFF0000u));
        }
        o[i * 32 + lane] = make_uint4(out[0], out[1], out[2], out[3]);
    }
}

// --------------------------------------------------------------------------- host
CUtensorMap tensor_map(const void *p, int rows, int cols, int box_rows) {
    static auto enc = (decltype(&cuTensorMapEncodeTiled))dlsym(dlopen("libcuda.so.1", RTLD_NOW), "cuTensorMapEncodeTiled");
    TORCH_CHECK(enc, "could not load cuTensorMapEncodeTiled from libcuda");
    CUtensorMap m;
    cuuint64_t dim[2] = {(cuuint64_t)cols, (cuuint64_t)rows}, stride[1] = {(cuuint64_t)cols * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)box_rows}, es[2] = {1, 1};
    CUresult r = enc(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void *>(p), dim, stride, box, es,
                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return m;
}

// K-split factor with the shortest schedule (in full-tile times), counting the measured cost of combining.
int pick_split(int tiles, double over2, double over4) {
    double best = (tiles + NUM_SMS - 1) / NUM_SMS, c2 = (tiles * 2 + NUM_SMS - 1) / NUM_SMS / 2. * over2,
           c4 = (tiles * 4 + NUM_SMS - 1) / NUM_SMS / 4. * over4;
    return c2 < best && c2 <= c4 ? 2 : c4 < best ? 4 : 1;
}

template <class K>
void launch(K k, int grid, const Args &a, cudaStream_t st) {
    // Set the smem limit once per kernel (the call is not free). Keyed by the kernel's address: every
    // instantiation has the same function-pointer type, so a per-template static flag would be shared.
    static std::unordered_set<const void *> &done = *new std::unordered_set<const void *>();
    if (done.insert((const void *)k).second)
        C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    k<<<grid, THREADS, SMEM, st>>>(a);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool F, bool D>
void run_gate_up(int ks, int g, const Args &a, cudaStream_t st) {
    if (ks == 1) launch(mlp_kernel<GATE_UP, 1, F, D>, g, a, st);
    else launch(mlp_kernel<GATE_UP, 2, F, D>, g, a, st);
}
template <bool F, bool D>
void run_down(int ks, int g, const Args &a, cudaStream_t st) {
    if (ks == 1) launch(mlp_kernel<DOWN, 1, F, D>, g, a, st);
    else if (ks == 2) launch(mlp_kernel<DOWN, 2, F, D>, g, a, st);
    else launch(mlp_kernel<DOWN, 4, F, D>, g, a, st);
}

void check_bf16_2d(const torch::Tensor &t, const char *name, int64_t cols) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kBFloat16 && t.dim() == 2 && t.is_contiguous(),
                name, " must be a contiguous 2-D bf16 CUDA tensor");
    TORCH_CHECK(t.size(1) == cols, name, " must have ", cols, " columns");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name, " must be 16-byte aligned");
}

}  // namespace

// y = [residual +] down( silu(r * x gate^T) * (r * x up^T) ).  r (rscale) and residual are optional.
// If residual is given it is updated IN PLACE and returned as y (it must not alias x unless the caller
// accepts that x changes; gate/up finish reading x before down starts, so aliasing is safe).
// With diag=true also returns per-warpgroup cycle counters for both phases: [total, load wait, epilogue].
std::vector<torch::Tensor> mlp_forward(torch::Tensor x, torch::Tensor gate, torch::Tensor up, torch::Tensor down,
                                       c10::optional<torch::Tensor> rscale, c10::optional<torch::Tensor> residual,
                                       bool diag) {
    check_bf16_2d(x, "x", HIDDEN);
    check_bf16_2d(gate, "gate", HIDDEN);
    check_bf16_2d(up, "up", HIDDEN);
    check_bf16_2d(down, "down", INTER);
    TORCH_CHECK(gate.size(0) == INTER && up.size(0) == INTER && down.size(0) == HIDDEN, "unexpected weight shapes");
    const bool fuse_norm = rscale.has_value(), fuse_res = residual.has_value();
    const int S = (int)x.size(0);
    TORCH_CHECK(S > 0, "empty input");
    if (fuse_norm)
        TORCH_CHECK(rscale->is_cuda() && rscale->scalar_type() == torch::kFloat && rscale->numel() == S &&
                    rscale->is_contiguous(), "rscale must be a contiguous float32 [S] CUDA tensor");
    if (fuse_res) {
        check_bf16_2d(*residual, "residual", HIDDEN);
        TORCH_CHECK(residual->size(0) == S, "residual must have S rows");
    }
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    auto opts = x.options();
    auto h = torch::empty({S, INTER}, opts);
    // With a residual, down reduce-adds into it: the residual tensor becomes the output (in place).
    auto y = fuse_res ? *residual : torch::empty({S, HIDDEN}, opts);

    const int rows = (S + TM - 1) / TM, t1 = rows * INTER / BN, t2 = rows * HIDDEN / BN;
    const int ks1 = pick_split(t1, 1.2, 99), ks2 = pick_split(t2, 1.08, 1.15);
    const int g1 = std::min(NUM_SMS, t1 * ks1), g2 = std::min(NUM_SMS, t2 * ks2);

    Args a;
    a.S = S;
    a.group = std::min(16, rows);
    a.x = tensor_map(x.data_ptr(), S, HIDDEN, TM);
    a.gate = tensor_map(gate.data_ptr(), INTER, HIDDEN, BN);
    a.up = tensor_map(up.data_ptr(), INTER, HIDDEN, BN);
    a.down = tensor_map(down.data_ptr(), HIDDEN, INTER, BN);
    a.h = tensor_map(h.data_ptr(), S, INTER, TM);
    a.hbox = tensor_map(h.data_ptr(), S, INTER, 64);
    a.ybox = tensor_map(y.data_ptr(), S, HIDDEN, 64);
    a.rscale = fuse_norm ? rscale->data_ptr<float>() : nullptr;
    a.res = fuse_res ? reinterpret_cast<const bf16 *>(residual->data_ptr()) : nullptr;

    // K-split scratch. `ready` counters are reset to zero by the kernel after use, so they persist.
    const int64_t slots = std::max<int64_t>(1, std::max<int64_t>((int64_t)t1 * 2 * (ks1 - 1), (int64_t)t2 * (ks2 - 1)));
    torch::Tensor partial = (ks1 > 1 || ks2 > 1) ? torch::empty({slots * WG * 128 * 128}, opts.dtype(torch::kFloat))
                                                 : torch::empty({1}, opts.dtype(torch::kFloat));
    static torch::Tensor &ready = *new torch::Tensor();        // leaked on purpose: no destructor after CUDA teardown
    const int64_t nready = (int64_t)t1 * 2 * WG;
    if (!ready.defined() || ready.numel() < nready || ready.device() != x.device())
        ready = torch::zeros({std::max<int64_t>(nready, 4096)}, opts.dtype(torch::kInt));
    a.partial = partial.data_ptr<float>();
    a.ready = ready.data_ptr<int>();

    torch::Tensor d1, d2;
    if (diag) {
        d1 = torch::zeros({g1 * WG, 3}, opts.dtype(torch::kLong));
        d2 = torch::zeros({g2 * WG, 3}, opts.dtype(torch::kLong));
    }
    // Phase 1 (gate/up) fuses the RMSNorm row scale if given; phase 2 (down) fuses the residual if given.
    auto phase1 = [&](auto F, auto D) {
        constexpr bool f = decltype(F)::value, dd = decltype(D)::value;
        a.diag = dd ? reinterpret_cast<unsigned long long *>(d1.data_ptr<int64_t>()) : nullptr;
        run_gate_up<f, dd>(ks1, g1, a, st);
    };
    auto phase2 = [&](auto F, auto D) {
        constexpr bool f = decltype(F)::value, dd = decltype(D)::value;
        a.diag = dd ? reinterpret_cast<unsigned long long *>(d2.data_ptr<int64_t>()) : nullptr;
        run_down<f, dd>(ks2, g2, a, st);
    };
    auto dispatch = [&](auto phase, bool fuse) {
        if (fuse) { if (diag) phase(std::true_type{}, std::true_type{}); else phase(std::true_type{}, std::false_type{}); }
        else { if (diag) phase(std::false_type{}, std::true_type{}); else phase(std::false_type{}, std::false_type{}); }
    };
    dispatch(phase1, fuse_norm);
    dispatch(phase2, fuse_res);

    if (!diag) return {y};
    auto info = torch::tensor({ks1, g1, ks2, g2}, torch::kLong);
    return {y, d1, d2, info};
}

torch::Tensor rms_scale(torch::Tensor x, double eps) {
    check_bf16_2d(x, "x", HIDDEN);
    c10::cuda::CUDAGuard guard(x.device());
    const int S = (int)x.size(0);
    auto r = torch::empty({S}, x.options().dtype(torch::kFloat));
    rms_scale_kernel<<<(S + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const bf16 *>(x.data_ptr()), r.data_ptr<float>(), S, (float)eps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return r;
}

torch::Tensor rmsnorm(torch::Tensor x, torch::Tensor w, double eps) {
    check_bf16_2d(x, "x", HIDDEN);
    TORCH_CHECK(w.is_cuda() && w.scalar_type() == torch::kBFloat16 && w.numel() == HIDDEN && w.is_contiguous(),
                "w must be a contiguous bf16 [4096] CUDA tensor");
    c10::cuda::CUDAGuard guard(x.device());
    const int S = (int)x.size(0);
    auto n = torch::empty_like(x);
    rmsnorm_kernel<<<(S + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const bf16 *>(x.data_ptr()), reinterpret_cast<const bf16 *>(w.data_ptr()),
        reinterpret_cast<bf16 *>(n.data_ptr()), S, (float)eps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return n;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mlp_forward", &mlp_forward, "Qwen3-8B MLP prefill (H200)", py::arg("x"), py::arg("gate"), py::arg("up"),
          py::arg("down"), py::arg("rscale") = py::none(), py::arg("residual") = py::none(), py::arg("diag") = false);
    m.def("rms_scale", &rms_scale, "per-row RMSNorm scale rsqrt(mean(x^2)+eps)");
    m.def("rmsnorm", &rmsnorm, "RMSNorm with Hugging Face rounding");
}

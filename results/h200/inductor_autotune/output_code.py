# AOT ID: ['0_inference']
import torch
from torch import device, empty_strided
from torch._inductor.select_algorithm import extern_kernels
from torch._inductor.async_compile import AsyncCompile
from torch._C._dynamo.guards import copy_if_misaligned
from torch._C import _cuda_getCurrentRawStream as get_raw_stream

assert_size_stride = torch._C._dynamo.guards.assert_size_stride
assert_size_stride_grouped = torch._C._dynamo.guards.assert_size_stride_grouped
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
async_compile = AsyncCompile()


# kernel path: /u/akadam2/torch_compiler_exploration/results/h200/inductor_autotune/cache/tmpcve7uq3d/bz/cbz6o4cf2l2bglznrx6iwqokkjesu5r3szsmwtqwzdayphicl3s2.py
# Topologically Sorted Source Nodes: [x, mul, sum_1, mean_squared_x, add, sqrt, x_1, to, mul_1], Original ATen: [aten._to_copy, aten.mul, aten.sum, aten.div, aten.add, aten.sqrt]
# Source node to ATen node mapping:
#   add => add
#   mean_squared_x => div
#   mul => mul
#   mul_1 => mul_1
#   sqrt => sqrt
#   sum_1 => sum_1
#   to => convert_element_type_1
#   x => convert_element_type
#   x_1 => div_1
# Graph fragment:
#   %arg0_1 : Tensor "bf16[1, 4096, 4096][16777216, 4096, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "bf16[4096][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %sum_1 : Tensor "f32[1, 4096, 1][4096, 1, 4096]cuda:0" = PlaceHolder[target=sum_1]
#   %convert_element_type : Tensor "f32[1, 4096, 4096][16777216, 4096, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg0_1, torch.float32), kwargs = {})
#   %mul : Tensor "f32[1, 4096, 4096][16777216, 4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type, %convert_element_type), kwargs = {})
#   %sum_1 : Tensor "f32[1, 4096, 1][4096, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul, [-1], True), kwargs = {})
#   %div : Tensor "f32[1, 4096, 1][4096, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_1, 4096), kwargs = {})
#   %add : Tensor "f32[1, 4096, 1][4096, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div, 1e-06), kwargs = {})
#   %sqrt : Tensor "f32[1, 4096, 1][4096, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%add,), kwargs = {})
#   %div_1 : Tensor "f32[1, 4096, 4096][16777216, 4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convert_element_type, %sqrt), kwargs = {})
#   %convert_element_type_1 : Tensor "bf16[1, 4096, 4096][16777216, 4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%div_1, torch.bfloat16), kwargs = {})
#   %mul_1 : Tensor "bf16[1, 4096, 4096][16777216, 4096, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg1_1, %convert_element_type_1), kwargs = {})
#   return %sum_1,%mul_1
import os
from torch._inductor.runtime.runtime_utils import cache_dir

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 4096, 'r0_': 4096},
    reduction_hint=ReductionHint.INNER,
    filename=os.path.join(cache_dir(), 'bz', 'cbz6o4cf2l2bglznrx6iwqokkjesu5r3szsmwtqwzdayphicl3s2.py'),
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'out_ptr1': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32, xcc_count=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'rank': 1, 'kernel_name': 'triton_red_fused__to_copy_add_div_mul_sqrt_sum_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 100671488}, 'add_persistent_rblock': True, 'backend_hash': 'DDD8EFE4F91E6DBDE6C3FDBDD048DC9B299CBBBB88FA9443D937C547C0B89F50', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': True, 'max_autotune_pointwise': False, 'max_autotune_reduction': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'coordinate_descent_tuning': True, 'coordinate_descent_search_radius': 1, 'coordinate_descent_check_all_directions': False}
)
@triton.jit
def triton_red_fused__to_copy_add_div_mul_sqrt_sum_0(in_ptr0, in_ptr1, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 4096
    r0_numel = 4096
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_1 + 4096*x0), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tmp1 * tmp1
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp5 = _tmp4 + tmp3
        _tmp4 = tl.where(r0_mask, tmp5, _tmp4)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp6 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp7 = tl.load(in_ptr0 + (r0_1 + 4096*x0), r0_mask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp8 = tmp7.to(tl.float32)
        tmp9 = tl.full([1, 1], 0.000244140625, tl.float32)
        tmp10 = tmp4 * tmp9
        tmp11 = tl.full([1, 1], 1e-06, tl.float32)
        tmp12 = tmp10 + tmp11
        tmp13 = tl.sqrt_rn(tmp12)
        tmp14 = (tmp8 / tmp13)
        tmp15 = tmp14.to(tl.float32)
        tmp16 = tmp6 * tmp15
        tl.store(out_ptr1 + (r0_1 + 4096*x0), tmp16, r0_mask)


# kernel path: /u/akadam2/torch_compiler_exploration/results/h200/inductor_autotune/cache/tmpcve7uq3d/xo/cxogcbd7ostpge5o2xxkr7iaakwr3mnwnapz3zuf3vrxxedi2rlx.py
# Topologically Sorted Source Nodes: [linear, xf, neg, exp, add_1, truediv_2, to_1, linear_1, mul_2], Original ATen: [aten._unsafe_view, aten._to_copy, aten.neg, aten.exp, aten.add, aten.div, aten.mul]
# Source node to ATen node mapping:
#   add_1 => add_1
#   exp => exp
#   linear => view_1
#   linear_1 => view_3
#   mul_2 => mul_2
#   neg => neg
#   to_1 => convert_element_type_5
#   truediv_2 => div_2
#   xf => convert_element_type_4
# Graph fragment:
#   %mm : Tensor "bf16[4096, 12288][12288, 1]cuda:0" = PlaceHolder[target=mm]
#   %mm_1 : Tensor "bf16[4096, 12288][12288, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %view_1 : Tensor "bf16[1, 4096, 12288][50331648, 12288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1, 4096, 12288]), kwargs = {})
#   %convert_element_type_4 : Tensor "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_1, torch.float32), kwargs = {})
#   %neg : Tensor "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convert_element_type_4,), kwargs = {})
#   %exp : Tensor "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg,), kwargs = {})
#   %add_1 : Tensor "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp, 1.0), kwargs = {})
#   %div_2 : Tensor "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convert_element_type_4, %add_1), kwargs = {})
#   %convert_element_type_5 : Tensor "bf16[1, 4096, 12288][50331648, 12288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%div_2, torch.bfloat16), kwargs = {})
#   %view_3 : Tensor "bf16[1, 4096, 12288][50331648, 12288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [1, 4096, 12288]), kwargs = {})
#   %mul_2 : Tensor "bf16[1, 4096, 12288][50331648, 12288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_5, %view_3), kwargs = {})
#   return %mul_2
import os
from torch._inductor.runtime.runtime_utils import cache_dir

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 67108864}, 
    filename=os.path.join(cache_dir(), 'xo', 'cxogcbd7ostpge5o2xxkr7iaakwr3mnwnapz3zuf3vrxxedi2rlx.py'),
    triton_meta={'signature': {'in_out_ptr0': '*bf16', 'in_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32, xcc_count=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'rank': 1, 'kernel_name': 'triton_poi_fused__to_copy__unsafe_view_add_div_exp_mul_neg_1', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 402653184}, 'backend_hash': 'DDD8EFE4F91E6DBDE6C3FDBDD048DC9B299CBBBB88FA9443D937C547C0B89F50', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': True, 'max_autotune_pointwise': False, 'max_autotune_reduction': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'coordinate_descent_tuning': True, 'coordinate_descent_search_radius': 1, 'coordinate_descent_check_all_directions': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy__unsafe_view_add_div_exp_mul_neg_1(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 50331648
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), None).to(tl.float32)
    tmp8 = tl.load(in_ptr0 + (x0), None).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp2 = -tmp1
    tmp3 = libdevice.exp(tmp2)
    tmp4 = tl.full([1], 1.0, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = (tmp1 / tmp5)
    tmp7 = tmp6.to(tl.float32)
    tmp9 = tmp7 * tmp8
    tl.store(in_out_ptr0 + (x0), tmp9, None)


# kernel path: /u/akadam2/torch_compiler_exploration/results/h200/inductor_autotune/cache/tmpcve7uq3d/xt/cxt32fnul3j5rrrbeicqyebkxxf4mgnjt4tyhmodhuhlx32nc3fd.py
# Topologically Sorted Source Nodes: [linear, xf, neg, exp, add_1, truediv_2, to_1, linear_1, mul_2, linear_2, add_2], Original ATen: [aten._unsafe_view, aten._to_copy, aten.neg, aten.exp, aten.add, aten.div, aten.mul, aten.view, aten.t, aten.mm]
# Source node to ATen node mapping:
#   add_1 => add_1
#   add_2 => add_2
#   exp => exp
#   linear => view_1
#   linear_1 => view_3
#   linear_2 => mm_2, permute_2, view_4, view_5
#   mul_2 => mul_2
#   neg => neg
#   to_1 => convert_element_type_5
#   truediv_2 => div_2
#   xf => convert_element_type_4
# Graph fragment:
#   %mul_2 : Tensor "bf16[1, 4096, 12288][50331648, 12288, 1]cuda:0" = PlaceHolder[target=mul_2]
#   %arg4_1 : Tensor "bf16[4096, 12288][12288, 1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg0_1 : Tensor "bf16[1, 4096, 4096][16777216, 4096, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %mm_2 : Tensor "bf16[4096, 4096][4096, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %view_1 : Tensor "bf16[1, 4096, 12288][50331648, 12288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1, 4096, 12288]), kwargs = {})
#   %convert_element_type_4 : Tensor "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_1, torch.float32), kwargs = {})
#   %neg : Tensor "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convert_element_type_4,), kwargs = {})
#   %exp : Tensor "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg,), kwargs = {})
#   %add_1 : Tensor "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp, 1.0), kwargs = {})
#   %div_2 : Tensor "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convert_element_type_4, %add_1), kwargs = {})
#   %convert_element_type_5 : Tensor "bf16[1, 4096, 12288][50331648, 12288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%div_2, torch.bfloat16), kwargs = {})
#   %view_3 : Tensor "bf16[1, 4096, 12288][50331648, 12288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [1, 4096, 12288]), kwargs = {})
#   %mul_2 : Tensor "bf16[1, 4096, 12288][50331648, 12288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_5, %view_3), kwargs = {})
#   %view_4 : Tensor "bf16[4096, 12288][12288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_2, [4096, 12288]), kwargs = {})
#   %permute_2 : Tensor "bf16[12288, 4096][1, 12288]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%arg4_1, [1, 0]), kwargs = {})
#   %mm_2 : Tensor "bf16[4096, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_4, %permute_2), kwargs = {})
#   %view_5 : Tensor "bf16[1, 4096, 4096][16777216, 4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 4096, 4096]), kwargs = {})
#   %add_2 : Tensor "bf16[1, 4096, 4096][16777216, 4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg0_1, %view_5), kwargs = {})
#   return %mm_2,%add_2

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.template(

num_stages=4,
num_warps=8,
triton_meta={'signature': {'arg_A': '*bf16', 'arg_B': '*bf16', 'in_ptr2': '*bf16', 'out_ptr1': '*bf16'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32, xcc_count=None), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
inductor_meta={'kernel_name': 'triton_tem_fused__to_copy__unsafe_view_add_div_exp_mm_mul_neg_t_view_2', 'backend_hash': 'DDD8EFE4F91E6DBDE6C3FDBDD048DC9B299CBBBB88FA9443D937C547C0B89F50', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': True, 'max_autotune_pointwise': False, 'max_autotune_reduction': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'coordinate_descent_tuning': True, 'coordinate_descent_search_radius': 1, 'coordinate_descent_check_all_directions': False, 'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'config_args': {'EVEN_K': True, 'USE_FAST_ACCUM': False, 'ACC_TYPE': 'tl.float32', 'BLOCK_M': 128, 'BLOCK_N': 256, 'BLOCK_K': 64, 'GROUP_M': 8, 'ALLOW_TF32': False}},

)
@triton.jit
def triton_tem_fused__to_copy__unsafe_view_add_div_exp_mm_mul_neg_t_view_2(arg_A, arg_B, in_ptr2, out_ptr1):
    EVEN_K : tl.constexpr = True
    USE_FAST_ACCUM : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    BLOCK_M : tl.constexpr = 128
    BLOCK_N : tl.constexpr = 256
    BLOCK_K : tl.constexpr = 64
    GROUP_M : tl.constexpr = 8
    ALLOW_TF32 : tl.constexpr = False
    INDEX_DTYPE : tl.constexpr = tl.int32
    A = arg_A
    B = arg_B

    M = 4096
    N = 4096
    K = 12288
    if M * N == 0:
        # early exit due to zero-size input(s)
        return
    stride_am = 12288
    stride_ak = 1
    stride_bk = 1
    stride_bn = 12288

    # based on triton.ops.matmul
    pid = tl.program_id(0).to(INDEX_DTYPE)
    grid_m = (M + BLOCK_M - 1) // BLOCK_M
    grid_n = (N + BLOCK_N - 1) // BLOCK_N

    # re-order program ID for better L2 performance
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // (group_size)
    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(INDEX_DTYPE)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(INDEX_DTYPE)
    if ((stride_am == 1 and stride_ak == M) or (stride_am == K and stride_ak == 1)) and (M >= BLOCK_M and K > 1):
        offs_a_m = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    else:
        offs_a_m = rm % M
    if ((stride_bk == 1 and stride_bn == K) or (stride_bk == N and stride_bn == 1)) and (N >= BLOCK_N and K > 1):
        offs_b_n = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)
    else:
        offs_b_n = rn % N
    offs_k = tl.arange(0, BLOCK_K).to(INDEX_DTYPE)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=ACC_TYPE)

    for k_idx in range(0, tl.cdiv(K, BLOCK_K)):

        a_k_idx_vals = offs_k[None, :] + (k_idx * BLOCK_K)
        b_k_idx_vals = offs_k[:, None] + (k_idx * BLOCK_K)

        idx_m = offs_a_m[:, None]
        idx_n = a_k_idx_vals
        xindex = idx_n + 12288*idx_m
        a = tl.load(A + (xindex))

        idx_m = b_k_idx_vals
        idx_n = offs_b_n[None, :]
        xindex = idx_n + 4096*idx_m
        b = tl.load(B + ((tl.broadcast_to(idx_m + 12288*idx_n, [BLOCK_K, BLOCK_N])).broadcast_to(xindex.shape)))


        acc += tl.dot(a, b, allow_tf32=ALLOW_TF32, out_dtype=ACC_TYPE)


    # rematerialize rm and rn to save registers
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(INDEX_DTYPE)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(INDEX_DTYPE)
    idx_m = rm[:, None]
    idx_n = rn[None, :]
    mask = (idx_m < M) & (idx_n < N)

    # inductor generates a suffix
    xindex = idx_n + 4096*idx_m
    tmp0 = acc.to(tl.bfloat16)
    tmp1 = tmp0.to(tl.float32)
    tmp2 = tl.load(in_ptr2 + (tl.broadcast_to(xindex, [BLOCK_M, BLOCK_N])), mask).to(tl.float32)
    tmp3 = tmp2 + tmp1
    tl.store(out_ptr1 + (tl.broadcast_to(xindex, [BLOCK_M, BLOCK_N])), tmp3, mask)


async_compile.wait(globals())
del async_compile

class Runner:
    def __init__(self, partitions):
        self.partitions = partitions

    def recursively_apply_fns(self, fns):
        new_callables = []
        for fn, c in zip(fns, self.partitions):
            new_callables.append(fn(c))
        self.partitions = new_callables

    def call(self, args):
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1 = args
        args.clear()
        assert_size_stride_grouped((arg0_1, arg1_1), ((1, 4096, 4096), (4096, )), ((16777216, 4096, 1), (1, )), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg0_1 = copy_if_misaligned(arg0_1)
            buf1 = empty_strided_cuda((1, 4096, 4096), (16777216, 4096, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [x, mul, sum_1, mean_squared_x, add, sqrt, x_1, to, mul_1], Original ATen: [aten._to_copy, aten.mul, aten.sum, aten.div, aten.add, aten.sqrt]
            # [Provenance debug handles] triton_red_fused__to_copy_add_div_mul_sqrt_sum_0:1
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__to_copy_add_div_mul_sqrt_sum_0.run(arg0_1, arg1_1, buf1, 4096, 4096, stream=raw_stream0)
            del arg1_1
            assert_size_stride(arg2_1, (12288, 4096), (4096, 1), 'input')
            buf2 = empty_strided_cuda((4096, 12288), (12288, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [x, mean_squared_x, add, sqrt, x_1, to, mul_1, linear], Original ATen: [aten._to_copy, aten.div, aten.add, aten.sqrt, aten.mul, aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:2
            extern_kernels.mm(reinterpret_tensor(buf1, (4096, 4096), (4096, 1), 0), reinterpret_tensor(arg2_1, (4096, 12288), (1, 4096), 0), out=buf2)
            del arg2_1
            assert_size_stride(arg3_1, (12288, 4096), (4096, 1), 'input')
            buf3 = empty_strided_cuda((4096, 12288), (12288, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [linear_1], Original ATen: [aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:3
            extern_kernels.mm(reinterpret_tensor(buf1, (4096, 4096), (4096, 1), 0), reinterpret_tensor(arg3_1, (4096, 12288), (1, 4096), 0), out=buf3)
            del arg3_1
            del buf1
            buf4 = reinterpret_tensor(buf2, (1, 4096, 12288), (50331648, 12288, 1), 0); del buf2  # reuse
            # Topologically Sorted Source Nodes: [linear, xf, neg, exp, add_1, truediv_2, to_1, linear_1, mul_2], Original ATen: [aten._unsafe_view, aten._to_copy, aten.neg, aten.exp, aten.add, aten.div, aten.mul]
            # [Provenance debug handles] triton_poi_fused__to_copy__unsafe_view_add_div_exp_mul_neg_1:4
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_view_add_div_exp_mul_neg_1.run(buf4, buf3, 50331648, stream=raw_stream0)
            del buf3
            assert_size_stride(arg4_1, (4096, 12288), (12288, 1), 'input')
            buf6 = empty_strided_cuda((1, 4096, 4096), (16777216, 4096, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [linear, xf, neg, exp, add_1, truediv_2, to_1, linear_1, mul_2, linear_2, add_2], Original ATen: [aten._unsafe_view, aten._to_copy, aten.neg, aten.exp, aten.add, aten.div, aten.mul, aten.view, aten.t, aten.mm]
            # [Provenance debug handles] triton_tem_fused__to_copy__unsafe_view_add_div_exp_mm_mul_neg_t_view_2:5
            raw_stream0 = get_raw_stream(0)
            triton_tem_fused__to_copy__unsafe_view_add_div_exp_mm_mul_neg_t_view_2.run(buf4, arg4_1, arg0_1, buf6, 512, 1, 1, stream=raw_stream0)
            del arg0_1
            del arg4_1
            del buf4
        return (buf6, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((1, 4096, 4096), (16777216, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg1_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg2_1 = rand_strided((12288, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg3_1 = rand_strided((12288, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg4_1 = rand_strided((4096, 12288), (12288, 1), device='cuda:0', dtype=torch.bfloat16)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

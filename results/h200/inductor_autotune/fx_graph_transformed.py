class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "bf16[1, 4096, 4096]", arg1_1: "bf16[4096]", arg2_1: "bf16[12288, 4096]", arg3_1: "bf16[12288, 4096]", arg4_1: "bf16[4096, 12288]"):
        # File: /u/akadam2/torch_compiler_exploration/mlp.py:18 in forward, code: x = x.float()
        convert_element_type: "f32[1, 4096, 4096]" = torch.ops.prims.convert_element_type.default(arg0_1, torch.float32)

        # File: /u/akadam2/torch_compiler_exploration/mlp.py:19 in forward, code: mean_squared_x = (x*x).sum(dim = -1, keepdim = True) / x.shape[-1]
        mul: "f32[1, 4096, 4096]" = torch.ops.aten.mul.Tensor(convert_element_type, convert_element_type)
        sum_1: "f32[1, 4096, 1]" = torch.ops.aten.sum.dim_IntList(mul, [-1], True);  mul = None
        div: "f32[1, 4096, 1]" = torch.ops.aten.div.Tensor(sum_1, 4096);  sum_1 = None

        # File: /u/akadam2/torch_compiler_exploration/mlp.py:20 in forward, code: x = x /torch.sqrt(mean_squared_x + self.eps)
        add: "f32[1, 4096, 1]" = torch.ops.aten.add.Tensor(div, 1e-06);  div = None
        sqrt: "f32[1, 4096, 1]" = torch.ops.aten.sqrt.default(add);  add = None
        div_1: "f32[1, 4096, 4096]" = torch.ops.aten.div.Tensor(convert_element_type, sqrt);  convert_element_type = sqrt = None

        # File: /u/akadam2/torch_compiler_exploration/mlp.py:22 in forward, code: return self.weight * x.to(dtype)
        convert_element_type_1: "bf16[1, 4096, 4096]" = torch.ops.prims.convert_element_type.default(div_1, torch.bfloat16);  div_1 = None
        mul_1: "bf16[1, 4096, 4096]" = torch.ops.aten.mul.Tensor(arg1_1, convert_element_type_1);  arg1_1 = convert_element_type_1 = None

        # File: /u/akadam2/torch_compiler_exploration/mlp.py:32 in forward, code: return self.down_proj(silu(self.gate_proj(x)) * self.up_proj(x))
        view: "bf16[4096, 4096]" = torch.ops.aten.reshape.default(mul_1, [4096, 4096])
        permute: "bf16[4096, 12288]" = torch.ops.aten.permute.default(arg2_1, [1, 0]);  arg2_1 = None
        mm: "bf16[4096, 12288]" = torch.ops.aten.mm.default(view, permute);  view = permute = None
        view_1: "bf16[1, 4096, 12288]" = torch.ops.aten.reshape.default(mm, [1, 4096, 12288]);  mm = None

        # File: /u/akadam2/torch_compiler_exploration/mlp.py:7 in silu, code: xf = x.float()
        convert_element_type_4: "f32[1, 4096, 12288]" = torch.ops.prims.convert_element_type.default(view_1, torch.float32);  view_1 = None

        # File: /u/akadam2/torch_compiler_exploration/mlp.py:8 in silu, code: return (xf / (1.0 + torch.exp(-xf))).to(x.dtype)
        neg: "f32[1, 4096, 12288]" = torch.ops.aten.neg.default(convert_element_type_4)
        exp: "f32[1, 4096, 12288]" = torch.ops.aten.exp.default(neg);  neg = None
        add_1: "f32[1, 4096, 12288]" = torch.ops.aten.add.Tensor(exp, 1.0);  exp = None
        div_2: "f32[1, 4096, 12288]" = torch.ops.aten.div.Tensor(convert_element_type_4, add_1);  convert_element_type_4 = add_1 = None
        convert_element_type_5: "bf16[1, 4096, 12288]" = torch.ops.prims.convert_element_type.default(div_2, torch.bfloat16);  div_2 = None

        # File: /u/akadam2/torch_compiler_exploration/mlp.py:32 in forward, code: return self.down_proj(silu(self.gate_proj(x)) * self.up_proj(x))
        view_2: "bf16[4096, 4096]" = torch.ops.aten.reshape.default(mul_1, [4096, 4096]);  mul_1 = None
        permute_1: "bf16[4096, 12288]" = torch.ops.aten.permute.default(arg3_1, [1, 0]);  arg3_1 = None
        mm_1: "bf16[4096, 12288]" = torch.ops.aten.mm.default(view_2, permute_1);  view_2 = permute_1 = None
        view_3: "bf16[1, 4096, 12288]" = torch.ops.aten.reshape.default(mm_1, [1, 4096, 12288]);  mm_1 = None
        mul_2: "bf16[1, 4096, 12288]" = torch.ops.aten.mul.Tensor(convert_element_type_5, view_3);  convert_element_type_5 = view_3 = None
        view_4: "bf16[4096, 12288]" = torch.ops.aten.reshape.default(mul_2, [4096, 12288]);  mul_2 = None
        permute_2: "bf16[12288, 4096]" = torch.ops.aten.permute.default(arg4_1, [1, 0]);  arg4_1 = None
        mm_2: "bf16[4096, 4096]" = torch.ops.aten.mm.default(view_4, permute_2);  view_4 = permute_2 = None
        view_5: "bf16[1, 4096, 4096]" = torch.ops.aten.reshape.default(mm_2, [1, 4096, 4096]);  mm_2 = None

        # File: /u/akadam2/torch_compiler_exploration/mlp.py:42 in forward, code: return x + self.mlp(self.post_attention_layernorm(x))
        add_2: "bf16[1, 4096, 4096]" = torch.ops.aten.add.Tensor(arg0_1, view_5);  arg0_1 = view_5 = None
        return (add_2,)

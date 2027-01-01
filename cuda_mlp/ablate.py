import sys, torch
sys.path.insert(0, "/u/akadam2/torch_compiler_exploration")
from cuda_mlp.bench import make_block, make_x, bench_ms
from cuda_mlp.qwen3_mlp import FusedMLPBlock, ext
E = ext(); block, _ = make_block(); f = FusedMLPBlock.from_block(block)
for S in (4096, 16384):
    x = make_x(S); x2 = x.view(S, 4096); r = E.rms_scale(x2, 1e-6); resbuf = x2.clone()  # reduce-add target
    cases = {"norm+res (shipped)": (r, resbuf), "norm only": (r, None), "res only": (None, resbuf), "neither (= Dec 14 kernel)": (None, None)}
    for name, (rs, res) in cases.items():
        ms = sorted(bench_ms(lambda: E.mlp_forward(x2, f.gate, f.up, f.down, rs, res)) for _ in range(3))[1]
        _, d1, d2, info = E.mlp_forward(x2, f.gate, f.up, f.down, rs, res, True)
        torch.cuda.synchronize()
        eff = lambda d, fl: 100 * fl / 132 / 4096 / d[:, 0].max().item()
        e1 = eff(d1.double().cpu(), 4 * S * 4096 * 12288); e2 = eff(d2.double().cpu(), 2 * S * 4096 * 12288)
        ep2 = 100 * d2[:, 2].double().mean().item() / d2[:, 0].double().mean().item()
        print(f"S={S:<6d} {name:28s} {ms:7.3f} ms  gate+up eff {e1:4.1f}%  down eff {e2:4.1f}%  down epilogue {ep2:4.1f}%", flush=True)

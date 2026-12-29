import torch
import torch.nn as nn
import torch.nn.functional as F


def silu(x):
    xf = x.float()
    return (xf / (1.0 + torch.exp(-xf))).to(x.dtype)

class RMSNorm(nn.Module):
    def __init__(self, d, eps = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype 
        x = x.float()
        mean_squared_x = (x*x).sum(dim = -1, keepdim = True) / x.shape[-1]
        x = x /torch.sqrt(mean_squared_x + self.eps)

        return self.weight * x.to(dtype)

class MLP(nn.Module):
    def __init__(self, d = 4096, I = 12288):
        super().__init__()
        self.up_proj = nn.Linear(in_features = d, out_features = I, bias = False)
        self.gate_proj = nn.Linear(in_features = d, out_features = I, bias = False)
        self.down_proj = nn.Linear(in_features = I, out_features = d, bias = False)

    def forward(self, x):
        return self.down_proj(silu(self.gate_proj(x)) * self.up_proj(x))

class MLPBlock(nn.Module):
    def __init__(self, d = 4096, I = 12288, eps = 1e-6):
        super().__init__()
        
        self.post_attention_layernorm = RMSNorm(d, eps)
        self.mlp = MLP(d, I)

    def forward(self, x):
        return x + self.mlp(self.post_attention_layernorm(x))

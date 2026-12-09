"""
一维定积分算子的数据生成：给定 f 在网格上的采样，真值是 F(x) = ∫_0^x f(t) dt 的解析值。

函数族与 01-DeepOnet/utils.py 完全一致（10 类），区别在于这里直接在整条网格上算出 F，
因为 FNO 学的是「场到场」的映射，不需要查询点这个概念。
"""

import math
from typing import Optional

import torch
import torch.nn.functional as F

# 10 类函数族，与 01-DeepOnet 的 utils.py 保持一致
FAMILIES = [
    "多项式",
    "正弦",
    "余弦",
    "指数",
    "对数",
    "高斯",
    "双曲正切",
    "根式",
    "幂函数",
    "有理函数",
]


def _logcosh(z):
    """数值稳定的 log(cosh(z))，避免大参数下 cosh 溢出。"""
    return F.softplus(2 * z) - z - math.log(2)


def sample_batch(n_samples: int = 512, n_grid: int = 64,
                 device="cpu", generator: Optional[torch.Generator] = None):
    """随机采样一批函数和它们的积分真值。

    Args:
        n_samples: 函数条数。
        n_grid: 网格点数，x = linspace(0, 1, n_grid)。
        device: 张量设备，可传 'cuda' / torch.device。
        generator: 可选的随机数生成器，用于复现（默认不固定种子）。

    Returns:
        f: [n_samples, n_grid]    网格上的函数值
        F: [n_samples, n_grid]    网格上的积分真值，F(0) = 0
        family: [n_samples]       每条函数所属函数族的编号
    """
    device = torch.device(device)
    n_grid = int(n_grid)
    x = torch.linspace(0, 1, n_grid, device=device)

    family = torch.randint(0, 10, (n_samples,), device=device, generator=generator)
    f_out = torch.empty(n_samples, n_grid, device=device)
    F_out = torch.empty(n_samples, n_grid, device=device)

    powers = torch.arange(1, 6, device=device)

    for k in range(10):
        idx = (family == k).nonzero(as_tuple=True)[0]
        nk = idx.numel()
        if nk == 0:
            continue
        xs = x.unsqueeze(0).expand(nk, n_grid)  # [nk, n_grid]

        def rand(*shape):
            return torch.rand(*shape, device=device, generator=generator)

        def randn(*shape):
            return torch.randn(*shape, device=device, generator=generator)

        if k == 0:
            # 多项式 sum c_j x^j, j = 1..5
            c = randn(nk, 5)
            fk = (c.unsqueeze(-1) * xs.unsqueeze(1) ** powers.view(1, 5, 1)).sum(1)
            Fk = (c.unsqueeze(-1) / (powers + 1).view(1, 5, 1)
                  * xs.unsqueeze(1) ** (powers + 1).view(1, 5, 1)).sum(1)
        elif k == 1:
            a = randn(nk, 1)
            b = 0.5 + 2 * rand(nk, 1)
            p = 2 * torch.pi * rand(nk, 1)
            fk = a * torch.sin(b * xs + p)
            Fk = a / b * (torch.cos(p) - torch.cos(b * xs + p))
        elif k == 2:
            a = randn(nk, 1)
            b = 0.5 + 2 * rand(nk, 1)
            p = 2 * torch.pi * rand(nk, 1)
            fk = a * torch.cos(b * xs + p)
            Fk = a / b * (torch.sin(b * xs + p) - torch.sin(p))
        elif k == 3:
            a = randn(nk, 1)
            fk = a * torch.exp(xs)
            Fk = a * (torch.exp(xs) - 1)
        elif k == 4:
            a = randn(nk, 1)
            s = 0.5 + 2 * rand(nk, 1)
            fk = a * torch.log(1 + s * xs)
            Fk = a / s * ((1 + s * xs) * torch.log(1 + s * xs) - s * xs)
        elif k == 5:
            # 高斯：真值用 erf 的解析式，float32 精度不够时临时升 double
            a = randn(nk, 1)
            mu = 0.2 + 0.6 * rand(nk, 1)
            sig = 0.1 + 0.3 * rand(nk, 1)
            fk = a * torch.exp(-((xs - mu) / sig) ** 2)
            erf_diff = torch.erf((xs - mu).double() / sig.double()) + torch.erf(mu.double() / sig.double())
            Fk = (a * sig * math.sqrt(math.pi) / 2 * erf_diff).to(xs.dtype)
        elif k == 6:
            a = randn(nk, 1)
            b = 0.5 + 2 * rand(nk, 1)
            c = 2 * rand(nk, 1) - 1
            fk = a * torch.tanh(b * xs + c)
            Fk = a / b * (_logcosh(b * xs + c) - _logcosh(c))
        elif k == 7:
            a = randn(nk, 1)
            s = 0.5 + 2 * rand(nk, 1)
            fk = a * torch.sqrt(1 + s * xs)
            Fk = 2 * a / (3 * s) * ((1 + s * xs) ** 1.5 - 1)
        elif k == 8:
            a = randn(nk, 1)
            p = 0.5 + 2.5 * rand(nk, 1)
            fk = a * xs ** p
            Fk = a / (p + 1) * xs ** (p + 1)
        else:  # k == 9
            a = randn(nk, 1)
            b = 0.5 + 2.5 * rand(nk, 1)
            fk = a / (1 + b * xs)
            Fk = a / b * torch.log(1 + b * xs)

        f_out[idx] = fk
        F_out[idx] = Fk

    return f_out, F_out, family


def to_model_input(f: torch.Tensor):
    """把函数值 [B, L] 补上坐标通道，得到 FNO 的输入 [B, L, 2]。"""
    B, L = f.shape
    grid = torch.linspace(0, 1, L, device=f.device, dtype=f.dtype)
    x = grid.view(1, L, 1).expand(B, L, 1)
    return torch.cat([f.unsqueeze(-1), x], dim=-1)

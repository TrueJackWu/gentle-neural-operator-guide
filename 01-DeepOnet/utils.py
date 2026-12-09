"""
训练数据生成器：随机造函数 f，并给出它的积分真值 F(x) = ∫_0^x f(t) dt。

这里有一个小设计：不固定网格、也不固定批大小，每次调用都重新抽
- 每条函数从 10 类函数族里随机挑一类（见 FUNCTION_FAMILIES）；
- 系数、频率、相位等参数全随机；
- 每条函数随机生成 check_num 个查询点，其中强制包含 x = 0 和 x = 1。

好处是模型看到的是「函数空间里的一大片」，而不是某几个固定样本，
之后在 test_mul.py 里就能直接测它对没见过函数族的泛化能力。
"""

import math
from typing import Union

import torch
import torch.nn.functional as F

# 10 类函数族，和 generate_random_function 里的 k = 0..9 一一对应
FUNCTION_FAMILIES = [
    "多项式  sum a_k x^k  (k=1..5)",
    "正弦    a·sin(bx+p)",
    "余弦    a·cos(bx+p)",
    "指数    a·exp(x)",
    "对数    a·ln(1+sx)",
    "高斯    a·exp(-((x-μ)/σ)^2)",
    "双曲正切 a·tanh(bx+c)",
    "根式    a·sqrt(1+sx)",
    "幂函数  a·x^p",
    "有理    a/(1+bx)",
]


def _logcosh(z):
    """数值稳定的 log(cosh(z))，避免大参数下 cosh 溢出。"""
    return F.softplus(2 * z) - z - math.log(2)


def generate_random_function(num_points: int = 100, batch_size: int = 128,
                             check_num: int = 8,
                             device: Union[str, torch.device] = "cpu"):
    """
    Args:
        num_points: 固定网格采样点数（网格为 x = linspace(0, 1, num_points)）。
        batch_size: 函数条数。
        check_num: 每条函数同时监督的查询点个数。
        device: 张量创建设备，可传 'cuda' / 'cuda:0' / torch.device，直接在该设备上生成。

    Returns:
        train_data: (batch_size, num_points)，固定网格上的函数值 f(x)。
        test_labels: (batch_size, 2, check_num)，
            test_labels[:, 0, :] = 查询点 xq，
            test_labels[:, 1, :] = 积分真值 F(xq) = ∫_0^{xq} f(t) dt。
        所有张量均在 device 上。
    """
    # 允许直接传 'cuda' / 'cpu' 字符串，也允许传 torch.device，统一成 torch.device
    device = torch.device(device)
    x = torch.linspace(0, 1, num_points, device=device)
    assert check_num >= 2, "check_num 至少为 2，才能同时容纳 0 和 1"
    xq = torch.cat([
        torch.zeros(batch_size, 1, device=device),
        torch.rand(batch_size, check_num - 2, device=device),
        torch.ones(batch_size, 1, device=device),
    ], dim=1)

    # 每条函数随机抽一类（共 10 类）
    label = torch.randint(0, 10, (batch_size,), device=device)

    # 预分配输出
    train_data = torch.empty(batch_size, num_points, device=device)
    F_out = torch.empty(batch_size, check_num, device=device)

    # ---- 按 label 分组，只计算实际出现的类别 ----
    # 提前准备多项式相关的索引
    powers = torch.arange(1, 6, device=device)
    i5 = torch.arange(5, device=device)

    for k in range(10):
        idx = (label == k).nonzero(as_tuple=True)[0]
        num_k = idx.numel()
        if num_k == 0:
            continue
        xqk = xq[idx]  # (num_k, check_num)

        if k == 0:
            # 多项式
            coeffs = torch.randn(num_k, 5, device=device)
            fk = (coeffs[:, None, :] * (x[None, :, None] ** i5[None, None, :])).sum(-1)
            Fk = ((coeffs[:, None, :] / powers) * (xqk[:, :, None] ** powers)).sum(-1)
        elif k == 1:
            a = torch.randn(num_k, 1, device=device)
            b = 0.5 + 2 * torch.rand(num_k, 1, device=device)
            p = 2 * torch.pi * torch.rand(num_k, 1, device=device)
            fk = a * torch.sin(b * x[None, :] + p)
            Fk = a / b * (torch.cos(p) - torch.cos(b * xqk + p))
        elif k == 2:
            a = torch.randn(num_k, 1, device=device)
            b = 0.5 + 2 * torch.rand(num_k, 1, device=device)
            p = 2 * torch.pi * torch.rand(num_k, 1, device=device)
            fk = a * torch.cos(b * x[None, :] + p)
            Fk = a / b * (torch.sin(b * xqk + p) - torch.sin(p))
        elif k == 3:
            a = torch.randn(num_k, 1, device=device)
            fk = a * torch.exp(x[None, :])
            Fk = a * (torch.exp(xqk) - 1)
        elif k == 4:
            a = torch.randn(num_k, 1, device=device)
            s = 0.5 + 2 * torch.rand(num_k, 1, device=device)
            fk = a * torch.log(1 + s * x[None, :])
            Fk = a / s * ((1 + s * xqk) * torch.log(1 + s * xqk) - s * xqk)
        elif k == 5:
            # 高斯：真值靠 erf 解析给出；erf 在 float32 下精度不够，临时升 double 再降回来
            a = torch.randn(num_k, 1, device=device)
            mu = 0.2 + 0.6 * torch.rand(num_k, 1, device=device)
            sig = 0.1 + 0.3 * torch.rand(num_k, 1, device=device)
            fk = a * torch.exp(-(((x[None, :] - mu) / sig) ** 2))
            erf_diff = (torch.erf(((xqk - mu) / sig).double())
                        + torch.erf((mu / sig).double()))
            Fk = (a * sig * math.sqrt(math.pi) / 2 * erf_diff).to(xqk.dtype)
        elif k == 6:
            a = torch.randn(num_k, 1, device=device)
            b = 0.5 + 2 * torch.rand(num_k, 1, device=device)
            c = 2 * torch.rand(num_k, 1, device=device) - 1
            fk = a * torch.tanh(b * x[None, :] + c)
            Fk = a / b * (_logcosh(b * xqk + c) - _logcosh(c))
        elif k == 7:
            a = torch.randn(num_k, 1, device=device)
            s = 0.5 + 2 * torch.rand(num_k, 1, device=device)
            fk = a * torch.sqrt(1 + s * x[None, :])
            Fk = 2 * a / (3 * s) * ((1 + s * xqk) ** 1.5 - 1)
        elif k == 8:
            a = torch.randn(num_k, 1, device=device)
            p = 0.5 + 2.5 * torch.rand(num_k, 1, device=device)
            fk = a * x[None, :] ** p
            Fk = a / (p + 1) * xqk ** (p + 1)
        else:  # k == 9
            a = torch.randn(num_k, 1, device=device)
            b = 0.5 + 2.5 * torch.rand(num_k, 1, device=device)
            fk = a / (1 + b * x[None, :])
            Fk = a / b * torch.log(1 + b * xqk)

        train_data[idx] = fk
        F_out[idx] = Fk

    test_labels = torch.stack([xq, F_out], dim=1)
    return train_data, test_labels

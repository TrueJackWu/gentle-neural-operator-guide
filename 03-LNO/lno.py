"""
局部神经算子（LNO）的教学版实现。

核心思想只有一句话：**把函数切成互相重叠的小窗口，每个窗口内做低阶谱展开，
窗口之间靠重叠拼接，这样网络就只在局部起作用，感受野可以算得出来**。

一个 LNO block 由两条路并联：
    谱路  ：分块 Legendre 投影 → 模态间线性混合 → 分块重建
    物理路：两层 3×3 卷积
两路各自裁掉边缘，对齐到同一块内部区域后相加，再过 GELU。

对照论文：Ye, Li, Qin, CMAAE 2024, 427:117062（arXiv:2203.08145）。

矩阵有两套来源，用法一致（都是 (m, n)）：
    legendres/LegendreConv{n}.mat   作者发布的原版矩阵，`load_legendre_pair` 读，默认优先用
    legendre_pair()                 本文件数值构造的替代品，文件缺失时自动顶上

关键量（默认 n=16, m=8, k=2）：
    n      一维窗口长度
    m      每个窗口保留的模态数，二维即 m²
    k      覆盖数：每个点被 k 个窗口（二维 k² 个）覆盖
    stride 窗口步长 n // k = 8
    border 谱路每侧裁掉 stride·(k−1) = 8，只留覆盖完整的内部区域
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_WINDOW = 16   # 窗口长度 n
N_MODES = 8     # 保留模态数 m
COVER = 2       # 覆盖数 k

MAT_DIR = Path(__file__).resolve().parent / "legendres"


def _validate_nm(n: int, m: int):
    """窗口长度与模态数的基本约束，避免静默生成错误形状的矩阵。"""
    if n < 2 or not 1 <= m <= n:
        raise ValueError(f"需要 n >= 2 且 1 <= m <= n，得到 n={n}, m={m}")


def load_legendre_pair(n: int = N_WINDOW, m: int = N_MODES, mat_dir: Path = MAT_DIR):
    """从作者发布的 legendres/LegendreConv{n}.mat 里取前 m 个模态。

    文件里存的是 (n, n) 的 forward / backward，只截取前 m 行就是低通截断。
    找不到文件时返回 None，由调用方退回数值构造。

    Returns:
        (forward, backward) 各 (m, n) 的 float64 数组，或 None。
    """
    path = Path(mat_dir) / f"LegendreConv{n}.mat"
    if not path.exists():
        return None
    _validate_nm(n, m)
    import scipy.io
    raw = scipy.io.loadmat(path)
    forward = np.ascontiguousarray(raw["forward"][:m], dtype=np.float64)
    backward = np.ascontiguousarray(raw["backward"][:m], dtype=np.float64)
    if forward.shape != (m, n) or backward.shape != (m, n):
        raise ValueError(f"{path.name} 的矩阵形状应为 {(m, n)}，"
                         f"实际为 {forward.shape} / {backward.shape}")
    return forward, backward


def legendre_pair(n: int = N_WINDOW, m: int = N_MODES):
    """在窗口 [-1, 1] 的 n 个等距点上构造 Legendre 正/反变换矩阵。

    正变换取最小二乘意义下的投影矩阵：
        forward = (PᵀP)⁻¹Pᵀ，P[i, k] = P_k(x_i)
    反变换就是基函数的取值矩阵：
        backward = Pᵀ
    两者合起来 B'ᵀA = P(PᵀP)⁻¹Pᵀ 是一个正交投影，把窗口内的函数投到
    前 m 个 Legendre 多项式张成的子空间上。对角增益落在 [0, 1]，不会放大；
    但 m < n 时仍有截断误差，边缘的对角增益更小，不能把它当成无损重建。

    Args:
        n: 窗口长度（采样点数）。
        m: 保留的模态数，必须 ≤ n。

    Returns:
        (forward, backward)，均为 (m, n) 的 float64 数组。
    """
    _validate_nm(n, m)
    x = np.linspace(-1.0, 1.0, n)
    P = np.polynomial.legendre.legvander(x, m - 1)   # (n, m)
    forward = np.linalg.pinv(P)                      # (m, n)
    backward = P.T                                   # (m, n)
    return forward, backward


def _geometry(n: int, k: int):
    """由窗口长度与覆盖数推出步长与每侧裁边宽。"""
    if k < 1 or n % k:
        raise ValueError(f"n 必须能被 k 整除，得到 n={n}, k={k}")
    stride = n // k
    return stride, stride * (k - 1)


def _frozen_block(mat: np.ndarray, k: int):
    """把 1D 变换矩阵外积成 2D 核。

    正反两支各除一次 k，合起来 1/k²，这是重叠窗口拼接时的归一化常数。
    """
    kernel = torch.from_numpy(mat).float()
    kernel = torch.kron(kernel, kernel) / k
    return kernel


class SpectralBlock(nn.Module):
    """谱层：分块 Legendre 投影 → 逐通道模态混合 → 分块重建。"""

    def __init__(self, forward, backward, channel: int = 1, k: int = COVER):
        super().__init__()
        n, m = forward.shape[1], forward.shape[0]
        self.n, self.modes_1d, self.k = int(n), int(m), int(k)
        self.stride, self.border_crop = _geometry(self.n, self.k)
        self.channel = int(channel)
        self.modes_2d = self.modes_1d ** 2

        # 正/反变换核冻结，不参与训练
        self.analysis = nn.Conv2d(1, self.modes_2d, kernel_size=self.n,
                                  stride=self.stride, bias=False)
        self.analysis.weight = nn.Parameter(
            _frozen_block(forward, self.k).view_as(self.analysis.weight), requires_grad=False)

        self.synthesis = nn.ConvTranspose2d(self.modes_2d, 1, kernel_size=self.n,
                                            stride=self.stride, bias=False)
        self.synthesis.weight = nn.Parameter(
            _frozen_block(backward, self.k).view_as(self.synthesis.weight), requires_grad=False)

        # 模态之间的线性混合：每个通道各自一套 m²×m² 权重
        width = self.channel * self.modes_2d
        self.mix = nn.Conv2d(width, width, kernel_size=1, groups=self.channel, bias=False)

    def forward(self, x):
        """[B, C, H, W] -> [B, C, H-2border, W-2border]"""
        b, c, h, w = x.shape
        coef = self.analysis(x.reshape(b * c, 1, h, w))
        coef = self.mix(coef.reshape(b, c * self.modes_2d, *coef.shape[-2:]))
        rec = self.synthesis(coef.reshape(b * c, self.modes_2d, *coef.shape[-2:]))
        rec = rec.reshape(b, c, *rec.shape[-2:])

        # 边缘窗口覆盖不满 k² 次，幅值会偏小，直接裁掉（论文称 corrosion）
        bd = self.border_crop
        return rec[..., bd:h - bd, bd:w - bd]


class PhysicalBlock(nn.Module):
    """物理层：两层 3×3 valid 卷积，每侧共收缩 2 个点。"""

    border_crop = 2

    def __init__(self, channel: int = 1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channel, channel, 3, bias=False),
            nn.GELU(),
            nn.Conv2d(channel, channel, 3, bias=False),
        )

    def forward(self, x):
        return self.layers(x)


class LNOBlock(nn.Module):
    """谱路 + 物理路，裁到同一块内部区域相加后激活。"""

    def __init__(self, forward, backward, channel: int = 1, k: int = COVER):
        super().__init__()
        self.spectral = SpectralBlock(forward, backward, channel=channel, k=k)
        self.physical = PhysicalBlock(channel=channel)
        if self.spectral.border_crop < PhysicalBlock.border_crop:
            raise ValueError("谱路裁边小于物理路收缩，两路对不齐：请加大 n 或减小 k")

    def forward(self, x):
        spec = self.spectral(x)
        phys = self.physical(x)
        gap = self.spectral.border_crop - PhysicalBlock.border_crop
        if gap:
            phys = phys[..., gap:-gap, gap:-gap]
        return F.gelu(spec + phys)


class LNO(nn.Module):
    """提升（3×3）→ N 个 LNOBlock → 投影（1×1 → GELU → 1×1）。

    补边由调用方负责：本网络内部全是 valid 卷积，输入每侧先补
    `output_margin` 个点，输出才与原始网格同尺寸。补什么边界条件
    （周期 / 常值 / 对称）正是「定解条件」的事，留给使用者决定。
    """

    def __init__(self, forward, backward, num_blocks: int = 1, channel: int = 16,
                 in_channels: int = 1, out_channels: int = 1, k: int = COVER,
                 head_width: int = 128):
        super().__init__()
        self.num_blocks = int(num_blocks)
        self.k = int(k)
        stride, border = _geometry(forward.shape[1], self.k)
        self.stride, self.border_crop = stride, border

        # 单侧感受野半径 = 每块收缩量 × 块数 + 提升层那 1 个点
        self.receptive_radius = border * self.num_blocks + 1
        self.output_margin = self.receptive_radius

        self.lifting = nn.Conv2d(in_channels, channel, 3, bias=False)
        self.blocks = nn.ModuleList(
            [LNOBlock(forward, backward, channel=channel, k=self.k)
             for _ in range(self.num_blocks)]
        )
        self.head_expand = nn.Conv2d(channel, head_width, 1, bias=False)
        self.head_out = nn.Conv2d(head_width, out_channels, 1, bias=False)

    def forward(self, x):
        """输入已补边：[B, C, L+2M, L+2M] -> [B, C, L, L]"""
        h, w = x.shape[-2:]
        margin = self.output_margin
        logic_h, logic_w = h - 2 * margin, w - 2 * margin
        if min(h, w) < 4 * margin + 1:
            raise ValueError(f"输入 {h}×{w} 太小，补边后至少需要 {4 * margin + 1}")

        # 谱路要求 (边长 - n) 能被 stride 整除，差一点就在右下补，出口再裁掉
        extra_h = -(logic_h - self.n_window()) % self.stride
        extra_w = -(logic_w - self.n_window()) % self.stride
        if extra_h or extra_w:
            x = F.pad(x, (0, extra_w, 0, extra_h), "circular")

        x = self.lifting(x)
        for block in self.blocks:
            x = block(x)
        x = self.head_out(F.gelu(self.head_expand(x)))

        if extra_h or extra_w:
            x = x[..., :logic_h, :logic_w]
        return x

    def n_window(self):
        """窗口长度，从谱层的卷积核尺寸读，避免再存一份。"""
        return self.blocks[0].spectral.n if self.num_blocks else N_WINDOW


def build_lno(num_blocks: int = 1, channel: int = 16, n: int = N_WINDOW,
              m: int = N_MODES, k: int = COVER, in_channels: int = 1,
              out_channels: int = 1, device=None, filters: str = "auto"):
    """按 (n, m, k) 造一个 LNO。

    filters:
        auto     有 legendres/LegendreConv{n}.mat 就用原版矩阵，否则数值构造
        mat      必须用原版矩阵，缺文件直接报错
        numeric  强制用 legendre_pair() 数值构造的那套
    """
    if filters not in ("auto", "mat", "numeric"):
        raise ValueError(f"filters 只能是 auto / mat / numeric，得到 {filters}")

    pair = load_legendre_pair(n, m) if filters in ("auto", "mat") else None
    if pair is None:
        if filters == "mat":
            raise FileNotFoundError(f"找不到 {MAT_DIR / f'LegendreConv{n}.mat'}")
        pair = legendre_pair(n, m)
        filter_source = "numeric"
    else:
        filter_source = "mat"
    forward, backward = pair

    net = LNO(forward, backward, num_blocks=num_blocks, channel=channel,
              in_channels=in_channels, out_channels=out_channels, k=k)
    # auto 只是选择策略；权重里必须记录真正使用的矩阵，否则换机器后可能静默换核
    net.filter_source = filter_source
    return net.to(device) if device is not None else net

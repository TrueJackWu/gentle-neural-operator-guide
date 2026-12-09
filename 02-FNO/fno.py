"""
FNO 最小实现：用谱卷积学习一维定积分算子 F(x) = ∫_0^x f(t) dt。

与 01-DeepOnet 学的算子相同，区别在结构：
    DeepONet 把函数压成系数、再按坐标索引；
    FNO 直接在「场」上做变换，输入输出都是网格上的场。

每一层谱卷积做的事（对照讲义 p.25-26）：
    ① 傅里叶正变换 rfft，取前 modes 个低频模态；
    ② 模态之间用可学习的复权重混合；
    ③ 逆变换回物理空间，丢掉的高频不参与计算；
    ④ 与一条 1×1 卷积支路相加，再过 GELU。

运行
    python fno.py                          # 默认 300 epoch，网格在 32/64/128 之间轮换
    python fno.py --epochs 30              # 快速跑通
    python fno.py --resolutions 64         # 只在 64 网格上训练
权重默认保存到脚本同目录的 fno_model.pth。
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn

import data

BASE_DIR = Path(__file__).resolve().parent

MODES = 16          # 保留的低频模态数
WIDTH = 32          # 隐层通道数
N_LAYERS = 4        # 谱卷积层数
DEFAULT_EPOCHS = 300
BATCH_SIZE = 32
N_TRAIN = 1024


class SpectralConv1d(nn.Module):
    """一维谱卷积：低频模态上做通道混合，等价于「傅里叶变换 → 线性映射 → 逆变换」。"""

    def __init__(self, in_channels: int, out_channels: int, modes: int):
        super().__init__()
        self.modes = modes
        scale = 1.0 / (in_channels * out_channels)
        # 复权重：(输入通道, 输出通道, 模态数)
        self.weights = nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes, dtype=torch.cfloat)
        )

    def forward(self, x):
        """x: [B, C, L] -> [B, C', L]"""
        xf = torch.fft.rfft(x, dim=-1)
        m = min(self.modes, xf.shape[-1])
        out = torch.zeros_like(xf)
        # 只在前 m 个模态上做混合，其余模态保持为 0，相当于谱截断
        out[..., :m] = torch.einsum("bil,iol->bol", xf[..., :m], self.weights[..., :m])
        return torch.fft.irfft(out, n=x.shape[-1], dim=-1)


class FNO1d(nn.Module):
    """提升 → 若干「谱卷积 + 1×1 卷积」层 → 投影。"""

    def __init__(self, modes: int = MODES, width: int = WIDTH,
                 n_layers: int = N_LAYERS, in_channels: int = 2, out_channels: int = 1):
        super().__init__()
        self.lift = nn.Linear(in_channels, width)
        self.spectral = nn.ModuleList(
            [SpectralConv1d(width, width, modes) for _ in range(n_layers)]
        )
        self.pointwise = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(n_layers)])
        self.project = nn.Sequential(
            nn.Linear(width, 128),
            nn.GELU(),
            nn.Linear(128, out_channels),
        )

    def forward(self, x):
        """x: [B, L, 2]（函数值 + 坐标）-> [B, L, 1]"""
        h = self.lift(x).permute(0, 2, 1)          # [B, width, L]
        for spec, point in zip(self.spectral, self.pointwise):
            h = torch.nn.functional.gelu(spec(h) + point(h))
        h = h.permute(0, 2, 1)                     # [B, L, width]
        return self.project(h)


def relative_l2(pred, target, eps: float = 1e-8):
    """整批相对 L2 误差：||pred - target|| / ||target||。

    不用逐样本相除：偶尔有函数幅度接近 0 的样本，分母极小会让 loss 爆掉。
    """
    diff = torch.norm((pred - target).reshape(-1))
    base = torch.norm(target.reshape(-1)) + eps
    return diff / base


def main():
    parser = argparse.ArgumentParser(description="训练 FNO 学习定积分算子")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="训练轮数")
    parser.add_argument("--n-train", type=int, default=N_TRAIN, help="训练样本数")
    parser.add_argument("--resolutions", default="32,64,128",
                        help="训练时轮换使用的网格点数，逗号分隔；给单个值即固定分辨率")
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda")
    parser.add_argument("--no-resample", action="store_true",
                        help="改为采样一次后反复使用（默认每轮重新采样）")
    parser.add_argument("--out", default=str(BASE_DIR / "fno_model.pth"), help="权重保存路径")
    args = parser.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    print(f"使用设备: {device}")

    model = FNO1d().to(device)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"模型参数: {n_param:,}，每轮样本: {args.n_train}，"
          f"训练网格: {args.resolutions}")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    resolutions = [int(r) for r in args.resolutions.split(",")]
    n_batch = max(1, args.n_train // BATCH_SIZE)

    def build_dataset(n_grid):
        f_, F_ = data.sample_batch(args.n_train, n_grid, device=device)[:2]
        return data.to_model_input(f_), F_.unsqueeze(-1)

    n_grid = resolutions[0]
    x_in, y_out = build_dataset(n_grid)

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        if not args.no_resample:
            # 在线采样：每轮换一批函数，并按顺序轮换网格密度
            n_grid = resolutions[(epoch - 1) % len(resolutions)]
            x_in, y_out = build_dataset(n_grid)

        perm = torch.randperm(args.n_train, device=device)
        total = 0.0
        for b in range(n_batch):
            idx = perm[b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
            pred = model(x_in[idx])
            loss = relative_l2(pred, y_out[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        scheduler.step()

        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch {epoch:>4d}（网格 {n_grid:>3d}）: 相对 L2 = {total / n_batch:.3e}，"
                  f"用时 {time.time() - t0:.0f}s")

    torch.save(model.state_dict(), args.out)
    print(f"训练完成，权重已保存到 {args.out}")


if __name__ == "__main__":
    main()

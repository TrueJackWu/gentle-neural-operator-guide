"""
DeepONet 最小实现：用神经算子学习「定积分」这个映射。

要学的算子
    G: f -> F,    F(x) = ∫_0^x f(t) dt
输入是一条函数 f（这里用 100 个固定传感器点上的取值表示），
输出是它的原函数 F 在若干查询点 x 处的值。因为 F(0) = 0，查询点里强制包含 x = 0 和 x = 1。

网络结构（两路各编一个特征，最后做内积）
    BranchNet     整条函数 [B, 100]    -> 特征 [B, 64]
    FourierTrunk  查询点 x [B, N, 1]   -> 特征 [B, N, 64]
    DeepOnet      两支特征 einsum      -> 预测 [B, N]

这就是 DeepONet 的核心思想：branch 编码「输入函数长什么样」，
trunk 编码「你想在哪个 x 上取输出」，两个特征向量点积得到该点的预测值。

运行
    python deepOnet.py                 # 默认训练 15000 步
    python deepOnet.py --steps 500     # 快速跑通
训练完成后权重保存在脚本同目录的 deeponet_model.pth。
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn

import utils as data_utils

# 与数据生成器保持一致的超参数
SENSOR_POINTS = 100   # 固定网格上的传感器采样点数，也是 branch 的输入维度
QUERY_POINTS = 32     # 每条函数同时监督的查询点个数
DEFAULT_STEPS = 15000
LEARNING_RATE = 1e-4

BASE_DIR = Path(__file__).resolve().parent


class BranchNet(nn.Module):
    """分支网络：把整条输入函数压成一个定长特征向量。"""

    def __init__(self, num_sensors: int = SENSOR_POINTS, hidden: int = 256, output_dim: int = 64):
        super().__init__()
        self.point_mlp = nn.Sequential(
            nn.Linear(num_sensors, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, output_dim),
        )

    def forward(self, funcs):
        return self.point_mlp(funcs)


class FourierTrunk(nn.Module):
    """主干网络：把查询点 x 编码成特征，用 sin/cos(kπx) 做傅里叶位置编码。

    直接喂一个标量 x 给 MLP 很难学出高频细节，加一组固定频率的正弦基就好学很多。
    """

    def __init__(self, n_freq: int = 16, hidden: int = 128, output_dim: int = 64):
        super().__init__()
        # 固定频率 [π, 2π, ..., nπ]，不参与训练
        self.register_buffer("freqs", torch.arange(1, n_freq + 1).float() * torch.pi)
        self.net = nn.Sequential(
            nn.Linear(1 + 2 * n_freq, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, output_dim),
        )

    def forward(self, x):
        a = x * self.freqs
        return self.net(torch.cat([x, torch.sin(a), torch.cos(a)], dim=-1))


class DeepOnet(nn.Module):
    """branch 特征与 trunk 特征做内积，得到查询点上的预测值。"""

    def __init__(self, num_sensors: int = SENSOR_POINTS):
        super().__init__()
        self.branch_net = BranchNet(num_sensors=num_sensors)
        self.trunk_net = FourierTrunk()

    def forward(self, x_func, x_query):
        """
        Args:
            x_func:  [B, num_sensors]        传感器点上的函数值
            x_query: [B, N, 1]               查询点坐标
        Returns:
            [B, N]                           每个查询点上的算子输出
        """
        branch = self.branch_net(x_func)          # [B, 64]
        trunk = self.trunk_net(x_query)           # [B, N, 64]
        return torch.einsum("bf,bnf->bn", branch, trunk)


def main():
    parser = argparse.ArgumentParser(description="训练 DeepONet 学习定积分算子")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="训练步数")
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda")
    parser.add_argument("--out", default=str(BASE_DIR / "deeponet_model.pth"), help="权重保存路径")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"使用设备: {device}")

    model = DeepOnet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # 余弦退火，训练后期自动把学习率降下去
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-6)

    print("开始训练")
    train_data, train_labels = data_utils.generate_random_function(
        device=device, check_num=QUERY_POINTS
    )
    print(f"输入函数形状: {tuple(train_data.shape)}，标签形状: {tuple(train_labels.shape)}")

    for step in range(1, args.steps + 1):
        # train_labels[:, 0] 是查询点，train_labels[:, 1] 是对应的积分真值
        y_pred = model(train_data, train_labels[:, 0].unsqueeze(-1))
        y_true = train_labels[:, 1]
        loss = ((y_pred - y_true) ** 2).mean()

        optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪，防止前期梯度过大把网络打飞
        torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=1.0)
        optimizer.step()
        scheduler.step()

        if step % 200 == 0 or step == 1:
            print(f"Step {step:>6d}: loss={loss.item():.3e}")

        # 每 50 步换一批随机函数，相当于在线采样，避免过拟合某一批数据
        if step % 50 == 0:
            train_data, train_labels = data_utils.generate_random_function(
                device=device, check_num=QUERY_POINTS
            )

    torch.save(model.state_dict(), args.out)
    print(f"训练完成，权重已保存到 {args.out}")


if __name__ == "__main__":
    main()

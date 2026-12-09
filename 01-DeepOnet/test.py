"""
单函数推理示例：拿训练好的权重，预测 f(x)=sin(x) 的原函数，并和解析解对比。

真值是 F(x) = 1 - cos(x)，模型应该在这条曲线上重合。

运行
    python test.py                     # 默认读同目录 deeponet_model.pth
    python test.py --model xxx.pth
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import torch

from deepOnet import DeepOnet

BASE_DIR = Path(__file__).resolve().parent
plt.rcParams["axes.unicode_minus"] = False
# SVG 里把文字转成路径，避免换台电脑打开时因缺字体变成方框
plt.rcParams["svg.fonttype"] = "path"


def main():
    parser = argparse.ArgumentParser(description="单函数推理测试")
    parser.add_argument("--model", default=str(BASE_DIR / "deeponet_model.pth"), help="权重路径")
    args = parser.parse_args()

    if not Path(args.model).exists():
        raise FileNotFoundError(f"找不到权重 {args.model}，请先运行 python deepOnet.py")

    print("推理测试")
    model = DeepOnet()
    state_dict = torch.load(args.model, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    device = next(model.parameters()).device

    # 网格点数必须和训练时一致（branch 的输入维度是固定的 100）
    grid = torch.linspace(0, 1, 100)
    f = torch.sin(grid)
    data = f.unsqueeze(0).to(device)          # [1, 100]
    q = grid.view(1, 100, 1).to(device)       # [1, 100, 1]

    true_integral = 1 - torch.cos(grid)       # 解析真值

    with torch.no_grad():
        y_pred = model(data, q).squeeze(0).cpu()

    rmse = torch.sqrt(torch.mean((y_pred - true_integral) ** 2)).item()
    print(f"RMSE = {rmse:.3e}")

    plt.figure(figsize=(6, 4))
    plt.plot(grid.numpy(), true_integral.numpy(), label="True Integral", linestyle="-")
    plt.plot(grid.numpy(), y_pred.numpy(), label="Predicted Integral", linestyle="--")
    plt.xlabel("x")
    plt.ylabel("Integral")
    plt.legend()
    plt.title("DeepONet Integral Prediction")
    plt.tight_layout()

    out_dir = BASE_DIR / "runs"
    out_dir.mkdir(exist_ok=True)
    out_svg = out_dir / "integral_single.svg"
    plt.savefig(out_svg, format="svg", bbox_inches="tight")
    print(f"对比图已保存到 {out_svg}")
    # 有图形界面就弹窗预览；无界面环境（服务器 / Agg 后端）自动跳过，避免报错
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()


if __name__ == "__main__":
    main()

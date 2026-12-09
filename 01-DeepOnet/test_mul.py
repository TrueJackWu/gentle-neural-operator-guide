"""
多函数族推理：一次测 8 条函数，看看模型是「真学会了积分」还是「只记住了训练样本」。

- 前 6 条属于训练时出现过的函数族，其中 tanh(2x-1) 是双曲正切族的一个具体成员；
- 后 2 条是训练集里没出现过的复合函数与不可导函数，用来观察真正的族外泛化。
- 真值积分统一从 x=0 开始数值累积（梯形法），天然满足 F(0)=0，不需要手推解析式。
- 结果打印成表格，并存成 4x2 的对比图。

输入格式（与数据生成器一致）：
    x_func  = [batch, num_points]，只有固定网格上的函数值，没有坐标；
    查询点 q = [batch, N, 1]，由 trunk 网络逐点编码。

运行
    python test_mul.py                 # 默认读同目录 deeponet_model.pth
    python test_mul.py --model xxx.pth
"""

import argparse
import unicodedata
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import torch
from matplotlib import font_manager
from scipy.integrate import cumulative_trapezoid

from deepOnet import DeepOnet

BASE_DIR = Path(__file__).resolve().parent


def _pad(text: str, width: int) -> str:
    """按显示宽度左对齐：中文占两格，直接用 len 会把表格弄歪。"""
    shown = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    return text + " " * max(width - shown, 0)


def setup_chinese_font():
    """标题里有中文，挑一个系统里真实存在的中文字体，避免出现方框。"""
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("SimHei", "Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Zen Hei"):
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False
    # SVG 里把文字转成路径，避免换台电脑打开时因缺字体变成方框
    plt.rcParams["svg.fonttype"] = "path"


def main():
    parser = argparse.ArgumentParser(description="多函数族推理测试")
    parser.add_argument("--model", default=str(BASE_DIR / "deeponet_model.pth"), help="权重路径")
    args = parser.parse_args()

    if not Path(args.model).exists():
        raise FileNotFoundError(f"找不到权重 {args.model}，请先运行 python deepOnet.py")

    setup_chinese_font()
    print("开始多族推理测试...")

    model = DeepOnet()
    state_dict = torch.load(args.model, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    device = next(model.parameters()).device

    grid = torch.linspace(0, 1, 100)  # 100 个传感器采样点，必须和训练时一致

    # ---------- 测试用例：(函数值, 名称, 是否训练过) ----------
    test_cases = [
        # ===== 训练过的已知族（族内） =====
        (torch.sin(grid),         "f(x)=sin(x) [族内]",         True),
        (torch.exp(grid / 2),     "f(x)=exp(x/2) [族内]",       True),
        (torch.log(1 + 2 * grid), "f(x)=ln(1+2x) [族内]",       True),
        (2 * grid ** 2 + grid,    "f(x)=2x^2+x [多项式, 族内]",  True),
        (torch.cos(2 * grid),     "f(x)=cos(2x) [族内]",        True),
        # ===== 训练族内的另一个具体成员 =====
        (torch.tanh(2 * grid - 1),   "f(x)=tanh(2x-1) [双曲正切, 族内]", True),
        # ===== 训练集未出现的族外新函数 =====
        (torch.exp(torch.sin(grid)), "f(x)=e^sin(x) [复合函数, 族外]",    False),
        (torch.abs(grid - 0.5),      "f(x)=|x-0.5| [不可导, 族外]",      False),
    ]

    fig, axes = plt.subplots(4, 2, figsize=(12, 16))
    axes = axes.flatten()

    print(f"{_pad('用例', 34)}{'RMSE':>12}{'最大绝对误差':>16}")
    for idx, (f_vals, title, in_train) in enumerate(test_cases):
        ax = axes[idx]

        data = f_vals.unsqueeze(0).to(device)   # [1, 100]
        q = grid.view(1, 100, 1).to(device)     # [1, 100, 1]

        # 真值：从 0 开始累积，initial=0 保证 F(0)=0
        true_integral = torch.tensor(
            cumulative_trapezoid(f_vals.numpy(), grid.numpy(), initial=0),
            dtype=torch.float32,
        )

        with torch.no_grad():
            y_pred = model(data, q).squeeze(0).cpu()

        rmse = torch.sqrt(torch.mean((y_pred - true_integral) ** 2)).item()
        max_err = (y_pred - true_integral).abs().max().item()
        print(f"{_pad(title, 34)}{rmse:>12.4e}{max_err:>16.4e}")

        # 真值实线、预测虚线；族内蓝、族外绿
        color = "#1f77b4" if in_train else "#2ca02c"
        ax.plot(grid.numpy(), true_integral.numpy(), color=color,
                linestyle="-", linewidth=2, label="True Integral")
        ax.plot(grid.numpy(), y_pred.numpy(), color="#ff7f0e",
                linestyle="--", linewidth=2, label="Predicted Integral")
        ax.set_title(f"{title}\nRMSE={rmse:.3e}, MaxErr={max_err:.2e}", fontsize=10)
        ax.set_xlabel("x")
        ax.set_ylabel("Integral")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    plt.tight_layout()

    out_dir = BASE_DIR / "runs"
    out_dir.mkdir(exist_ok=True)
    out_svg = out_dir / "integral_multi.svg"
    plt.savefig(out_svg, format="svg", bbox_inches="tight")
    print(f"测试图已保存到 {out_svg}")
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()


if __name__ == "__main__":
    main()

"""
FNO 推理测试：域内精度、分辨率泛化、指定函数检查。

三件事：
1. 域内：随机抽训练时见过的 10 类函数族，看相对 L2；
2. 分辨率泛化：同一条函数在不同网格密度上推理，误差是否稳定（FNO 的招牌能力）；
3. 指定函数：exp(x) 与 tanh(2x-1) 是训练族内的具体成员，|x-0.5| 才是族外函数。

运行
    python test.py                       # 默认读同目录 fno_model.pth
    python test.py --model other.pth
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import torch
from matplotlib import font_manager

import data
from fno import FNO1d

BASE_DIR = Path(__file__).resolve().parent


def setup_plot():
    """中文字体回退链；SVG 里把文字转成路径，换机器打开不缺字。"""
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("SimHei", "Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Zen Hei"):
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["svg.fonttype"] = "path"


def predict(model, f, device):
    """f: [B, L] 网格函数值 -> 预测的积分值 [B, L]"""
    with torch.no_grad():
        out = model(data.to_model_input(f.to(device)))
    return out.squeeze(-1).cpu()


def rel_l2(pred, target):
    """整批相对 L2 误差，与训练时的度量一致。"""
    diff = torch.norm((pred - target).reshape(-1))
    base = torch.norm(target.reshape(-1)) + 1e-8
    return (diff / base).item()


def main():
    parser = argparse.ArgumentParser(description="FNO 推理测试")
    parser.add_argument("--model", default=str(BASE_DIR / "fno_model.pth"), help="权重路径")
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda")
    args = parser.parse_args()

    if not Path(args.model).exists():
        raise FileNotFoundError(f"找不到权重 {args.model}，请先运行 python fno.py")

    setup_plot()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))

    model = FNO1d().to(device)
    model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
    model.eval()

    # ---------- 1. 域内精度 ----------
    f_in, F_in, _ = data.sample_batch(64, 64, device=device)
    pred_in = predict(model, f_in, device)
    err_in = rel_l2(pred_in, F_in.cpu())
    print(f"域内（64 网格、64 个样本）相对 L2: {err_in:.3e}")

    # ---------- 2. 分辨率泛化 ----------
    # 先在 256 网格上采样，再按等间隔抽取成 128 / 64，保证是同一条函数
    f_hi, F_hi, _ = data.sample_batch(16, 256, device=device)
    grid_errors = {}
    for n_grid, step in [(64, 4), (128, 2), (256, 1)]:
        f_sub = f_hi[:, ::step].contiguous()
        F_sub = F_hi[:, ::step].contiguous()
        pred = predict(model, f_sub, device)
        grid_errors[n_grid] = rel_l2(pred, F_sub.cpu())
        print(f"分辨率 {n_grid:>3d}: 相对 L2 = {grid_errors[n_grid]:.3e}")

    # ---------- 3. 指定函数：两条族内、一条族外 ----------
    grid = torch.linspace(0, 1, 64)
    check_cases = [
        ("exp(x) [族内]", torch.exp(grid)),
        ("tanh(2x-1) [族内]", torch.tanh(2 * grid - 1)),
        ("|x-0.5| [族外]", torch.abs(grid - 0.5)),
    ]
    check_results = []
    for name, f_val in check_cases:
        # 真值统一用从 0 开始的梯形累积（torch 版不带 initial 参数，手动补一个 0）
        Fx = torch.cat([torch.zeros(1), torch.cumulative_trapezoid(f_val, grid)])
        pred = predict(model, f_val.unsqueeze(0), device).squeeze(0)
        err = rel_l2(pred.unsqueeze(0), Fx.unsqueeze(0))
        check_results.append((name, err, f_val, Fx, pred))
        print(f"指定函数 {name:>22s}: 相对 L2 = {err:.3e}")

    # ---------- 画图 ----------
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    ax = axes[0, 0]
    ax.plot(F_in[0].cpu(), label="真值 F", linewidth=2)
    ax.plot(pred_in[0], "--", label="FNO 预测", linewidth=2)
    ax.set_title(f"域内示例（相对 L2={err_in:.2e}）")
    ax.set_xlabel("网格点")
    ax.set_ylabel("积分值")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    name, err, f_val, Fx, pred = check_results[0]
    ax.plot(Fx, label="真值 F", linewidth=2)
    ax.plot(pred, "--", label="FNO 预测", linewidth=2)
    ax.set_title(f"指定 {name}（相对 L2={err:.2e}）")
    ax.set_xlabel("网格点")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    name, err, f_val, Fx, pred = check_results[2]
    ax.plot(Fx, label="真值 F", linewidth=2)
    ax.plot(pred, "--", label="FNO 预测", linewidth=2)
    ax.set_title(f"指定 {name}（相对 L2={err:.2e}）")
    ax.set_xlabel("网格点")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    grids = list(grid_errors.keys())
    # 用线性纵轴 + 柱顶标数值：对数轴会触发 mathtext 的负号字形问题，SVG 里会变成方框
    ax.bar([str(g) for g in grids], [grid_errors[g] for g in grids], color="#4c72b0", width=0.55)
    ax.set_title("同一批函数在不同网格上的误差")
    ax.set_xlabel("网格点数")
    ax.set_ylabel("相对 L2")
    ax.set_ylim(0, max(grid_errors.values()) * 1.25)
    for i, g in enumerate(grids):
        ax.text(i, grid_errors[g], f"{grid_errors[g]:.2e}", ha="center", va="bottom", fontsize=9)
    ax.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    out_dir = BASE_DIR / "runs"
    out_dir.mkdir(exist_ok=True)
    out_svg = out_dir / "fno_test.svg"
    plt.savefig(out_svg, format="svg", bbox_inches="tight")
    print(f"测试图已保存到 {out_svg}")

    if "agg" not in matplotlib.get_backend().lower():
        plt.show()


if __name__ == "__main__":
    main()

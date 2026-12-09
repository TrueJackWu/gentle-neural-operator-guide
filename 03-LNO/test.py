"""
评估 LNO 并出图。只读权重，不训练。

用法：
    python test.py --dataset heat
    python test.py --dataset adv --ckpt lno_adv.pth

三个参照一起看才有意义：
    persistence  直接把输入当输出（什么都不做）
    baseline     传统做法：一步显式格式（自带稳定子步）/ 整格平移
    LNO          网络预测

产物写到 runs/：field_<tag>.svg（单样本 2×3 细节）、curves_<tag>.svg（训练曲线）、
metrics_<tag>.csv。
"""

import argparse
import csv
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import font_manager
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter

import data
from lno import build_lno

BASE_DIR = Path(__file__).resolve().parent

# 对数轴刻度默认走 mathtext，SimHei 没有 U+2212，负号会缺字形；统一换成纯文本
PLAIN = FuncFormatter(lambda v, _: f"{v:g}")


def setup_plot():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("SimHei", "Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Zen Hei"):
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["svg.fonttype"] = "path"
    # mathtext 用 DejaVu，否则科学计数法的负号会缺字形
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["axes.formatter.use_mathtext"] = False


def plot_field(u_in, u_true, u_pred, rel, idx, horizon, path):
    """单样本 2×3：输入 / 真值 / 预测 / 对数误差 / 中线剖线 / 散点。"""
    err = np.abs(u_pred - u_true)
    vmin, vmax = float(u_true.min()), float(u_true.max())
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))

    for ax, field, title in ((axes[0, 0], u_in, "输入 u(t)"),
                             (axes[0, 1], u_true, "真值 u(t+h)"),
                             (axes[0, 2], u_pred, f"预测（相对 L2={rel:.4f}）")):
        im = ax.imshow(field, cmap="RdBu_r", vmin=vmin, vmax=vmax, origin="lower")
        ax.set(title=title, xlabel="x", ylabel="y")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    ax = axes[1, 0]
    floor = max(float(err[err > 0].min()) if (err > 0).any() else 1e-6, 1e-6)
    im = ax.imshow(np.clip(err, floor, None), cmap="inferno", origin="lower",
                   norm=LogNorm(floor, max(float(err.max()), floor * 10)))
    ax.set(title=f"绝对误差（对数色标），最大 {err.max():.4f}", xlabel="x", ylabel="y")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("误差")
    cb.ax.yaxis.set_major_formatter(PLAIN)

    mid = u_true.shape[0] // 2
    ax = axes[1, 1]
    ax.plot(u_true[mid], "k-", lw=2, label="真值")
    ax.plot(u_pred[mid], "r--", lw=1.6, label="预测")
    ax.set(title=f"中线剖线 y={mid}", xlabel="x", ylabel="u")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1, 2]
    ax.scatter(u_true.ravel(), u_pred.ravel(), s=4, alpha=0.35, color="tab:blue")
    lim = [min(vmin, u_pred.min()), max(vmax, u_pred.max())]
    ax.plot(lim, lim, "k--", lw=1)
    r2 = float(np.corrcoef(u_pred.ravel(), u_true.ravel())[0, 1] ** 2)
    ax.set(title=f"预测 vs 真值，R^2={r2:.4f}", xlabel="真值", ylabel="预测")
    ax.grid(alpha=0.3)

    fig.suptitle(f"测试样本 #{idx}，horizon={horizon}", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)


def plot_curves(history, baseline, path):
    """训练曲线：mse / 测试误差（含物理基线）/ 学习率。"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    axes[0].semilogy(history["step"], history["mse"], color="tab:blue")
    axes[0].set(title="训练 mse", xlabel="step", ylabel="mse")
    axes[0].yaxis.set_major_formatter(PLAIN)

    axes[1].semilogy(history["step"], history["test"], color="tab:blue")
    axes[1].axhline(baseline, color="k", ls=":", lw=1, label="物理基线")
    axes[1].set(title="测试集相对 L2", xlabel="step", ylabel="相对 L2")
    axes[1].yaxis.set_major_formatter(PLAIN)
    axes[1].legend(fontsize=8)

    axes[2].plot(history["step"], history["lr"], color="tab:purple")
    axes[2].set(title="学习率（warmup + 余弦退火）", xlabel="step", ylabel="lr")

    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="评估 LNO")
    parser.add_argument("--dataset", default="heat", choices=["heat", "adv"])
    parser.add_argument("--data-dir", default=str(data.default_data_dir()), help="npz 所在目录")
    parser.add_argument("--data", default=None, help="直接指定 npz")
    parser.add_argument("--ckpt", default=None, help="权重路径，默认 lno_<dataset>.pth")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--filters", default=None, choices=["auto", "mat", "numeric"],
                        help="Legendre 矩阵来源，默认跟随权重里存的配置")
    args = parser.parse_args()

    setup_plot()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    ckpt_path = Path(args.ckpt) if args.ckpt else BASE_DIR / f"lno_{args.dataset}.pth"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    config, history, meta = ckpt["config"], ckpt["history"], ckpt["meta"]

    npz = Path(args.data) if args.data else data.find_npz(Path(args.data_dir), args.dataset)
    (_, _, x1, y1), data_meta = data.load_split(npz)
    x1, y1 = x1.to(device), y1.to(device)

    expected_kind = "heat2d" if args.dataset == "heat" else "adv2d"
    if data_meta.get("kind") != expected_kind:
        raise ValueError(f"--dataset {args.dataset} 需要 {expected_kind}，"
                         f"但 {npz.name} 是 {data_meta.get('kind')}")
    changed = [key for key in ("res", "horizon", "nu", "cx", "cy")
               if key in meta and key in data_meta and meta[key] != data_meta[key]]
    if changed:
        print(f"注意：测试数据与权重的训练配置在 {changed} 上不同，结果属于跨参数评估")

    net = build_lno(num_blocks=config["blocks"], channel=config["channel"], device=device,
                    filters=args.filters or config.get("filters", "auto"))
    net.load_state_dict(ckpt["model"])
    net.eval()

    m = net.output_margin
    with torch.no_grad():
        pred = net(F.pad(x1, (m, m, m, m), "circular"))

    err = data.rel_l2(pred, y1)
    persist = data.rel_l2(x1, y1)
    baseline = data.rel_l2(data.physics_baseline(x1, data_meta), y1)
    naive = data.rel_l2(data.physics_baseline(x1, data_meta, substeps=1), y1)
    per_sample = ((pred - y1).flatten(1).norm(dim=1) / y1.flatten(1).norm(dim=1)).cpu().numpy()
    idx = int(np.argsort(per_sample)[len(per_sample) // 2])   # 取中位数样本，避免只挑最好的看

    print(f"persistence {persist:.4f}   朴素一步 {naive:.4f}   稳定子步 {baseline:.4f}   LNO {err:.4f}")
    print(f"最好 test {min(history['test']):.4f} @ step {history['step'][int(np.argmin(history['test']))]}")
    print(f"逐样本误差：中位 {per_sample[idx]:.4f}，最差 {per_sample.max():.4f}")

    out_dir = BASE_DIR / "runs"
    out_dir.mkdir(exist_ok=True)
    np.savez(out_dir / f"eval_{args.dataset}.npz",
             pred=pred.cpu().numpy(), truth=y1.cpu().numpy(), per_sample=per_sample)

    with open(out_dir / f"metrics_{args.dataset}.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["item", "value"])
        writer.writerow(["data", npz.name])
        writer.writerow(["filters", net.filter_source])
        writer.writerow(["params", sum(p.numel() for p in net.parameters() if p.requires_grad)])
        writer.writerow(["persistence", f"{persist:.6f}"])
        writer.writerow(["baseline_naive", f"{naive:.6f}"])
        writer.writerow(["baseline_stable", f"{baseline:.6f}"])
        writer.writerow(["lno_rel_l2", f"{err:.6f}"])

    plot_field(x1[idx, 0].cpu().numpy(), y1[idx, 0].cpu().numpy(), pred[idx, 0].cpu().numpy(),
               float(per_sample[idx]), idx, data_meta["horizon"],
               out_dir / f"field_{args.dataset}.svg")
    plot_curves(history, baseline, out_dir / f"curves_{args.dataset}.svg")
    print(f"产物 -> {out_dir}")


if __name__ == "__main__":
    main()

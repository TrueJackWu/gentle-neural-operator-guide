"""
训练 LNO 学习一个时间步的推进算子：u(t) -> u(t + h)。

数据是一对一对的二维场（热传导 / 对流），模型只学「推进一步」，
不碰时间积分格式，所以可以先只看单步精度，再谈长时推进。

运行（在 03-LNO 目录下）：

    python train.py --dataset heat --data-dir "E:\\path\\to\\data"
    python train.py --dataset adv  --data-dir "E:\\path\\to\\data" --out lno_adv.pth

产物是 lno_<tag>.pth，里面同时存权重、训练曲线和配置，之后改图不必重训。
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import data
from lno import build_lno

BASE_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="训练 LNO")
    parser.add_argument("--dataset", default="heat", choices=["heat", "adv"], help="heat2d / adv2d")
    parser.add_argument("--data-dir", default=str(data.default_data_dir()), help="npz 所在目录")
    parser.add_argument("--data", default=None, help="直接指定某个 npz，优先级高于 --data-dir")
    parser.add_argument("--steps", type=int, default=5000, help="优化步数")
    parser.add_argument("--batch", type=int, default=128, help="批大小")
    parser.add_argument("--blocks", type=int, default=1, help="LNOBlock 个数")
    parser.add_argument("--channel", type=int, default=16, help="lifting 之后的通道数")
    parser.add_argument("--lr", type=float, default=1e-3, help="峰值学习率")
    parser.add_argument("--warmup", type=int, default=100, help="线性预热步数")
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda")
    parser.add_argument("--filters", default="auto", choices=["auto", "mat", "numeric"],
                        help="Legendre 矩阵来源：auto 优先用 legendres/*.mat")
    parser.add_argument("--out", default=None, help="权重路径，默认 lno_<dataset>.pth")
    args = parser.parse_args()

    ckpt_path = Path(args.out) if args.out else BASE_DIR / f"lno_{args.dataset}.pth"
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))

    npz = Path(args.data) if args.data else data.find_npz(Path(args.data_dir), args.dataset)
    (x0, y0, x1, y1), meta = data.load_split(npz)
    x0, y0, x1, y1 = [t.to(device) for t in (x0, y0, x1, y1)]
    res = int(meta["res"])

    net = build_lno(num_blocks=args.blocks, channel=args.channel, device=device,
                    filters=args.filters)
    # 补边只做一次：数据是周期方腔，所以用 circular；网络内部全是 valid 卷积
    m = net.output_margin
    x0 = F.pad(x0, (m, m, m, m), "circular")
    x1 = F.pad(x1, (m, m, m, m), "circular")

    n_param = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"设备 {device}｜数据 {npz.name}")
    print(f"训练 {len(x0)} 条 / 测试 {len(x1)} 条｜网格 {res}² → 补边后 {tuple(x0.shape[-2:])}"
          f"｜horizon {meta['horizon']}｜感受野半径 {net.receptive_radius}")
    print(f"可训练参数 {n_param:,}｜Legendre 矩阵 {net.filter_source}")

    optimizer = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.steps - args.warmup, 1), eta_min=1e-6)

    history = {"step": [], "lr": [], "mse": [], "test": []}
    t0 = time.time()
    for step in range(args.steps):
        # 手动 warmup，之后交给余弦退火
        lr = args.lr * (step + 1) / args.warmup if step < args.warmup else scheduler.get_last_lr()[0]
        for group in optimizer.param_groups:
            group["lr"] = lr

        idx = torch.randint(0, len(x0), (args.batch,), device=device)
        loss = ((net(x0[idx]) - y0[idx]) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step >= args.warmup:
            scheduler.step()

        if step % 100 == 0 or step == args.steps - 1:
            net.eval()
            with torch.no_grad():
                test_err = data.rel_l2(net(x1), y1)
            net.train()
            history["step"].append(step)
            history["lr"].append(lr)
            history["mse"].append(loss.item())
            history["test"].append(test_err)
            print(f"Step {step:>5d}: lr={lr:.1e} loss={loss.item():.2e} test={test_err:.4f}")

    torch.save({
        "model": net.state_dict(),
        "history": history,
        "config": {"dataset": args.dataset, "blocks": args.blocks, "channel": args.channel,
                   "filters": net.filter_source,
                   "res": res, "steps": args.steps, "batch": args.batch, "lr": args.lr},
        "meta": meta,
    }, ckpt_path)
    print(f"训练完成，用时 {time.time() - t0:.0f}s -> {ckpt_path}")


if __name__ == "__main__":
    main()

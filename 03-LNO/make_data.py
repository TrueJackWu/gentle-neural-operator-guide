"""
生成 2D 单步推进算子的训练数据：u(t) -> u(t + h)。

两个数据集都在周期方腔 [0, 2π)² 上，用谱方法精确推进（不是时间积分，
所以没有格式误差，数据本身就是算子真值）：

    heat2d   u_t = ν ∇²u     →  u_hat *= exp(-ν |k|² h)
    adv2d    u_t + c·∇u = 0  →  u_hat *= exp(-i (cx kx + cy ky) h)

初始场是带随机相位的低模叠加，谱幅值按 (1 + (|k|/k0)²)^(-decay) 衰减，
再做逐样本标准化（mean 0 / std 1）。因为算子是线性的，标准化只改变整体幅度，
推进后的场 u1 保持物理幅度：heat 会耗散能量，adv 保持能量。

用法（在 03-LNO 目录下）：

    python make_data.py --kind heat --out-dir data
    python make_data.py --kind adv  --out-dir data --n-train 2000 --n-test 64

出来的是 npz，默认约 166 MB（5000 条 64² 训练样本），已被 .gitignore 忽略。
文件名末尾的 5000x64 是「训练 5000 条 × 测试 64 条」：两批用不同种子
（训练 seed、测试 seed+1）各自独立生成，测试集不参与训练。
"""

import argparse
from pathlib import Path

import numpy as np
import torch

import data

BASE_DIR = Path(__file__).resolve().parent


def wavenumbers(res: int):
    """整数波数网格：定义域长 2π，所以波数就是 index。"""
    k = np.fft.fftfreq(res, d=1.0 / res)
    kx, ky = np.meshgrid(k, k)
    return kx, ky


def random_field(rng, res: int, k0: float, decay: float) -> np.ndarray:
    """带随机相位的低模叠加，逐样本标准化到 mean 0 / std 1。"""
    kx, ky = wavenumbers(res)
    mag = np.hypot(kx, ky)
    amp = np.zeros_like(mag)
    nonzero = mag > 0
    amp[nonzero] = (1.0 + (mag[nonzero] / k0) ** 2) ** (-decay)

    coef = np.zeros_like(mag, dtype=complex)
    coef[nonzero] = amp[nonzero] * np.exp(1j * rng.uniform(0, 2 * np.pi, int(nonzero.sum())))
    u = np.real(np.fft.ifft2(coef))
    u = u - u.mean()
    return u / u.std()


def advance(u: np.ndarray, kx, ky, kind: str, h: float,
            nu: float = 0.05, c: tuple = (1.0, 0.5)) -> np.ndarray:
    """一步精确推进（谱空间乘一个对角算子）。"""
    uh = np.fft.fft2(u)
    if kind == "heat2d":
        uh = uh * np.exp(-nu * (kx ** 2 + ky ** 2) * h)
    else:
        uh = uh * np.exp(-1j * (c[0] * kx + c[1] * ky) * h)
    return np.real(np.fft.ifft2(uh))


def make_split(n: int, seed: int, res: int, kind: str, h: float, k0: float,
               decay: float, nu: float, c: tuple) -> tuple:
    """生成 n 对 (u0, u1)。"""
    rng = np.random.default_rng(seed)
    kx, ky = wavenumbers(res)
    u0 = np.empty((n, res, res), dtype=np.float32)
    u1 = np.empty((n, res, res), dtype=np.float32)
    for i in range(n):
        field = random_field(rng, res, k0, decay)
        u0[i] = field
        u1[i] = advance(field, kx, ky, kind, h, nu=nu, c=c)
    return u0, u1


def check_independent(train: np.ndarray, test: np.ndarray) -> float:
    """核对测试集没有混进训练集：返回两份数据里最像的一对的余弦相似度。"""
    a = train.reshape(len(train), -1).astype(np.float32)
    b = test.reshape(len(test), -1).astype(np.float32)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    return float((b @ a.T).max())


def main():
    parser = argparse.ArgumentParser(description="生成 LNO 训练数据")
    parser.add_argument("--kind", default="heat", choices=["heat", "adv"], help="heat2d / adv2d")
    parser.add_argument("--out-dir", default=str(BASE_DIR / "data"), help="npz 输出目录")
    parser.add_argument("--res", type=int, default=64, help="每个方向的网格点数")
    parser.add_argument("--n-train", type=int, default=5000)
    parser.add_argument("--n-test", type=int, default=64)
    parser.add_argument("--horizon", type=float, default=None, help="默认 heat 0.3 / adv 0.2")
    parser.add_argument("--nu", type=float, default=0.05, help="heat2d 的粘性系数")
    parser.add_argument("--cx", type=float, default=1.0, help="adv2d 的 x 向速度")
    parser.add_argument("--cy", type=float, default=0.5, help="adv2d 的 y 向速度")
    parser.add_argument("--k0", type=float, default=4.0, help="初始场的特征波数")
    parser.add_argument("--decay", type=float, default=1.5, help="谱幅值衰减指数，越大越光滑")
    parser.add_argument("--seed", type=int, default=7000, help="训练集种子，测试集用 seed+1")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的 npz")
    args = parser.parse_args()

    kind = "heat2d" if args.kind == "heat" else "adv2d"
    h = args.horizon if args.horizon is not None else (0.3 if kind == "heat2d" else 0.2)
    c = (args.cx, args.cy)

    tag = (f"res{args.res}_h{h:g}_nu{args.nu:g}_k{args.k0:g}_{args.n_train}x{args.n_test}"
           if kind == "heat2d" else
           f"res{args.res}_h{h:g}_c{args.cx:g}_{args.cy:g}_k{args.k0:g}_{args.n_train}x{args.n_test}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{kind}_{tag}.npz"
    if path.exists() and not args.force:
        print(f"{path.name} 已存在，加 --force 覆盖")
        return

    u0_train, u1_train = make_split(args.n_train, args.seed, args.res, kind, h,
                                    args.k0, args.decay, args.nu, c)
    u0_test, u1_test = make_split(args.n_test, args.seed + 1, args.res, kind, h,
                                  args.k0, args.decay, args.nu, c)

    meta = {"kind": kind, "res": args.res, "horizon": h, "k0": args.k0,
            "std_u": 1.0, "n_train": args.n_train, "n_test": args.n_test, "seed0": args.seed}
    if kind == "heat2d":
        meta["nu"] = args.nu
    else:
        meta["cx"], meta["cy"] = args.cx, args.cy

    np.savez(path, u0_train=u0_train, u1_train=u1_train, u0_test=u0_test, u1_test=u1_test,
             **{f"meta_{k}": v for k, v in meta.items()})
    print(f"写入 {path}（{path.stat().st_size / 1e6:.0f} MB）")
    print(f"u0 std {u0_train.std():.3f} → u1 std {u1_train.std():.3f}")
    print(f"训练集 {args.n_train} 条（seed {args.seed}）/ 测试集 {args.n_test} 条（seed {args.seed + 1}）"
          f"，两批独立生成，最像的一对余弦相似度 {check_independent(u0_train, u0_test):.3f}")

    # 顺手核对两个参照：物理基线的误差应该远小于「什么都不做」
    x0 = torch.from_numpy(u0_test[:, None])
    y1 = torch.from_numpy(u1_test[:, None])
    persist = data.rel_l2(x0, y1)
    baseline = data.rel_l2(data.physics_baseline(x0, meta), y1)
    print(f"persistence {persist:.4f}  物理基线 {baseline:.4f}")


if __name__ == "__main__":
    main()

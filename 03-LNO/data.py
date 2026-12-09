"""
数据读取与参照基线。

本仓库不附带训练数据（两个 npz 各约 166 MB），需要先用 make_data.py 现生成：
    python make_data.py --kind heat
    python make_data.py --kind adv
也可以把现成的 heat2d_*.npz / adv2d_*.npz 放进 `--data-dir` 指定的目录，
或者直接用 `--data` 指到某个 npz 文件。

npz 里需要四个键：u0_train, u1_train, u0_test, u1_test，形状都是 (N, res, res)；
外加若干 meta_ 开头的标量，记录方程类型、网格数、时间跨度、粘性等参数。
"""

import math
import os
from pathlib import Path

import numpy as np
import torch

KEYS = ("u0_train", "u1_train", "u0_test", "u1_test")
PATTERNS = {"heat": "heat2d*.npz", "adv": "adv2d*.npz"}


def default_data_dir() -> Path:
    """默认数据目录：优先读环境变量 LNO_DATA_DIR，否则用脚本旁的 ./data。"""
    env = os.environ.get("LNO_DATA_DIR")
    return Path(env) if env else Path(__file__).resolve().parent / "data"


def find_npz(data_dir: Path, kind: str) -> Path:
    """在数据目录里按方程类型找 npz。"""
    if kind not in PATTERNS:
        raise ValueError(f"未知数据集 {kind}，可选 {list(PATTERNS)}")
    hits = sorted(Path(data_dir).glob(PATTERNS[kind]))
    if not hits:
        raise FileNotFoundError(
            f"在 {data_dir} 下找不到 {PATTERNS[kind]}；"
            f"请用 --data-dir 或环境变量 LNO_DATA_DIR 指向数据目录"
        )
    if len(hits) > 1:
        names = "\n  ".join(path.name for path in hits)
        raise ValueError(
            f"在 {data_dir} 下找到多个 {kind} 数据集，不能默认选第一个：\n  {names}\n"
            f"请用 --data 明确指定其中一个 npz"
        )
    return hits[0]


def load_split(path) -> tuple:
    """读 npz，返回 (x0, y0, x1, y1) 与 meta。

    四个张量形状均为 (N, 1, res, res)。数据生成时已逐样本标准化，这里不再处理；
    输出场保持原幅度，因为「扩散会耗散能量」这条信息就藏在幅度里。
    """
    with np.load(path) as raw:
        missing = [key for key in KEYS if key not in raw.files]
        if missing:
            raise KeyError(f"{path} 缺少数据键 {missing}，需要 {list(KEYS)}")
        arrays = [np.asarray(raw[key]) for key in KEYS]
        meta = {k[5:]: raw[k].item() for k in raw.files if k.startswith("meta_")}
    if any(arr.ndim != 3 for arr in arrays):
        raise ValueError(f"{path} 中四个数组都应为 (N, res, res)")
    if arrays[0].shape != arrays[1].shape or arrays[2].shape != arrays[3].shape:
        raise ValueError(f"{path} 中输入与输出数组的形状不配对")
    if arrays[0].shape[1:] != arrays[2].shape[1:]:
        raise ValueError(f"{path} 中训练集与测试集的空间形状不一致")
    x0, y0, x1, y1 = [torch.from_numpy(arr[:, None]).float() for arr in arrays]
    return (x0, y0, x1, y1), meta


def rel_l2(pred: torch.Tensor, target: torch.Tensor) -> float:
    """相对 L2 误差 ||pred-target|| / ||target||。"""
    return ((pred - target).pow(2).sum().sqrt() / target.pow(2).sum().sqrt()).item()


def physics_baseline(u: torch.Tensor, meta: dict, substeps=None) -> torch.Tensor:
    """一步物理参照，用来判断网络是否真的学到了东西。

    heat2d：显式 Euler，u + dt·ν·∇²u/dx²
        substeps=None 时按 dt·ν/dx² ≤ 0.2 自动分子步（稳定域内）；
        substeps=1 就是「整个 horizon 走一步」的朴素做法，此时这个算例
        已经越过稳定界（dt·ν/dx² ≈ 1.56），误差会比「什么都不做」还大。
    adv2d ：整数格平移，残差只有亚格子那点分数位移。
    """
    h = float(meta["horizon"])
    dx = 2.0 * math.pi / int(meta["res"])
    if meta["kind"] == "heat2d":
        nu = float(meta["nu"])
        if substeps is None:
            substeps = max(1, math.ceil(h * nu / dx ** 2 / 0.2))
        dt = h / substeps
        field = u
        for _ in range(int(substeps)):
            lap = sum(torch.roll(field, s, d) for s, d in ((1, -2), (-1, -2), (1, -1), (-1, -1))) - 4 * field
            field = field + dt * nu * lap / dx ** 2
        return field
    # 位移按 (y, x) 的顺序给 torch.roll，别把 cx / cy 对调
    shift = (int(round(float(meta["cy"]) * h / dx)), int(round(float(meta["cx"]) * h / dx)))
    return torch.roll(u, shift, (-2, -1))

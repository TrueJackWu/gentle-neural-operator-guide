# gentle-neural-operator-guide

This is a repository specifically designed for beginners of neural operators.

面向神经算子入门的示例仓库，每个子目录是一个可独立运行的最小示例。目前包含一维定积分算子 $G: f \mapsto F,\ F(x)=\int_0^x f(t)\,dt$ 的 DeepONet 与 FNO 实现，以及二维时间推进算子 $u(t)\mapsto u(t+h)$ 的 LNO 实现。

## 目录

| 路径 | 内容 |
| --- | --- |
| `00-guide/` | 入门导读：什么是神经算子、和神经网络的区别、有哪些典型结构、有什么用 |
| `01-DeepOnet/` | DeepONet 实现：数据生成、训练、单函数与多函数族测试 |
| `02-FNO/` | 同一积分算子的 FNO 实现：谱卷积、分辨率泛化测试 |
| `03-LNO/` | 二维热传导 / 对流的 LNO 实现：窗口 Legendre 变换、感受野、与作者权重对齐 |

各子目录的原理说明、运行方式与结果解读，见该目录下的 README。

## 环境

Python 3.9 及以上，安装依赖：

```bash
pip install -r requirements.txt
```

## 快速开始

```bash
cd 01-DeepOnet
python deepOnet.py          # 训练，默认 15000 步
python test.py              # 单函数推理
python test_mul.py          # 多函数族泛化测试

cd ../02-FNO
python fno.py               # 训练，默认 300 epoch
python test.py              # 域内 / 分辨率泛化 / 指定函数测试

cd ../03-LNO
python make_data.py --kind heat   # 先生成数据（不随仓库分发）
python train.py --dataset heat    # 训练，默认 5000 步
python test.py --dataset heat     # 三个参照对比 + 出图
```

详细参数、输出文件与结果判读见各目录下的 README。

## 复现：从 clone 到出图

三条命令链路，按顺序复制即可。总共约 10 分钟（CPU 也能跑，有 CUDA 自动用）。

```bash
git clone https://github.com/TrueJackWu/gentle-neural-operator-guide.git
cd gentle-neural-operator-guide
pip install -r requirements.txt
```

### 01-DeepOnet（500 步约 1 分钟；15000 步约数分钟）

```bash
cd 01-DeepOnet
python deepOnet.py --steps 500 --out quick.pth   # 先跑通链路
python test.py --model quick.pth
python test_mul.py --model quick.pth
```

**应看到**：终端打印 8 行误差表（用例名 / RMSE / 最大绝对误差）；生成 `runs/integral_single.svg` 与 `runs/integral_multi.svg`。跑满效果用 `python deepOnet.py`（默认 15000 步）。

### 02-FNO（300 epoch 本机约 65 秒）

```bash
cd ../02-FNO
python fno.py --epochs 300
python test.py
```

**应看到**：`runs/fno_test.svg`（2×2 四联图）；终端打印域内、不同网格（64/128/256）与指定函数的相对 L2，量级 `1e-3 ~ 1e-2`。

### 03-LNO（造数据 1–2 分钟；训练 5000 步约 4.4 分钟）

```bash
cd ../03-LNO
python make_data.py --kind heat    # 生成 data/heat2d_*.npz，约 166 MB，不入库
python train.py --dataset heat
python test.py --dataset heat
```

**应看到**：`runs/field_heat.svg`（2×3：输入/真值/预测/对数误差/剖线/散点）、`runs/curves_heat.svg`、`runs/metrics_heat.csv`。csv 里应含四个数：persistence、朴素显式差分、稳定子步差分、LNO，其中 LNO 在 `0.003 ~ 0.004`。

对流同理：`--kind adv`、`--dataset adv`。

### 复现自检

- [ ] 三条链路都不报错
- [ ] 每个子目录的 `runs/` 下都出现了对应 SVG
- [ ] `01-DeepOnet/runs/integral_multi.svg` 的 8 个小图标题都带 RMSE
- [ ] `03-LNO/runs/metrics_heat.csv` 的 LNO 行在 `0.003 ~ 0.004`

> 说明：权重（`*.pth`）、`runs/`、`03-LNO/data/*.npz` 都被 `.gitignore` 忽略，需要自己跑出来；SVG 里的文字已转成路径，换机器打开不会缺字。
> Windows 下若无 `source`，激活虚拟环境用 `.venv\Scripts\activate`；本机实测 Python 3.13 + torch 2.x。


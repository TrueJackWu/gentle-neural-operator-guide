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

## 结果概览

| 子目录 | 关键数字 |
| --- | --- |
| `02-FNO` | 域内相对 L2 `6.6e-3`；74,209 参数；300 epoch 本机约 65 秒 |
| `03-LNO` | heat `0.0034` / adv `0.0061`（相对 L2）；与稳定子步显式差分同量级 |
| `01-DeepOnet` | 误差随训练步数变化，判读方式见该目录 README 的「结果判读」 |

## 文档

| 文档 | 内容 |
| --- | --- |
| [`docs/reproduce.md`](docs/reproduce.md) | 从 clone 到出图的完整命令、每步预期输出、自检清单 |
| [`00-guide/01-guide.md`](00-guide/01-guide.md) | 概念导读：什么是神经算子、几种结构怎么选 |
| 各子目录 `README.md` | 原理、参数表、结果判读、已知限制 |

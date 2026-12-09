# gentel-neural-operator-guide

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

## 来源

- `01-DeepOnet/` 的初始代码整理自 [truewzy/neural-operator](https://gitee.com/truewzy/neural-operator)。
- `03-LNO/` 的 `legendres/` 矩阵与网络结构参考 [truewzy/torch-local-neural-operators](https://gitee.com/truewzy/torch-local-neural-operators)，教学版重写了数据、训练、评估与绘图流程。
- LNO 论文：[Local Neural Operator for Solving Partial Differential Equations on General Domains](https://arxiv.org/abs/2203.08145)。

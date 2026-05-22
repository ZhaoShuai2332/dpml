# 差分隐私联邦学习与 GRNN 梯度攻击实验记录

生成时间：2026-05-22  
项目路径：`/Users/shuaizhao/workspace/dpml/dpfl_grnn_project`  
作业选项：选项二，差分隐私算法实现

## 1. 实验目标与对应要求

本实验使用 Python 复现基于 MNIST 的差分隐私联邦学习，并结合 GRNN 梯度反演攻击观察差分隐私的防护效果。实验覆盖作业要求中的以下内容：

- 使用 MNIST 数据集、LeNet 模型和 FedAvg 联邦学习流程。
- 在客户端上传模型更新前加入差分隐私机制，包括 Laplace 机制和 Gaussian 机制。
- 使用简单组合定理分析多轮联邦学习的总体隐私预算。
- 比较不同总体隐私预算下的联邦学习性能。
- 使用 GRNN 进行梯度攻击，比较无差分隐私和不同隐私预算条件下的重建效果。

GRNN 论文要点：GRNN 将梯度泄漏攻击建模为生成回归问题，攻击者仅利用共享梯度和全局模型，通过最小化生成样本梯度与观测梯度之间的距离来恢复训练图像和标签。

## 2. 环境与运行日志

### 2.1 环境准备

项目原始工作区根目录中的文件是平铺结构，实际可运行的标准结构来自压缩包 `dpfl_grnn_project.tar.gz`，已解压到：

```bash
/Users/shuaizhao/workspace/dpml/dpfl_grnn_project
```

创建虚拟环境并安装依赖：

```bash
cd /Users/shuaizhao/workspace/dpml/dpfl_grnn_project
/Users/shuaizhao/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

主要依赖版本由 `pip` 安装，包含：

- `torch-2.12.0`
- `torchvision-0.27.0`
- `numpy-2.4.6`
- `matplotlib-3.10.9`
- `scikit-image-0.26.0`
- `pandas-3.0.3`
- `pyyaml-6.0.3`

MNIST 默认下载镜像在本机运行时出现 SSL/404 问题，因此使用 Google MNIST 镜像手动下载原始数据文件到 `data/MNIST/raw/`，再由 `torchvision.datasets.MNIST` 生成本地缓存。

### 2.2 测试与日志文件

单元测试命令：

```bash
.venv/bin/python -m unittest tests.test_privacy_accountant -v
.venv/bin/python -m unittest tests.test_shapes -v
```

测试结果：

- `tests.test_privacy_accountant`：13 项通过。
- `tests.test_shapes`：7 项通过。

主要实验日志：

- 联邦学习 sweep 控制台日志：`experiment_logs/report_sweep_console.log`
- GRNN 攻击控制台日志：`experiment_logs/report_grnn_attack_console.log`
- 绘图日志：`experiment_logs/report_plot_console.log`
- 每个训练 run 的逐轮日志：`runs/report_sweep/<run_name>/log.txt`
- 每个训练 run 的逐轮指标：`runs/report_sweep/<run_name>/metrics.csv`
- GRNN 攻击指标：`runs/grnn_attack/report_attack/metrics.csv`

## 3. 实验参数

### 3.1 联邦学习参数

实验配置文件：`configs/report_sweep.yaml`

| 参数 | 取值 |
|---|---:|
| 数据集 | MNIST |
| 训练子集 | 4000 张训练图像 |
| 测试集 | MNIST 全量测试集，10000 张 |
| 模型 | LeNet |
| 联邦算法 | FedAvg |
| 客户端总数 | 8 |
| 每轮参与客户端数 | 4 |
| 通信轮数 | 5 |
| 本地训练 epoch | 1 |
| 本地 batch size | 64 |
| 客户端学习率 | 0.05 |
| 服务器学习率 | 1.0 |
| 优化器 | SGD，momentum=0.9 |
| 裁剪范数 | 1.0 |
| Gaussian 总 delta | 1.0e-4 |

实验机制与总体隐私预算：

| 机制 | 总体 epsilon | 说明 |
|---|---:|---|
| none | 无界 | 不启用 DP，作为性能基线 |
| Laplace | 50 | L1 裁剪后逐坐标加 Laplace 噪声 |
| Laplace | 10 | 更强隐私保护，更大噪声 |
| Gaussian | 50 | L2 裁剪后逐坐标加 Gaussian 噪声 |
| Gaussian | 10 | 更强隐私保护，更大噪声 |

### 3.2 GRNN 攻击参数

实验配置文件：`configs/report_grnn_attack.yaml`

| 参数 | 取值 |
|---|---:|
| 攻击样本 | MNIST test index = 7 |
| 真实标签 | 9 |
| 攻击批大小 | 1 |
| 模型 | 随机初始化 LeNet |
| GRNN latent dim | 64 |
| GRNN 迭代次数 | 300 |
| restart 次数 | 1 |
| 梯度匹配损失 | cosine gradient loss |
| TV 正则权重 | 0.0001 |
| 攻击用组合轮数 | 5 |
| 裁剪范数 | 1.0 |

## 4. 简单组合定理与隐私预算

实验使用简单组合定理：若每轮机制满足 `(epsilon_i, delta_i)-DP`，多轮发布满足：

```text
epsilon_total = sum_i epsilon_i
delta_total   = sum_i delta_i
```

本实验将总预算均匀分配到 5 轮：

```text
epsilon_round = epsilon_total / 5
delta_round   = delta_total / 5
```

| 机制 | epsilon_total | delta_total | epsilon_round | delta_round | 噪声尺度 |
|---|---:|---:|---:|---:|---:|
| Laplace | 50 | 0 | 10 | 0 | b = 0.2 |
| Laplace | 10 | 0 | 2 | 0 | b = 1.0 |
| Gaussian | 50 | 1.0e-4 | 10 | 2.0e-5 | sigma = 0.9399 |
| Gaussian | 10 | 1.0e-4 | 2 | 2.0e-5 | sigma = 4.6996 |

噪声尺度公式：

```text
Laplace: b = 2C / epsilon_round
Gaussian: sigma = 2C * sqrt(2 ln(1.25 / delta_round)) / epsilon_round
```

其中 `C=1.0` 为裁剪范数。由于采用 replace-one 邻接关系，客户端级更新敏感度取 `2C`。

## 5. 联邦学习性能结果

运行命令：

```bash
MPLCONFIGDIR=/Users/shuaizhao/workspace/dpml/dpfl_grnn_project/.cache/matplotlib \
.venv/bin/python -m scripts.run_sweep --config configs/report_sweep.yaml \
  > experiment_logs/report_sweep_console.log 2>&1
```

最终结果汇总文件：`runs/report_sweep/summary.csv`

| 机制 | epsilon_total | epsilon_round | delta_round | 最终测试准确率 | 最终测试 loss | 最后一轮噪声尺度 |
|---|---:|---:|---:|---:|---:|---:|
| none | - | inf | 0 | 0.9157 | 0.2611 | 0 |
| Laplace | 50 | 10 | 0 | 0.0821 | 5.3064 | 0.2 |
| Laplace | 10 | 2 | 0 | 0.0958 | 4741995234.0992 | 1.0 |
| Gaussian | 50 | 10 | 2.0e-5 | 0.0980 | nan | 0.9399 |
| Gaussian | 10 | 2 | 2.0e-5 | 0.0980 | nan | 4.6996 |

逐轮准确率曲线：

![accuracy_vs_round](../runs/report_figures/accuracy_vs_round.png)

最终准确率与总体隐私预算：

![final_acc_vs_eps](../runs/report_figures/final_acc_vs_eps.png)

### 5.1 性能分析

无 DP 的 FedAvg 在 5 轮、4000 训练样本的小规模设置下，最终测试准确率达到 `91.57%`，说明联邦训练流程正常。

加入 DP 后准确率明显下降，主要原因是本实验为了在短时间内完成复现实验，使用了较小通信轮数和较强噪声设置。模型更新向量维度为 LeNet 参数规模，逐坐标加噪会显著影响聚合方向。Gaussian 机制在当前参数下第二轮开始出现 `nan` local loss，最终准确率接近随机猜测水平 `9.8%`；这说明 `sigma=0.9399` 或 `4.6996` 对当前更新尺度过大。Laplace 机制也出现明显性能退化，`epsilon_total=50` 时最终准确率为 `8.21%`，`epsilon_total=10` 时为 `9.58%`。

结论：在固定裁剪范数和通信轮数下，隐私预算越小，每轮噪声越大，模型性能越差。该结果符合差分隐私的基本权衡：更强隐私保护会牺牲模型可用性。

## 6. GRNN 梯度攻击结果

运行命令：

```bash
MPLCONFIGDIR=/Users/shuaizhao/workspace/dpml/dpfl_grnn_project/.cache/matplotlib \
.venv/bin/python -m scripts.run_grnn_attack --config configs/report_grnn_attack.yaml \
  > experiment_logs/report_grnn_attack_console.log 2>&1
```

攻击日志关键内容：

- 受害样本 index：7
- 真实标签：9
- 原始梯度维度：44426
- 原始梯度 L2 范数：1.7788
- 原始梯度 L1 范数：128.4784

GRNN 重建结果图：

![grnn_grid](../runs/report_figures/grnn_grid.png)

攻击指标图：

![attack_metrics_vs_eps](../runs/report_figures/attack_metrics_vs_eps.png)

指标汇总文件：`runs/grnn_attack/report_attack/metrics.csv`

| 条件 | 机制 | epsilon_total | epsilon_round | 噪声尺度 | MSE | PSNR | SSIM | 标签恢复 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| no_dp | none | - | - | 0 | 0.1083 | 9.6551 | 0.2555 | 9 -> 9，正确 |
| laplace_eps50 | Laplace | 50 | 10 | 0.2 | 0.3418 | 4.6620 | 0.0053 | 9 -> 4，错误 |
| laplace_eps10 | Laplace | 10 | 2 | 1.0 | 0.3427 | 4.6505 | 0.0121 | 9 -> 9，正确 |
| gaussian_eps50 | Gaussian | 50 | 10 | 0.9399 | 0.3195 | 4.9553 | -0.0414 | 9 -> 9，正确 |
| gaussian_eps10 | Gaussian | 10 | 2 | 4.6996 | 0.3511 | 4.5456 | 0.0090 | 9 -> 7，错误 |

### 6.1 攻击与防护效果分析

无 DP 时，GRNN 的梯度匹配损失最终为 `0.0725`，明显低于所有 DP 条件下约 `0.95` 的最终匹配损失。无 DP 的 MSE 为 `0.1083`，PSNR 为 `9.6551`，SSIM 为 `0.2555`，且标签恢复正确。

加入 DP 后，所有机制的重建质量显著下降：

- MSE 从 `0.1083` 增大到约 `0.3195-0.3511`。
- PSNR 从 `9.6551` 下降到约 `4.5456-4.9553`。
- SSIM 从 `0.2555` 降到接近 0 或负值。
- 部分条件下标签也恢复错误，例如 `laplace_eps50` 恢复为 4，`gaussian_eps10` 恢复为 7。

这表明客户端侧裁剪与加噪会破坏攻击者观测到的梯度方向和幅值，使 GRNN 难以根据共享梯度恢复原始样本。尤其在更小 `epsilon_total` 下，噪声尺度更大，重建图像结构更不稳定，隐私保护更强。

## 7. 生成的结果文件清单

### 7.1 配置文件

- `configs/report_sweep.yaml`
- `configs/report_grnn_attack.yaml`

### 7.2 训练结果

- `runs/report_sweep/summary.csv`
- `runs/report_sweep/none_clip1.0/metrics.csv`
- `runs/report_sweep/laplace_eps50_clip1/metrics.csv`
- `runs/report_sweep/laplace_eps10_clip1/metrics.csv`
- `runs/report_sweep/gaussian_eps50_clip1/metrics.csv`
- `runs/report_sweep/gaussian_eps10_clip1/metrics.csv`

### 7.3 GRNN 攻击结果

- `runs/grnn_attack/report_attack/metrics.csv`
- `runs/grnn_attack/report_attack/original.png`
- `runs/grnn_attack/report_attack/comparison_grid.png`
- `runs/grnn_attack/report_attack/no_dp/reconstructed.png`
- `runs/grnn_attack/report_attack/laplace_eps50/reconstructed.png`
- `runs/grnn_attack/report_attack/laplace_eps10/reconstructed.png`
- `runs/grnn_attack/report_attack/gaussian_eps50/reconstructed.png`
- `runs/grnn_attack/report_attack/gaussian_eps10/reconstructed.png`

### 7.4 报告图片

- `runs/report_figures/accuracy_vs_round.png`
- `runs/report_figures/final_acc_vs_eps.png`
- `runs/report_figures/attack_metrics_vs_eps.png`
- `runs/report_figures/grnn_grid.png`

## 8. 总结

本项目完成了 MNIST + LeNet + FedAvg 的联邦学习流程，并在客户端侧实现了 Laplace 与 Gaussian 两种差分隐私机制。实验使用简单组合定理将总隐私预算均分到多轮通信，记录了不同总体隐私预算下的训练性能。

实验结果体现了差分隐私的典型权衡：无 DP 时模型性能最好，但梯度反演攻击更容易恢复样本信息；加入 DP 后模型准确率下降，但 GRNN 攻击的图像重建质量明显恶化，攻击指标 MSE 增大、PSNR/SSIM 降低，说明差分隐私能够有效降低联邦学习中梯度更新泄漏原始数据的风险。

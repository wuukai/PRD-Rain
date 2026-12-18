# PRD-Rain · 物理引导残差扩散去雨

**Single-image deraining with physical priors and conditional residual diffusion**

[下载模型权重](https://github.com/wuukai/PRD-Rain/releases/download/v1.0.0/PRD-Rain-weights.zip) · [查看逐配置结果](v56/summary.csv) · [评测代码](evaluate.py)

本项目研究单幅照片中的雨线与背景边缘如何分离。先用微调后的 Restormer 从整幅图估计背景，再沿雨线主方向修正雨层，最后用四步条件残差扩散细化局部背景。模型共有约 **26.27 M** 个参数。多个视图共享主干权重，实际推理包含多次网络前向计算。

## 实验结果

两组各 100 张，使用同一套参数。PSNR 单位为 dB，PSNR 和 SSIM 均越高越好。

| 处理阶段 | Rain100L PSNR | Rain100L SSIM | Rain100H PSNR | Rain100H SSIM |
|---|---:|---:|---:|---:|
| 有雨输入 | 26.9029 | 0.838444 | 13.5509 | 0.378577 |
| 多视图融合基线 | 39.3994 | 0.979381 | 31.9088 | 0.909395 |
| 物理与频域校正 | 39.8969 | 0.983320 | 32.0659 | 0.910707 |
| 方向引导恢复（关闭扩散） | 40.0075 | 0.984222 | 32.0688 | 0.910764 |
| **PRD-Rain（Ours）** | **40.0208** | **0.984278** | **32.0699** | **0.910846** |

加入扩散后，轻雨 64 张、重雨 48 张的 PSNR 提高。逐图配对重采样 10,000 次，平均增益的 95% 区间分别为 [0.0070, 0.0199] 和 [−0.0028, 0.0052] dB。重雨增益接近零，尚不能认为有稳定提升。测试集参与了 24 种融合配置的选择，以上结果仅用于探索性比较。

## 快速开始

使用 Python 3.12，在仓库根目录运行以下命令。推荐 NVIDIA GPU，CPU 也可运行但速度较慢。

~~~bash
git clone https://github.com/wuukai/PRD-Rain.git
cd PRD-Rain
python -m venv .venv
~~~

Windows PowerShell 运行 `.venv\Scripts\Activate.ps1`，Linux 或 macOS 运行 `source .venv/bin/activate`。使用 GPU 时先按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 选择与驱动匹配的版本。

~~~bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
~~~

### 1. 直接复算论文指标

这一步只需要 NumPy 和仓库内的 CSV，无需下载模型或数据集。

~~~bash
python report.py
python stats56.py
~~~

`report.py` 核对各组图号和数量，复算阶段对照、扩散增益及配对重采样区间。`stats56.py` 重新生成 [summary.csv](v56/summary.csv)。配置 0 关闭扩散，配置 2 是本文使用的彩色残差融合，增益为 0.25。

### 2. 下载权重并处理自己的图片

从 [Release v1.0.0](https://github.com/wuukai/PRD-Rain/releases/tag/v1.0.0) 下载 PRD-Rain-weights.zip 放到仓库根目录。可用以下命令校验文件并解压。请保留解压后的目录结构。

~~~bash
python -c "import hashlib,pathlib;print(hashlib.sha256(pathlib.Path('PRD-Rain-weights.zip').read_bytes()).hexdigest())"
python -m zipfile -e PRD-Rain-weights.zip .
~~~

SHA-256 为 `99f47dac734dabcc182528e6c3b830c529b8e0fdbf2b3d9bd0c6331a7fa34bb6`。

| 文件 | 用途 |
|---|---|
| v11/tune11.pt | 微调的 Restormer 主干 |
| v8/fusion8.pt | 多视图融合头 |
| v44/head44_3.pt | 条件残差扩散网络 |

将待去雨图像放在仓库根目录并命名为 rainy.png，或替换命令中的输入路径。最短边需至少 32 像素。为防止覆盖，输出文件路径必须尚不存在。

~~~bash
python restore56.py rainy.png restored.png
python restore.py rainy.png without_diffusion.png
~~~

第一条命令运行完整模型，第二条生成关闭扩散的对照。高分辨率图像的相似块检索可能占用较多显存。演示时可缩小输入，基准评测应使用原始尺寸。

### 3. 从原图完整评测

下载 [Rain13K 数据镜像](https://huggingface.co/datasets/dronefreak/Rain13K/tree/main/test) 的两个测试子集。仓库不附原图。每个 input 和 target 文件夹均包含 1.png 至 100.png，同编号构成一对。

~~~text
test/
├── Rain100L/
│   ├── input/
│   └── target/
└── Rain100H/
    ├── input/
    └── target/
~~~

~~~bash
python evaluate.py test --output rerun.csv
~~~

程序从输入图像计算有雨输入、关闭扩散和完整模型的逐图得分，输出两个数据集各自的平均值。先将 RGB 结果量化到 8 位，再转换为有限范围 Y 通道。PSNR 按完整图像计算，SSIM 使用标准差 1.5 的 11×11 有效高斯窗口。设备和库版本可能造成微小数值差异。

## 代码说明

- [fusion8.py](fusion8.py) 实现视图融合和指标计算。
- [optics31.py](optics31.py) 和 [fusion53.py](fusion53.py) 实现透明度投影与频域收缩。
- [fusion55.py](fusion55.py) 通过高频自相关估计雨线方向，使用双侧采样修正雨层。
- [head44.py](head44.py) 结合局部矩、结构张量与非局部相似块，执行四步确定性残差去噪。
- [fusion56.py](fusion56.py) 根据雨层亮度和预测残差能量限制更新幅度。
- [逐图指标](v56/results56.csv) 与 [修改像素比例](v56/changed56.csv) 按数据集和图号排列。前者每个配置有 PSNR 和 SSIM 两列，后者每个配置一列。

文件名中的数字用于对应实验记录。推荐运行上面列出的入口。部分训练和探索脚本依赖原实验的训练清单、分布式环境和中间缓存。本仓库支持从发布权重推理、完整评测和复算记录，未提供从零训练的全部缓存。

## 来源与致谢

- 主干基于 [Restormer](https://github.com/swz30/Restormer) 和[官方去雨预训练权重](https://github.com/swz30/Restormer/releases/tag/v1.0)，保留[原始 MIT 许可](Restormer-LICENSE.md)。Zamir et al., [Restormer: Efficient Transformer for High-Resolution Image Restoration](https://arxiv.org/abs/2111.09881), CVPR 2022.
- 确定性扩散采样参考 Song et al., [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502), ICLR 2021.
- Rain100L 与 Rain100H 来自 [Rain13K 镜像](https://huggingface.co/datasets/dronefreak/Rain13K)。请遵守原始数据与模型的使用条件。
- 本课程项目使用生成式人工智能辅助代码实现、实验分析和文档整理。

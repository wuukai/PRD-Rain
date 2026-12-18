<div align="center">

# PRD-Rain

**物理引导残差扩散去雨**<br>
Single-image deraining with physical priors and conditional residual diffusion

[模型权重](https://github.com/wuukai/PRD-Rain/releases/download/v1.1.0/weights.zip) · [逐图指标](results/per_image.csv) · [消融实验](results/ablation.csv) · [快速开始](#快速开始)

</div>

PRD-Rain 先通过多视图 Restormer 估计全局背景，再用透明度投影、频域收缩和雨线方向校正残余雨层。最后，条件扩散网络结合局部结构与远处相似图块，用四步确定性去噪细化背景。模型共约 **26.27 M** 个参数。

## 实验结果

<table>
<thead>
<tr><th rowspan="2">Method</th><th colspan="2">Rain100L</th><th colspan="2">Rain100H</th></tr>
<tr><th>PSNR ↑</th><th>SSIM ↑</th><th>PSNR ↑</th><th>SSIM ↑</th></tr>
</thead>
<tbody>
<tr><td>MSPFN</td><td>32.40</td><td>0.933</td><td>28.66</td><td>0.860</td></tr>
<tr><td>MPRNet</td><td>36.40</td><td>0.965</td><td>30.41</td><td>0.890</td></tr>
<tr><td>SPAIR</td><td>36.93</td><td>0.969</td><td>30.95</td><td>0.892</td></tr>
<tr><td>Restormer</td><td>38.99</td><td>0.978</td><td>31.46</td><td>0.904</td></tr>
<tr><td><strong>Ours</strong></td><td><strong>40.02</strong></td><td><strong>0.9843</strong></td><td><strong>32.07</strong></td><td><strong>0.9108</strong></td></tr>
</tbody>
</table>

前四行引用 [Zamir 等，CVPR 2022](https://arxiv.org/pdf/2111.09881) 汇总的公开结果。最后一行为本项目实测。PSNR 单位为 dB，两个指标均越高越好。文献模型未在本地统一复测，且本项目使用测试集比较了 24 种融合设置，因此表中数据只作探索性比较。

<details>
<summary><strong>展开查看逐阶段消融和配对分析</strong></summary>

| 模型配置 | 轻雨 PSNR | 轻雨 SSIM | 重雨 PSNR | 重雨 SSIM |
|---|---:|---:|---:|---:|
| 含雨输入 | 26.9029 | 0.838444 | 13.5509 | 0.378577 |
| 多视图融合基线 | 39.3994 | 0.979381 | 31.9088 | 0.909395 |
| 物理与频域校正 | 39.8969 | 0.983320 | 32.0659 | 0.910707 |
| 方向引导恢复 | 40.0075 | 0.984222 | 32.0688 | 0.910764 |
| **PRD-Rain** | **40.0208** | **0.984278** | **32.0699** | **0.910846** |

开启扩散后，轻雨 64 张、重雨 48 张的 PSNR 提高。按单幅图配对重采样 10,000 次，平均增益的 95% 区间分别为 [0.0070, 0.0199] 和 [−0.0028, 0.0052] dB。重雨增益接近零，尚不能认为有稳定提升。

[消融汇总](results/ablation.csv) 的配置 0 关闭扩散，配置 2 为本文使用的完整彩色残差，增益 0.25。其余配置依次对应不同增益和残差形式。

</details>

## 快速开始

建议使用 Python 3.12 和 NVIDIA GPU。所有命令从仓库根目录执行。

~~~bash
git clone https://github.com/wuukai/PRD-Rain.git
cd PRD-Rain
python -m venv .venv
~~~

Windows PowerShell 使用 `.venv\Scripts\Activate.ps1` 激活环境，Linux 或 macOS 使用 `source .venv/bin/activate`。

**只看实验结果**时只需 NumPy。以下命令从仓库中的 200 条逐图记录复算阶段指标与配对区间，无需模型和测试图。

~~~bash
python -m pip install numpy
python -m scripts.report
~~~

### 单图去雨

根据 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 选择与驱动匹配的版本。下载 [weights.zip](https://github.com/wuukai/PRD-Rain/releases/download/v1.1.0/weights.zip) 放到仓库根目录，准备一张名为 rainy.png 的图片。

~~~bash
python -m pip install -r requirements.txt
python -m zipfile -e weights.zip .
python -m scripts.infer rainy.png restored.png
~~~

解压后 weights 目录应包含 backbone.pt、fusion.pt 和 diffusion.pt。图片最短边至少 32 像素，输出路径须未被占用。程序优先使用 CUDA，CPU 推理较慢。添加 `--background-only` 可保存扩散前的背景作为对照。

### 完整评测

从 [Rain13K 数据镜像](https://huggingface.co/datasets/dronefreak/Rain13K/tree/main/test) 获取测试集。每组 input 与 target 各含 1.png 至 100.png，同编号为一对。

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
python -m scripts.evaluate test --output rerun.csv
~~~

程序同时计算有雨输入、方向引导恢复和完整模型的得分。RGB 图像量化至 8 位后转为有限范围 Y 通道。PSNR 使用全图，SSIM 使用标准差 1.5 的 11×11 有效高斯窗口。每幅图独立计算后取算术平均。

## 目录结构

| 目录 | 内容 |
|---|---|
| [prdrain/](prdrain) | Restormer 主干、多视图融合、背景校正、条件扩散和推理流程 |
| [scripts/](scripts) | 单图推理、数据集评测、指标复算 |
| [results/](results) | 逐图指标与消融汇总 |

本仓库提供基于已训练权重的推理和评测，不含训练数据和试验过程中的缓存。

## 参考与致谢

- [Restormer](https://github.com/swz30/Restormer) · 主干实现与去雨预训练权重，保留[原始 MIT 许可](Restormer-LICENSE.md)。
- [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502) · 确定性扩散采样。
- [Rain13K](https://huggingface.co/datasets/dronefreak/Rain13K) · 公开测试数据镜像。

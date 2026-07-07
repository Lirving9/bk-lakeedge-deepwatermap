# BK LakeEdge DeepWaterMap

[English](README.md)

本仓库是对 DeepWaterMap 水体识别模型相关组件的一次独立工程化整理和复现，用于多光谱遥感影像水体分割实验。

DeepWaterMap 是一个基于深度学习的模型，用于从 6 个 Landsat 对应波段的 GeoTIFF 影像中识别地表水体。本项目在原始研究代码基础上整理了 Python 包结构、命令行入口、测试、依赖配置和说明文档，方便后续继续实验、推理、本科论文工作和二次开发。

## 与 DeepWaterMap 原项目的关系

本仓库不是原始 DeepWaterMap 仓库的 GitHub fork。它保留的是面向工程复现和实验使用的部分内容，并在此基础上补充了项目结构。

上游项目：

- 原始仓库：https://github.com/isikdogan/deepwatermap
- 原作者：F. Isikdogan
- 相关论文：
  - L. F. Isikdogan, A. C. Bovik, and P. Passalacqua, "Seeing Through the Clouds with DeepWaterMap," IEEE Geoscience and Remote Sensing Letters, 2019.
  - F. Isikdogan, A. C. Bovik, and P. Passalacqua, "Surface Water Mapping by Deep Learning," IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2017.

原始模型结构、checkpoint 来源、样例数据来源和论文引用均来自上述仓库及相关论文。本仓库主要补充 Python 包结构、命令行封装、测试、项目布局和说明文档。

第三方来源说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 许可证状态

DeepWaterMap 原仓库目前没有通过 GitHub license endpoint 暴露明确的开源许可证；该状态已于 2026-07-07 检查，接口返回 `404`。

由于原项目没有可检测到的许可证，本仓库不声称其中的衍生代码具备完整、清晰的开源授权。如果要正式对外分发、商用，或长期公开复用复制/改造自上游的代码和模型资产，建议先确认原作者授权，或等待上游项目发布明确许可证。

本仓库采用的谨慎授权状态说明见 [LICENSE_STATUS.md](LICENSE_STATUS.md)。

## 项目结构

```text
src/deepwatermap/
  model.py                 # DeepWaterMap 模型结构
  inference.py             # 推理流程和命令行入口
  training.py              # 训练入口
  metrics.py               # 训练指标和损失函数
  tools/
    merge_bands.py         # 合并 Landsat B2-B7 单波段影像
    crop_tiles.py          # 将大 GeoTIFF 裁剪为小块
  data_tools/
    create_tfrecords.py    # 生成 TFRecord 数据
    download_dataset.py    # 原始 Earth Engine 数据导出脚本归档
tests/
  unit/                    # 不依赖重型 ML/Geo 环境的轻量测试
scripts/
  run_inference.py         # 源码目录下的推理便捷脚本
```

`checkpoints/`、推理结果、本地说明文档和大体积遥感数据不应提交到 Git，避免仓库膨胀。

## 环境安装

创建虚拟环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
```

安装完整推理和地理数据处理依赖：

```bash
python -m pip install -e ".[dev,inference,geo]"
```

如果只运行当前轻量测试，只需要：

```bash
python -m pip install pytest pytest-cov numpy
python -m pytest
```

## 模型推理

先准备原作者提供的训练权重，放到：

```text
checkpoints/cp.135.ckpt.index
checkpoints/cp.135.ckpt.data-00000-of-00001
```

输入影像需要是 6 波段 GeoTIFF，波段顺序应尽量对应：

```text
B2: Blue
B3: Green
B4: Red
B5: Near Infrared
B6: Shortwave Infrared 1
B7: Shortwave Infrared 2
```

安装后运行：

```bash
deepwatermap-infer \
  --checkpoint_path checkpoints/cp.135.ckpt \
  --image_path path/to/six_band_image.tif \
  --save_path inference_results/water_map.png
```

不安装命令行脚本时，也可以在源码目录下运行：

```bash
PYTHONPATH=src python3 -m deepwatermap \
  --checkpoint_path checkpoints/cp.135.ckpt \
  --image_path path/to/six_band_image.tif \
  --save_path inference_results/water_map.png
```

## 数据处理工具

合并 Landsat B2-B7 单波段文件：

```bash
deepwatermap-merge-bands path/to/landsat_folder
```

将大 GeoTIFF 裁剪为 512x512 小块：

```bash
deepwatermap-crop-tiles path/to/image.tif --output_dir cropped_images
```

## 测试

当前测试主要覆盖不依赖 TensorFlow、Rasterio 和真实遥感数据的工程化逻辑：

```bash
python -m pytest
python -m pytest --cov
```

## 论文引用与致谢

如果使用原始 DeepWaterMap 模型、结构、checkpoint 或数据流程，请引用上方列出的原始论文，并注明原项目来源：

```text
https://github.com/isikdogan/deepwatermap
```

本仓库只是面向学术复现和实验使用的工程化整理。DeepWaterMap 的原始研究贡献归原作者所有。

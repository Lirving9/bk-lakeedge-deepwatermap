# BK LakeEdge DeepWaterMap

这个仓库是对原作者 DeepWaterMap 水体识别模型的一次复现和工程化整理。

DeepWaterMap 是一个基于深度学习的多光谱遥感影像水体分割模型，用于从 6 个 Landsat 对应波段的 GeoTIFF 影像中识别水体区域。本项目在原始代码基础上整理了 Python 包结构、命令行入口、测试、依赖配置和说明文档，方便后续继续实验、推理和二次开发。

## 原作者来源

本项目复现和整理自 Isikdogan 的 DeepWaterMap 项目：

```text
https://github.com/isikdogan/deepwatermap
```

原始模型结构、checkpoint 下载来源、样例数据来源和论文引用均来自上述仓库。需要注意：原仓库没有声明明确开源许可证，因此如果要正式对外分发、商用或作为开源项目长期维护，建议先补充授权信息或确认原作者许可。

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

`checkpoints/`、推理结果、本地说明文档和大体积遥感数据不会提交到 Git，避免仓库膨胀。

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

## 论文引用

如果使用原始 DeepWaterMap 模型，请引用原作者论文：

L. F. Isikdogan, A. C. Bovik, and P. Passalacqua, "Seeing Through the Clouds with DeepWaterMap," IEEE Geoscience and Remote Sensing Letters, 2019.

F. Isikdogan, A. C. Bovik, and P. Passalacqua, "Surface Water Mapping by Deep Learning," IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2017.

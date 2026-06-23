# BK LakeEdge DeepWaterMap

This repository packages DeepWaterMap v2.0 as an engineering-oriented Python project for segmenting surface water from 6-band multispectral GeoTIFF imagery.

## Original Source

This project is reorganized from the upstream DeepWaterMap repository by Isikdogan:

```text
https://github.com/isikdogan/deepwatermap
```

The original model architecture, checkpoint links, sample-data references, and paper citations come from that upstream project. The upstream repository does not declare a license, so add an explicit license or obtain permission before redistributing this as a formally open-source project.

## Project Layout

```text
src/deepwatermap/
  model.py                 # DeepWaterMap model architecture
  inference.py             # Inference pipeline and CLI
  training.py              # Training entry point
  metrics.py               # Training metrics and loss
  tools/
    merge_bands.py         # Merge Landsat B2-B7 bands into one GeoTIFF
    crop_tiles.py          # Split large GeoTIFF files into tiles
  data_tools/
    create_tfrecords.py    # Dataset conversion utility
    download_dataset.py    # Archival Earth Engine export utility
tests/
  unit/                    # Lightweight tests that avoid heavy ML/geospatial deps
scripts/
  run_inference.py         # Source-checkout convenience wrapper
```

Large checkpoints, local notes, sample rasters, inference results, and tile outputs are intentionally ignored by Git.

## Setup

Create an environment and install the package:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev,inference,geo]"
```

If you only need to run the lightweight tests in this repository, `numpy` and `pytest` are enough:

```bash
python3 -m pytest
```

## Inference

Download or place the trained checkpoint prefix under `checkpoints/cp.135.ckpt`. The expected files are:

```text
checkpoints/cp.135.ckpt.index
checkpoints/cp.135.ckpt.data-00000-of-00001
```

Run inference with the console entry point:

```bash
deepwatermap-infer \
  --checkpoint_path checkpoints/cp.135.ckpt \
  --image_path path/to/six_band_image.tif \
  --save_path inference_results/water_map.png
```

From a source checkout without installing console scripts:

```bash
PYTHONPATH=src python3 -m deepwatermap \
  --checkpoint_path checkpoints/cp.135.ckpt \
  --image_path path/to/six_band_image.tif \
  --save_path inference_results/water_map.png
```

## Data Preparation Tools

Merge Landsat B2-B7 single-band files:

```bash
deepwatermap-merge-bands path/to/landsat_folder
```

Crop a large GeoTIFF into 512x512 tiles:

```bash
deepwatermap-crop-tiles path/to/image.tif --output_dir cropped_images
```

## Training

Training requires TFRecord files prepared from the full dataset:

```bash
deepwatermap-train --checkpoint_path checkpoints/ --data_path path/to/tfrecords
```

## Citation

If you use the original DeepWaterMap model, cite:

L. F. Isikdogan, A. C. Bovik, and P. Passalacqua, "Seeing Through the Clouds with DeepWaterMap," IEEE Geoscience and Remote Sensing Letters, 2019.

F. Isikdogan, A. C. Bovik, and P. Passalacqua, "Surface Water Mapping by Deep Learning," IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2017.

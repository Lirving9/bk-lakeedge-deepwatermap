# BK LakeEdge DeepWaterMap

[中文说明](README.zh-CN.md)

This repository is an independent engineering reorganization and reproduction of selected DeepWaterMap components for multispectral remote-sensing water segmentation.

DeepWaterMap is a deep-learning model for detecting surface water from 6-band Landsat-style GeoTIFF imagery. This repository reorganizes the original research code into a Python package with command-line entry points, tests, dependency metadata, and clearer project documentation for later experiments, inference, and thesis work.

## Relationship to DeepWaterMap

This repository is not a GitHub fork of the original DeepWaterMap repository. It keeps a curated, engineering-oriented subset of the original project and adds project structure around it.

Upstream project:

- Original repository: https://github.com/isikdogan/deepwatermap
- Original author: F. Isikdogan
- Related papers:
  - L. F. Isikdogan, A. C. Bovik, and P. Passalacqua, "Seeing Through the Clouds with DeepWaterMap," IEEE Geoscience and Remote Sensing Letters, 2019.
  - F. Isikdogan, A. C. Bovik, and P. Passalacqua, "Surface Water Mapping by Deep Learning," IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2017.

The model architecture, checkpoint source, sample-data source, and paper references come from the upstream project and its publications. This repository adds packaging, command-line wrappers, tests, project layout, and documentation.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution details.

## License Status

The upstream DeepWaterMap repository does not currently expose an explicit open-source license through GitHub's license endpoint; this was checked on 2026-07-07 and the endpoint returned `404`.

Because the original project has no detected license, this repository does not claim a clean open-source license for the derived code. Before redistribution, commercial use, or long-term public reuse of copied or adapted upstream code/model assets, verify permission from the original author or wait for the upstream project to publish explicit license terms.

See [LICENSE_STATUS.md](LICENSE_STATUS.md) for the cautious license-status note used by this repository.

## Project Layout

```text
src/deepwatermap/
  model.py                 # DeepWaterMap model architecture
  inference.py             # Inference flow and CLI entry point
  training.py              # Training entry point
  metrics.py               # Training metrics and loss functions
  tools/
    merge_bands.py         # Merge Landsat B2-B7 single-band images
    crop_tiles.py          # Crop large GeoTIFF files into tiles
  data_tools/
    create_tfrecords.py    # TFRecord generation tools
    download_dataset.py    # Archived Earth Engine export helper
tests/
  unit/                    # Lightweight tests that avoid heavy ML/GIS dependencies
scripts/
  run_inference.py         # Source-tree inference helper
```

`checkpoints/`, inference outputs, local notes, and large remote-sensing datasets should not be committed to Git.

## Environment Setup

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
```

Install full inference and geospatial dependencies:

```bash
python -m pip install -e ".[dev,inference,geo]"
```

For the current lightweight tests only:

```bash
python -m pip install pytest pytest-cov numpy
python -m pytest
```

## Model Inference

Prepare the original author-provided checkpoint files under:

```text
checkpoints/cp.135.ckpt.index
checkpoints/cp.135.ckpt.data-00000-of-00001
```

Input imagery should be a 6-band GeoTIFF with bands ordered as closely as possible to:

```text
B2: Blue
B3: Green
B4: Red
B5: Near Infrared
B6: Shortwave Infrared 1
B7: Shortwave Infrared 2
```

After installation, run:

```bash
deepwatermap-infer \
  --checkpoint_path checkpoints/cp.135.ckpt \
  --image_path path/to/six_band_image.tif \
  --save_path inference_results/water_map.png
```

Without installing the console script, run from the source tree:

```bash
PYTHONPATH=src python3 -m deepwatermap \
  --checkpoint_path checkpoints/cp.135.ckpt \
  --image_path path/to/six_band_image.tif \
  --save_path inference_results/water_map.png
```

## Data Tools

Merge Landsat B2-B7 single-band files:

```bash
deepwatermap-merge-bands path/to/landsat_folder
```

Crop a large GeoTIFF into 512x512 tiles:

```bash
deepwatermap-crop-tiles path/to/image.tif --output_dir cropped_images
```

## Tests

The current tests focus on engineering logic that does not require TensorFlow, Rasterio, or real remote-sensing data:

```bash
python -m pytest
python -m pytest --cov
```

## Citation and Acknowledgements

If you use the original DeepWaterMap model, architecture, checkpoints, or dataset workflow, cite the original papers listed above and credit the upstream project:

```text
https://github.com/isikdogan/deepwatermap
```

This repository is a packaging and engineering reorganization for academic reproduction and experimentation. The original DeepWaterMap research contributions belong to the original authors.

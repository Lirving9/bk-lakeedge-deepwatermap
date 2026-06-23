"""Inference helpers for DeepWaterMap GeoTIFF inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def find_padding(value: int, divisor: int = 32) -> tuple[int, int]:
    """Return symmetric padding that makes ``value`` divisible by ``divisor``."""
    if value <= 0:
        raise ValueError("value must be positive")
    if divisor <= 0:
        raise ValueError("divisor must be positive")

    divisible_value = max(divisor, int(divisor * np.ceil(value / divisor)))
    total_padding = divisible_value - value
    before = total_padding // 2
    after = total_padding - before
    return before, after


def pad_image(image: np.ndarray, divisor: int = 32) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    """Pad a 6-band image so every spatial axis is divisible by ``divisor``."""
    if image.ndim != 3:
        raise ValueError("input image must have shape height x width x channels")
    if image.shape[-1] != 6:
        raise ValueError("DeepWaterMap expects exactly 6 spectral bands")

    row_padding = find_padding(image.shape[0], divisor=divisor)
    column_padding = find_padding(image.shape[1], divisor=divisor)
    padded = np.pad(
        image,
        ((row_padding[0], row_padding[1]), (column_padding[0], column_padding[1]), (0, 0)),
        mode="reflect",
    )
    return padded, row_padding, column_padding


def crop_padding(
    image: np.ndarray,
    row_padding: tuple[int, int],
    column_padding: tuple[int, int],
) -> np.ndarray:
    """Crop an image back to its pre-padding spatial extent."""
    row_end = -row_padding[1] if row_padding[1] else None
    column_end = -column_padding[1] if column_padding[1] else None
    return image[row_padding[0] : row_end, column_padding[0] : column_end]


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Convert imagery to float32, replace non-finite values, and scale to [0, 1]."""
    normalized = image.astype(np.float32, copy=False)
    normalized = np.nan_to_num(normalized, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    normalized = normalized - np.min(normalized)
    normalized = normalized / np.maximum(np.max(normalized), 1)
    return normalized


def soft_threshold(water_map: np.ndarray) -> np.ndarray:
    """Apply the DeepWaterMap soft threshold used by the original script."""
    thresholded = 1.0 / (1.0 + np.exp(-(16 * (water_map - 0.5))))
    return np.clip(thresholded, 0, 1)


def run_inference(checkpoint_path: str | Path, image_path: str | Path, save_path: str | Path) -> Path:  # pragma: no cover
    """Run DeepWaterMap inference and save a grayscale water probability map."""
    import cv2
    import tifffile as tiff

    from deepwatermap.model import model as build_model

    checkpoint_path = Path(checkpoint_path)
    image_path = Path(image_path)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    water_model = build_model()
    water_model.load_weights(str(checkpoint_path))

    image = tiff.imread(str(image_path))
    image, row_padding, column_padding = pad_image(image)
    image = normalize_image(image)

    prediction = water_model.predict(np.expand_dims(image, axis=0))
    water_map = np.squeeze(prediction)
    water_map = crop_padding(water_map, row_padding, column_padding)
    water_map = soft_threshold(water_map)

    cv2.imwrite(str(save_path), (water_map * 255).astype(np.uint8))
    return save_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run DeepWaterMap inference on a 6-band GeoTIFF.")
    parser.add_argument("--checkpoint_path", required=True, help="Path to the model checkpoint prefix")
    parser.add_argument("--image_path", required=True, help="Path to the input 6-band GeoTIFF image")
    parser.add_argument("--save_path", required=True, help="Path where the output PNG will be saved")
    return parser


def cli(argv: list[str] | None = None) -> Path:  # pragma: no cover
    args = build_parser().parse_args(argv)
    return run_inference(args.checkpoint_path, args.image_path, args.save_path)


def main(checkpoint_path: str | Path, image_path: str | Path, save_path: str | Path) -> Path:  # pragma: no cover
    """Backward-compatible callable used by the original script."""
    return run_inference(checkpoint_path, image_path, save_path)


if __name__ == "__main__":  # pragma: no cover
    cli()

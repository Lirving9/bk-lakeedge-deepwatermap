"""Utilities for splitting a GeoTIFF into fixed-size tiles."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TileWindow:
    column: int
    row: int
    width: int
    height: int


def iter_tile_windows(width: int, height: int, tile_size: int = 512):
    """Yield tile windows that cover an image without exceeding its bounds."""
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")

    for column in range(0, width, tile_size):
        for row in range(0, height, tile_size):
            yield TileWindow(
                column=column,
                row=row,
                width=min(tile_size, width - column),
                height=min(tile_size, height - row),
            )


def crop_geotiff(input_tif: str | Path, output_dir: str | Path | None = None, tile_size: int = 512) -> list[Path]:  # pragma: no cover
    """Crop a GeoTIFF into tiles and return the generated file paths."""
    import rasterio
    from rasterio.windows import Window

    input_path = Path(input_tif)
    output_folder = Path(output_dir) if output_dir else input_path.parent / "cropped_images"
    output_folder.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    with rasterio.open(input_path) as src:
        for tile in iter_tile_windows(src.width, src.height, tile_size):
            window = Window(tile.column, tile.row, tile.width, tile.height)
            output_path = output_folder / f"tile_{tile.column}_{tile.row}.tif"

            profile = src.profile.copy()
            profile.update(
                {
                    "height": tile.height,
                    "width": tile.width,
                    "transform": rasterio.windows.transform(window, src.transform),
                }
            )

            with rasterio.open(output_path, "w", **profile) as dst:
                dst.write(src.read(window=window))
            saved_paths.append(output_path)

    return saved_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Crop a GeoTIFF into fixed-size tiles.")
    parser.add_argument("input_tif", help="Input GeoTIFF path")
    parser.add_argument("--output_dir", help="Directory for tile outputs")
    parser.add_argument("--tile_size", type=int, default=512, help="Tile width and height in pixels")
    return parser


def main(argv: list[str] | None = None) -> list[Path]:  # pragma: no cover
    args = build_parser().parse_args(argv)
    saved_paths = crop_geotiff(args.input_tif, args.output_dir, args.tile_size)
    print(f"Saved {len(saved_paths)} tile(s)")
    return saved_paths


if __name__ == "__main__":  # pragma: no cover
    main()

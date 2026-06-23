"""Archive utility for exporting the original DeepWaterMap dataset.

This script mirrors the upstream Google Earth Engine workflow. It is kept for
reference; most users should download the published dataset/checkpoints instead.
"""

from __future__ import annotations

import argparse
import time

INPUT_BANDS = ("B2", "B3", "B4", "B5", "B6", "B7")


def build_dataset(ee, date_start: str, date_end: str):
    input_bands = (
        ee.ImageCollection("LANDSAT/LC08/C01/T1")
        .filterDate(date_start, date_end)
        .median()
        .select(list(INPUT_BANDS))
        .uint16()
    )
    labels = (
        ee.ImageCollection("JRC/GSW1_0/YearlyHistory")
        .filter(ee.Filter.date(date_start, date_end))
        .select("waterClass")
        .first()
        .uint16()
    )
    return input_bands.addBands(labels)


def download_tile(ee, dataset, tile_list, index: int, save_path: str, save_folder: str):
    current_tile = tile_list.get(index)
    tile_geometry = ee.Feature(current_tile).geometry().getInfo()["coordinates"]
    task = ee.batch.Export.image.toDrive(
        image=dataset,
        description=save_path,
        folder=save_folder,
        fileNamePrefix=save_path,
        region=tile_geometry,
        scale=30,
    )
    task.start()
    return task


def export_dataset(date_start: str, date_end: str, subsample_ratio: int, sleep_seconds: int) -> None:
    import ee

    ee.Initialize()
    valid_tiles = ee.FeatureCollection("users/isikdogan/valid_tiles_filtered")
    valid_tiles = valid_tiles.filter(ee.Filter.gt("occurrence", 1.0))
    tile_list = valid_tiles.toList(valid_tiles.size())
    dataset = build_dataset(ee, date_start, date_end)

    num_tiles = valid_tiles.size().getInfo()
    for index in range(0, num_tiles, subsample_ratio):
        save_path = f"tile_{index}"
        save_folder = f"tiles_data_{(index // 10000) * 10000}"
        try:
            download_tile(ee, dataset, tile_list, index, save_path, save_folder)
        except Exception as exc:
            print(exc)
            print("Capacity reached, waiting...")
            time.sleep(1200)
            download_tile(ee, dataset, tile_list, index, save_path, save_folder)
        print(f"Exporting {save_path} ({index} / {num_tiles})")
        time.sleep(sleep_seconds)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export the original DeepWaterMap dataset from Earth Engine.")
    parser.add_argument("--date_start", default="2015-01-01")
    parser.add_argument("--date_end", default="2015-12-31")
    parser.add_argument("--subsample_ratio", type=int, default=1)
    parser.add_argument("--sleep_seconds", type=int, default=10)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    export_dataset(args.date_start, args.date_end, args.subsample_ratio, args.sleep_seconds)


if __name__ == "__main__":
    main()

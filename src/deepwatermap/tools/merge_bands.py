"""Utilities for combining Landsat B2-B7 single-band files into one GeoTIFF."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

REQUIRED_BANDS = (2, 3, 4, 5, 6, 7)
BAND_PATTERN = re.compile(r"(?:^|[_\-.])B(?P<band>[2-7])(?:[_\-.]|$)", re.IGNORECASE)


def _extract_band_number(path: Path) -> int | None:
    match = BAND_PATTERN.search(path.name)
    if not match:
        return None
    return int(match.group("band"))


def find_landsat_band_files(folder_path: str | Path) -> list[str]:
    """Return B2-B7 GeoTIFF paths in the order required by DeepWaterMap."""
    folder = Path(folder_path)
    if not folder.is_dir():
        raise FileNotFoundError(f"input folder does not exist: {folder}")

    band_files: dict[int, Path] = {}
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in {".tif", ".tiff"}:
            continue
        band = _extract_band_number(path)
        if band in REQUIRED_BANDS and band not in band_files:
            band_files[band] = path

    missing_bands = [band for band in REQUIRED_BANDS if band not in band_files]
    if missing_bands:
        raise FileNotFoundError(f"missing Landsat bands: {missing_bands}")

    return [str(band_files[band]) for band in REQUIRED_BANDS]


def merge_landsat_bands(folder_path: str | Path, output_path: str | Path | None = None) -> Path:  # pragma: no cover
    """Merge B2-B7 single-band GeoTIFF files into one 6-band GeoTIFF."""
    import rasterio

    folder = Path(folder_path)
    band_files = find_landsat_band_files(folder)
    output = Path(output_path) if output_path else folder / "merged_bands_234567.tif"

    bands = []
    for band_file in band_files:
        with rasterio.open(band_file) as src:
            bands.append(src.read(1))

    with rasterio.open(band_files[0]) as src:
        metadata = src.meta.copy()

    metadata.update(count=len(bands))
    output.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output, "w", **metadata) as dst:
        for index, band in enumerate(bands, start=1):
            dst.write(band, index)

    return output


def run_merge(folder_path: str | Path) -> Path:  # pragma: no cover
    """Backward-compatible function name used by the old script."""
    return merge_landsat_bands(folder_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Merge Landsat B2-B7 GeoTIFF bands.")
    parser.add_argument("folder_path", help="Folder containing B2, B3, B4, B5, B6, and B7 GeoTIFF files")
    parser.add_argument("--output_path", help="Optional output GeoTIFF path")
    return parser


def main(argv: list[str] | None = None) -> Path:  # pragma: no cover
    args = build_parser().parse_args(argv)
    output = merge_landsat_bands(args.folder_path, args.output_path)
    print(f"Saved merged bands to: {output}")
    return output


if __name__ == "__main__":  # pragma: no cover
    main()

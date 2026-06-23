import pytest

from deepwatermap.tools.crop_tiles import TileWindow, build_parser as build_crop_parser
from deepwatermap.tools.crop_tiles import iter_tile_windows
from deepwatermap.tools.merge_bands import build_parser as build_merge_parser
from deepwatermap.tools.merge_bands import find_landsat_band_files


def test_iter_tile_windows_covers_partial_edges():
    windows = list(iter_tile_windows(width=1025, height=513, tile_size=512))

    assert windows == [
        TileWindow(column=0, row=0, width=512, height=512),
        TileWindow(column=0, row=512, width=512, height=1),
        TileWindow(column=512, row=0, width=512, height=512),
        TileWindow(column=512, row=512, width=512, height=1),
        TileWindow(column=1024, row=0, width=1, height=512),
        TileWindow(column=1024, row=512, width=1, height=1),
    ]


def test_iter_tile_windows_rejects_invalid_tile_size():
    with pytest.raises(ValueError, match="tile_size must be positive"):
        list(iter_tile_windows(width=10, height=10, tile_size=0))


def test_find_landsat_band_files_rejects_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError, match="input folder does not exist"):
        find_landsat_band_files(tmp_path / "missing")


def test_find_landsat_band_files_reports_missing_bands(tmp_path):
    (tmp_path / "LC08_TEST_B2.TIF").write_text("placeholder")

    with pytest.raises(FileNotFoundError, match="missing Landsat bands"):
        find_landsat_band_files(tmp_path)


def test_tool_parsers_accept_expected_arguments():
    merge_args = build_merge_parser().parse_args(["landsat_folder", "--output_path", "merged.tif"])
    crop_args = build_crop_parser().parse_args(["image.tif", "--output_dir", "tiles", "--tile_size", "256"])

    assert merge_args.folder_path == "landsat_folder"
    assert merge_args.output_path == "merged.tif"
    assert crop_args.input_tif == "image.tif"
    assert crop_args.output_dir == "tiles"
    assert crop_args.tile_size == 256

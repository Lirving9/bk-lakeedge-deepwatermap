from pathlib import Path


def test_inference_padding_keeps_shape_divisible_by_32():
    from deepwatermap.inference import find_padding

    assert find_padding(64) == (0, 0)
    assert find_padding(33) == (15, 16)
    assert find_padding(5) == (13, 14)


def test_soft_threshold_maps_values_into_unit_interval():
    import numpy as np

    from deepwatermap.inference import soft_threshold

    values = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    result = soft_threshold(values)

    assert result.shape == values.shape
    assert np.all(result >= 0)
    assert np.all(result <= 1)
    assert result[0] < result[1] < result[2]


def test_landsat_band_files_are_returned_in_required_order(tmp_path):
    from deepwatermap.tools.merge_bands import find_landsat_band_files

    for band in range(2, 8):
        (tmp_path / f"LC08_TEST_B{band}.TIF").write_text("placeholder")

    result = find_landsat_band_files(tmp_path)

    assert [Path(path).name for path in result] == [
        "LC08_TEST_B2.TIF",
        "LC08_TEST_B3.TIF",
        "LC08_TEST_B4.TIF",
        "LC08_TEST_B5.TIF",
        "LC08_TEST_B6.TIF",
        "LC08_TEST_B7.TIF",
    ]

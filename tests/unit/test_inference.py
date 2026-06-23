import numpy as np
import pytest

from deepwatermap.inference import build_parser, crop_padding, find_padding, normalize_image, pad_image


def test_find_padding_rejects_invalid_values():
    with pytest.raises(ValueError, match="value must be positive"):
        find_padding(0)

    with pytest.raises(ValueError, match="divisor must be positive"):
        find_padding(1, divisor=0)


def test_pad_image_and_crop_padding_restore_original_shape():
    image = np.arange(5 * 33 * 6, dtype=np.uint16).reshape(5, 33, 6)

    padded, row_padding, column_padding = pad_image(image)
    restored = crop_padding(padded, row_padding, column_padding)

    assert padded.shape == (32, 64, 6)
    assert restored.shape == image.shape
    np.testing.assert_array_equal(restored, image)


def test_pad_image_validates_expected_shape():
    with pytest.raises(ValueError, match="height x width x channels"):
        pad_image(np.ones((5, 5), dtype=np.float32))

    with pytest.raises(ValueError, match="exactly 6 spectral bands"):
        pad_image(np.ones((5, 5, 3), dtype=np.float32))


def test_normalize_image_handles_non_finite_values():
    image = np.array([[[np.nan, np.inf, -np.inf, 1, 2, 3]]], dtype=np.float32)

    result = normalize_image(image)

    assert result.dtype == np.float32
    assert np.isfinite(result).all()
    assert result.min() == 0
    assert result.max() <= 1


def test_inference_parser_accepts_required_paths():
    args = build_parser().parse_args(
        [
            "--checkpoint_path",
            "checkpoints/cp.135.ckpt",
            "--image_path",
            "image.tif",
            "--save_path",
            "water.png",
        ]
    )

    assert args.checkpoint_path == "checkpoints/cp.135.ckpt"
    assert args.image_path == "image.tif"
    assert args.save_path == "water.png"

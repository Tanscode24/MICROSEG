import numpy as np
import pytest
import tifffile

from microseg import synthetic
from microseg.data_loader import (decode_mask, find_pairs, inspect_image, load_image, load_label_image,
                                  load_mask, load_splits, save_label_image, dataset_statistics)
from microseg.validation import validate_dataset


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_load_image_preserves_dtype(tmp_path, dtype):
    arr = (np.arange(64 * 48) % 200).astype(dtype).reshape(64, 48)
    p = tmp_path / "img.tif"
    tifffile.imwrite(p, arr)
    out = load_image(p)
    assert out.dtype == dtype
    np.testing.assert_array_equal(out, arr)
    info = inspect_image(p)
    assert info["shape"] == (64, 48)
    assert info["bit_depth"] == np.dtype(dtype).itemsize * 8
    assert info["n_channels"] == 1


def test_load_multichannel_selects_channel(tmp_path):
    arr = np.stack([np.full((10, 12), i, np.uint16) for i in range(3)], axis=-1)
    p = tmp_path / "rgb.tif"
    tifffile.imwrite(p, arr)
    assert load_image(p, channel=2).max() == 2
    assert inspect_image(p)["n_channels"] == 3
    with pytest.raises(IndexError):
        load_image(p, channel=5)


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "nope.tif")


def test_decode_touching_objects_with_different_colours():
    rgb = np.zeros((10, 10, 3), np.uint8)
    rgb[2:6, 2:5] = (255, 0, 0)
    rgb[2:6, 5:8] = (0, 255, 0)      # touches the red object
    rgb[8:10, 0:2] = (255, 0, 0)     # same colour as first, but separate -> distinct object
    lab = decode_mask(rgb, "rgb_code")
    assert lab.max() == 3
    assert len(np.unique(lab[2:6, 2:5])) == 1 and len(np.unique(lab[2:6, 5:8])) == 1
    assert lab[3, 3] != lab[3, 6]


def test_channel0_decoding_can_merge_when_only_other_channels_differ():
    rgb = np.zeros((6, 8, 3), np.uint8)
    rgb[1:5, 1:4] = (255, 0, 0)
    rgb[1:5, 4:7] = (255, 255, 0)  # same red channel -> channel0 cannot separate
    assert decode_mask(rgb, "rgb_code").max() == 2
    assert decode_mask(rgb, "channel0").max() == 1


def test_decode_roundtrip_synthetic(synth_image):
    _, labels = synth_image
    rgb = synthetic.encode_color_mask(labels)
    decoded = decode_mask(rgb, "rgb_code")
    assert decoded.max() == labels.max()
    # same partition up to label permutation
    pairs = {(a, b) for a, b in zip(labels.ravel(), decoded.ravel())}
    assert len(pairs) == labels.max() + 1


def test_decode_rejects_bad_method():
    with pytest.raises(ValueError):
        decode_mask(np.zeros((4, 4, 3), np.uint8), "bogus")


def test_label_image_roundtrip(tmp_path, synth_image):
    _, labels = synth_image
    p = save_label_image(labels, tmp_path / "m" / "lab.tif")
    np.testing.assert_array_equal(load_label_image(p), labels)


def test_pairing_and_splits(synthetic_dataset):
    splits = load_splits(synthetic_dataset / "metadata")
    assert set(splits) == {"training", "test"}
    res = find_pairs(synthetic_dataset / "images", synthetic_dataset / "masks", splits)
    assert len(res.pairs) == 3
    assert not res.images_without_mask and not res.masks_without_image
    assert {p.split for p in res.pairs} == {"training", "test"}
    lab = load_mask(res.pairs[0].mask_path)
    assert lab.max() > 0
    stats = dataset_statistics(res.pairs)
    assert len(stats) == 3 and (stats["n_nuclei"] > 0).all()


def test_pairing_reports_unmatched(synthetic_dataset):
    (synthetic_dataset / "masks" / "SYNTHETIC_000.png").unlink()
    res = find_pairs(synthetic_dataset / "images", synthetic_dataset / "masks")
    assert res.images_without_mask == ["SYNTHETIC_000"]


def test_validation_pass_and_fail(synthetic_dataset):
    rep = validate_dataset(synthetic_dataset)
    assert rep.ok, rep.to_text()
    assert rep.summary["n_pairs"] == 3
    (synthetic_dataset / "images" / "SYNTHETIC_001.tif").unlink()
    rep2 = validate_dataset(synthetic_dataset)
    assert not rep2.ok
    assert any("Mask without image" in e for e in rep2.errors)


def test_validation_flags_shape_mismatch_and_expected_values(synthetic_dataset):
    tifffile.imwrite(synthetic_dataset / "images" / "SYNTHETIC_002.tif", np.ones((50, 50), np.uint16) * 7)
    rep = validate_dataset(synthetic_dataset, expected_count=200, expected_shape=(520, 696), expected_dtype="uint16")
    assert any("Shape mismatch" in e for e in rep.errors)
    assert any("Constant image" in e for e in rep.errors)
    assert any("expected 200" in w for w in rep.warnings)


def test_validation_missing_directories(tmp_path):
    rep = validate_dataset(tmp_path / "nothing")
    assert not rep.ok

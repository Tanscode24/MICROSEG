import numpy as np
import pytest

from microseg import preprocessing as pp


def test_normalize_minmax_range_and_constant():
    img = np.array([[10, 20], [30, 40]], np.uint16)
    out = pp.normalize_minmax(img)
    assert out.dtype == np.float32 and out.min() == 0 and out.max() == 1
    assert np.all(pp.normalize_minmax(np.full((5, 5), 7)) == 0)


def test_normalize_dtype():
    img = np.array([[0, 65535]], np.uint16)
    np.testing.assert_allclose(pp.normalize_dtype(img), [[0, 1]])
    np.testing.assert_allclose(pp.normalize_dtype(np.array([[0, 255]], np.uint8)), [[0, 1]])


def test_percentile_normalize_clips_outliers():
    rng = np.random.default_rng(0)
    img = rng.normal(1000, 10, (100, 100))
    img[0, 0] = 1e6  # hot pixel
    out = pp.percentile_normalize(img, 1, 99)
    assert out.min() == 0 and out.max() == 1
    assert 0.3 < np.median(out) < 0.7  # hot pixel did not compress the range
    with pytest.raises(ValueError):
        pp.percentile_normalize(img, 50, 10)


def test_filters_reduce_noise():
    rng = np.random.default_rng(1)
    img = 0.5 + rng.normal(0, 0.1, (128, 128))
    assert pp.gaussian_filter(img, 2).std() < img.std() / 2
    assert pp.median_filter(img, 3).std() < img.std()
    np.testing.assert_allclose(pp.gaussian_filter(img, 0), img.astype(np.float32))


def test_clahe_output_range():
    rng = np.random.default_rng(2)
    out = pp.clahe(rng.uniform(0, 100, (64, 64)))
    assert 0 <= out.min() and out.max() <= 1


def test_background_correction_removes_gradient():
    yy, xx = np.mgrid[0:200, 0:200]
    gradient = 100 + xx.astype(float)
    corrected = pp.background_correction(gradient, sigma=30)
    assert corrected[:, 60:140].std() < 0.1 * gradient.std()


@pytest.mark.parametrize("denoise", ["none", "gaussian", "median"])
def test_preprocess_chain(synth_image, cfg, denoise):
    img, _ = synth_image
    c = {"preprocessing": dict(cfg["preprocessing"], denoise=denoise, clahe=True, background_correction=True)}
    out = pp.preprocess(img, c)
    assert out.shape == img.shape and out.dtype == np.float32
    assert 0 <= out.min() and out.max() <= 1


def test_preprocess_unknown_option(synth_image):
    with pytest.raises(ValueError):
        pp.preprocess(synth_image[0], {"preprocessing": {"denoise": "magic"}})


def test_noise_sigma_estimate():
    rng = np.random.default_rng(3)
    est = pp.noise_sigma(0.5 + rng.normal(0, 0.05, (256, 256)))
    assert abs(est - 0.05) < 0.005


def test_image_quality_snr(synth_image):
    img, lab = synth_image
    q = pp.image_quality(img, lab > 0)
    assert q["snr"] > 5 and q["cnr"] > 1
    assert 0 <= q["saturated_frac"] <= 1

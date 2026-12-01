import numpy as np
import pytest

from microseg import classical, deep_learning, evaluation, pipeline, robustness, synthetic, watershed
from microseg.preprocessing import preprocess


def test_otsu_and_empty_images():
    img = np.zeros((50, 50), np.float32)
    img[10:20, 10:20] = 1
    assert classical.otsu_mask(img).sum() == 100
    assert not classical.otsu_mask(np.zeros((20, 20))).any()
    assert not classical.adaptive_mask(np.ones((20, 20))).any()


def test_remove_small_and_cleanup():
    m = np.zeros((40, 40), bool)
    m[5:15, 5:15] = True
    m[30, 30] = True
    out = classical.remove_small(m, 5)
    assert out.sum() == 100
    lab = classical.label_components(m)
    assert lab.max() == 2
    clean = classical.morphological_cleanup(m, 1, 1, 5, True)
    assert classical.label_components(clean).max() == 1


def test_fill_holes():
    m = np.zeros((20, 20), bool)
    m[5:15, 5:15] = True
    m[9:11, 9:11] = False
    assert classical.fill_holes(m).sum() == 100


@pytest.mark.parametrize("method", ["otsu", "adaptive"])
def test_threshold_segmentation_finds_nuclei(synth_image, cfg, method):
    img, gt = synth_image
    lab = classical.segment_threshold(preprocess(img, cfg), cfg, method)
    assert lab.dtype == np.int32 and lab.shape == img.shape
    assert lab.max() >= gt.max() * 0.6
    assert evaluation.pixel_metrics(gt, lab)["pixel_dice"] > 0.85


def test_watershed_splits_touching_pair(cfg):
    img, gt = synthetic.touching_pair(separation=-2, seed=3)
    pre = preprocess(img, cfg)
    assert classical.segment_threshold(pre, cfg).max() == 1  # merged without watershed
    ws = watershed.segment_watershed(pre, cfg)
    assert ws.max() == 2
    res = evaluation.instance_metrics(gt, ws)
    assert res["tp"] == 2


def test_watershed_empty_and_marker_guarantee():
    assert watershed.watershed_from_mask(np.zeros((30, 30), bool)).max() == 0
    m = np.zeros((30, 30), bool)
    m[10:13, 10:13] = True  # tiny object with flat distance map
    assert watershed.watershed_from_mask(m, min_distance=7).max() == 1


def test_watershed_beats_cc_on_synthetic(synth_image, cfg):
    img, gt = synth_image
    pre = preprocess(img, cfg)
    f_cc = evaluation.instance_metrics(gt, classical.segment_threshold(pre, cfg))["object_f1"]
    f_ws = evaluation.instance_metrics(gt, watershed.segment_watershed(pre, cfg))["object_f1"]
    assert f_ws >= f_cc


def test_pipeline_segment_dispatch(synth_image, cfg):
    img, _ = synth_image
    for m in ("otsu", "adaptive", "watershed"):
        out = pipeline.segment(img, m, cfg)
        assert set(out) == {"labels", "preprocessed", "binary"}
    with pytest.raises(ValueError):
        pipeline.segment(img, "unknown", cfg)
    with pytest.raises(RuntimeError):
        pipeline.segment(img, "cellpose", cfg, None)


def test_cellpose_optional(cfg):
    if deep_learning.cellpose_available():
        pytest.skip("Cellpose installed; optional-absence path not testable here")
    with pytest.raises(ImportError):
        deep_learning.CellposeSegmenter()
    methods, cp = pipeline.resolve_methods(cfg, ["otsu", "cellpose"])
    assert methods == ["otsu"] and cp is None


@pytest.mark.parametrize("kind,level", [("gaussian_noise", 0.05), ("contrast", 0.5),
                                        ("brightness", 0.3), ("brightness", -0.3), ("blur", 2.0)])
def test_degradations_valid_range(synth_image, kind, level):
    img, _ = synth_image
    out = robustness.degrade(img, kind, level, np.random.default_rng(0))
    assert out.shape == img.shape and out.dtype == np.float32
    assert 0 <= out.min() and out.max() <= 1
    assert not np.allclose(out, robustness.to_unit(img), atol=1e-3)


def test_degradation_identity_and_errors(synth_image):
    img, _ = synth_image
    base = robustness.degrade(img, "blur", 0.0)
    np.testing.assert_allclose(base, robustness.quantize(robustness.to_unit(img)), atol=1e-6)
    with pytest.raises(ValueError):
        robustness.degrade(img, "fog", 1.0)


def test_nearest_neighbour_gap():
    lab = np.zeros((30, 60), np.int32)
    lab[10:20, 10:20] = 1
    lab[10:20, 20:30] = 2   # touching 1
    lab[10:20, 40:50] = 3   # 10 px from 2
    df = robustness.nearest_neighbour_gap(lab).set_index("gt_label")
    assert df.loc[1, "nn_gap_px"] == 0 and df.loc[2, "nn_gap_px"] == 0
    assert df.loc[3, "nn_gap_px"] == pytest.approx(10.0)


def test_touching_pair_geometry():
    _, lab = synthetic.touching_pair(separation=4, radius=10)
    assert lab.max() == 2
    _, lab0 = synthetic.touching_pair(separation=-3, radius=10)
    assert lab0.max() == 2

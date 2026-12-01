import math

import numpy as np
import pytest

from microseg import evaluation as ev
from microseg.reporting import summarize


def test_perfect_prediction(two_squares):
    r = ev.evaluate(two_squares, two_squares)
    for k in ("pixel_dice", "pixel_iou", "object_precision", "object_recall", "object_f1", "mean_ap",
              "mean_matched_iou"):
        assert r[k] == pytest.approx(1.0), k
    assert r["false_positives"] == r["missed_instances"] == r["count_abs_error"] == 0


def test_label_permutation_invariance(two_squares):
    perm = np.where(two_squares == 1, 7, np.where(two_squares == 2, 3, 0))
    assert ev.evaluate(two_squares, perm)["object_f1"] == 1.0


def test_pixel_metrics_known_values():
    gt = np.zeros((10, 10), int); gt[0:5, :] = 1          # 50 px
    pr = np.zeros((10, 10), int); pr[2:7, :] = 1          # 50 px, overlap 30
    r = ev.pixel_metrics(gt, pr)
    assert r["pixel_tp"] == 30 and r["pixel_fp"] == 20 and r["pixel_fn"] == 20
    assert r["pixel_dice"] == pytest.approx(60 / 100)
    assert r["pixel_iou"] == pytest.approx(30 / 70)
    assert r["pixel_precision"] == pytest.approx(0.6) and r["pixel_recall"] == pytest.approx(0.6)


def test_iou_matrix_values():
    gt = np.zeros((10, 10), int); gt[0:4, 0:4] = 1                 # 16 px
    pr = np.zeros((10, 10), int); pr[0:4, 2:6] = 1                 # 16 px, overlap 8
    iou = ev.iou_matrix(gt, pr)
    assert iou.shape == (1, 1)
    assert iou[0, 0] == pytest.approx(8 / 24)


def test_threshold_rejects_low_iou():
    gt = np.zeros((10, 10), int); gt[0:4, 0:4] = 1
    pr = np.zeros((10, 10), int); pr[0:4, 2:6] = 1   # IoU 1/3
    r = ev.instance_metrics(gt, pr, iou_threshold=0.5)
    assert r["tp"] == 0 and r["false_positives"] == 1 and r["missed_instances"] == 1
    assert r["object_f1"] == 0
    assert ev.instance_metrics(gt, pr, iou_threshold=0.3)["tp"] == 1


def test_merge_detected(two_squares):
    merged = (two_squares > 0).astype(int)
    merged[14:21, 14:21] = 1  # bridge -> one predicted object covering both
    from skimage.measure import label
    merged = label(merged)
    r = ev.evaluate(two_squares, merged)
    assert r["n_pred"] == 1 and r["n_merges"] == 1
    assert r["count_abs_error"] == 1 and r["count_rel_error"] == pytest.approx(0.5)
    assert r["tp"] <= 1


def test_split_detected():
    gt = np.zeros((20, 20), int); gt[5:15, 5:15] = 1
    # three fragments with IoU 0.3 / 0.3 / 0.4 -> none matched at 0.5
    pr = np.zeros((20, 20), int); pr[5:15, 5:8] = 1; pr[5:15, 8:11] = 2; pr[5:15, 11:15] = 3
    r = ev.evaluate(gt, pr)
    assert r["n_splits"] == 1 and r["tp"] == 0 and r["false_positives"] == 3
    # an exact half has IoU 0.5 and counts as a match (threshold is inclusive)
    half = np.zeros((20, 20), int); half[5:15, 5:10] = 1; half[5:15, 10:15] = 2
    assert ev.evaluate(gt, half)["tp"] == 1


def test_hungarian_one_to_one():
    gt = np.zeros((10, 20), int); gt[:, 0:10] = 1; gt[:, 10:20] = 2
    pr = np.zeros((10, 20), int); pr[:, 0:11] = 1; pr[:, 11:20] = 2
    m = ev.match_instances(ev.iou_matrix(gt, pr), 0.5)
    assert sorted((a, b) for a, b, _ in m) == [(0, 0), (1, 1)]


def test_empty_cases(two_squares):
    empty = np.zeros_like(two_squares)
    both = ev.evaluate(empty, empty)
    assert both["pixel_dice"] == 1 and both["object_f1"] == 1 and both["mean_ap"] == 1
    assert math.isnan(both["count_rel_error"])
    fp_only = ev.evaluate(empty, two_squares)
    assert fp_only["object_precision"] == 0 and math.isnan(fp_only["object_recall"])
    assert fp_only["false_positives"] == 2 and fp_only["object_f1"] == 0
    fn_only = ev.evaluate(two_squares, empty)
    assert fn_only["object_recall"] == 0 and math.isnan(fn_only["object_precision"])
    assert fn_only["missed_instances"] == 2 and fn_only["pixel_dice"] == 0


def test_shape_mismatch_raises(two_squares):
    with pytest.raises(ValueError):
        ev.evaluate(two_squares, np.zeros((5, 5), int))


def test_boolean_prediction_accepted(two_squares):
    assert ev.evaluate(two_squares, two_squares > 0)["object_f1"] == 1.0


def test_mean_ap_monotone_with_quality(two_squares):
    shrunk = two_squares.copy()
    shrunk[5, 5:15] = 0          # remove one row of object 1 (IoU 0.9)
    r = ev.evaluate(two_squares, shrunk)
    assert r["object_f1"] == 1.0
    assert 0.5 < r["mean_ap"] < 1.0


def test_summarize_micro_macro():
    import pandas as pd
    df = pd.DataFrame([
        {"method": "a", "tp": 9, "false_positives": 1, "missed_instances": 0, "n_gt": 9, "n_pred": 10, "object_f1": 0.9},
        {"method": "a", "tp": 0, "false_positives": 0, "missed_instances": 1, "n_gt": 1, "n_pred": 0, "object_f1": 0.0},
    ])
    s = summarize(df).iloc[0]
    assert s["object_f1_mean"] == pytest.approx(0.45)
    assert s["micro_object_f1"] == pytest.approx(18 / 20)

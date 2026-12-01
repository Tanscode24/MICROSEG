# Generated results - SYNTHETIC (all images)

Generated 2026-11-30T05:45:29+00:00 from results/tables/synthetic_all

> **SYNTHETIC DATA. These numbers verify that the software runs end to end. They are not microscopy results and must not be reported as findings.**

## Segmentation accuracy (macro mean over images)

| method | n_images | pixel_dice_mean | pixel_iou_mean | object_precision_mean | object_recall_mean | object_f1_mean | mean_ap_mean | mean_matched_iou_mean |
|---|---|---|---|---|---|---|---|---|
| adaptive | 6 | 0.920 | 0.852 | 0.845 | 0.659 | 0.740 | 0.345 | 0.790 |
| otsu | 6 | 0.962 | 0.926 | 0.947 | 0.762 | 0.844 | 0.481 | 0.849 |
| watershed | 6 | 0.962 | 0.926 | 1.000 | 1.000 | 1.000 | 0.824 | 0.909 |

## Counting and error types

| method | total_gt | total_pred | count_abs_error_mean | count_rel_error_mean | false_positives_mean | missed_instances_mean | n_merges_mean | n_splits_mean |
|---|---|---|---|---|---|---|---|---|
| adaptive | 177 | 137 | 6.667 | 0.222 | 3.500 | 10.167 | 5.667 | 0 |
| otsu | 177 | 141 | 6.000 | 0.197 | 1.333 | 7.333 | 5.333 | 0 |
| watershed | 177 | 177 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 |

## Micro-averaged object scores

| method | micro_object_precision | micro_object_recall | micro_object_f1 |
|---|---|---|---|
| adaptive | 0.847 | 0.655 | 0.739 |
| otsu | 0.943 | 0.751 | 0.836 |
| watershed | 1.000 | 1.000 | 1.000 |

## Robustness (object F1, macro mean)

### blur

| level | adaptive | otsu | watershed |
|---|---|---|---|
| 0.000 | 0.740 | 0.844 | 1.000 |
| 1.000 | 0.723 | 0.833 | 1.000 |
| 2.000 | 0.643 | 0.763 | 1.000 |
| 3.000 | 0.599 | 0.674 | 0.998 |
| 4.000 | 0.526 | 0.598 | 0.992 |

### brightness

| level | adaptive | otsu | watershed |
|---|---|---|---|
| -0.300 | 0.851 | 0.760 | 0.897 |
| -0.150 | 0.847 | 0.852 | 1.000 |
| 0.000 | 0.740 | 0.844 | 1.000 |
| 0.150 | 0.740 | 0.844 | 1.000 |
| 0.300 | 0.720 | 0.819 | 1.000 |

### contrast

| level | adaptive | otsu | watershed |
|---|---|---|---|
| 0.100 | 0.698 | 0.844 | 1.000 |
| 0.250 | 0.726 | 0.855 | 1.000 |
| 0.500 | 0.749 | 0.844 | 1.000 |
| 0.750 | 0.736 | 0.844 | 1.000 |
| 1.000 | 0.740 | 0.849 | 1.000 |

### gaussian_noise

| level | adaptive | otsu | watershed |
|---|---|---|---|
| 0.000 | 0.740 | 0.844 | 1.000 |
| 0.010 | 0.740 | 0.844 | 1.000 |
| 0.020 | 0.740 | 0.843 | 1.000 |
| 0.050 | 0.736 | 0.848 | 1.000 |
| 0.100 | 0.756 | 0.844 | 1.000 |

## Touching-pair experiment (SYNTHETIC by design; fraction correctly split)

| separation | adaptive | otsu | watershed |
|---|---|---|---|
| -14.000 | 0.000 | 0.000 | 0.000 |
| -12.000 | 0.000 | 0.000 | 0.000 |
| -10.000 | 0.000 | 0.000 | 1.000 |
| -8.000 | 0.000 | 0.000 | 1.000 |
| -6.000 | 0.000 | 0.000 | 1.000 |
| -4.000 | 0.000 | 0.000 | 1.000 |
| -2.000 | 0.000 | 0.000 | 1.000 |
| 0.000 | 0.000 | 0.000 | 1.000 |
| 1.000 | 0.000 | 0.000 | 1.000 |
| 2.000 | 0.000 | 0.000 | 1.000 |
| 4.000 | 1.000 | 1.000 | 1.000 |
| 6.000 | 1.000 | 1.000 | 1.000 |

## Recall by nearest-neighbour gap

| gap_bin | adaptive | otsu | watershed |
|---|---|---|---|
| [0, 1) | 0.207 | 0.345 | 1.000 |
| [1, 3) | 0.214 | 0.571 | 1.000 |
| [10, 31) | 1.000 | 1.000 | 1.000 |
| [3, 6) | 0.826 | 1.000 | 1.000 |
| [6, 10) | 1.000 | 1.000 | 1.000 |

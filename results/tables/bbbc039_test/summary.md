# Experiment summary (BBBC039)


Generated (UTC): 2026-12-01T10:34:50+00:00

## Per-method results (macro mean over images)

| method | n_images | pixel_dice_mean | pixel_iou_mean | object_precision_mean | object_recall_mean | object_f1_mean | mean_ap_mean | count_rel_error_mean | n_merges_mean | n_splits_mean |
|---|---|---|---|---|---|---|---|---|---|---|
| adaptive | 50 | 0.950 | 0.904 | 0.911 | 0.739 | 0.812 | 0.510 | 0.195 | 14.800 | 0.000 |
| otsu | 50 | 0.942 | 0.891 | 0.901 | 0.709 | 0.790 | 0.496 | 0.220 | 13.160 | 0.000 |
| watershed | 50 | 0.942 | 0.891 | 0.936 | 0.847 | 0.888 | 0.606 | 0.101 | 5.320 | 2.100 |

## Micro-averaged object scores (TP/FP/FN pooled over images)

| method | total_gt | total_pred | micro_object_precision | micro_object_recall | micro_object_f1 |
|---|---|---|---|---|---|
| adaptive | 5720 | 4554 | 0.913 | 0.727 | 0.809 |
| otsu | 5720 | 4407 | 0.904 | 0.697 | 0.787 |
| watershed | 5720 | 5177 | 0.939 | 0.849 | 0.892 |

Matching: Hungarian one-to-one assignment, TP if IoU >= 0.5. See docs/methodology.md.

# Experiment summary (SYNTHETIC)

> **SYNTHETIC DATA - SOFTWARE FUNCTIONALITY CHECK ONLY.** These numbers come from procedurally generated images and are not microscopy or biological findings.


Generated (UTC): 2026-11-30T05:45:19+00:00

## Per-method results (macro mean over images)

| method | n_images | pixel_dice_mean | pixel_iou_mean | object_precision_mean | object_recall_mean | object_f1_mean | mean_ap_mean | count_rel_error_mean | n_merges_mean | n_splits_mean |
|---|---|---|---|---|---|---|---|---|---|---|
| adaptive | 6 | 0.920 | 0.852 | 0.845 | 0.659 | 0.740 | 0.345 | 0.222 | 5.667 | 0.000 |
| otsu | 6 | 0.962 | 0.926 | 0.947 | 0.762 | 0.844 | 0.481 | 0.197 | 5.333 | 0.000 |
| watershed | 6 | 0.962 | 0.926 | 1.000 | 1.000 | 1.000 | 0.824 | 0.000 | 0.000 | 0.000 |

## Micro-averaged object scores (TP/FP/FN pooled over images)

| method | total_gt | total_pred | micro_object_precision | micro_object_recall | micro_object_f1 |
|---|---|---|---|---|---|
| adaptive | 177 | 137 | 0.847 | 0.655 | 0.739 |
| otsu | 177 | 141 | 0.943 | 0.751 | 0.836 |
| watershed | 177 | 177 | 1.000 | 1.000 | 1.000 |

Matching: Hungarian one-to-one assignment, TP if IoU >= 0.5. See docs/methodology.md.

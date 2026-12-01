# Generated results - BBBC039 (test)

Generated 2026-12-01T11:04:40+00:00 from results\tables\bbbc039_test

## Segmentation accuracy (macro mean over images)

| method | n_images | pixel_dice_mean | pixel_iou_mean | object_precision_mean | object_recall_mean | object_f1_mean | mean_ap_mean | mean_matched_iou_mean |
|---|---|---|---|---|---|---|---|---|
| adaptive | 50 | 0.950 | 0.904 | 0.911 | 0.739 | 0.812 | 0.510 | 0.866 |
| otsu | 50 | 0.942 | 0.891 | 0.901 | 0.709 | 0.790 | 0.496 | 0.876 |
| watershed | 50 | 0.942 | 0.891 | 0.936 | 0.847 | 0.888 | 0.606 | 0.880 |

## Counting and error types

| method | total_gt | total_pred | count_abs_error_mean | count_rel_error_mean | false_positives_mean | missed_instances_mean | n_merges_mean | n_splits_mean |
|---|---|---|---|---|---|---|---|---|
| adaptive | 5720 | 4554 | 23.320 | 0.195 | 7.960 | 31.280 | 14.800 | 0.000 |
| otsu | 5720 | 4407 | 26.260 | 0.220 | 8.440 | 34.700 | 13.160 | 0.000 |
| watershed | 5720 | 5177 | 10.900 | 0.101 | 6.360 | 17.220 | 5.320 | 2.100 |

## Micro-averaged object scores

| method | micro_object_precision | micro_object_recall | micro_object_f1 |
|---|---|---|---|
| adaptive | 0.913 | 0.727 | 0.809 |
| otsu | 0.904 | 0.697 | 0.787 |
| watershed | 0.939 | 0.849 | 0.892 |

## Robustness (object F1, macro mean)

### blur

| level | adaptive | otsu | watershed |
|---|---|---|---|
| 0.000 | 0.812 | 0.790 | 0.888 |
| 1.000 | 0.801 | 0.782 | 0.883 |
| 2.000 | 0.773 | 0.755 | 0.875 |
| 3.000 | 0.739 | 0.726 | 0.861 |
| 4.000 | 0.692 | 0.689 | 0.846 |

### brightness

| level | adaptive | otsu | watershed |
|---|---|---|---|
| -0.300 | 0.231 | 0.149 | 0.156 |
| -0.150 | 0.599 | 0.472 | 0.494 |
| 0.000 | 0.812 | 0.790 | 0.888 |
| 0.150 | 0.813 | 0.790 | 0.888 |
| 0.300 | 0.812 | 0.790 | 0.888 |

### contrast

| level | adaptive | otsu | watershed |
|---|---|---|---|
| 0.100 | 0.394 | 0.763 | 0.849 |
| 0.250 | 0.706 | 0.783 | 0.881 |
| 0.500 | 0.807 | 0.788 | 0.885 |
| 0.750 | 0.809 | 0.789 | 0.885 |
| 1.000 | 0.812 | 0.789 | 0.886 |

### gaussian_noise

| level | adaptive | otsu | watershed |
|---|---|---|---|
| 0.000 | 0.812 | 0.790 | 0.888 |
| 0.010 | 0.810 | 0.790 | 0.885 |
| 0.020 | 0.813 | 0.789 | 0.884 |
| 0.050 | 0.813 | 0.778 | 0.867 |
| 0.100 | 0.666 | 0.735 | 0.812 |

## Touching-pair experiment (SYNTHETIC by design; fraction correctly split)

| separation | adaptive | otsu | watershed |
|---|---|---|---|
| -14.000 | 0.000 | 0.000 | 0.000 |
| -12.000 | 0.000 | 0.000 | 0.000 |
| -10.000 | 0.000 | 0.000 | 0.000 |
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

| gap_bin | n_gt_objects | adaptive | otsu | watershed |
|---|---|---|---|---|
| [0, 1) | 1650 | 0.241 | 0.231 | 0.695 |
| [1, 3) | 430 | 0.607 | 0.605 | 0.835 |
| [3, 6) | 570 | 0.881 | 0.863 | 0.905 |
| [6, 10) | 677 | 0.954 | 0.922 | 0.919 |
| [10, 31) | 2393 | 0.982 | 0.931 | 0.926 |

# Statistical comparison - BBBC039 (test)

Bootstrap: 10000 resamples of images, seed 42. Paired test: two-sided Wilcoxon signed-rank; Holm-corrected p-values across all rows. For count_rel_error lower is better; 'a_better_images' counts images where method A is better.

## Means with 95 % bootstrap CI

| method | object_f1 | mean_ap | pixel_dice | count_rel_error | object_precision | object_recall |
|---|---|---|---|---|---|---|
| adaptive | 0.812 [0.780, 0.840] | 0.510 [0.478, 0.538] | 0.950 [0.946, 0.952] | 0.195 [0.169, 0.229] | 0.911 [0.894, 0.927] | 0.739 [0.702, 0.771] |
| otsu | 0.790 [0.755, 0.819] | 0.496 [0.464, 0.524] | 0.942 [0.939, 0.946] | 0.220 [0.194, 0.252] | 0.901 [0.879, 0.919] | 0.709 [0.672, 0.742] |
| watershed | 0.888 [0.859, 0.908] | 0.606 [0.577, 0.629] | 0.942 [0.939, 0.946] | 0.101 [0.080, 0.130] | 0.936 [0.918, 0.949] | 0.847 [0.814, 0.871] |

## Paired differences (A - B)

| method_a | method_b | metric | diff [95% CI] | A better | p (Holm) |
|---|---|---|---|---|---|
| otsu | adaptive | object_f1 | -0.022 [-0.031, -0.013] | 10/50 | 0.00019 |
| otsu | adaptive | mean_ap | -0.014 [-0.028, +0.001] | 17/50 | 0.16 |
| otsu | adaptive | pixel_dice | -0.007 [-0.011, -0.003] | 17/50 | 0.0092 |
| otsu | adaptive | count_rel_error | +0.025 [+0.018, +0.031] | 2/50 | <1e-4 |
| otsu | adaptive | object_precision | -0.011 [-0.021, -0.001] | 19/50 | 0.16 |
| otsu | adaptive | object_recall | -0.030 [-0.039, -0.020] | 9/50 | <1e-4 |
| otsu | watershed | object_f1 | -0.097 [-0.118, -0.078] | 2/50 | <1e-4 |
| otsu | watershed | mean_ap | -0.110 [-0.133, -0.089] | 2/50 | <1e-4 |
| otsu | watershed | pixel_dice | +0.000 [+0.000, +0.000] | 3/50 | 0.16 |
| otsu | watershed | count_rel_error | +0.120 [+0.101, +0.139] | 0/50 | <1e-4 |
| otsu | watershed | object_precision | -0.035 [-0.049, -0.023] | 9/50 | <1e-4 |
| otsu | watershed | object_recall | -0.138 [-0.164, -0.115] | 0/50 | <1e-4 |
| adaptive | watershed | object_f1 | -0.075 [-0.095, -0.056] | 5/50 | <1e-4 |
| adaptive | watershed | mean_ap | -0.096 [-0.123, -0.070] | 7/50 | <1e-4 |
| adaptive | watershed | pixel_dice | +0.007 [+0.003, +0.011] | 33/50 | 0.0092 |
| adaptive | watershed | count_rel_error | +0.095 [+0.076, +0.115] | 4/50 | <1e-4 |
| adaptive | watershed | object_precision | -0.025 [-0.039, -0.011] | 12/50 | 0.0029 |
| adaptive | watershed | object_recall | -0.109 [-0.135, -0.085] | 4/50 | <1e-4 |

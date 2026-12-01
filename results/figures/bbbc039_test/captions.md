# Figure captions (BBBC039)

**method_comparison.png** - Per-image pixel Dice, object F1 (Hungarian matching, IoU >= 0.5), mean accuracy over IoU 0.50-0.95 and relative count error for each method; dots are images (n=50), black lines are means.

**count_comparison.png** - Predicted vs ground-truth nuclei per image. Points below the dashed line indicate under-counting (typically merged touching nuclei).

**robustness_object_f1.png** - object_f1 as each degradation becomes more severe (n=50 images). Contrast reduction includes fixed noise (sigma=0.01); all degraded images re-quantised to 4096 levels. Error bars: SD across images.

**robustness_pixel_dice.png** - pixel_dice as each degradation becomes more severe (n=50 images). Contrast reduction includes fixed noise (sigma=0.01); all degraded images re-quantised to 4096 levels. Error bars: SD across images.

**touching_pairs.png** - SYNTHETIC controlled experiment: fraction of trials in which both of two disc-shaped nuclei (radius 12 px) were recovered at IoU >= 0.5, versus edge separation. 10 noise realisations per separation.

**crowding_recall.png** - Object recall of ground-truth nuclei grouped by boundary-to-boundary gap to their nearest neighbour (0 = touching).

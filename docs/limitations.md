# Limitations

## Status of this release
* The classical experiments were run on BBBC039 on the author's machine (results in `reports/research_report.md`). The pretrained Cellpose comparison was **not** run.
* Degradation levels are fractions of each image's own range, so they are not comparable across images or across degradation types. Clipping at zero partly suppresses background noise in the noise experiment.
* `image_quality()['saturated_frac']` checks the 16-bit maximum; BBBC039 holds 12-bit data, so saturation was measured separately (26/200 images, ≤ 0.28 % of pixels).
* The Cellpose wrapper was written against the inspected API of Cellpose 4.2.1.1 (and the documented 3.x API). It was **not executed**, because PyTorch and the pretrained weights could not be downloaded in the build environment. Its only tested path is "Cellpose not installed → skip gracefully".

## Data
* BBBC039 covers one cell line (U2OS), one stain (Hoechst), one microscope, one magnification and 2-D widefield images. Conclusions may not transfer to tissue sections, 3-D stacks, other modalities or other cell types.
* The ground truth comes from human annotators and contains some disagreement and boundary uncertainty. An IoU threshold of 0.9 or more partly measures annotation style.
* Part of BBBC039 is also in BBBC038 (DSB 2018). Pretrained models may have seen those images.
* The two mask decodings (`rgb_code`, `channel0`) were confirmed to agree exactly on all 200 real masks (23,615 objects).

## Methods
* Classical parameters are global. A single `min_distance` cannot suit both small and large nuclei, and elongated or irregular (for example mitotic or apoptotic) nuclei break the convexity assumption of distance-transform watershed.
* Synthetic degradations are simplified. Noise is additive Gaussian rather than signal-dependent Poisson, blur uses a Gaussian PSF rather than a true defocus PSF, and the degradations are applied after acquisition to already-noisy images, so the original noise is still there.
* The merge/split definitions use a 25 % overlap heuristic. Other definitions (such as Caicedo et al. 2019's) can give different counts.
* No statistical significance testing is implemented yet. Bootstrap intervals and paired tests are future work.

## Synthetic data
* The synthetic nuclei are convex ellipses with uniform texture and no debris, mitoses or out-of-focus objects. Watershed is near-perfect on them by construction. **Its synthetic F1 of 1.0 is not evidence about real performance.**

## Engineering
* The code was developed and tested on Linux with Python 3.13. Windows 11 with Python 3.11/3.12 is the intended target: all paths use `pathlib`, there are no POSIX-only calls, and file names inside the ZIP are short. All 65 tests also passed on Windows 11 with Python 3.14, after fixing one cross-drive path bug.
* Images are processed one at a time with no batching or multiprocessing. That is acceptable for 200 images of 520×696.

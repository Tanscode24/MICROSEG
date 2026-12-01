# Methodology

## 1. Architecture

```mermaid
flowchart LR
    A[TIFF image<br/>16-bit] --> B[Preprocessing<br/>percentile norm · Gaussian/median<br/>optional CLAHE / background]
    M[PNG mask] --> D[Decode colours →<br/>instance labels]
    B --> C1[Otsu threshold] --> E[Morphology<br/>open · close · fill · size filter]
    B --> C2[Adaptive threshold] --> E
    E --> F1[Connected components]
    E --> F2[Distance transform →<br/>markers → watershed]
    A --> G[Cellpose pretrained<br/>optional]
    F1 & F2 & G --> H[Evaluation<br/>pixel + instance metrics]
    D --> H
    H --> I[CSV · JSON · Markdown · figures]
```

| Module | Responsibility |
|---|---|
| `data_loader` | TIFF/PNG input and output, channel handling, mask decoding, pairing by file stem, split files, statistics |
| `validation` | Integrity checks before any experiment |
| `preprocessing` | Normalisation, filters, CLAHE, background correction, quality descriptors |
| `classical` | Otsu and adaptive thresholds, morphology, connected components |
| `watershed` | Distance transform, marker detection, marker-controlled watershed |
| `deep_learning` | Optional wrapper for pretrained Cellpose inference |
| `evaluation` | Pixel and instance metrics, Hungarian matching, merge/split errors |
| `robustness` | Degradation model and crowding analysis |
| `synthetic` | Test-image generator (used only for software testing) |
| `pipeline` | Runs the steps above in order |
| `reporting`, `visualization` | Outputs |

## 2. Preprocessing (applied in this order)

1. **Background correction** (optional; off by default). Subtract a Gaussian-smoothed copy of the image with σ = 50 px, then clip at 0. The σ must be much larger than a nucleus (BBBC039 nuclei are roughly 10–25 px across) so that the nuclei themselves are not removed.
2. **Percentile normalisation.** Clip to the 1st and 99.8th percentiles, then rescale to [0, 1]. Using percentiles makes this robust to hot pixels and bright debris, which would squeeze a plain min–max scaling. It also makes the pipeline almost invariant to global gain and offset (see §6).
3. **Denoising.** Gaussian with σ = 1 px (default) or a 3×3 median filter.
4. **CLAHE** (optional; off by default). This boosts local contrast for dim nuclei but also amplifies background noise. Whether to use it is decided by validation-split metrics, not by how the images look.

## 3. Segmentation methods

| ID | Pipeline | Separates touching nuclei? |
|---|---|---|
| `otsu` | Otsu global threshold → morphology → 4-connected components | No |
| `adaptive` | Local Gaussian-weighted threshold (block 101 px, offset −0.01) **and** intensity > 0.5 × Otsu → morphology → components | No |
| `watershed` | Otsu mask → Euclidean distance transform → Gaussian smoothing (σ=1) → local maxima ≥ `min_distance` apart (at least one per component) → watershed on −distance inside the mask | Yes |
| `cellpose` | Pretrained Cellpose model, inference only | Yes |

Morphology steps: an opening with a radius-1 disk (removes specks and thin bridges), a closing with a radius-1 disk (fills small gaps), hole filling, and removal of objects smaller than 30 px.

Why `adaptive` uses a global floor: a purely local threshold also responds to noise in empty background, where the local mean is just background. Requiring each pixel to also exceed half the Otsu threshold suppresses this. The floor is a configurable design choice (`adaptive_global_floor`).

**Key watershed parameter.** `min_distance` should be roughly the radius of the smallest nucleus you want to resolve. Lower values split elongated nuclei (over-segmentation). Higher values leave touching pairs merged.

## 4. Parameter selection protocol

* Parameters are tuned on the **training/validation** splits only (`scripts/tune_parameters.py`). The script refuses to run on `test`.
* Final numbers are reported once, on the **test** split, with the frozen configuration.
* Every run saves the configuration it used (`results/logs/<run>_config.yaml`).

## 5. Evaluation

### Pixel level
TP, FP and FN are counted over foreground pixels.
* Dice = 2TP/(2TP+FP+FN). This equals pixel F1.
* IoU = TP/(TP+FP+FN)
* Precision and recall

### Instance level (the primary analysis)
1. Build the IoU matrix between every ground-truth object and every predicted object, using a single `bincount` contingency table.
2. Find the one-to-one assignment that maximises total IoU (Hungarian algorithm, `scipy.optimize.linear_sum_assignment`).
3. A matched pair counts as a **true positive** if IoU ≥ 0.5 (inclusive). Unmatched predictions are **false positives**. Unmatched ground-truth objects are **missed instances**. When IoU > 0.5, each object can have at most one such partner, so the Hungarian step only matters at thresholds ≤ 0.5.
4. Metrics reported:
   * object precision, recall and F1
   * **mean accuracy** TP/(TP+FP+FN), averaged over IoU thresholds 0.50:0.05:0.95. This is the metric used in the Data Science Bowl 2018.
   * mean IoU of matched pairs
   * absolute count error |N̂−N|, relative count error |N̂−N|/N, and the signed error

### Error types (our definitions, inspired by Caicedo et al. 2019)
* **Merge:** one predicted object contains ≥ 2 ground-truth objects, each with at least 25 % of its own area inside that prediction.
* **Split:** one ground-truth object for which ≥ 2 predicted objects each cover at least 25 % of its area.

These are heuristics. They are reported alongside the matching-based metrics, never instead of them.

### Edge cases
* If both masks are empty, every agreement score is 1.0.
* Any other 0/0 ratio is NaN (for example, recall when the ground truth is empty). Averages use `nanmean`.

### Aggregation
* **Macro:** the mean, SD and median over images, so every image counts equally.
* **Micro:** TP, FP and FN are pooled over all images before dividing, so crowded images count more.

Both are reported. Comparisons between methods are paired (same images). For real data, add bootstrap 95 % confidence intervals over images, or a Wilcoxon signed-rank test on per-image F1; see future work.

## 6. Robustness experiments

Each raw image is rescaled affinely to u ∈ [0,1] using its own min and max. After degradation, u is clipped to [0,1] (to simulate saturation and under-range) and quantised to 4096 levels (12-bit) to simulate digitisation.

| Degradation | Model | Levels (default) | Physical analogue |
|---|---|---|---|
| Gaussian noise | u + N(0, σ²) | σ = 0, 0.01, 0.02, 0.05, 0.10 | read noise, low light |
| Contrast | ū + c(u − ū) + N(0, 0.01²) | c = 1, 0.75, 0.5, 0.25, 0.1 | weaker stain or shorter exposure with fixed sensor noise |
| Brightness | u + b, then clipped | b = −0.3 … +0.3 | offset error; saturation (+) or crushed dim nuclei (−) |
| Blur | Gaussian PSF of σ px | σ = 0 … 4 | defocus |

**Why contrast also includes noise.** Percentile normalisation undoes a pure global affine change of intensity almost exactly. Testing contrast alone would only confirm that invariance. With a fixed noise floor, lowering contrast lowers the SNR, which is the case that matters physically.

**Closely positioned nuclei.** Two experiments cover this:
* *Synthetic, controlled.* Pairs of disc-shaped nuclei of radius 12 px are placed with edge separation from −14 px (overlapping) to +6 px (gap). There are 10 noise realisations per separation. A trial succeeds if both nuclei are matched at IoU ≥ 0.5 and exactly two objects are predicted.
* *Real data, observational.* For each ground-truth nucleus, the boundary-to-boundary gap to its nearest neighbour is computed (0 = touching). Recall is then reported in gap bins [0,1), [1,3), [3,6), [6,10) and [10,31) px.

## 7. Cellpose comparison (optional)

* Inference only, using published pretrained weights. The model, package version, GPU flag and thresholds are logged through `CellposeSegmenter.describe()`.
* Cellpose receives the **raw** image, because it does its own percentile normalisation.
* Caveat: BBBC039 overlaps BBBC038 (DSB 2018), and generalist models train on large public collections. The Cellpose result is therefore an upper reference point, not a clean held-out comparison.

## 8. Software verification

`pytest` covers:
* input and output of 8- and 16-bit images
* colour-mask decoding, including the case where `channel0` merges objects
* pairing and validation failures
* every preprocessing operation
* thresholding, morphology and watershed (including empty images and a guaranteed marker for every object)
* metrics against hand-computed values (pixel counts, IoU, threshold inclusivity, merges, splits, empty cases, permutation invariance, micro vs macro averaging)
* degradations
* crowding gaps
* figure generation
* CSV export
* the full command-line chain

See `docs/reproducibility.md` for the recorded test run.

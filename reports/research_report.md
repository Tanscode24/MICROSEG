# Computational Microscopy for Automated Cell-Nuclei Segmentation and Quantitative Image Analysis

### A Reproducible Computational Study of Fluorescence Microscopy Image Segmentation

**Tanishka Singh**
B.Tech, Electronics and Computer Engineering, Jaypee Institute of Information Technology, India
*Independent undergraduate research project. It was not carried out at, supervised by, or endorsed by any external institution or researcher.*

---

> **Status.** All classical experiments were run on the real BBBC039 dataset: parameters were tuned on the validation split and every result is reported on the held-out test split (50 images, 5,720 annotated nuclei). The optional pretrained Cellpose comparison was **not** run.

---

## 1. Abstract

Finding every cell nucleus is the first step of most quantitative fluorescence-microscopy analyses, and errors at this step propagate into every per-cell measurement. This project developed MICROSEG, an open, tested Python pipeline for nucleus segmentation and evaluation, and applied it to BBBC039: 200 Hoechst-stained U2OS images with 23,615 annotated nuclei. Three classical methods were compared: Otsu thresholding, adaptive thresholding and marker-controlled watershed. Evaluation combined pixel overlap with Hungarian instance matching (IoU ≥ 0.5), count and merge/split errors, bootstrap confidence intervals and paired tests. On the 50-image held-out test split, watershed reached an object F1 of 0.888 (95 % CI 0.859–0.908), compared with 0.790 for Otsu, and halved the relative count error (22.0 % → 10.1 %); Otsu counted better on none of the 50 images. Pixel Dice did not distinguish the two (difference 0.000). The method with the highest Dice, adaptive thresholding, was significantly worse at the instance level. Touching nuclei made up 29 % of the test nuclei and accounted for 73 % of Otsu's missed nuclei. Watershed raised their recall from 0.23 to 0.70. Under controlled degradations, negative intensity offsets that clip dim signal were the most damaging; watershed was the most robust to blur; and adaptive thresholding failed at low contrast through false detections in the background.

## 2. Introduction

Fluorescence microscopy turns biology into images, but biological conclusions come from **numbers**: how many cells there are, how much signal each contains, and what shape each has. Turning images into numbers requires segmentation, which means deciding which pixels belong to which object. Nuclei stained with a DNA dye are usually segmented first, because they are compact, bright and present in every cell. Their outlines then anchor counts, cell-cycle analysis and the segmentation of the whole cell (Caicedo et al., 2019; Meijering, 2012).

Two observations motivate this study. First, **"good segmentation" depends on how it is measured**. A method that merges every pair of touching nuclei can keep a high pixel-level Dice score, because almost every foreground pixel is still correct, while getting the cell count badly wrong. Second, **image quality varies** across experiments: noise, staining intensity, exposure and focus all change. A method's accuracy on clean benchmark images is therefore only part of the picture. This project addresses both points by combining careful instance-aware evaluation with controlled image degradations.

The emphasis is on **reproducibility**. Parameters are chosen on validation data and reported once on a held-out test split. Every run records its full configuration and software environment. Every metric is unit-tested against hand-computed values.

## 3. Scientific background

**Image formation.** A widefield fluorescence image is approximately the true fluorophore distribution convolved with the microscope's point-spread function (PSF). Background and out-of-focus light are added, Poisson shot noise and camera read noise corrupt the signal, and the result is digitised with a finite bit depth and saturation limit. Each robustness experiment in §8 perturbs one of these terms.

**Classical segmentation.** Otsu's method (Otsu, 1979) picks the global threshold that maximises the variance between the foreground and background intensity classes. Adaptive thresholding instead compares each pixel with its local neighbourhood, which tolerates uneven illumination. Morphological opening and closing remove specks and fill small gaps. Connected-component labelling then gives one label per connected foreground region, so it cannot separate nuclei that touch. The **watershed transform** (Meyer & Beucher, 1990) treats an image as a landscape and floods it from markers. Applied to the negated distance transform of a binary mask, it splits touching, roughly convex objects along the "neck" between them. Using markers avoids the over-segmentation the plain watershed is known for. Otsu thresholding followed by seeded watershed remains one of the most common nucleus pipelines (Caicedo et al., 2019).

**Learning-based segmentation.** Convolutional networks such as U-Net (Ronneberger et al., 2015) learn the segmentation from annotated examples. Instance-aware designs such as StarDist (Schmidt et al., 2018) and Cellpose (Stringer et al., 2021) handle touching objects explicitly. Recent generalist models such as Cellpose-SAM (Pachitariu et al., 2025, preprint) aim to work on new data without retraining. Responsible use of pretrained models requires reporting their versions and settings, and considering whether their training data overlaps the test data (Laine et al., 2021).

**Evaluation.** Metrics should match the scientific question (Maier-Hein et al., 2024). For counting and per-cell measurement, the question is whether each nucleus was found exactly once with an accurate boundary. That calls for object matching, count errors and error-type analysis, in addition to pixel overlap.

## 4. Research problem

> *How reliably can computational image-analysis methods segment and quantify cell nuclei in fluorescence microscopy images, and how do variations in image quality influence segmentation performance?*

* **RQ1.** On BBBC039, how do Otsu, adaptive thresholding and marker-controlled watershed compare on pixel, object and count metrics?
* **RQ2.** How much of the gap between methods is explained by touching or crowded nuclei?
* **RQ3.** How does each method degrade under noise, contrast loss, brightness offset and blur?
* **RQ4.** *(Optional; not performed.)* Where does a pretrained generalist model (Cellpose) sit relative to the classical methods?

## 5. Objectives

1. Implement validated data handling for BBBC039, including correct decoding of its colour-coded masks.
2. Implement a documented preprocessing chain and three classical segmentation methods.
3. Implement pixel- and instance-level metrics with explicit matching rules and edge-case behaviour, verified by unit tests.
4. Design and run controlled robustness and crowding experiments.
5. Integrate an optional pretrained Cellpose comparison without making it a dependency.
6. Produce reproducible outputs and report results with confidence intervals and stated limitations.

## 6. Dataset

BBBC039 version 1 (Broad Bioimage Benchmark Collection; Ljosa et al., 2012) contains 200 fields of view of U2OS cells from a chemical screen, one per compound. The images show the Hoechst (DNA) channel of Cell Painting images (Bray et al., 2016) and are distributed under CC0. The annotations are PNG files in which touching nuclei have different colours while separate nuclei may share a colour. They are therefore decoded by connected-component labelling of equal-colour regions. MICROSEG implements the official decoding (channel 0) and a stricter variant using all three channels. Validation of the downloaded data gave the following:

| Quantity | Value |
|---|---|
| Image–mask pairs / validation result | 200 / 200, PASS (0 errors) |
| Images per split (training / validation / test) | 100 / 50 / 50 |
| Image size and format | 520 × 696 px, 16-bit TIFF; 12-bit data (maximum 4,095) |
| Saturated pixels | present in 26 of 200 images; mean 0.003 %, maximum 0.28 % of pixels |
| Annotated nuclei (decoded) | 23,615 in total; 5,720 in the test split |
| Nuclei per image | mean 118 ± 43, range 0–231 |
| Median nucleus area | ≈ 623 px (equivalent radius ≈ 14 px) |
| Decoding check | official `channel0` and `rgb_code` decodings agree exactly (23,615 objects each) |
| Images with no annotated nuclei | 3 (2 in training, 1 in validation, none in test) |

## 7. Methodology

### 7.1 Preprocessing

Images are clipped to their 1st–99.8th intensity percentiles, rescaled to [0, 1] and smoothed with a Gaussian filter (σ = 1 px). Median filtering, CLAHE (Zuiderveld, 1994) and background subtraction are implemented but were not used, because the default chain was kept fixed during tuning.

### 7.2 Segmentation methods

* **Otsu + connected components:**
  * global Otsu threshold;
  * opening and closing with a radius-1 disk, then hole filling;
  * removal of objects under 30 px;
  * 4-connected labelling.
* **Adaptive + connected components:**
  * Gaussian-weighted local threshold (101-px block, offset −0.01);
  * combined with a global floor of half the Otsu value;
  * then the same morphology as above.
* **Otsu + marker-controlled watershed:**
  * distance transform of the Otsu mask, smoothed with σ = 1;
  * markers at local maxima at least `min_distance` apart, with at least one guaranteed per component;
  * watershed of the negated distance map, restricted to the mask.
* **Cellpose** (pretrained, inference only) is implemented as an option and was not run.

### 7.3 Evaluation

**Pixel metrics.** Dice, IoU, precision and recall of the foreground.

**Instance matching.** An IoU matrix is computed between all ground-truth and predicted objects. A one-to-one assignment maximising total IoU is found with the Hungarian algorithm (Kuhn, 1955), and a matched pair is a true positive if IoU ≥ 0.5.

**Reported metrics:**
* object precision, recall and F1;
* mean accuracy TP/(TP+FP+FN) averaged over IoU 0.50:0.05:0.95;
* mean IoU of matched pairs;
* count errors;
* merges (one prediction covering ≥ 25 % of each of two or more ground-truth nuclei) and splits (the reverse);
* recall stratified by the boundary-to-boundary gap to the nearest neighbouring nucleus.

**Statistics.** Methods were compared on the same 50 test images:
* 95 % percentile bootstrap CIs (Efron, 1979) over images, with 10,000 resamples;
* two-sided Wilcoxon signed-rank tests (Wilcoxon, 1945) on per-image differences;
* Holm correction (Holm, 1979) across all 18 comparisons.

### 7.4 Implementation and verification

MICROSEG is a Python package built on NumPy, SciPy, scikit-image and pandas (van der Walt et al., 2014; Virtanen et al., 2020; Harris et al., 2020). It has command-line scripts and six notebooks. A pytest suite of 65 tests passed both in the Linux build environment and on the author's Windows 11 machine (Python 3.14).

## 8. Experimental design

### 8.1 Parameter tuning (validation split)

A grid search over watershed `min_distance` ∈ {5, 7, 9, 11, 13, 15, 17} px, Gaussian σ ∈ {1, 2} and minimum object size ∈ {15, 30} px (28 settings) was ranked by mean object F1 on the 50 validation images. The selected setting was `min_distance` = 13 px, σ = 1, minimum size 30 px. This `min_distance` agrees with the measured median nucleus radius of about 14 px. With it, the validation scores were: object F1 0.854, mean accuracy 0.586, pixel Dice 0.903 and relative count error 10.4 %. The configuration was then frozen.

### 8.2 Crowding and touching nuclei (RQ2)

Each ground-truth nucleus is assigned to one of five bins by its gap to the nearest neighbour: [0,1), [1,3), [3,6), [6,10) and [10,31) px, where 0 means touching. In a complementary synthetic experiment, pairs of disc-shaped nuclei of radius 12 px were placed at edge separations from −14 to +6 px (10 trials each), to isolate the geometric limit of each method.

### 8.3 Image-quality robustness (RQ3)

Each test image is rescaled to [0, 1] by its own minimum and maximum, degraded, clipped and re-quantised to 12 bits. The degradations are:
* additive Gaussian noise, σ = 0–0.10;
* contrast reduction, c = 1–0.1, with a fixed noise floor of σ = 0.01;
* brightness offset, −0.3 to +0.3, followed by clipping;
* Gaussian blur, σ = 0–4 px.

Contrast is paired with fixed noise because per-image percentile normalisation almost exactly cancels a pure linear intensity change. Levels are fractions of each image's own range, so a given level is not directly comparable across images or across degradation types.

## 9. Results

### 9.1 Segmentation accuracy on the test split (RQ1)

**Table 1.** Test split, 50 images, 5,720 nuclei. Mean over images, with 95 % bootstrap CI.

| Method | Pixel Dice | Object precision | Object recall | Object F1 (IoU ≥ 0.5) | Mean accuracy 0.50–0.95 | Relative count error |
|---|---|---|---|---|---|---|
| Otsu + CC | 0.942 [0.939, 0.946] | 0.901 [0.879, 0.919] | 0.709 [0.672, 0.742] | 0.790 [0.755, 0.819] | 0.496 [0.464, 0.524] | 22.0 % [19.4, 25.2] |
| Adaptive + CC | **0.950** [0.946, 0.952] | 0.911 [0.894, 0.927] | 0.739 [0.702, 0.771] | 0.812 [0.780, 0.840] | 0.510 [0.478, 0.538] | 19.5 % [16.9, 22.9] |
| Otsu + watershed | 0.942 [0.939, 0.946] | **0.936** [0.918, 0.949] | **0.847** [0.814, 0.871] | **0.888** [0.859, 0.908] | **0.606** [0.577, 0.629] | **10.1 %** [8.0, 13.0] |
| Cellpose (pretrained) | not evaluated | — | — | — | — | — |

Micro-averaged object F1 (TP, FP and FN pooled over images) was almost the same: 0.787, 0.809 and 0.892 respectively. The result is therefore not driven by a few images.

**Table 2.** Paired differences on the same 50 images. Holm-corrected Wilcoxon p-values.

| Comparison | Metric | Difference [95 % CI] | Images where the second method was better | p |
|---|---|---|---|---|
| Watershed − Otsu | Object F1 | +0.097 [+0.078, +0.118] | 2 / 50 | < 10⁻⁴ |
| Watershed − Otsu | Object recall | +0.138 [+0.115, +0.164] | 0 / 50 | < 10⁻⁴ |
| Watershed − Otsu | Rel. count error | −0.120 [−0.139, −0.101] | 0 / 50 | < 10⁻⁴ |
| Watershed − Otsu | Pixel Dice | 0.000 [0.000, 0.000] | 3 / 50 (by < 0.001) | 0.16 (n.s.) |
| Watershed − Adaptive | Object F1 | +0.075 [+0.056, +0.095] | 5 / 50 | < 10⁻⁴ |
| Watershed − Adaptive | Pixel Dice | −0.007 [−0.011, −0.003] | 33 / 50 | 0.009 |
| Adaptive − Otsu | Object F1 | +0.022 [+0.013, +0.031] | 10 / 50 | 0.0002 |
| Adaptive − Otsu | Mean accuracy 0.5–0.95 | +0.014 [−0.001, +0.028] | 17 / 50 | 0.16 (n.s.) |

*Counts from `stats_paired_differences.csv`; the remaining images are wins for the first method or exact ties.*

All methods under-counted: 4,407 (Otsu), 4,554 (adaptive) and 5,177 (watershed) predictions against 5,720 true nuclei. Precision was high for every method (0.90–0.94), so the methods differed mainly in **recall**. Watershed reduced merges from 13.2 to 5.3 per image and missed instances from 34.7 to 17.2 per image, while introducing 2.1 splits per image (connected components: 0). For matched nuclei, boundary agreement was similar across methods (mean matched IoU 0.876–0.880).

*Figures: `results/figures/bbbc039_test/method_comparison.png`, `count_comparison.png`, and example overlays `methods_<image>.png`.*

### 9.2 Crowding (RQ2)

**Table 3.** Object recall by gap to the nearest annotated nucleus (test split).

| Gap (px) | Nuclei (share) | Otsu | Adaptive | Watershed |
|---|---|---|---|---|
| [0, 1), touching | 1,650 (28.8 %) | 0.231 | 0.241 | **0.695** |
| [1, 3) | 430 (7.5 %) | 0.605 | 0.607 | **0.835** |
| [3, 6) | 570 (10.0 %) | 0.863 | 0.881 | **0.905** |
| [6, 10) | 677 (11.8 %) | 0.922 | **0.954** | 0.919 |
| [10, 31), isolated | 2,393 (41.8 %) | 0.931 | **0.982** | 0.926 |

Touching nuclei accounted for 73 % of Otsu's 1,735 missed nuclei and 80 % of adaptive thresholding's. Nuclei closer than 3 px accounted for 83 % and 91 % respectively. For watershed, touching nuclei still made up 59 % of its 861 missed nuclei. For isolated nuclei the ordering changed: adaptive thresholding had the highest recall (0.982), and watershed (0.926) was not better than Otsu (0.931).

In the synthetic touching-pair experiment with the tuned parameters, both connected-component methods separated pairs only when the gap was at least 4 px. Watershed separated them from −8 px (overlapping) upwards and failed at −10 px or more.

### 9.3 Robustness to image quality (RQ3)

**Table 4.** Object F1 at the clean level and the most severe level of each degradation (test split, 50 images).

| Condition | Otsu + CC | Adaptive + CC | Watershed |
|---|---|---|---|
| Clean | 0.790 | 0.812 | 0.888 |
| Noise σ = 0.10 | 0.735 | 0.666 | 0.812 |
| Contrast c = 0.1 (+ fixed noise) | 0.763 | **0.394** | 0.849 |
| Brightness −0.15 | 0.472 | 0.599 | 0.494 |
| Brightness −0.30 | 0.149 | 0.231 | 0.156 |
| Brightness +0.30 | 0.790 | 0.812 | 0.888 |
| Blur σ = 4 px | 0.689 | 0.692 | **0.846** |

* **Blur** reduced F1 by 0.10–0.12 for the connected-component methods but by only 0.04 for watershed.
* **Positive brightness offsets** had no effect on any method.
* **Negative offsets** were the most damaging condition tested, for every method.
* **Adaptive thresholding at contrast 0.1** collapsed. False positives rose from 8.1 to 314.8 per image, while missed instances barely changed (31.2 → 33.9). At noise σ = 0.10 it produced 97.2 false positives per image.

*Figures: `robustness_object_f1.png`, `robustness_pixel_dice.png`, `crowding_recall.png`, `touching_pairs.png`.*

**Figure 5.** Automatically selected examples of the three main error types (`results/figures/bbbc039_test/examples/`): (a) `example_merge.png`, (b) `example_split.png`, (c) `example_missed_dim.png`. Ground truth in white with the target nucleus in teal, predictions in amber. Display contrast is stretched to each crop.

## 10. Discussion

**Pixel overlap is not a sufficient measure of nucleus segmentation.** The clearest result of this study is that pixel Dice and instance-level metrics disagree about which method is best. Otsu thresholding and marker-controlled watershed produced the same foreground (Dice difference 0.000). Yet watershed halved the counting error, and Otsu counted better on none of the 50 test images. Adaptive thresholding even achieved the highest Dice of all three methods while being significantly worse than watershed at the instance level (F1 −0.075). Choosing a method by Dice alone would therefore have selected the wrong one. The reason is structural. When two touching nuclei are merged into one object, almost every pixel is still labelled as foreground correctly, so the pixel score barely changes. The count, however, loses a cell, and any per-cell measurement averages two nuclei together. For studies that use segmentation to count cells or measure them individually, this supports reporting matched-object metrics and count errors alongside, or instead of, pixel overlap, in line with the recommendation that metrics should match the scientific question (Maier-Hein et al., 2024).

**Touching nuclei are the main source of counting error.** Stratifying by crowding located the problem precisely. Nuclei touching a neighbour made up 29 % of the test set, but caused 73 % of the nuclei that Otsu missed and 80 % of those that adaptive thresholding missed. Connected-component labelling cannot separate objects that share a boundary, so these methods recovered fewer than one in four touching nuclei. Watershed raised recall in this group from 0.23 to 0.70, and this single change accounts for most of its overall improvement. Even so, touching nuclei still make up 59 % of watershed's remaining misses. One residual merge is shown in Figure 5a: image `IXMtest_D20_s3_w19D371AF3-0189-48A3-AF3B-D108DE6A017F` (rows 333–437, columns 10–110): a single watershed object contains 3 annotated nuclei (areas 398, 392, 400 px, i.e. 0.6, 0.59, 0.6× the median area in that image; each at least 100 % inside it), which Otsu + CC covers with 1 object(s). The three nuclei are irregular, kidney-shaped and curved, and they touch along long boundaries. Watershed did separate a brighter neighbouring nucleus from this cluster, but not these three, because the contact between them is too wide to form a narrow "neck": the distance transform has no clear saddle between their centres, so only one marker is placed for the group. Adaptive thresholding partly separated the cluster (two objects), because the slightly darker gaps between the nuclei fall below its local threshold. The synthetic touching-pair experiment showed the same limit under controlled conditions: with the tuned parameters, watershed separated two discs up to about 8 px of overlap but failed beyond it.

**Watershed trades merges for splits, but not every "split" is over-segmentation.** The improvement is not free. Watershed produced on average 2.1 splits per image, an error that connected-component methods cannot make, and for isolated nuclei its recall (0.926) was no better than Otsu's (0.931). In principle, a nucleus whose outline has an indentation (elongated, irregular or dividing nuclei) can produce more than one peak in the distance map, and each peak becomes a separate marker. Visual inspection of the clearest automatically selected split (Figure 5b) showed a different mechanism, however: image `IXMtest_K01_s5_w1A3DE001A-72D6-4321-8B25-4300AB0207AC` (rows 0–49, columns 4–71): one annotated nucleus of 252 px (0.43× the median area in that image; eccentricity 0.79, solidity 0.96) is divided into 2 watershed objects. The region is a dim, blurred cluster of several nuclei that Otsu merges into a single object. Watershed divides that cluster into two pieces but places the boundary straight through the middle of one dim nucleus rather than between nuclei. This "split" is therefore a *misplaced boundary inside a cluster that remains under-segmented*: the distance map of a merged blob reflects the blob's overall shape, not the positions of the dim nuclei inside it. The split count thus mixes genuine over-segmentation with boundary misplacement in clusters, and should not be read purely as over-splitting. Low-contrast, out-of-focus clusters like this one are difficult for every method tested. This is the other side of the `min_distance` parameter. The tuned value of 13 px, close to the median nucleus radius of about 14 px, balances the two errors for the validation images. A smaller value would split more nuclei, a larger one would merge more. In the synthetic experiment the effect was visible directly: with an earlier, smaller `min_distance` of 7 px, watershed could separate discs overlapping by up to 10 px, while with the tuned value of 13 px that limit fell to 8 px.

**A second, independent error source: dim nuclei.** Not all missed nuclei are crowding problems. For isolated nuclei, adaptive thresholding had the highest recall (0.982, compared with 0.931 for Otsu). A single global threshold is set by the overall intensity distribution, and it can lie above the signal of weakly stained nuclei. A local threshold compares each nucleus only with its surroundings. An example of a dim nucleus missed by Otsu and watershed is shown in Figure 5c: image `IXMtest_G01_s2_w1FBE52723-8BDF-4346-89BB-216A4A69ED1C` (rows 0–56, columns 605–692): an isolated nucleus (624 px, 1.03× the median area; 30 px from its nearest neighbour) whose background-corrected signal is 0.3× the median nucleus in that image is missed by Otsu and watershed, and is recovered by adaptive thresholding. The nucleus is of normal size and shape and is clearly visible once the display contrast is stretched, yet neither method produces any object for it, while adaptive thresholding outlines it closely. Merging and missed dim nuclei therefore have different causes and different remedies: one is fixed by splitting objects, the other by better thresholding. This suggests combining the two, watershed applied to a locally thresholded mask. That combination was not tested here, because it would have to be selected on the validation split rather than chosen after seeing the test results.

**Robustness depends on which information a method relies on.** The degradation experiments separate this behaviour clearly.
* *Positive intensity offsets had no effect on any method.* Each image is normalised by its own percentiles, which cancels an offset, and most nucleus signal lies in the lower part of the dynamic range (99th percentile ≈ 957 against a mean maximum of 2,647), so little of it saturates.
* *Negative offsets were the most damaging condition tested* (F1 ≈ 0.15–0.23 at −0.3). Shifting intensities down and clipping at zero removes the signal of dim nuclei entirely, and no later processing step can recover clipped signal. In practice this corresponds to an incorrect camera offset or over-aggressive background subtraction, and it suggests that preprocessing should avoid clipping dim signal.
* *Blur affected the connected-component methods two to three times more than watershed* (F1 loss 0.10–0.12 against 0.04 at σ = 4 px). Blurring fills the narrow gaps between neighbouring nuclei, creating more merges. The distance transform still finds separate centres inside the merged blobs, so watershed partly compensates.
* *Adaptive thresholding failed at low contrast through false detections, not missed nuclei.* At contrast 0.1, false positives rose from 8 to 315 per image while missed nuclei barely changed. Its offset is a fixed value rather than one scaled to the noise level, so when the signal is compressed relative to a constant noise floor, background noise passes the local threshold. The effect was stronger than in the pure-noise experiment. A likely contributing factor is the degradation model itself: in the noise experiment, clipping at zero removes part of the background noise, whereas contrast compression lifts the background away from zero.

These comparisons are valid *within* a degradation type. Because the levels are defined relative to each image's own range, the experiments do not show that one type of degradation is generally more harmful than another.

**Practical implications.** For a counting experiment on images like these, three recommendations follow:
* separate touching nuclei, since this halves the counting error;
* report instance-level metrics, because pixel overlap would not reveal the problem;
* make sure acquisition and preprocessing never clip dim signal, which was the one image defect that defeated every method.

The remaining errors (residual merges in dense clusters, splits of irregular nuclei, and missed dim nuclei) are exactly the cases that learned instance-segmentation models such as StarDist or Cellpose are designed to handle. Comparing them on the same test split would be the natural next step.

## 11. Limitations

1. BBBC039 covers one cell line, one stain and 2-D widefield images; generalisation to other cell types, tissue sections or 3-D data was not tested.
2. The ground truth contains annotator variability. Accuracy at strict IoU thresholds (mean accuracy ≈ 0.5–0.6 against matched IoU ≈ 0.88) partly reflects differences in boundary style.
3. The degradation models are simplified (additive Gaussian noise, a Gaussian PSF) and are applied to images that already contain noise. Levels are relative to each image's own range, and are not comparable across degradation types. Clipping at zero partly suppresses background noise in the noise experiment.
4. Classical parameters were tuned globally. The preprocessing options (CLAHE, background correction) and the threshold used before watershed were not included in the tuning.
5. The merge/split definitions are heuristics with a 25 % overlap rule. The ground truth also contains some very small annotated objects (fragments of a few tens of pixels, against a median nucleus area of about 623 px). These count as missed instances for every method, because objects under 30 px are removed. A fragment lying inside a predicted nucleus is also counted as a merge, so the reported merge counts are upper bounds. Because this affects all methods equally, it does not change their ranking. Conversely, visual inspection showed that some counted "splits" are boundaries misplaced inside merged clusters rather than over-segmented single nuclei (Figure 5b). Error examples (Figure 5) were therefore selected only from nucleus-sized objects (at least 0.4× the image's median area) that do not touch the image border.
6. The saturation descriptor in the quality module assumes the full 16-bit range. For these 12-bit data, saturation was measured separately (§6).
7. The pretrained Cellpose comparison (RQ4) was not performed.

## 12. Future work

* Evaluate the optional pretrained Cellpose model, reporting its version and possible overlap with its training data.
* Watershed applied to the adaptive-threshold mask, and a noise-scaled adaptive offset, both selected on the validation split.
* Size-adaptive marker detection (h-maxima) to reduce splits of large or irregular nuclei.
* Signal-dependent (Poisson–Gaussian) noise and defocus PSF models.
* Fine-tuning a small learned model on the training split for a fair comparison.
* Measuring how segmentation errors bias downstream per-cell quantities such as integrated Hoechst intensity (DNA content).

## 13. Conclusion

On held-out BBBC039 test images, marker-controlled watershed segmented nuclei significantly better than threshold-only methods. Object F1 was 0.888 compared with 0.790, and the counting error fell from 22.0 % to 10.1 %; Otsu counted better on none of the 50 test images. The gain came almost entirely from separating touching nuclei, which make up 29 % of the data and cause most of the counting errors. Pixel-level Dice did not register this improvement and would have ranked the methods incorrectly. Image-quality experiments showed that intensity offsets which clip dim signal were by far the most damaging condition tested. Watershed was the most robust to blur, and adaptive thresholding was vulnerable to noise at low contrast. Together, these results show that nucleus segmentation for counting should be evaluated at the instance level, stratified by crowding, and checked against realistic variation in image quality.

## Acknowledgements

Image set BBBC039v1 (Caicedo et al., 2019), available from the Broad Bioimage Benchmark Collection (Ljosa et al., 2012). Software development was assisted by an AI coding assistant (Claude, Anthropic), which helped write and test code and draft documentation. All experiments were run, checked and interpreted by the author, and every reported number comes from the result files in the project repository.

## 14. References

* Bray, M.-A. et al. (2016). Cell Painting, a high-content image-based assay for morphological profiling using multiplexed fluorescent dyes. *Nature Protocols* 11, 1757–1774. doi:10.1038/nprot.2016.105
* Caicedo, J. C. et al. (2019). Evaluation of deep learning strategies for nucleus segmentation in fluorescence images. *Cytometry Part A* 95(9), 952–965. doi:10.1002/cyto.a.23863
* Caicedo, J. C. et al. (2019b). Nucleus segmentation across imaging experiments: the 2018 Data Science Bowl. *Nature Methods* 16, 1247–1253. doi:10.1038/s41592-019-0612-7
* Efron, B. (1979). Bootstrap methods: another look at the jackknife. *The Annals of Statistics* 7(1), 1–26. doi:10.1214/aos/1176344552
* Harris, C. R. et al. (2020). Array programming with NumPy. *Nature* 585, 357–362. doi:10.1038/s41586-020-2649-2
* Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2), 65–70.
* Kuhn, H. W. (1955). The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly* 2, 83–97. doi:10.1002/nav.3800020109
* Laine, R. F., Arganda-Carreras, I., Henriques, R. & Jacquemet, G. (2021). Avoiding a replication crisis in deep-learning-based bioimage analysis. *Nature Methods* 18, 1136–1144. doi:10.1038/s41592-021-01284-3
* Ljosa, V., Sokolnicki, K. L. & Carpenter, A. E. (2012). Annotated high-throughput microscopy image sets for validation. *Nature Methods* 9, 637. doi:10.1038/nmeth.2083
* Maier-Hein, L. et al. (2024). Metrics reloaded: recommendations for image analysis validation. *Nature Methods* 21, 195–212. doi:10.1038/s41592-023-02151-z
* Meijering, E. (2012). Cell segmentation: 50 years down the road. *IEEE Signal Processing Magazine* 29(5), 140–145.
* Meyer, F. & Beucher, S. (1990). Morphological segmentation. *Journal of Visual Communication and Image Representation* 1(1), 21–46. doi:10.1016/1047-3203(90)90014-M
* Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics* 9(1), 62–66. doi:10.1109/TSMC.1979.4310076
* Pachitariu, M., Rariden, M. & Stringer, C. (2025). Cellpose-SAM: superhuman generalization for cellular segmentation. *bioRxiv* (preprint). doi:10.1101/2025.04.28.651001
* Ronneberger, O., Fischer, P. & Brox, T. (2015). U-Net: convolutional networks for biomedical image segmentation. *MICCAI 2015*, LNCS 9351, 234–241. doi:10.1007/978-3-319-24574-4_28
* Schmidt, U., Weigert, M., Broaddus, C. & Myers, G. (2018). Cell detection with star-convex polygons. *MICCAI 2018*, LNCS 11071, 265–273. doi:10.1007/978-3-030-00934-2_30
* Stringer, C., Wang, T., Michaelos, M. & Pachitariu, M. (2021). Cellpose: a generalist algorithm for cellular segmentation. *Nature Methods* 18, 100–106. doi:10.1038/s41592-020-01018-x
* van der Walt, S. et al. (2014). scikit-image: image processing in Python. *PeerJ* 2, e453. doi:10.7717/peerj.453
* Virtanen, P. et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods* 17, 261–272. doi:10.1038/s41592-019-0686-2
* Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin* 1(6), 80–83. doi:10.2307/3001968
* Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. In P. S. Heckbert (ed.), *Graphics Gems IV*, 474–485. Academic Press.
* Broad Bioimage Benchmark Collection. BBBC039v1. https://bbbc.broadinstitute.org/BBBC039 (CC0; accessed November 2026).

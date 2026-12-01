# Scientific background

## Why segment nuclei?

Most quantitative cell-imaging experiments start by finding every nucleus. Cell counts, cell-cycle state, the intensity of a marker per cell and morphological profiles all depend on knowing which pixels belong to which cell. The nucleus is usually the most reliable object to detect. Stained with a DNA dye such as Hoechst 33342 or DAPI, it appears as a compact, high-contrast object. That makes it the natural "seed" for segmenting the rest of the cell (Caicedo et al., 2019; Meijering, 2012).

Errors at this first step carry through to everything after it. Merging two touching nuclei under-counts cells and averages their measurements together. Splitting one nucleus in two invents a cell. Neither error necessarily changes the pixel-level overlap much, which is why instance-level evaluation is essential.

## The imaging process in brief

A widefield fluorescence microscope excites the fluorophore and collects the emitted light through an objective onto a camera. The recorded image is approximately:

* the true fluorophore distribution, **convolved with the point-spread function (PSF)**. The PSF blurs edges, and defocus enlarges it;
* plus out-of-focus light and **background** (autofluorescence, uneven illumination);
* sampled by the camera pixels and corrupted by **noise**: Poisson (shot) noise, whose variance grows with the signal, plus Gaussian read noise;
* then **digitised**, often as 12-bit data stored in 16-bit files, and subject to **saturation** at the top of the range.

Each robustness experiment in MICROSEG perturbs one of these factors: noise, signal relative to noise (contrast), offset and saturation (brightness), and PSF width (blur).

Advanced optical methods such as confocal, light-sheet and super-resolution microscopy change these factors. They give better optical sectioning, lower out-of-focus background and different noise regimes. The analysis problems, however, stay the same: finding objects, separating them, and quantifying them reliably.

## Classical segmentation

* **Global thresholding (Otsu, 1979).** Otsu's method picks the grey level that maximises the variance between the foreground and background classes. It is fast, has no parameters, and works well when nuclei are bright on a dark, fairly even background. It struggles with uneven illumination and with dim nuclei next to bright ones.
* **Adaptive (local) thresholding.** Each pixel is compared with a weighted mean of its neighbourhood. This handles slow background changes but can respond to noise in empty regions.
* **Mathematical morphology.** Opening (erosion followed by dilation) removes specks and thin bridges. Closing (dilation followed by erosion) seals small gaps. Hole filling and size filtering finish the cleanup.
* **Connected components.** These give one label per connected foreground region, so touching nuclei become one object.
* **Watershed (Meyer & Beucher, 1990).** The image is treated as a landscape and flooded from markers. Using the negated **distance transform** of the binary mask as the landscape turns each roughly convex nucleus into a basin, and the "neck" between two touching nuclei becomes a ridge. Marker control (one seed per nucleus) is what prevents the classic over-segmentation of the watershed. Otsu thresholding followed by seeded watershed is still one of the most widely used nucleus pipelines (Caicedo et al., 2019).

## Machine-learning segmentation

Convolutional networks such as U-Net (Ronneberger et al., 2015) learn pixel classifications from annotated examples. Instance-aware variants address touching objects directly. StarDist predicts star-convex polygons (Schmidt et al., 2018). Cellpose predicts flow fields that converge inside each cell (Stringer et al., 2021). Cellpose-SAM combines the Cellpose framework with a pretrained Segment-Anything transformer backbone (Pachitariu et al., 2025, preprint).

Generalist pretrained models can segment new images without retraining. Their accuracy and failure modes on a particular assay should still be verified, and their training data may overlap public benchmarks (Laine et al., 2021).

## Evaluation

Metric choice should follow the scientific question (Maier-Hein et al., 2024). For counting and measuring individual cells, the relevant questions are whether every nucleus was found exactly once and whether its boundary is accurate. These are answered by **object matching** at an IoU threshold, by **counts**, and by specific error types (merges and splits). Pixel Dice is reported too, but on its own it can be misleading.

## Further reading

See `reports/references.bib`; every entry was checked against a publisher, PubMed or dblp record.

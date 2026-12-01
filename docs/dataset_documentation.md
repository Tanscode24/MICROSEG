# Dataset documentation: BBBC039

## Verified facts

Checked against the official page, https://bbbc.broadinstitute.org/BBBC039, in November 2026.

| Property | Value |
|---|---|
| Name / version | BBBC039, version 1 ("BBBC039v1"): *Nuclei of U2OS cells in a chemical screen* |
| Images | 200 fields of view, one per compound (200 bioactive compounds) |
| Annotated objects | about 23,000 according to the dataset page; 23,615 decoded instance objects measured by `scripts/inspect_dataset.py` |
| Dimensions | 520 × 696 pixels |
| Bit depth / format | 16-bit TIFF images; ground truth stored as PNG |
| Modality | Fluorescence microscopy, Hoechst (DNA) stain, single channel |
| Cell line | U2OS (human osteosarcoma) |
| Origin | DNA channel of images originally acquired with the Cell Painting assay |
| Splits | Training, validation and test lists in `metadata.zip` (18 KB). The page recommends using these same partitions so that results stay comparable |
| Licence | CC0 1.0 Universal (public-domain dedication) |
| Overlap | A small fraction of the images also appears in BBBC038 (Kaggle Data Science Bowl 2018) |

### Download links

| File | Size | URL |
|---|---|---|
| images.zip | 77.9 MB | https://data.broadinstitute.org/bbbc/BBBC039/images.zip |
| masks.zip | 2.8 MB | https://data.broadinstitute.org/bbbc/BBBC039/masks.zip |
| metadata.zip | 18 KB | Listed on the dataset page; no direct URL was visible in our check. `scripts/download_bbbc039.py` tries `.../BBBC039/metadata.zip`. If that fails, download it from the page by hand |

### Citation requested by the BBBC

> "We used image set BBBC039v1 Caicedo et al. 2018, available from the Broad Bioimage Benchmark Collection [Ljosa et al., Nature Methods, 2012]."

The paper is: Caicedo J.C. et al. *Evaluation of Deep Learning Strategies for Nucleus Segmentation in Fluorescence Images.* Cytometry Part A 95(9):952–965 (2019), doi:10.1002/cyto.a.23863. Its bioRxiv preprint dates from 2018, which is why the BBBC says "Caicedo et al. 2018".

## Ground-truth annotation format

The official description says the annotations are "stored as PNG files encoding masks of independent nuclei". When two nuclei touch, they get different colours, and the PNGs have to be decoded into label matrices before use.

This means that:

1. A PNG mask is **not** an instance-label image. Several separate nuclei may share the same colour.
2. Nuclei that touch never share a colour. Connected-component labelling of regions with the **same colour** therefore recovers one label per nucleus.
3. The official example (a gist by J. C. Caicedo) keeps channel 0 (`gt[:,:,0]`) and calls `skimage.morphology.label`. This labels connected regions of equal value, with scikit-image's default full (8-) connectivity.

### MICROSEG implementation (`microseg.data_loader.decode_mask`)

* `channel0` reproduces the official example exactly.
* `rgb_code` (the default) packs R, G and B into one integer and then applies the same labelling. When channel 0 already tells touching nuclei apart, both modes give the same result. If two touching nuclei differed only in G or B, `channel0` would merge them and `rgb_code` would not.
* `scripts/inspect_dataset.py` decodes every real mask both ways and warns about every image where the counts differ. **After downloading, check the validation log.** If no disagreements are reported, the interpretation has been confirmed on the actual files.
* Both modes give labels 1..N in sequence, with 0 as background, as `int32`.

On the synthetic sample, `channel0` does merge some nuclei: the synthetic palette deliberately includes colours that share a red channel. This shows the check works. **It says nothing about the real BBBC039 masks.**

## Expected folder layout

```
data/raw/BBBC039/
├── images/      200 × *.tif   (e.g. IXMtest_A02_s1_w1051DAA7C-7042-435F-99F0-1E847D9B42CB.tif)
├── masks/       200 × *.png   (same stem as the image)
└── metadata/    training.txt, validation.txt, test.txt
```

Images and masks are matched by **file stem**, meaning the file name without its extension. Split files may list `.png` or `.tif` names, since only the stem is used.

## Integrity checks (`scripts/inspect_dataset.py`)

These are errors (validation fails):
* a required folder is missing
* an image has no mask, or a mask has no image
* a file cannot be read
* the image and mask shapes differ
* an image is constant
* the splits overlap

These are warnings:
* the count is not 200
* the shape is not 520×696
* the dtype is not uint16
* a mask is empty
* the two decodings disagree
* an image is a duplicate (matched by SHA-256 of its pixels)
* an image is not listed in any split

Statistics recorded from the validation run (reported in §6 of `reports/research_report.md`):
* the number of nuclei per split
* the range of nuclei per image
* the median nucleus area
* the raw intensity range actually used. 16-bit containers often hold 12-bit camera data; `inspect_image` reports `effective_bits`.

## Synthetic sample dataset (`data/sample/synthetic/`)

There are six procedurally generated 256×256 16-bit images, produced by `scripts/make_synthetic_data.py` (seed 42). They contain elliptical "nuclei" with touching pairs, Gaussian blur, an illumination gradient, Poisson noise and read noise. Their masks are BBBC039-style colour-coded PNGs. **They exist only to test the software.** They are far easier than real data: the nuclei are convex and uniform, with no debris, mitoses or out-of-focus cells. Nothing measured on them is a finding.

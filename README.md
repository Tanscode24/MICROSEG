# MICROSEG

**Computational Microscopy for Automated Cell-Nuclei Segmentation and Quantitative Image Analysis**
*A Reproducible Computational Study of Fluorescence Microscopy Image Segmentation*

Tanishka Singh · B.Tech Electronics and Computer Engineering, Jaypee Institute of Information Technology, India
Independent undergraduate research project.

> **Context.** I carried out this project independently, out of an interest in combining fluorescence microscopy with quantitative image analysis. It was not developed at, supervised by, or endorsed by any university, laboratory or researcher.

---

## Research question

> How reliably can computational image-analysis methods segment and quantify cell nuclei in fluorescence microscopy images, and how do variations in image quality influence segmentation performance?

## Main results (BBBC039, held-out test split: 50 images, 5,720 nuclei)

| Method | Pixel Dice | Object F1 (IoU ≥ 0.5) [95 % CI] | Relative count error |
|---|---|---|---|
| Otsu + connected components | 0.942 | 0.790 [0.755, 0.819] | 22.0 % |
| Adaptive threshold + connected components | 0.950 | 0.812 [0.780, 0.840] | 19.5 % |
| **Otsu + marker-controlled watershed** | 0.942 | **0.888** [0.859, 0.908] | **10.1 %** |

* Watershed raised object F1 by 0.097 [0.078, 0.118] over Otsu and halved the counting error. Otsu counted better on none of the 50 test images (paired Wilcoxon, Holm-corrected p < 10⁻⁴).
* **Pixel Dice did not detect this difference** (Δ = 0.000). The method with the highest Dice (adaptive) was significantly worse at the instance level.
* Touching nuclei (29 % of all nuclei) caused 73 % of Otsu's missed nuclei. Watershed raised their recall from 0.23 to 0.70.
* Robustness: offsets that clip dim signal were the most damaging degradation; watershed was the most robust to blur; adaptive thresholding failed at low contrast through false detections.

Full report: **[reports/research_report.md](reports/research_report.md)** · Abstract: [reports/abstract.md](reports/abstract.md)

## What MICROSEG does

| Stage | Implementation |
|---|---|
| Data | BBBC039v1 (200 × 520×696 16-bit Hoechst images, 23,615 annotated nuclei, CC0). Validated loading; colour-coded masks decoded into instance labels |
| Preprocessing | Percentile normalisation, Gaussian or median filtering, optional CLAHE and background correction, image-quality descriptors |
| Classical segmentation | Otsu or adaptive thresholding → morphology → connected components; distance-transform **marker-controlled watershed** |
| Learned model (optional, not evaluated) | Wrapper for pretrained **Cellpose**, inference only |
| Evaluation | Pixel Dice/IoU; **Hungarian instance matching at IoU ≥ 0.5**; object precision, recall, F1; accuracy averaged over IoU 0.5–0.95; count, merge and split errors; bootstrap CIs and paired Wilcoxon tests |
| Robustness | Noise, contrast (fixed noise floor), brightness (with clipping), blur; synthetic touching-pair experiment; recall vs crowding |
| Protocol | Parameters tuned on the validation split only; results reported once on the test split; configuration of every run saved |

## Reproducing the results

Windows PowerShell (Python 3.11–3.14):

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q                                   # 65 tests

python scripts/download_bbbc039.py                   # ~80 MB from the Broad Bioimage Benchmark Collection
python scripts/inspect_dataset.py --dataset bbbc039
python scripts/tune_parameters.py --dataset bbbc039 --split validation --min-distance 5 7 9 11 13 15 17 --sigma 1.0 2.0 --min-size 15 30 --write-config
python scripts/run_pipeline.py  --config config_tuned.yaml --dataset bbbc039 --split test
python scripts/run_benchmark.py --config config_tuned.yaml --dataset bbbc039 --split test
python scripts/stats_compare.py --dataset bbbc039 --split test
python scripts/find_error_examples.py --config config_tuned.yaml --dataset bbbc039 --split test
python scripts/generate_figures.py --dataset bbbc039 --split test
python scripts/generate_report.py  --dataset bbbc039 --split test
```

`config_tuned.yaml` is the frozen configuration used for every reported result. See `docs/reproducibility.md` and `environment/environment_notes.md`.

## Repository map

```
MICROSEG/
├── config.yaml / config_tuned.yaml   default and tuned (frozen) parameters
├── src/microseg/            the package (14 modules)
├── scripts/                 command-line entry points
├── tests/                   pytest suite (65 tests)
├── notebooks/               01–06 exploratory notebooks
├── data/                    raw/ (BBBC039 goes here, not included) · sample/synthetic/ (test images)
├── results/                 tables · figures · logs (BBBC039 and synthetic software checks)
├── docs/                    background · dataset · methodology · reproducibility · limitations
├── reports/                 research report · abstract · generated results · references.bib
└── environment/             Windows / CUDA notes
```

Folders and files named `synthetic` contain procedurally generated images used **only to test the software**. They are not microscopy results.

## Acknowledgements

Image set BBBC039v1 (Caicedo et al., 2019), available from the Broad Bioimage Benchmark Collection (Ljosa et al., *Nature Methods*, 2012).

Software development for this project was assisted by an AI coding assistant (Claude, Anthropic), which helped write and test code and draft documentation. All experiments on BBBC039 were run, checked and interpreted by the author, and every reported number comes from the result files in this repository.

## Citing and licence

Please cite this software (`CITATION.cff`) and the BBBC039 dataset. Code: MIT (`LICENSE`). BBBC039: CC0 (not included). Cellpose: BSD-3-Clause (optional, not included).

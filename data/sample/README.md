# Sample data: SYNTHETIC

`synthetic/` contains 6 procedurally generated images (256×256, uint16, values within a 12-bit range) with BBBC039-style colour-coded masks and train/test split files. Every file name starts with `SYNTHETIC_`.

* Generator: `src/microseg/synthetic.py`. To regenerate: `python scripts/make_synthetic_data.py` (seed 42).
* Purpose: lets the tests, scripts and notebooks run without the real dataset.
* **They are not microscopy images.** Do not report results on them as findings.

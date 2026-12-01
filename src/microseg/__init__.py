"""MICROSEG: reproducible nuclei segmentation and quantitative evaluation
for fluorescence microscopy images.

The package is organised as small, independently testable modules:

- ``data_loader``   : TIFF / PNG I/O, BBBC039 mask decoding, image-mask pairing
- ``validation``    : dataset integrity checks
- ``preprocessing`` : normalisation, filtering, CLAHE, background correction, quality metrics
- ``classical``     : Otsu / adaptive thresholding, morphology, connected components
- ``watershed``     : distance-transform, marker-controlled watershed
- ``deep_learning`` : optional pretrained Cellpose inference (not required)
- ``evaluation``    : pixel-level and instance-level metrics
- ``robustness``    : controlled image degradations and crowding analysis
- ``synthetic``     : synthetic test images (software testing ONLY)
- ``visualization`` : figures
- ``reporting``     : CSV / JSON / Markdown outputs
- ``pipeline``      : end-to-end orchestration
"""

__version__ = "1.0.0"
__author__ = "Tanishka Singh"

__all__ = ["__version__", "__author__"]

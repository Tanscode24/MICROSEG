"""Synthetic nuclei images - FOR SOFTWARE TESTING ONLY.

These images are generated from simple geometric and noise models. They are
NOT microscopy data and results obtained on them are NOT biological or
experimental findings. They exist so that every part of the software can be
exercised and unit-tested without the real BBBC039 dataset.

Image model
-----------
* Nuclei: filled ellipses with random axes, orientation and brightness, plus a
  smooth intensity texture; some are placed deliberately in contact.
* Optics: Gaussian blur (approximate point-spread function).
* Background: offset + smooth illumination gradient.
* Noise: Poisson (shot) noise + Gaussian read noise.
* Output: 16-bit integer image (values in a 12-bit range, as is common for
  scientific cameras) and an instance label image.
* Ground truth can also be exported in a BBBC039-like colour-coded PNG where
  touching nuclei receive different colours.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from skimage import draw, filters, segmentation


def _ellipse(labels: np.ndarray, label: int, r: float, c: float, ra: float, rb: float, angle: float,
             allow_overlap: bool = False) -> bool:
    rr, cc = draw.ellipse(r, c, ra, rb, shape=labels.shape, rotation=angle)
    if rr.size == 0:
        return False
    if not allow_overlap and np.any(labels[rr, cc] > 0):
        return False
    labels[rr, cc] = label
    return True


def generate_image(shape: tuple[int, int] = (256, 256), n_nuclei: int = 25, n_touching_pairs: int = 4,
                   radius_range: tuple[float, float] = (8.0, 14.0), blur_sigma: float = 1.5,
                   background: float = 200.0, signal_range: tuple[float, float] = (1200.0, 2500.0),
                   read_noise: float = 20.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return (uint16 image, int32 instance labels)."""
    rng = np.random.default_rng(seed)
    H, W = shape
    labels = np.zeros(shape, dtype=np.int32)
    label = 1
    # touching pairs: second ellipse placed so it just meets the first
    for _ in range(n_touching_pairs):
        for _attempt in range(50):
            ra, rb = rng.uniform(*radius_range, size=2)
            r, c = rng.uniform(radius_range[1] + 2, H - 3 * radius_range[1]), rng.uniform(
                radius_range[1] + 2, W - 3 * radius_range[1])
            theta = rng.uniform(0, np.pi)
            tmp = labels.copy()
            if not _ellipse(tmp, label, r, c, ra, rb, theta):
                continue
            direction = rng.uniform(0, 2 * np.pi)
            d = ra + rb - 1.5  # slight overlap of the geometric ellipses -> contact
            r2, c2 = r + d * np.sin(direction), c + d * np.cos(direction)
            ra2, rb2 = rng.uniform(*radius_range, size=2)
            region = np.zeros(shape, np.int32)
            if not _ellipse(region, 1, r2, c2, ra2, rb2, rng.uniform(0, np.pi)):
                continue
            region_mask = (region > 0) & (tmp == 0)
            if region_mask.sum() < 30 or np.any(labels[region > 0] > 0):
                continue
            tmp[region_mask] = label + 1
            labels = tmp
            label += 2
            break
    # isolated nuclei
    attempts = 0
    while label <= n_nuclei and attempts < 2000:
        attempts += 1
        ra, rb = rng.uniform(*radius_range, size=2)
        r, c = rng.uniform(0, H), rng.uniform(0, W)
        theta = rng.uniform(0, np.pi)
        grown = labels.copy()
        if _ellipse(grown, label, r, c, ra + 3, rb + 3, theta):  # require a >= 3 px margin
            if _ellipse(labels, label, r, c, ra, rb, theta):
                label += 1
    labels = segmentation.relabel_sequential(labels)[0].astype(np.int32)

    # intensity model
    signal = np.zeros(shape, dtype=np.float64)
    brightness = rng.uniform(*signal_range, size=labels.max() + 1)
    brightness[0] = 0
    texture = filters.gaussian(rng.normal(0, 1, shape), sigma=2.0)
    texture = 1.0 + 0.15 * texture / (np.abs(texture).max() + 1e-9)
    signal = brightness[labels] * texture * (labels > 0)
    signal = filters.gaussian(signal, sigma=blur_sigma, preserve_range=True)
    yy, xx = np.mgrid[0:H, 0:W]
    gradient = background * (1.0 + 0.3 * (xx / W) + 0.2 * (yy / H))
    expected = signal + gradient
    noisy = rng.poisson(np.clip(expected, 0, None)).astype(np.float64)
    noisy += rng.normal(0, read_noise, shape)
    image = np.clip(np.round(noisy), 0, 4095).astype(np.uint16)
    return image, labels


def touching_pair(separation: float, radius: float = 12.0, shape: tuple[int, int] = (64, 96),
                  blur_sigma: float = 1.5, seed: int = 0, noise: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """Two circular nuclei whose centres are ``2*radius + separation`` apart.

    ``separation`` < 0 means the discs overlap (contact region shared between
    them and assigned to the nearer centre), 0 = tangent, > 0 = gap in pixels.
    """
    rng = np.random.default_rng(seed)
    H, W = shape
    cy = H / 2
    d = 2 * radius + separation
    c1, c2 = W / 2 - d / 2, W / 2 + d / 2
    yy, xx = np.mgrid[0:H, 0:W]
    d1 = np.hypot(yy - cy, xx - c1)
    d2 = np.hypot(yy - cy, xx - c2)
    labels = np.zeros(shape, np.int32)
    labels[(d1 <= radius) & (d1 <= d2)] = 1
    labels[(d2 <= radius) & (d2 < d1)] = 2
    signal = 2000.0 * (labels > 0)
    signal = filters.gaussian(signal, sigma=blur_sigma, preserve_range=True)
    img = rng.poisson(signal + 200.0).astype(np.float64) + rng.normal(0, noise, shape)
    return np.clip(np.round(img), 0, 4095).astype(np.uint16), labels


# ------------------------------------------------------------- BBBC039-like PNG
def encode_color_mask(labels: np.ndarray, seed: int = 0) -> np.ndarray:
    """Encode instance labels as an RGB image in which touching objects get different colours.

    A greedy graph colouring of the touching-adjacency graph is used, so (like
    BBBC039) non-touching objects may share a colour and decoding *requires*
    connected-component analysis.
    """
    labels = np.asarray(labels)
    n = int(labels.max())
    adjacency: dict[int, set[int]] = {i: set() for i in range(1, n + 1)}
    # 8-connected neighbour pairs (decoding uses full connectivity)
    shifts = [(labels[:, :-1], labels[:, 1:]), (labels[:-1, :], labels[1:, :]),
              (labels[:-1, :-1], labels[1:, 1:]), (labels[:-1, 1:], labels[1:, :-1])]
    for a, b in shifts:
        sel = (a > 0) & (b > 0) & (a != b)
        for x, y in np.unique(np.stack([a[sel], b[sel]], axis=1), axis=0) if sel.any() else []:
            adjacency[int(x)].add(int(y)); adjacency[int(y)].add(int(x))
    palette = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0],
                        [255, 0, 255], [0, 255, 255], [128, 128, 255], [255, 128, 0]], np.uint8)
    colour = {}
    for node in range(1, n + 1):
        used = {colour[nb] for nb in adjacency[node] if nb in colour}
        colour[node] = next(k for k in range(len(palette)) if k not in used)
    rgb = np.zeros(labels.shape + (3,), np.uint8)
    for node, k in colour.items():
        rgb[labels == node] = palette[k]
    return rgb


def write_sample_dataset(root: str | Path, n_images: int = 4, shape: tuple[int, int] = (256, 256),
                         seed: int = 2027) -> list[str]:
    """Write a small BBBC039-shaped synthetic dataset (images/, masks/, metadata/)."""
    import imageio.v3 as iio
    import tifffile

    root = Path(root)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "masks").mkdir(parents=True, exist_ok=True)
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    names = []
    for i in range(n_images):
        img, lab = generate_image(shape=shape, n_nuclei=22 + 3 * i, n_touching_pairs=3 + i, seed=seed + i)
        name = f"SYNTHETIC_{i:03d}"
        tifffile.imwrite(str(root / "images" / f"{name}.tif"), img)
        iio.imwrite(str(root / "masks" / f"{name}.png"), encode_color_mask(lab))
        names.append(name)
    half = max(1, n_images // 2)
    (root / "metadata" / "training.txt").write_text("\n".join(f"{n}.png" for n in names[:half]) + "\n", encoding="utf-8")
    (root / "metadata" / "test.txt").write_text("\n".join(f"{n}.png" for n in names[half:]) + "\n", encoding="utf-8")
    (root / "README_SYNTHETIC.txt").write_text(
        "SYNTHETIC DATA - generated by microseg.synthetic for software testing only.\n"
        "These are not microscopy images. Do not report results on them as findings.\n", encoding="utf-8")
    return names

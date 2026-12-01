# Environment notes (Windows 11 · VS Code · Python 3.11/3.12)

## 1. Core setup (CPU; this is all the classical pipeline needs)

```powershell
# In PowerShell, from the folder that contains MICROSEG
cd MICROSEG
py -3.11 -m venv .venv            # or: py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .                  # makes `import microseg` work everywhere
python -m pytest -q               # should end with "passed"
```

If PowerShell blocks activation ("running scripts is disabled"), run this once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

**VS Code:** open the `MICROSEG` folder, press Ctrl+Shift+P, choose "Python: Select Interpreter" and pick `.venv`. Notebooks then use the same kernel.

## 2. Optional: Cellpose on CPU

```powershell
pip install cellpose
python -c "import cellpose, importlib.metadata as m; print(m.version('cellpose'))"
```

The first run downloads pretrained weights, a few hundred MB, into `%USERPROFILE%\.cellpose`. Cellpose 4.x uses a Cellpose-SAM transformer model, which is **slow on CPU**: expect tens of seconds per 520×696 image. To try Cellpose quickly, start with `--limit 5`.

## 3. Optional: Cellpose on the RTX 3050 (6 GB) with CUDA

1. Install a recent NVIDIA driver. `nvidia-smi` should work in PowerShell.
2. Install a CUDA build of PyTorch **before** Cellpose. Pick the command for your CUDA version from https://pytorch.org/get-started/locally/. It typically has this form:
   ```powershell
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   ```
   (Use the CUDA tag the PyTorch page shows for your driver. Do not guess.)
3. Check:
   ```powershell
   python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
4. `pip install cellpose`, then set `cellpose.use_gpu: auto` (the default) or `true` in `config.yaml`.
5. With 6 GB of VRAM, single 520×696 images fit easily. If you see out-of-memory errors, lower `batch_size` (Cellpose's argument) or use CPU.

The GPU only changes **speed**. The classical methods never use it.

## 4. Version notes

| Package | Tested here | Notes |
|---|---|---|
| Python | 3.13.x (Linux build environment) | Code avoids 3.12+/3.13-only syntax; `requires-python >= 3.10` |
| numpy | 2.x | numpy 1.24+ also supported by the code |
| scikit-image | 0.26 | Morphology calls use `scipy.ndimage` to avoid 0.26 deprecations; small-object removal is implemented locally for cross-version stability |
| scipy, tifffile, imageio, matplotlib, pandas, PyYAML | recent | see `requirements.txt` |
| cellpose | **not installed / not run** | API inspected from the 4.2.1.1 wheel; 3.x API also handled |

PyWavelets is **not** required. Noise is estimated with the Immerkær (1996) method instead of scikit-image's wavelet estimator.

## 5. Record your own environment

Each run writes a `summary.json` that contains `environment` (Python, platform, package versions, CUDA flag). Commit those files with your results.

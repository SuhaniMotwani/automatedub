# Demucs Background Separation Setup Guide (Windows)

Optional background music/ambience preservation (`--keep-background`) uses Facebook Research **Demucs** (`htdemucs`, two-stem `vocals` / `no_vocals` split) inside a **separate virtual environment (`venv_demucs`)** so the main `venv` and `venv_xtts` remain isolated and untouched.

All audio separation runs **100% locally** on your machine (model weights are downloaded once on first run and cached locally).

---

## 1. Prerequisites

- Windows 10/11 with NVIDIA GPU (recommended) and CUDA drivers.
- **Python 3.11** (`py --list`).
- **FFmpeg (shared build recommended) on `PATH`**:
  - Ensure `ffmpeg.exe` (and FFmpeg shared DLLs if your `torchaudio`/`torchcodec` build dynamically loads them) are on your system `PATH`.
  - To verify in PowerShell:
    ```powershell
    where.exe ffmpeg
    ffmpeg -version
    ```
  - If you downloaded the Gyan/BtbN "full-shared" FFmpeg build, add its `bin\` directory (containing `ffmpeg.exe` and `avcodec-*.dll` / `avformat-*.dll` / `avutil-*.dll`) to your `PATH`:
    ```powershell
    $env:PATH = "C:\path\to\ffmpeg-shared\bin;$env:PATH"
    ```

---

## 2. Create `venv_demucs` (Isolated Environment)

Run these commands from the project root (`c:\Projects\autmatedub-project`) in **PowerShell**:

```powershell
# 1. Create a separate virtual environment named venv_demucs
py -3.11 -m venv venv_demucs

# 2. Activate venv_demucs
.\venv_demucs\Scripts\Activate.ps1

# 3. Upgrade pip
python -m pip install --upgrade pip

# 4. Install CUDA-enabled PyTorch and torchaudio FIRST (never install plain torch from PyPI)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu130
#    (Or use cu124 if your driver uses CUDA 12.4:
#     pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124)

# 5. Install demucs and soundfile
pip install demucs soundfile

# 6. Verify demucs CLI options
demucs --help

# 7. Deactivate when finished
deactivate
```

---

## 3. Verified `demucs` CLI Options (`demucs --help`)

`separator_worker.py` invokes `demucs.separate` with the real flags confirmed from `demucs --help`:
- `-n htdemucs` — Pretrained Hybrid Transformer Demucs model (`--name`).
- `--two-stems vocals` — Split only into `vocals` and `no_vocals`.
- `-o <output_dir>` — Output root folder (`--out`, which creates `<output_dir>/htdemucs/<track_stem>/no_vocals.wav`).
- `-d cuda` (or `cpu`) — Compute device (`--device`; defaults to `cuda` if available else `cpu`).

---

## 4. Usage

### Keep Background Music/Ambience Under the Dub
```powershell
venv\Scripts\python.exe main.py "https://www.youtube.com/watch?v=YOUR_VIDEO_ID" --keep-background
```

### Strict Mode (Stop Instead of Falling Back if an Optional Feature Fails)
```powershell
venv\Scripts\python.exe main.py "https://www.youtube.com/watch?v=YOUR_VIDEO_ID" --keep-background --strict
```

### Force Fresh Separation (Bypass Cached `no_vocals`)
```powershell
venv\Scripts\python.exe main.py "https://www.youtube.com/watch?v=YOUR_VIDEO_ID" --keep-background --no-cache
```

# XTTS-v2 Voice Cloning Setup Guide (Windows)

Optional zero-shot voice cloning (`--clone-voice`) uses Coqui **XTTS-v2** (`coqui-tts`) inside a **separate virtual environment (`venv_xtts`)** so that the main pipeline `venv` (and its CUDA PyTorch + `faster-whisper` setup) is never disturbed.

Everything runs **100% locally** on your machine — no audio or video is uploaded anywhere.

---

## 1. Prerequisites

- Windows 10/11 with NVIDIA GPU (recommended) and CUDA drivers installed.
- `ffmpeg` available on `PATH`.
- **Python 3.11** (recommended for `coqui-tts` prebuilt wheels; verify with `py --list`).

---

## 2. Create `venv_xtts` (Isolated Environment)

Run these commands from the project root (`c:\Projects\autmatedub-project`) in **PowerShell**:

```powershell
# 1. Create a separate virtual environment named venv_xtts using Python 3.11
py -3.11 -m venv venv_xtts

# 2. Activate venv_xtts
.\venv_xtts\Scripts\Activate.ps1

# 3. Upgrade pip
python -m pip install --upgrade pip

# 4. Install CUDA-enabled PyTorch FIRST (never install plain torch from PyPI)
#    Match your CUDA driver / cu124 or cu130:
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu130
#    (If a wheel for cu130 is not available for Python 3.11, use cu128 or cu124:)
#    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

# 5. Install the maintained coqui-tts package (plus soundfile/numpy if not pulled automatically)
pip install coqui-tts soundfile

# 6. Deactivate when finished
deactivate
```

> **Note:** Do **not** install `coqui-tts` into the main `venv`. `voice_cloner.py` automatically locates `venv_xtts\Scripts\python.exe` and runs `xtts_worker.py` in a subprocess.

---

## 3. Verify Installation

Check CUDA and XTTS-v2 import inside `venv_xtts`:

```powershell
.\venv_xtts\Scripts\python.exe -c "import torch; from TTS.api import TTS; print('CUDA:', torch.cuda.is_available(), 'Torch:', torch.__version__)"
```

On the first `--clone-voice` run, `coqui-tts` will download the XTTS-v2 checkpoint once into your local cache (`%LOCALAPPDATA%\tts`).
By running XTTS-v2, you agree to the Coqui Public Model License (CPML) for non-commercial use (or check Coqui licensing for commercial use).

---

## 4. Usage

### Automatic Reference Clip Selection
Automatically picks an 8–12 second clean speech window from the original video audio (saved under `samples/output/test_run/reference/`) and clones the speaker's voice:

```powershell
venv\Scripts\python.exe main.py "https://www.youtube.com/watch?v=YOUR_VIDEO_ID" --clone-voice
```

### Custom Reference Clip Override
Provide your own clean 8–12 second WAV/MP3 reference clip:

```powershell
venv\Scripts\python.exe main.py "https://www.youtube.com/watch?v=YOUR_VIDEO_ID" --clone-voice --reference-clip path\to\speaker_ref.wav
```

### Fallback Behavior
If `venv_xtts` is not yet installed, XTTS fails to load, or a segment fails to synthesize, `voice_cloner.py` prints a clear warning and automatically falls back to the standard `edge-tts` path so your pipeline run still succeeds.

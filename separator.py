"""
separator.py - Background music/ambience separation orchestrator (runs in main venv).

Extracts full-quality 44.1 kHz stereo audio from the downloaded video into a separate
cache file (leaving the original video and 16kHz Whisper WAV untouched), invokes
separator_worker.py inside the isolated venv_demucs environment to run Demucs
(htdemucs, --two-stems vocals), and caches the resulting no_vocals WAV track.
"""

import os
import shutil
import subprocess
import sys
from typing import List, Optional


class SeparationError(Exception):
    """Raised when background separation fails or venv_demucs is unavailable."""
    pass


def find_demucs_python(demucs_python: Optional[str] = None) -> Optional[str]:
    """Locates the isolated venv_demucs Python executable."""
    candidates: List[str] = []
    if demucs_python:
        candidates.append(demucs_python)
    env_py = os.environ.get("DEMUCS_PYTHON")
    if env_py:
        candidates.append(env_py)

    project_root = os.path.dirname(os.path.abspath(__file__))
    for base in (project_root, os.getcwd()):
        if sys.platform == "win32":
            candidates.append(os.path.join(base, "venv_demucs", "Scripts", "python.exe"))
        else:
            candidates.append(os.path.join(base, "venv_demucs", "bin", "python"))

    for cand in candidates:
        if cand and os.path.isfile(cand):
            return os.path.abspath(cand)
    return None


def extract_hq_audio(
    video_path: str,
    output_wav_path: str,
    use_cache: bool = True,
) -> str:
    """
    Extracts full-quality 44.1 kHz stereo 16-bit PCM WAV from video_path into a
    new file without altering the original video or 16 kHz Whisper WAV.
    """
    if not video_path or not os.path.exists(video_path) or os.path.getsize(video_path) == 0:
        raise SeparationError(f"Video file not found or empty for HQ audio extraction: {video_path}")

    abs_wav = os.path.abspath(output_wav_path)
    os.makedirs(os.path.dirname(abs_wav), exist_ok=True)

    if use_cache and os.path.exists(abs_wav) and os.path.getsize(abs_wav) > 0:
        print(f"[separator] Reusing cached HQ stereo audio: '{abs_wav}'", flush=True)
        return abs_wav

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        video_path,
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "44100",
        "-ac",
        "2",
        abs_wav,
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
    except FileNotFoundError as err:
        raise SeparationError("ffmpeg not found on PATH for HQ audio extraction.") from err

    if proc.returncode != 0:
        raise SeparationError(f"ffmpeg failed extracting HQ 44.1kHz stereo WAV: {proc.stderr.strip()}")

    if not os.path.exists(abs_wav) or os.path.getsize(abs_wav) == 0:
        raise SeparationError(f"Extracted HQ audio file is missing or empty: {abs_wav}")

    print(f"[separator] Extracted 44.1kHz stereo audio -> '{abs_wav}'", flush=True)
    return abs_wav


def separate_background(
    video_path: str,
    output_dir: str,
    use_cache: bool = True,
    model: str = "htdemucs",
    demucs_python: Optional[str] = None,
) -> str:
    """
    Extracts 44.1 kHz stereo audio from video_path and runs Demucs (`htdemucs`,
    two-stem vocals / no_vocals) inside venv_demucs to isolate background audio.

    Caches the `no_vocals` WAV in output_dir and reuses it when `use_cache=True`.

    Args:
        video_path: Path to original downloaded video (read-only).
        output_dir: Cache/working output directory (e.g. samples/output or test_run).
        use_cache: Reuse cached HQ audio and `no_vocals` stem if present.
        model: Demucs model name (default: 'htdemucs').
        demucs_python: Optional path override to venv_demucs Python executable.

    Returns:
        Absolute path to the isolated stereo 44.1 kHz `no_vocals` WAV file.

    Raises:
        SeparationError: If venv_demucs is missing, audio extraction fails, or Demucs fails.
    """
    if not video_path or not os.path.exists(video_path) or os.path.getsize(video_path) == 0:
        raise SeparationError(f"Input video file not found or empty: {video_path}")

    abs_output_dir = os.path.abspath(output_dir)
    os.makedirs(abs_output_dir, exist_ok=True)

    video_stem = os.path.splitext(os.path.basename(video_path))[0]
    cached_no_vocals = os.path.join(abs_output_dir, f"{video_stem}.{model}.no_vocals.wav")

    if use_cache and os.path.exists(cached_no_vocals) and os.path.getsize(cached_no_vocals) > 0:
        print(f"[separator] Using cached background stem: '{cached_no_vocals}'", flush=True)
        return os.path.abspath(cached_no_vocals)

    demucs_py = find_demucs_python(demucs_python=demucs_python)
    worker_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "separator_worker.py")
    if not demucs_py or not os.path.exists(worker_script):
        raise SeparationError(
            "Demucs virtual environment ('venv_demucs') or separator_worker.py not found (see SEPARATOR_SETUP.md)."
        )

    hq_wav = os.path.join(abs_output_dir, f"{video_stem}.hq_44k.wav")
    extract_hq_audio(video_path, hq_wav, use_cache=use_cache)

    sep_work_dir = os.path.join(abs_output_dir, "_demucs_work")
    os.makedirs(sep_work_dir, exist_ok=True)

    cmd = [
        demucs_py,
        worker_script,
        "--audio-path",
        hq_wav,
        "--output-dir",
        sep_work_dir,
        "--model",
        model,
    ]

    print(f"[separator] Launching Demucs worker ({model}, two-stem vocals/no_vocals)...", flush=True)
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        last_lines: List[str] = []
        if proc.stdout is not None:
            for line in proc.stdout:
                cleaned = line.rstrip("\r\n")
                if cleaned:
                    print(cleaned, flush=True)
                    last_lines.append(cleaned)
                    if len(last_lines) > 20:
                        last_lines.pop(0)
        rc = proc.wait()
        if rc != 0:
            tail = " | ".join(last_lines[-5:]) if last_lines else f"exit code {rc}"
            raise SeparationError(f"Demucs worker failed (code {rc}): {tail}")

        hq_stem = os.path.splitext(os.path.basename(hq_wav))[0]
        raw_no_vocals = os.path.join(sep_work_dir, model, hq_stem, "no_vocals.wav")
        if not os.path.exists(raw_no_vocals) or os.path.getsize(raw_no_vocals) == 0:
            raise SeparationError(f"Expected no_vocals stem missing or empty: {raw_no_vocals}")

        shutil.copyfile(raw_no_vocals, cached_no_vocals)
        return os.path.abspath(cached_no_vocals)
    finally:
        shutil.rmtree(sep_work_dir, ignore_errors=True)

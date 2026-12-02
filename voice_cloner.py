"""
voice_cloner.py - Zero-shot XTTS-v2 voice cloning orchestrator (runs in main venv).

Selects/loads a clean speaker reference clip via voice_reference.py, spawns
xtts_worker.py inside the isolated venv_xtts environment via subprocess,
post-processes remainders with pitch-preserving atempo without cutting words,
and falls back cleanly to edge-tts (synthesizer.py) if XTTS is unavailable or
any segment fails.
"""

import json
import os
import shutil
import subprocess
import sys
import wave
from typing import Any, Dict, List, Optional

import numpy as np

import synthesizer
import voice_reference


MIN_PEAK_AMPLITUDE = 0.001


def find_xtts_python(xtts_python: Optional[str] = None) -> Optional[str]:
    """Locates the isolated venv_xtts Python executable."""
    candidates: List[str] = []
    if xtts_python:
        candidates.append(xtts_python)
    env_py = os.environ.get("XTTS_PYTHON")
    if env_py:
        candidates.append(env_py)

    project_root = os.path.dirname(os.path.abspath(__file__))
    for base in (project_root, os.getcwd()):
        if sys.platform == "win32":
            candidates.append(os.path.join(base, "venv_xtts", "Scripts", "python.exe"))
        else:
            candidates.append(os.path.join(base, "venv_xtts", "bin", "python"))

    for cand in candidates:
        if cand and os.path.isfile(cand):
            return os.path.abspath(cand)
    return None


def _read_int16_wav(wav_path: str) -> Optional[np.ndarray]:
    """Reads a mono 16-bit PCM WAV file into a 1D int16 numpy array."""
    if not os.path.exists(wav_path) or os.path.getsize(wav_path) == 0:
        return None
    try:
        with wave.open(wav_path, "rb") as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != 24000:
                return None
            frames = wf.readframes(wf.getnframes())
            return np.frombuffer(frames, dtype=np.int16)
    except Exception:
        return None


def _peak_from_int16(samples: np.ndarray) -> float:
    if len(samples) == 0:
        return 0.0
    return float(np.max(np.abs(samples.astype(np.int32)))) / 32768.0


def _trim_silence_int16(samples: np.ndarray, sr: int = 24000, threshold: int = 150) -> np.ndarray:
    if len(samples) == 0:
        return samples
    active = np.where(np.abs(samples.astype(np.int32)) > threshold)[0]
    if len(active) == 0:
        return samples
    last_idx = int(active[-1])
    pad_samples = int(round(0.05 * sr))
    keep_samples = min(len(samples), last_idx + 1 + pad_samples)
    if keep_samples < len(samples) - pad_samples:
        return samples[:keep_samples]
    return samples


def _pad_int16_to_duration(samples: np.ndarray, target_duration: float, sr: int = 24000) -> np.ndarray:
    target_len = int(round(target_duration * sr))
    if len(samples) >= target_len:
        return samples
    return np.pad(samples, (0, target_len - len(samples)), mode="constant", constant_values=0)


def _write_int16_wav(wav_path: str, samples: np.ndarray, sr: int = 24000) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(wav_path)), exist_ok=True)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.ascontiguousarray(samples, dtype=np.int16).tobytes())


def _atempo_small_remainder(
    samples: np.ndarray,
    factor: float,
    in_wav: str,
    out_wav: str,
    sr: int = 24000,
) -> np.ndarray:
    """Applies pitch-preserving ffmpeg atempo for small remainder adjustments."""
    _write_int16_wav(in_wav, samples, sr=sr)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            in_wav,
            "-filter:a",
            f"atempo={factor:.4f}",
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sr),
            "-ac",
            "1",
            out_wav,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    loaded = _read_int16_wav(out_wav)
    return loaded if loaded is not None else samples


def _fallback_edge_tts_whole_run(
    segments: List[Dict[str, Any]],
    output_dir: str,
    gender: Optional[str],
    source_audio_path: Optional[str],
    tts_concurrency: int,
) -> List[Dict[str, Any]]:
    print("[voice_cloner] Voice mode fallback: edge-tts (whole run)", flush=True)
    return synthesizer.synthesize_segments(
        segments=segments,
        output_dir=output_dir,
        gender=gender,
        source_audio_path=source_audio_path,
        tts_concurrency=tts_concurrency,
    )


def clone_and_synthesize(
    segments: List[Dict[str, Any]],
    output_dir: str,
    source_audio_path: Optional[str] = None,
    reference_clip: Optional[str] = None,
    gender: Optional[str] = None,
    tts_concurrency: int = 8,
    xtts_python: Optional[str] = None,
    language: str = "en",
) -> List[Dict[str, Any]]:
    """
    Synthesizes dubbed English speech segments using zero-shot Coqui XTTS-v2 voice cloning
    via an isolated venv_xtts subprocess, with automatic fallback to edge-tts on errors.

    Returns the same segment dict contract as synthesizer.synthesize_segments()
    (adds 'audio_path' and 'audio_duration' per segment).
    """
    if not segments:
        return []

    print("[voice_cloner] Voice mode: XTTS-v2 zero-shot voice cloning", flush=True)

    worker_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "xtts_worker.py")
    xtts_py = find_xtts_python(xtts_python=xtts_python)

    if not xtts_py or not os.path.exists(worker_script):
        print(
            "[voice_cloner] Warning: XTTS worker environment ('venv_xtts') is unavailable "
            "(see XTTS_SETUP.md). Falling back to edge-tts for the whole run.",
            flush=True,
        )
        return _fallback_edge_tts_whole_run(
            segments, output_dir, gender, source_audio_path, tts_concurrency
        )

    # Resolve or extract speaker reference WAV (under samples/output/test_run/reference/)
    try:
        ref_wav_path, ref_start, ref_end = voice_reference.select_reference_clip(
            audio_path=source_audio_path,
            segments=segments,
            override_clip=reference_clip,
        )
    except Exception as ref_err:
        print(
            f"[voice_cloner] Warning: Failed to prepare reference clip ({ref_err}). "
            f"Falling back to edge-tts for the whole run.",
            flush=True,
        )
        return _fallback_edge_tts_whole_run(
            segments, output_dir, gender, source_audio_path, tts_concurrency
        )

    print(
        f"[voice_cloner] Active reference clip: '{ref_wav_path}' "
        f"({ref_start:.2f}s - {ref_end:.2f}s)",
        flush=True,
    )

    abs_output_dir = os.path.abspath(output_dir)
    os.makedirs(abs_output_dir, exist_ok=True)
    temp_dir = os.path.join(abs_output_dir, "_temp_xtts")
    os.makedirs(temp_dir, exist_ok=True)

    sample_rate = 24000
    total_segments = len(segments)
    jobs: List[Dict[str, Any]] = []
    raw_paths_by_idx: Dict[int, str] = {}

    try:
        # 1. Handle empty segments immediately and queue non-empty segments for XTTS worker
        for idx, seg in enumerate(segments):
            start = float(seg.get("start", 0.0))
            end = float(seg.get("end", 0.0))
            target_duration = max(0.1, end - start)
            text_to_speak = (seg.get("english_text") or seg.get("text") or "").strip()
            final_wav_path = os.path.join(abs_output_dir, f"segment_{idx:04d}.wav")

            if not text_to_speak:
                silent = np.zeros(int(round(target_duration * sample_rate)), dtype=np.int16)
                _write_int16_wav(final_wav_path, silent, sr=sample_rate)
                seg["audio_path"] = os.path.abspath(final_wav_path)
                seg["audio_duration"] = round(len(silent) / sample_rate, 4)
                print(
                    f"[voice_cloner] Segment {idx + 1}/{total_segments} ({start:.2f}s - {end:.2f}s): "
                    f"empty text -> generated {target_duration:.2f}s silence",
                    flush=True,
                )
            else:
                raw_wav = os.path.join(temp_dir, f"xtts_raw_{idx:04d}.wav")
                raw_paths_by_idx[idx] = raw_wav
                jobs.append({
                    "id": idx,
                    "text": text_to_speak,
                    "out_path": raw_wav,
                    "target_duration": round(target_duration, 3),
                })

        if not jobs:
            return segments

        job_file = os.path.join(temp_dir, "xtts_jobs.json")
        with open(job_file, "w", encoding="utf-8") as jf:
            json.dump(jobs, jf, indent=2, ensure_ascii=False)

        # 2. Run xtts_worker.py in isolated venv_xtts subprocess (streaming progress lines live)
        cmd = [
            xtts_py,
            worker_script,
            "--job-file",
            job_file,
            "--reference-wav",
            ref_wav_path,
            "--language",
            language,
        ]
        print(
            f"[voice_cloner] Launching XTTS worker ({len(jobs)} segments) via '{xtts_py}'...",
            flush=True,
        )

        worker_failed_completely = False
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            if proc.stdout is not None:
                for line in proc.stdout:
                    cleaned = line.rstrip("\r\n")
                    if cleaned:
                        print(cleaned, flush=True)
            rc = proc.wait()
            if rc != 0:
                print(
                    f"[voice_cloner] Warning: XTTS worker exited with code {rc}.",
                    flush=True,
                )
                # Check if at least one clip was created; otherwise full fallback
                produced_any = any(
                    os.path.exists(p) and os.path.getsize(p) > 0
                    for p in raw_paths_by_idx.values()
                )
                if not produced_any:
                    worker_failed_completely = True
        except Exception as proc_err:
            print(
                f"[voice_cloner] Warning: Could not execute XTTS worker ({proc_err}).",
                flush=True,
            )
            worker_failed_completely = True

        if worker_failed_completely:
            print(
                "[voice_cloner] Warning: XTTS produced no clips. Falling back to edge-tts for the whole run.",
                flush=True,
            )
            return _fallback_edge_tts_whole_run(
                segments, output_dir, gender, source_audio_path, tts_concurrency
            )

        # 3. Post-process each XTTS output clip (or fall back per-segment to edge-tts if missing/silent)
        for idx in sorted(raw_paths_by_idx.keys()):
            seg = segments[idx]
            start = float(seg.get("start", 0.0))
            end = float(seg.get("end", 0.0))
            target_duration = max(0.1, end - start)
            final_wav_path = os.path.join(abs_output_dir, f"segment_{idx:04d}.wav")
            raw_wav = raw_paths_by_idx[idx]

            samples = _read_int16_wav(raw_wav)
            if samples is None or len(samples) / sample_rate <= 0.05 or _peak_from_int16(samples) < MIN_PEAK_AMPLITUDE:
                print(
                    f"[voice_cloner] Warning: XTTS failed or produced silent audio for segment {idx + 1} "
                    f"(index {idx}). Falling back to edge-tts for this segment.",
                    flush=True,
                )
                fb_dir = os.path.join(temp_dir, f"fallback_{idx:04d}")
                seg_copy = dict(seg)
                synthesizer.synthesize_segments(
                    [seg_copy],
                    fb_dir,
                    gender=gender,
                    source_audio_path=source_audio_path,
                    tts_concurrency=1,
                )
                fb_path = seg_copy.get("audio_path")
                if fb_path and os.path.exists(fb_path):
                    shutil.copyfile(fb_path, final_wav_path)
                    seg["audio_path"] = os.path.abspath(final_wav_path)
                    seg["audio_duration"] = seg_copy.get("audio_duration", round(target_duration, 4))
                continue

            # Valid XTTS output: trim trailing silence, apply atempo only for small remainders, never cut words
            trimmed = _trim_silence_int16(samples, sr=sample_rate)
            raw_dur = len(samples) / sample_rate
            trimmed_dur = len(trimmed) / sample_rate
            final_samples = trimmed
            status_note = "xtts"

            if trimmed_dur <= target_duration:
                gap = target_duration - trimmed_dur
                if gap > 0.6 and (trimmed_dur / target_duration) >= 0.85:
                    factor = max(0.88, trimmed_dur / target_duration)
                    stretched = _atempo_small_remainder(
                        trimmed,
                        factor,
                        os.path.join(temp_dir, f"atempo_in_{idx:04d}.wav"),
                        os.path.join(temp_dir, f"atempo_out_{idx:04d}.wav"),
                        sr=sample_rate,
                    )
                    final_samples = _pad_int16_to_duration(stretched, target_duration, sr=sample_rate)
                    status_note = f"xtts + atempo ({factor:.2f}x) + padded"
                else:
                    final_samples = _pad_int16_to_duration(trimmed, target_duration, sr=sample_rate)
                    status_note = f"xtts + padded {gap:.2f}s silence"
            else:
                # Overlong remainder: small pitch-preserving atempo up to 1.15x, NEVER cut words
                needed = trimmed_dur / target_duration
                clamped_factor = min(1.15, needed)
                if clamped_factor > 1.02:
                    stretched = _atempo_small_remainder(
                        trimmed,
                        clamped_factor,
                        os.path.join(temp_dir, f"atempo_in_{idx:04d}.wav"),
                        os.path.join(temp_dir, f"atempo_out_{idx:04d}.wav"),
                        sr=sample_rate,
                    )
                    stretched = _trim_silence_int16(stretched, sr=sample_rate)
                else:
                    stretched = trimmed

                stretched_dur = len(stretched) / sample_rate
                if stretched_dur <= target_duration:
                    final_samples = _pad_int16_to_duration(stretched, target_duration, sr=sample_rate)
                    status_note = f"xtts + atempo ({clamped_factor:.2f}x) + padded"
                else:
                    final_samples = stretched
                    overflow = stretched_dur - target_duration
                    print(
                        f"[voice_cloner] Warning: Segment {idx + 1} runs long by {overflow:.2f}s "
                        f"after XTTS speed + atempo ({clamped_factor:.2f}x). Keeping full audio.",
                        flush=True,
                    )
                    status_note = f"xtts + atempo ({clamped_factor:.2f}x) (runs long by {overflow:.2f}s)"

            _write_int16_wav(final_wav_path, final_samples, sr=sample_rate)
            final_dur = round(len(final_samples) / sample_rate, 4)
            seg["audio_path"] = os.path.abspath(final_wav_path)
            seg["audio_duration"] = final_dur

            print(
                f"[voice_cloner] Segment {idx + 1}/{total_segments} ({start:.2f}s - {end:.2f}s): "
                f"raw duration: {raw_dur:.2f}s vs. final written duration: {final_dur:.2f}s "
                f"(target: {target_duration:.2f}s) [{status_note}]",
                flush=True,
            )

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    print(f"[voice_cloner] Finished processing {total_segments} segments.", flush=True)
    return segments


# Convenience alias matching synthesizer.synthesize_segments contract
synthesize_segments = clone_and_synthesize

"""
xtts_worker.py - Standalone XTTS-v2 inference worker (runs inside venv_xtts).

Loads Coqui XTTS-v2 once, reads a JSON job file (list of {id, text, out_path}),
a reference speaker WAV, and a language code (default "en"), splits long text
into <=230 char sentence chunks, adapts XTTS speed in [0.85, 1.25] to approach
target durations without cutting words, writes 24kHz mono WAVs, and prints progress.
"""

import argparse
import json
import os
import re
import sys
import time
import wave
from typing import Any, Dict, List, Optional

import numpy as np


def split_text_for_xtts(text: str, max_chars: int = 230) -> List[str]:
    """
    Splits long text into natural sentence/clause chunks each <= max_chars characters.
    Never drops words.
    """
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    # 1. Split by sentence punctuation
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    chunks: List[str] = []
    current = ""

    def _flush_piece(piece: str) -> None:
        nonlocal current
        if len(piece) <= max_chars:
            if not current:
                current = piece
            elif len(current) + 1 + len(piece) <= max_chars:
                current = f"{current} {piece}"
            else:
                chunks.append(current)
                current = piece
            return

        # Piece still > max_chars: flush existing buffer first, then split by words
        if current:
            chunks.append(current)
            current = ""
        words = piece.split(" ")
        buf = ""
        for w in words:
            if len(w) > max_chars:
                if buf:
                    chunks.append(buf)
                    buf = ""
                for idx in range(0, len(w), max_chars):
                    chunks.append(w[idx : idx + max_chars])
            elif not buf:
                buf = w
            elif len(buf) + 1 + len(w) <= max_chars:
                buf = f"{buf} {w}"
            else:
                chunks.append(buf)
                buf = w
        if buf:
            current = buf

    for sent in sentences:
        if len(sent) <= max_chars:
            _flush_piece(sent)
        else:
            clauses = [c.strip() for c in re.split(r"(?<=[,;:])\s+", sent) if c.strip()]
            for clause in clauses:
                _flush_piece(clause)

    if current:
        chunks.append(current)
    return chunks


def _trim_silence_float32(samples: np.ndarray, sr: int = 24000, threshold: float = 0.005) -> np.ndarray:
    """Trims leading/trailing digital silence from float32 audio, preserving a 40ms tail."""
    if len(samples) == 0:
        return samples
    active = np.where(np.abs(samples) > threshold)[0]
    if len(active) == 0:
        return samples
    start_idx = max(0, int(active[0]) - int(0.02 * sr))
    end_idx = min(len(samples), int(active[-1]) + int(0.04 * sr))
    return samples[start_idx:end_idx]


def _write_pcm16_wav(out_path: str, samples: np.ndarray, sr: int = 24000) -> None:
    """Writes float32 [-1.0, 1.0] or int16 mono audio to a 24kHz 16-bit PCM WAV file."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if samples.dtype != np.int16:
        clipped = np.clip(samples, -1.0, 1.0)
        int16_data = (clipped * 32767.0).astype(np.int16)
    else:
        int16_data = samples
    with wave.open(out_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(int16_data.tobytes())


def _synthesize_chunks(
    tts: Any,
    xtts_model: Any,
    gpt_cond_latent: Any,
    speaker_embedding: Any,
    chunks: List[str],
    reference_wav: str,
    language: str,
    speed: float,
    sample_rate: int = 24000,
) -> np.ndarray:
    """Synthesizes one or more <=230-char chunks using XTTS-v2 and concatenates them cleanly."""
    audio_parts: List[np.ndarray] = []
    pause = np.zeros(int(round(0.08 * sample_rate)), dtype=np.float32)

    for c_idx, chunk in enumerate(chunks):
        if xtts_model is not None and gpt_cond_latent is not None and speaker_embedding is not None:
            out = xtts_model.inference(
                text=chunk,
                language=language,
                gpt_cond_latent=gpt_cond_latent,
                speaker_embedding=speaker_embedding,
                speed=float(speed),
            )
            wav_arr = np.asarray(out["wav"], dtype=np.float32).squeeze()
        else:
            try:
                wav_list = tts.tts(
                    text=chunk,
                    speaker_wav=reference_wav,
                    language=language,
                    speed=float(speed),
                )
            except TypeError:
                wav_list = tts.tts(
                    text=chunk,
                    speaker_wav=reference_wav,
                    language=language,
                )
            wav_arr = np.asarray(wav_list, dtype=np.float32).squeeze()

        wav_arr = _trim_silence_float32(wav_arr, sr=sample_rate)
        if len(wav_arr) > 0:
            audio_parts.append(wav_arr)
            if c_idx < len(chunks) - 1:
                audio_parts.append(pause)

    if not audio_parts:
        return np.array([], dtype=np.float32)
    return np.concatenate(audio_parts)


def run_worker(job_file: str, reference_wav: str, language: str = "en") -> int:
    os.environ.setdefault("COQUI_TOS_AGREED", "1")

    if not os.path.exists(job_file):
        print(f"[xtts_worker] Error: Job file not found: {job_file}", file=sys.stderr, flush=True)
        return 1
    if not os.path.exists(reference_wav):
        print(f"[xtts_worker] Error: Reference WAV not found: {reference_wav}", file=sys.stderr, flush=True)
        return 1

    with open(job_file, "r", encoding="utf-8") as jf:
        jobs: List[Dict[str, Any]] = json.load(jf)

    if not jobs:
        print("[xtts_worker] No synthesis jobs provided.", flush=True)
        return 0

    try:
        import torch
        from TTS.api import TTS
    except Exception as err:
        print(f"[xtts_worker] Error importing torch/TTS in venv_xtts: {err}", file=sys.stderr, flush=True)
        return 2

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[xtts_worker] Loading XTTS-v2 locally on device={device} (language={language})...", flush=True)
    t_load = time.perf_counter()
    try:
        tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    except Exception as err:
        print(f"[xtts_worker] Error loading XTTS-v2 model: {err}", file=sys.stderr, flush=True)
        return 3
    print(f"[xtts_worker] Model loaded in {time.perf_counter() - t_load:.2f}s.", flush=True)

    # Precompute speaker conditioning latents once for fast per-segment inference
    xtts_model = None
    gpt_cond_latent = None
    speaker_embedding = None
    try:
        xtts_model = tts.synthesizer.tts_model
        gpt_cond_latent, speaker_embedding = xtts_model.get_conditioning_latents(
            audio_path=[reference_wav]
        )
    except Exception:
        xtts_model = None
        gpt_cond_latent = None
        speaker_embedding = None

    sample_rate = 24000
    total = len(jobs)
    failures = 0

    for idx, job in enumerate(jobs):
        job_id = job.get("id", idx)
        text = (job.get("text") or "").strip()
        out_path = job["out_path"]
        target_dur: Optional[float] = job.get("target_duration")
        req_speed = float(job.get("speed") or 1.0)
        req_speed = max(0.85, min(1.25, req_speed))

        if not text:
            continue

        chunks = split_text_for_xtts(text, max_chars=230)
        try:
            used_speed = req_speed
            wav_arr = _synthesize_chunks(
                tts,
                xtts_model,
                gpt_cond_latent,
                speaker_embedding,
                chunks,
                reference_wav,
                language,
                used_speed,
                sample_rate=sample_rate,
            )

            dur = len(wav_arr) / sample_rate
            # If target_duration is provided and clip is significantly off-window, adjust XTTS speed in [0.85, 1.25]
            if (
                target_dur is not None
                and float(target_dur) > 0.2
                and len(wav_arr) > 0
                and abs(dur - float(target_dur)) > 0.35
                and abs(req_speed - 1.0) < 1e-3
            ):
                desired_speed = max(0.85, min(1.25, dur / float(target_dur)))
                if abs(desired_speed - used_speed) >= 0.05:
                    retry_arr = _synthesize_chunks(
                        tts,
                        xtts_model,
                        gpt_cond_latent,
                        speaker_embedding,
                        chunks,
                        reference_wav,
                        language,
                        desired_speed,
                        sample_rate=sample_rate,
                    )
                    if len(retry_arr) > 0:
                        wav_arr = retry_arr
                        used_speed = desired_speed
                        dur = len(wav_arr) / sample_rate

            if len(wav_arr) == 0 or float(np.max(np.abs(wav_arr))) < 0.001:
                raise RuntimeError("XTTS generated empty or silent audio (peak < 0.001)")

            _write_pcm16_wav(out_path, wav_arr, sr=sample_rate)
            print(
                f"[xtts_worker] Segment {idx + 1}/{total} (id={job_id}): "
                f"{dur:.2f}s (speed={used_speed:.2f}x, chunks={len(chunks)}) -> {out_path}",
                flush=True,
            )
        except Exception as err:
            failures += 1
            print(
                f"[xtts_worker] Warning: segment id={job_id} failed: {err}",
                file=sys.stderr,
                flush=True,
            )

    print(f"[xtts_worker] Finished {total - failures}/{total} clips successfully.", flush=True)
    return 0 if failures < total else 4


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone XTTS-v2 synthesis worker.")
    parser.add_argument("--job-file", required=True, help="Path to JSON list of {id, text, out_path}.")
    parser.add_argument("--reference-wav", required=True, help="Path to 24kHz mono speaker reference WAV.")
    parser.add_argument("--language", default="en", help="Target TTS language code (default: 'en').")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    sys.exit(run_worker(args.job_file, args.reference_wav, language=args.language))

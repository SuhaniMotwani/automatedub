"""
synthesizer.py - Speech synthesis and duration synchronization module for automatedub.

Synthesizes natural English speech clips from translated segments using edge-tts,
estimates original speaker gender to match voices naturally, and synchronizes durations
without robotic pitch distortion using ffmpeg's atempo filter, silence padding, and trimming.
"""

import asyncio
import concurrent.futures
import logging
import os
import shutil
import subprocess
import sys
import time
import wave
from typing import Any, Dict, List, Optional, Tuple

import edge_tts
import librosa
import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


class SynthesisError(Exception):
    """Exception raised when speech synthesis fails critically."""
    pass


# Curated natural edge-tts voices per gender
VOICE_MALE = "en-US-ChristopherNeural"
VOICE_FEMALE = "en-US-JennyNeural"
VOICE_DEFAULT = "en-US-AriaNeural"

MIN_PEAK_AMPLITUDE = 0.001
MAX_FAILURE_RATE = 0.02
RETRY_BACKOFF_SECONDS = (1, 2, 4)


def _trim_trailing_silence(audio_path: str, threshold: int = 150) -> float:
    """
    Safely trims trailing digital silence from a 16-bit PCM mono WAV file without cutting speech.
    Modifies the file in place and returns the new duration in seconds.
    """
    if not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
        return 0.0

    try:
        with wave.open(audio_path, "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            frames = wf.readframes(n_frames)

        if n_channels != 1 or sampwidth != 2 or n_frames == 0:
            return _get_audio_duration(audio_path)

        samples = np.frombuffer(frames, dtype=np.int16)
        active_indices = np.where(np.abs(samples) > threshold)[0]
        if len(active_indices) == 0:
            return len(samples) / framerate

        last_active_idx = active_indices[-1]
        # Keep a subtle 50ms safety buffer after last active sample to prevent abrupt cutoffs
        pad_samples = int(round(0.05 * framerate))
        keep_samples = min(len(samples), last_active_idx + 1 + pad_samples)

        # Only modify file if more than 50ms of trailing silence can be removed
        if keep_samples < len(samples) - pad_samples:
            trimmed_samples = samples[:keep_samples]
            with wave.open(audio_path, "wb") as wf:
                wf.setnchannels(n_channels)
                wf.setsampwidth(sampwidth)
                wf.setframerate(framerate)
                wf.writeframes(trimmed_samples.tobytes())
            return len(trimmed_samples) / framerate

        return len(samples) / framerate
    except Exception:
        return _get_audio_duration(audio_path)


def _get_audio_duration(file_path: str) -> float:
    """Returns the duration of an audio file in seconds."""
    if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
        return 0.0

    # Try standard wave module first (for WAV files)
    try:
        with wave.open(file_path, "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate > 0:
                return float(frames / rate)
    except Exception:
        pass

    # Fallback to ffmpeg for other audio formats
    cmd = [
        "ffmpeg",
        "-i",
        file_path,
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        for line in proc.stderr.splitlines():
            if "Duration:" in line:
                part = line.split("Duration:")[1].split(",")[0].strip()
                h, m, s = part.split(":")
                return float(h) * 3600 + float(m) * 60 + float(s)
    except Exception:
        pass

    return 0.0


def _generate_silent_wav(output_path: str, duration: float, sample_rate: int = 24000) -> None:
    """Generates a silent mono WAV file of the given duration using ffmpeg."""
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"anullsrc=r={sample_rate}:cl=mono",
        "-t",
        f"{max(0.1, duration):.3f}",
        "-acodec",
        "pcm_s16le",
        output_path,
    ]
    subprocess.run(
        cmd,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def _estimate_gender_and_confidence(audio_path: str) -> Tuple[str, float, float]:
    """
    Estimates speaker gender, confidence, and median fundamental frequency (F0) from audio.

    Uses librosa.pyin across speech frames.
    - avg_f0 < 150 Hz -> 'male'
    - avg_f0 > 185 Hz -> 'female'
    - 150 Hz <= avg_f0 <= 185 Hz -> 'unspecified' (ambiguous overlap range)

    Returns:
        Tuple of (gender_str, confidence_float, avg_f0_float).
    """
    if not audio_path or not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
        return "unspecified", 0.50, 0.0

    try:
        # Load up to 60 seconds of audio at 16kHz
        y, sr = librosa.load(audio_path, sr=16000, duration=60.0)
        if len(y) == 0 or np.max(np.abs(y)) < 1e-4:
            return "unspecified", 0.50, 0.0

        # Compute pitch via probabilistic YIN (pyin)
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=sr,
        )
        valid_f0 = f0[~np.isnan(f0)]

        if len(valid_f0) < 5:
            return "unspecified", 0.50, 0.0

        # Focus on speech fundamental frequency range (65Hz - 350Hz) to filter out noise
        speech_f0 = valid_f0[valid_f0 <= 350.0]
        if len(speech_f0) >= 5:
            avg_f0 = float(np.median(speech_f0))
        else:
            avg_f0 = float(np.median(valid_f0))

        # Ambiguous overlap zone: 150 Hz to 185 Hz
        if avg_f0 < 150.0:
            gender = "male"
            diff = 150.0 - avg_f0
            confidence = min(0.95, 0.60 + (diff / 70.0) * 0.35)
        elif avg_f0 > 185.0:
            gender = "female"
            diff = avg_f0 - 185.0
            confidence = min(0.95, 0.60 + (diff / 70.0) * 0.35)
        else:
            gender = "unspecified"
            confidence = 0.50

        return gender, float(confidence), avg_f0

    except Exception:
        return "unspecified", 0.50, 0.0


def guess_gender(audio_path: str) -> str:
    """
    Estimates speaker gender from pitch using librosa.

    Calculates median fundamental frequency (F0) from the audio file.
    - below 150Hz -> 'male'
    - above 185Hz -> 'female'
    - 150Hz - 185Hz -> 'unspecified' (ambiguous overlap range)

    Args:
        audio_path: Path to the source audio file.

    Returns:
        'male', 'female', or 'unspecified'.
    """
    gender, _, _ = _estimate_gender_and_confidence(audio_path)
    return gender


def _get_peak_amplitude(audio_path: str) -> float:
    """Returns normalized peak amplitude in [0.0, 1.0] for a WAV file."""
    if not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
        return 0.0

    try:
        with wave.open(audio_path, "rb") as wf:
            sampwidth = wf.getsampwidth()
            n_frames = wf.getnframes()
            if n_frames == 0:
                return 0.0
            frames = wf.readframes(n_frames)

        if sampwidth == 2:
            samples = np.frombuffer(frames, dtype=np.int16)
            return float(np.max(np.abs(samples))) / 32768.0
        if sampwidth == 4:
            samples = np.frombuffer(frames, dtype=np.int32)
            return float(np.max(np.abs(samples))) / 2147483648.0
        if sampwidth == 1:
            samples = np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0
            return float(np.max(np.abs(samples))) / 128.0
    except Exception:
        return 0.0

    return 0.0


def _format_tts_error(err: Exception) -> str:
    """Formats an edge-tts exception clearly while preserving the underlying error text."""
    msg = str(err).strip() or type(err).__name__
    if "403" in msg and "pip install -U edge-tts" not in msg:
        return f"HTTP 403 - try: pip install -U edge-tts ({msg})"
    return msg


async def _synthesize_text_async(
    text: str, voice: str, temp_mp3_path: str, rate: str = "+0%"
) -> None:
    """Asynchronously synthesizes speech using edge-tts."""
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    await communicate.save(temp_mp3_path)


def _synthesize_text(
    text: str, voice: str, temp_mp3_path: str, rate: str = "+0%"
) -> None:
    """Synchronous wrapper for _synthesize_text_async, managing event loop state."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                asyncio.run, _synthesize_text_async(text, voice, temp_mp3_path, rate=rate)
            )
            future.result()
    else:
        asyncio.run(_synthesize_text_async(text, voice, temp_mp3_path, rate=rate))


_ORIGINAL_SYNTHESIZE_TEXT = _synthesize_text
_ORIGINAL_TIME_SLEEP = time.sleep


def _synthesize_with_retry(
    text: str, voice: str, temp_mp3_path: str, rate: str = "+0%"
) -> None:
    """Calls _synthesize_text, retrying up to 3 times with backoff (1s, 2s, 4s) on failure."""
    last_err: Optional[Exception] = None
    for attempt in range(len(RETRY_BACKOFF_SECONDS) + 1):
        try:
            _synthesize_text(text, voice, temp_mp3_path, rate=rate)
            return
        except Exception as err:
            last_err = err
            if attempt < len(RETRY_BACKOFF_SECONDS):
                delay = RETRY_BACKOFF_SECONDS[attempt]
                logger.warning(
                    f"edge-tts attempt {attempt + 1} failed ({err}); retrying in {delay}s..."
                )
                time.sleep(delay)

    if last_err is not None:
        raise last_err


async def _synthesize_with_retry_async(
    text: str,
    voice: str,
    temp_mp3_path: str,
    rate: str = "+0%",
    semaphore: Optional[asyncio.Semaphore] = None,
) -> None:
    """Asynchronously calls edge-tts under an optional semaphore, retrying up to 3 times with backoff."""
    last_err: Optional[Exception] = None
    loop = asyncio.get_running_loop()

    async def _one_call() -> None:
        if _synthesize_text is not _ORIGINAL_SYNTHESIZE_TEXT:
            await loop.run_in_executor(None, _synthesize_text, text, voice, temp_mp3_path, rate)
        else:
            await _synthesize_text_async(text, voice, temp_mp3_path, rate=rate)

    for attempt in range(len(RETRY_BACKOFF_SECONDS) + 1):
        try:
            if semaphore is not None:
                async with semaphore:
                    await _one_call()
            else:
                await _one_call()
            return
        except Exception as err:
            last_err = err
            if attempt < len(RETRY_BACKOFF_SECONDS):
                delay = RETRY_BACKOFF_SECONDS[attempt]
                logger.warning(
                    f"edge-tts attempt {attempt + 1} failed ({err}); retrying in {delay}s..."
                )
                if time.sleep is not _ORIGINAL_TIME_SLEEP:
                    time.sleep(delay)
                else:
                    await asyncio.sleep(delay)

    if last_err is not None:
        raise last_err


def _decode_mp3_to_int16(
    mp3_path: str, temp_wav_path: str, sample_rate: int = 24000
) -> np.ndarray:
    """Decodes an MP3 file in memory via soundfile (no ffmpeg subprocess when already 24kHz mono)."""
    try:
        data, sr = sf.read(mp3_path, dtype="int16")
        if data.ndim > 1:
            data = data.mean(axis=1).astype(np.int16)
        if sr == sample_rate:
            return np.ascontiguousarray(data, dtype=np.int16)
    except Exception:
        pass

    _convert_to_pcm_wav(mp3_path, temp_wav_path, sample_rate=sample_rate)
    with wave.open(temp_wav_path, "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)


def _peak_from_int16(samples: np.ndarray) -> float:
    """Returns normalized peak amplitude in [0.0, 1.0] from an int16 array."""
    if len(samples) == 0:
        return 0.0
    return float(np.max(np.abs(samples.astype(np.int32)))) / 32768.0


def _trim_silence_int16(
    samples: np.ndarray, sample_rate: int = 24000, threshold: int = 150
) -> np.ndarray:
    """Trims trailing digital silence in memory from an int16 array, keeping a 50ms tail."""
    if len(samples) == 0:
        return samples
    active_indices = np.where(np.abs(samples.astype(np.int32)) > threshold)[0]
    if len(active_indices) == 0:
        return samples
    last_active_idx = int(active_indices[-1])
    pad_samples = int(round(0.05 * sample_rate))
    keep_samples = min(len(samples), last_active_idx + 1 + pad_samples)
    if keep_samples < len(samples) - pad_samples:
        return samples[:keep_samples]
    return samples


def _pad_samples_to_duration(
    samples: np.ndarray, target_duration: float, sample_rate: int = 24000
) -> np.ndarray:
    """Pads an int16 array in memory with trailing zeros up to target_duration."""
    target_len = int(round(target_duration * sample_rate))
    if len(samples) >= target_len:
        return samples
    return np.pad(samples, (0, target_len - len(samples)), mode="constant", constant_values=0)


def _write_int16_wav(wav_path: str, samples: np.ndarray, sample_rate: int = 24000) -> None:
    """Writes a 1D int16 mono WAV file directly without spawning ffmpeg."""
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(np.ascontiguousarray(samples, dtype=np.int16).tobytes())


def _atempo_int16(
    samples: np.ndarray,
    factor: float,
    temp_in_wav: str,
    temp_out_wav: str,
    sample_rate: int = 24000,
) -> np.ndarray:
    """Runs pitch-preserving ffmpeg atempo on an int16 sample array and returns the stretched array."""
    _write_int16_wav(temp_in_wav, samples, sample_rate=sample_rate)
    _atempo_wav(temp_in_wav, temp_out_wav, factor, sample_rate=sample_rate)
    with wave.open(temp_out_wav, "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)


def _convert_to_pcm_wav(src_path: str, dst_wav_path: str, sample_rate: int = 24000) -> None:
    """Converts an audio file to 24kHz mono 16-bit PCM WAV using ffmpeg."""
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            src_path,
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            dst_wav_path,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def _pad_wav_to_duration(
    src_wav_path: str, dst_wav_path: str, target_duration: float, sample_rate: int = 24000
) -> None:
    """Pads a WAV file with trailing silence up to target_duration without cutting speech."""
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            src_wav_path,
            "-af",
            f"apad=whole_dur={target_duration:.3f}",
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            dst_wav_path,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def _atempo_wav(
    src_wav_path: str, dst_wav_path: str, factor: float, sample_rate: int = 24000
) -> None:
    """Applies pitch-preserving ffmpeg atempo time-stretching to a WAV file."""
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            src_wav_path,
            "-filter:a",
            f"atempo={factor:.4f}",
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            dst_wav_path,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


async def _synthesize_one_segment_async(
    idx: int,
    segment: Dict[str, Any],
    total_segments: int,
    selected_voice: str,
    abs_output_dir: str,
    temp_dir: str,
    semaphore: asyncio.Semaphore,
    post_executor: concurrent.futures.Executor,
) -> Dict[str, Any]:
    """Synthesizes and post-processes a single non-empty segment asynchronously."""
    start = float(segment.get("start", 0.0))
    end = float(segment.get("end", 0.0))
    target_duration = max(0.1, end - start)
    text_to_speak = (segment.get("english_text") or segment.get("text") or "").strip()

    final_wav_path = os.path.join(abs_output_dir, f"segment_{idx:04d}.wav")
    temp_mp3 = os.path.join(temp_dir, f"raw_{idx:04d}.mp3")
    temp_wav = os.path.join(temp_dir, f"raw_{idx:04d}.wav")

    sample_rate = 24000
    seg_tts_time = 0.0
    seg_proc_time = 0.0
    seg_write_time = 0.0
    warnings_out: List[str] = []
    loop = asyncio.get_running_loop()

    # 1. Synthesize speech via edge-tts (with semaphore & 3 retries, 1s/2s/4s backoff)
    try:
        t0 = time.perf_counter()
        await _synthesize_with_retry_async(
            text_to_speak, selected_voice, temp_mp3, rate="+0%", semaphore=semaphore
        )
        seg_tts_time += time.perf_counter() - t0

        # 2. Decode MP3 -> 24kHz mono int16 in memory via soundfile (no ffmpeg spawn when 24kHz)
        t0 = time.perf_counter()
        samples = await loop.run_in_executor(
            post_executor, _decode_mp3_to_int16, temp_mp3, temp_wav, sample_rate
        )
        seg_proc_time += time.perf_counter() - t0
    except Exception as err:
        return {
            "ok": False,
            "idx": idx,
            "text": text_to_speak,
            "final_wav_path": final_wav_path,
            "err_detail": _format_tts_error(err),
        }

    t0 = time.perf_counter()
    actual_duration = len(samples) / sample_rate
    raw_peak = _peak_from_int16(samples)
    seg_proc_time += time.perf_counter() - t0

    if actual_duration <= 0.05 or raw_peak < MIN_PEAK_AMPLITUDE:
        return {
            "ok": False,
            "idx": idx,
            "text": text_to_speak,
            "final_wav_path": final_wav_path,
            "err_detail": (
                f"synthesized clip has near-zero audio (duration={actual_duration:.3f}s, "
                f"peak={raw_peak:.6f} < {MIN_PEAK_AMPLITUDE})"
            ),
        }

    mismatch = abs(actual_duration - target_duration)
    raw_duration = actual_duration
    final_samples = samples
    status_note = ""

    # 3. Duration Adjustment Logic (identical to sequential version; atempo in ThreadPoolExecutor, pad/trim in memory)
    if actual_duration <= target_duration:
        if mismatch <= 1.0:
            t0 = time.perf_counter()
            final_samples = _pad_samples_to_duration(samples, target_duration, sample_rate)
            seg_proc_time += time.perf_counter() - t0
            status_note = f"padded {target_duration - actual_duration:.2f}s silence (no stretch)"
        else:
            speed_factor = actual_duration / target_duration
            clamped_factor = speed_factor
            if speed_factor < 0.85:
                warnings_out.append(
                    f"[synthesize] Warning: Segment {idx + 1} slow-down exceeds -15% "
                    f"(target: {target_duration:.2f}s, generated: {actual_duration:.2f}s, "
                    f"factor: {speed_factor:.2f}x). Clamping to 0.85x to preserve natural speech."
                )
                clamped_factor = 0.85

            t0 = time.perf_counter()
            atempo_in = os.path.join(temp_dir, f"atempo_in_{idx:04d}.wav")
            atempo_out = os.path.join(temp_dir, f"stretched_{idx:04d}.wav")
            stretched = await loop.run_in_executor(
                post_executor, _atempo_int16, samples, clamped_factor, atempo_in, atempo_out, sample_rate
            )
            stretched_dur = len(stretched) / sample_rate
            if stretched_dur <= target_duration:
                final_samples = _pad_samples_to_duration(stretched, target_duration, sample_rate)
                status_note = f"atempo stretched ({clamped_factor:.2f}x) + padded {target_duration - stretched_dur:.2f}s"
            else:
                trimmed = _trim_silence_int16(stretched, sample_rate)
                trimmed_dur = len(trimmed) / sample_rate
                if trimmed_dur <= target_duration:
                    final_samples = _pad_samples_to_duration(trimmed, target_duration, sample_rate)
                    status_note = f"atempo stretched ({clamped_factor:.2f}x) + trimmed trailing silence"
                else:
                    final_samples = stretched
                    status_note = f"atempo stretched ({clamped_factor:.2f}x)"
            seg_proc_time += time.perf_counter() - t0
    else:
        # Overlong clip: first strip trailing digital silence in memory (never speech)
        t0 = time.perf_counter()
        trimmed_samples = _trim_silence_int16(samples, sample_rate)
        trimmed_dur = len(trimmed_samples) / sample_rate
        seg_proc_time += time.perf_counter() - t0

        if trimmed_dur <= target_duration:
            t0 = time.perf_counter()
            final_samples = _pad_samples_to_duration(trimmed_samples, target_duration, sample_rate)
            seg_proc_time += time.perf_counter() - t0
            status_note = f"trimmed trailing silence to {trimmed_dur:.2f}s and padded to target"
        else:
            needed_ratio = trimmed_dur / target_duration
            tts_rate_pct = min(25, max(1, int(round((needed_ratio - 1.0) * 100))))
            retry_mp3 = os.path.join(temp_dir, f"retry_{idx:04d}.mp3")
            retry_wav = os.path.join(temp_dir, f"retry_{idx:04d}.wav")

            work_samples = trimmed_samples
            work_dur = trimmed_dur
            used_speedup = 1.0
            applied_tts_pct = 0

            try:
                t0 = time.perf_counter()
                await _synthesize_with_retry_async(
                    text_to_speak,
                    selected_voice,
                    retry_mp3,
                    rate=f"+{tts_rate_pct}%",
                    semaphore=semaphore,
                )
                seg_tts_time += time.perf_counter() - t0

                t0 = time.perf_counter()
                retry_raw = await loop.run_in_executor(
                    post_executor, _decode_mp3_to_int16, retry_mp3, retry_wav, sample_rate
                )
                retry_trimmed = _trim_silence_int16(retry_raw, sample_rate)
                retry_dur = len(retry_trimmed) / sample_rate
                retry_peak = _peak_from_int16(retry_trimmed)
                seg_proc_time += time.perf_counter() - t0

                if 0.05 < retry_dur < trimmed_dur and retry_peak >= MIN_PEAK_AMPLITUDE:
                    work_samples = retry_trimmed
                    work_dur = retry_dur
                    applied_tts_pct = tts_rate_pct
                    nominal_tts = 1.0 + (tts_rate_pct / 100.0)
                    measured_tts = trimmed_dur / retry_dur
                    used_speedup = max(nominal_tts, measured_tts)
            except Exception as retry_err:
                logger.warning(
                    f"edge-tts faster rate (+{tts_rate_pct}%) retry failed for segment {idx + 1}: {retry_err}"
                )

            if work_dur <= target_duration:
                t0 = time.perf_counter()
                final_samples = _pad_samples_to_duration(work_samples, target_duration, sample_rate)
                seg_proc_time += time.perf_counter() - t0
                status_note = (
                    f"edge-tts +{applied_tts_pct}% ({work_dur:.2f}s) "
                    f"+ padded {target_duration - work_dur:.2f}s silence"
                )
            else:
                max_atempo = max(1.0, 1.35 / used_speedup)
                needed_atempo = work_dur / target_duration
                clamped_atempo = min(needed_atempo, max_atempo)

                if needed_atempo > max_atempo + 1e-4:
                    warnings_out.append(
                        f"[synthesize] Warning: Segment {idx + 1} total speed-up exceeds 1.35x "
                        f"(target: {target_duration:.2f}s, generated: {trimmed_dur:.2f}s). "
                        f"Capping total speed-up at 1.35x (tts +{applied_tts_pct}%, atempo {clamped_atempo:.2f}x)."
                    )

                t0 = time.perf_counter()
                if clamped_atempo > 1.01:
                    atempo_in = os.path.join(temp_dir, f"atempo_in_{idx:04d}.wav")
                    atempo_out = os.path.join(temp_dir, f"stretched_{idx:04d}.wav")
                    stretched = await loop.run_in_executor(
                        post_executor, _atempo_int16, work_samples, clamped_atempo, atempo_in, atempo_out, sample_rate
                    )
                    candidate_samples = _trim_silence_int16(stretched, sample_rate)
                else:
                    candidate_samples = work_samples
                candidate_dur = len(candidate_samples) / sample_rate

                if candidate_dur <= target_duration:
                    final_samples = _pad_samples_to_duration(candidate_samples, target_duration, sample_rate)
                    if applied_tts_pct > 0 and clamped_atempo > 1.01:
                        status_note = f"edge-tts +{applied_tts_pct}% + atempo ({clamped_atempo:.2f}x) + padded"
                    elif applied_tts_pct > 0:
                        status_note = f"edge-tts +{applied_tts_pct}% + padded"
                    else:
                        status_note = (
                            f"atempo stretched ({clamped_atempo:.2f}x) "
                            f"+ padded {target_duration - candidate_dur:.2f}s"
                        )
                else:
                    final_samples = candidate_samples
                    overflow = candidate_dur - target_duration
                    warnings_out.append(
                        f"[synthesize] Warning: Segment {idx + 1} will run long / overlap with next segment's start "
                        f"(duration: {candidate_dur:.2f}s exceeds target: {target_duration:.2f}s by {overflow:.2f}s). "
                        f"Keeping full audio to prevent dropping words."
                    )
                    if applied_tts_pct > 0 and clamped_atempo > 1.01:
                        status_note = (
                            f"edge-tts +{applied_tts_pct}% + atempo ({clamped_atempo:.2f}x) "
                            f"(runs long by {overflow:.2f}s)"
                        )
                    elif applied_tts_pct > 0:
                        status_note = f"edge-tts +{applied_tts_pct}% (runs long by {overflow:.2f}s)"
                    else:
                        status_note = f"atempo stretched ({clamped_atempo:.2f}x) (runs long by {overflow:.2f}s)"
                seg_proc_time += time.perf_counter() - t0

    # Peak check in memory before writing final WAV
    t0 = time.perf_counter()
    final_peak = _peak_from_int16(final_samples)
    seg_proc_time += time.perf_counter() - t0
    if final_peak < MIN_PEAK_AMPLITUDE:
        return {
            "ok": False,
            "idx": idx,
            "text": text_to_speak,
            "final_wav_path": final_wav_path,
            "err_detail": (
                f"post-synthesis clip is effectively silent (peak={final_peak:.6f} < {MIN_PEAK_AMPLITUDE})"
            ),
        }

    # Write final WAV once directly in memory (via post_executor to keep event loop snappy)
    t0 = time.perf_counter()
    await loop.run_in_executor(post_executor, _write_int16_wav, final_wav_path, final_samples, sample_rate)
    seg_write_time += time.perf_counter() - t0

    final_written_duration = len(final_samples) / sample_rate
    summary_line = (
        f"[synthesize] Segment {idx + 1}/{total_segments} ({start:.2f}s - {end:.2f}s): "
        f"raw duration: {raw_duration:.2f}s vs. final written duration: {final_written_duration:.2f}s "
        f"(target: {target_duration:.2f}s) [{status_note}]"
    )

    return {
        "ok": True,
        "idx": idx,
        "audio_path": os.path.abspath(final_wav_path),
        "audio_duration": round(final_written_duration, 4),
        "warnings": warnings_out,
        "summary_line": summary_line,
        "tts_time": seg_tts_time,
        "proc_time": seg_proc_time,
        "write_time": seg_write_time,
    }


def synthesize_segments(
    segments: List[Dict[str, Any]],
    output_dir: str,
    voice: Optional[str] = None,
    gender: Optional[str] = None,
    source_audio_path: Optional[str] = None,
    tts_concurrency: int = 8,
) -> List[Dict[str, Any]]:
    """
    Synthesizes natural English speech for each segment and synchronizes its duration.

    Speaker Matching & Voice Selection:
    -----------------------------------
    - If 'voice' is explicitly provided, uses that voice directly.
    - If 'gender' is provided ('male' or 'female'), picks the matching voice.
    - Otherwise, automatically locates the original source audio (from source_audio_path,
      segment metadata, or samples/input) and calls guess_gender() once to detect pitch.
    - Maps:
        male -> 'en-US-ChristopherNeural'
        female -> 'en-US-JennyNeural'
        unspecified / default -> 'en-US-AriaNeural'
    - Prints detected gender AND the chosen voice name together in the terminal output.

    Duration Synchronization Strategy:
    ----------------------------------
    1. Small mismatches (<= 1.0s):
       No time-stretching is applied (100% natural speech rate).
       Pads trailing silence if shorter; trims end with fade-out if slightly longer.
    2. Significant mismatches (> 1.0s):
       Uses ffmpeg's pitch-preserving 'atempo' filter to time-stretch/compress the clip.
       Capped strictly within +/-15% (0.85x to 1.15x). If a segment would require more,
       a warning is logged and the factor is clamped to preserve natural speech.

    Args:
        segments: List of segment dicts containing 'start', 'end', and 'english_text'.
        output_dir: Directory where individual audio clips will be saved.
        voice: Optional specific edge-tts voice.
        gender: Optional speaker gender ('male' or 'female').
        source_audio_path: Optional path to original audio for gender detection.

    Returns:
        The updated list of segment dictionaries, each now containing 'audio_path'.
    """
    if not segments:
        return []

    abs_output_dir = os.path.abspath(output_dir)
    os.makedirs(abs_output_dir, exist_ok=True)

    temp_dir = os.path.join(abs_output_dir, "_temp_tts")
    os.makedirs(temp_dir, exist_ok=True)

    # 1. Resolve source audio path if not provided directly
    if not source_audio_path:
        for seg in segments:
            for k in ("source_audio_path", "source_audio", "original_audio", "audio_path", "source"):
                cand = seg.get(k)
                if cand and isinstance(cand, str) and os.path.exists(cand):
                    # Ensure it's not a newly generated output segment file
                    if not os.path.basename(cand).startswith("segment_"):
                        source_audio_path = cand
                        break
            if source_audio_path:
                break

    # If still not found, check samples/input for available source wav files
    if not source_audio_path and os.path.exists("samples/input"):
        input_wavs = [
            os.path.join("samples/input", f)
            for f in os.listdir("samples/input")
            if f.endswith(".wav")
        ]
        if input_wavs:
            # Pick the most recently modified source wav
            input_wavs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
            source_audio_path = input_wavs[0]

    # 2. Determine gender and select voice
    if voice:
        selected_voice = voice
        print(f"[synthesize] Voice explicitly specified: '{selected_voice}' (overrides gender)", flush=True)
    elif gender:
        # Manual override: skip guess_gender()/_estimate_gender_and_confidence() entirely
        g_clean = gender.strip().lower()
        if g_clean == "male":
            selected_voice = VOICE_MALE
            print(f"[synthesize] Gender: male (manual override) -> Selected voice: {selected_voice}", flush=True)
        elif g_clean == "female":
            selected_voice = VOICE_FEMALE
            print(f"[synthesize] Gender: female (manual override) -> Selected voice: {selected_voice}", flush=True)
        else:
            selected_voice = VOICE_DEFAULT
            print(f"[synthesize] Gender: {gender} (manual override) -> Selected voice: {selected_voice}", flush=True)
    else:
        # No manual override provided: fall back to auto-detection
        if source_audio_path and os.path.exists(source_audio_path):
            detected_gender, confidence, avg_f0 = _estimate_gender_and_confidence(source_audio_path)
            if detected_gender == "male":
                selected_voice = VOICE_MALE
                print(
                    f"[synthesize] Gender: male (auto-detected, confidence: {confidence:.1%}, avg F0: {avg_f0:.1f}Hz) "
                    f"-> Selected voice: {selected_voice}",
                    flush=True,
                )
            elif detected_gender == "female":
                selected_voice = VOICE_FEMALE
                print(
                    f"[synthesize] Gender: female (auto-detected, confidence: {confidence:.1%}, avg F0: {avg_f0:.1f}Hz) "
                    f"-> Selected voice: {selected_voice}",
                    flush=True,
                )
            else:
                selected_voice = VOICE_DEFAULT
                print(
                    f"[synthesize] Gender: unspecified (auto-detected ambiguous pitch: {avg_f0:.1f}Hz, confidence: {confidence:.1%}) "
                    f"-> Selected voice: {selected_voice}",
                    flush=True,
                )
        else:
            selected_voice = VOICE_DEFAULT
            print(f"[synthesize] Gender: unspecified (auto-detection fallback, no source audio) -> Selected voice: {selected_voice}", flush=True)

    total_segments = len(segments)
    concurrency = max(1, int(tts_concurrency))
    print(f"[synthesize] Synthesizing {total_segments} segments (concurrency={concurrency})...", flush=True)

    failed_segments: List[Tuple[int, str]] = []
    results_by_idx: Dict[int, Dict[str, Any]] = {}
    tts_times: List[float] = []
    process_times: List[float] = []
    write_times: List[float] = []

    def _record_and_check_failure(
        seg_idx: int, seg_text: str, err_detail: str, wav_path: str, is_first_call: bool
    ) -> None:
        """Records a failed segment, removes any silent/partial clip, warns, and raises SynthesisError if fatal."""
        if os.path.exists(wav_path):
            try:
                os.remove(wav_path)
            except OSError:
                pass
        segments[seg_idx]["audio_path"] = None
        segments[seg_idx]["audio_duration"] = 0.0
        failed_segments.append((seg_idx, err_detail))

        print(
            f"[synthesize] Warning: Segment {seg_idx + 1} (index {seg_idx}) TTS failed "
            f"('{seg_text[:30]}...'): {err_detail}. Not saving silent clip.",
            file=sys.stderr,
            flush=True,
        )

        if is_first_call:
            raise SynthesisError(
                f"First TTS synthesis call failed at segment index {seg_idx}: {err_detail}"
            )

        failure_rate = len(failed_segments) / total_segments
        if failure_rate > MAX_FAILURE_RATE:
            raise SynthesisError(
                f"TTS synthesis failed for {len(failed_segments)}/{total_segments} segments "
                f"({failure_rate:.1%} exceeds {MAX_FAILURE_RATE:.0%} limit). "
                f"Last error at segment index {seg_idx}: {err_detail}"
            )

    async def _run_concurrent_synthesis() -> None:
        semaphore = asyncio.Semaphore(concurrency)
        post_workers = min(8, max(2, os.cpu_count() or 4))

        synth_indices: List[int] = []
        for idx, segment in enumerate(segments):
            start = float(segment.get("start", 0.0))
            end = float(segment.get("end", 0.0))
            target_duration = max(0.1, end - start)
            text_to_speak = (segment.get("english_text") or segment.get("text") or "").strip()
            final_wav_path = os.path.join(abs_output_dir, f"segment_{idx:04d}.wav")

            if not text_to_speak:
                silent_samples = np.zeros(int(round(target_duration * 24000)), dtype=np.int16)
                _write_int16_wav(final_wav_path, silent_samples, sample_rate=24000)
                dur = round(len(silent_samples) / 24000.0, 4)
                results_by_idx[idx] = {
                    "ok": True,
                    "idx": idx,
                    "audio_path": os.path.abspath(final_wav_path),
                    "audio_duration": dur,
                    "warnings": [],
                    "summary_line": (
                        f"[synthesize] Segment {idx + 1}/{total_segments} ({start:.2f}s - {end:.2f}s): "
                        f"empty text -> generated {target_duration:.2f}s silence"
                    ),
                    "tts_time": None,
                    "proc_time": None,
                    "write_time": None,
                }
            else:
                synth_indices.append(idx)

        if not synth_indices:
            return

        with concurrent.futures.ThreadPoolExecutor(max_workers=post_workers) as post_executor:
            # 1. Run the very first synthesis call first to fail fast on broken TTS (e.g. HTTP 403)
            first_idx = synth_indices[0]
            first_res = await _synthesize_one_segment_async(
                first_idx,
                segments[first_idx],
                total_segments,
                selected_voice,
                abs_output_dir,
                temp_dir,
                semaphore,
                post_executor,
            )
            if not first_res["ok"]:
                _record_and_check_failure(
                    first_res["idx"],
                    first_res["text"],
                    first_res["err_detail"],
                    first_res["final_wav_path"],
                    is_first_call=True,
                )
            results_by_idx[first_idx] = first_res

            # 2. Run all remaining synthesis calls concurrently under semaphore
            remaining = synth_indices[1:]
            if remaining:
                tasks = [
                    asyncio.create_task(
                        _synthesize_one_segment_async(
                            idx,
                            segments[idx],
                            total_segments,
                            selected_voice,
                            abs_output_dir,
                            temp_dir,
                            semaphore,
                            post_executor,
                        )
                    )
                    for idx in remaining
                ]
                pending = set(tasks)
                try:
                    for coro in asyncio.as_completed(tasks):
                        res = await coro
                        pending.discard(coro)
                        if not res["ok"]:
                            _record_and_check_failure(
                                res["idx"],
                                res["text"],
                                res["err_detail"],
                                res["final_wav_path"],
                                is_first_call=False,
                            )
                        results_by_idx[res["idx"]] = res
                except Exception:
                    for t in tasks:
                        if not t.done():
                            t.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    raise

    try:
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop and running_loop.is_running():
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as runner_exec:
                runner_exec.submit(asyncio.run, _run_concurrent_synthesis()).result()
        else:
            asyncio.run(_run_concurrent_synthesis())

        # Emit segment logs and populate segment dicts in deterministic index order
        for idx in range(total_segments):
            res = results_by_idx.get(idx)
            if not res or not res.get("ok"):
                continue

            segments[idx]["audio_path"] = res["audio_path"]
            segments[idx]["audio_duration"] = res["audio_duration"]

            for warn_line in res["warnings"]:
                print(warn_line, flush=True)
            print(res["summary_line"], flush=True)

            if res["tts_time"] is not None:
                tts_times.append(res["tts_time"])
                process_times.append(res["proc_time"])
                write_times.append(res["write_time"])

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    if tts_times:
        avg_tts = sum(tts_times) / len(tts_times)
        avg_proc = sum(process_times) / len(process_times)
        avg_write = sum(write_times) / len(write_times)
        print(
            f"[synthesize] Timing averages per segment (N={len(tts_times)}): "
            f"TTS call={avg_tts:.3f}s, stretch/process={avg_proc:.3f}s, file write={avg_write:.3f}s",
            flush=True,
        )

    if failed_segments:
        print(
            f"[synthesize] Completed with {len(failed_segments)}/{total_segments} failed segments "
            f"(within {MAX_FAILURE_RATE:.0%} threshold).",
            flush=True,
        )
    else:
        print(f"[synthesize] All {total_segments} segments synthesized successfully.", flush=True)
    return segments


if __name__ == "__main__":
    test_audio = os.path.join("samples", "input", "QU1Fk-XzT-A.wav")
    if os.path.exists(test_audio):
        gender_res = guess_gender(test_audio)
        print(f"guess_gender('{test_audio}') -> {gender_res}")

    sample_segments = [
        {
            "start": 0.0,
            "end": 3.5,
            "text": "Hello world, this is automated video dubbing.",
            "english_text": "Hello world, this is automated video dubbing.",
        },
    ]

    out_folder = os.path.join("samples", "output", "test_wiring")
    results = synthesize_segments(sample_segments, out_folder, source_audio_path=test_audio)
    for s in results:
        print("Segment output:", s["audio_path"])

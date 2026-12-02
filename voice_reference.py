"""
voice_reference.py - Clean single-speaker reference clip selector for XTTS-v2 voice cloning.

Selects an 8-12 second continuous speech window with high voiced ratio, strong speech
energy, and low non-speech energy/variance (minimal background music), avoiding the
first 60 seconds when intro music is present, and extracts a 24kHz mono WAV under
samples/output/test_run/reference/ without altering the original audio.
"""

import os
import subprocess
import wave
from typing import Any, Dict, List, Optional, Tuple

import librosa
import numpy as np


DEFAULT_REFERENCE_DIR = os.path.join("samples", "output", "test_run", "reference")


def _get_wav_duration(path: str) -> float:
    """Returns duration in seconds for a WAV file, falling back to librosa/ffmpeg."""
    try:
        with wave.open(path, "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate > 0:
                return float(frames / rate)
    except Exception:
        pass
    try:
        return float(librosa.get_duration(path=path))
    except Exception:
        return 0.0


def _cut_to_24k_mono_wav(
    src_audio_path: str,
    dst_wav_path: str,
    start: Optional[float] = None,
    duration: Optional[float] = None,
) -> str:
    """Cuts (or converts) audio to 24kHz mono 16-bit PCM WAV using ffmpeg without altering source."""
    os.makedirs(os.path.dirname(os.path.abspath(dst_wav_path)), exist_ok=True)
    cmd = ["ffmpeg", "-y"]
    if start is not None and start > 0.0:
        cmd.extend(["-ss", f"{start:.3f}"])
    cmd.extend(["-i", src_audio_path])
    if duration is not None and duration > 0.0:
        cmd.extend(["-t", f"{duration:.3f}"])
    cmd.extend([
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "24000",
        "-ac", "1",
        dst_wav_path,
    ])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return os.path.abspath(dst_wav_path)


def _build_candidate_windows(
    segments: List[Dict[str, Any]],
    total_dur: float,
    min_dur: float = 8.0,
    max_dur: float = 12.0,
) -> List[Tuple[float, float, List[Tuple[float, float]]]]:
    """
    Builds candidate (win_start, win_end, speech_intervals_in_window) windows
    from transcribed segments, aiming for 8-12 seconds of continuous speech.
    """
    clean_segs: List[Tuple[float, float]] = []
    for seg in sorted(segments, key=lambda s: float(s.get("start", 0.0))):
        s0 = max(0.0, float(seg.get("start", 0.0)))
        s1 = min(total_dur, float(seg.get("end", s0)))
        if s1 - s0 >= 0.3:
            clean_segs.append((s0, s1))

    candidates: List[Tuple[float, float, List[Tuple[float, float]]]] = []

    for i in range(len(clean_segs)):
        w_start = clean_segs[i][0]
        # Single long segment > max_dur: take an 8-12s slice from inside it
        if clean_segs[i][1] - w_start > max_dur:
            sub_end = w_start + 10.0
            candidates.append((w_start, sub_end, [(w_start, sub_end)]))
            if clean_segs[i][1] - w_start >= 16.0:
                mid_start = w_start + (clean_segs[i][1] - w_start - 10.0) / 2.0
                candidates.append((mid_start, mid_start + 10.0, [(mid_start, mid_start + 10.0)]))
            continue

        # Accumulate adjacent segments into 8-12s windows
        included: List[Tuple[float, float]] = [clean_segs[i]]
        for j in range(i + 1, len(clean_segs)):
            gap = clean_segs[j][0] - included[-1][1]
            # Avoid windows spanning huge silent/music gaps (> 2.5s)
            if gap > 2.5:
                break
            proposed_end = clean_segs[j][1]
            dur = proposed_end - w_start
            if dur > max_dur:
                # If adding full segment exceeds max_dur, see if clamping at max_dur helps
                if included[-1][1] - w_start >= min_dur:
                    break
                clamped_end = w_start + max_dur
                if clamped_end - clean_segs[j][0] >= 1.5:
                    included.append((clean_segs[j][0], clamped_end))
                    candidates.append((w_start, clamped_end, list(included)))
                break
            included.append(clean_segs[j])
            dur = included[-1][1] - w_start
            if min_dur <= dur <= max_dur:
                candidates.append((w_start, included[-1][1], list(included)))

    # Fallback for very short clips where no multi-segment window hits 8.0s
    if not candidates and clean_segs:
        best_single = max(clean_segs, key=lambda pair: pair[1] - pair[0])
        w_start, w_end = best_single
        if w_end - w_start > max_dur:
            w_end = w_start + max_dur
        candidates.append((w_start, w_end, [(w_start, w_end)]))

        # Also allow a combined span if total speech is spread closely
        if len(clean_segs) > 1:
            span_start = clean_segs[0][0]
            span_end = min(span_start + max_dur, clean_segs[-1][1])
            span_segs = [(a, min(b, span_end)) for a, b in clean_segs if a < span_end]
            if span_segs and (span_end - span_start) > (w_end - w_start):
                candidates.append((span_start, span_end, span_segs))

    # Deduplicate nearly identical windows
    deduped: List[Tuple[float, float, List[Tuple[float, float]]]] = []
    seen = set()
    for ws, we, ivs in candidates:
        key = (round(ws, 1), round(we, 1))
        if key not in seen:
            seen.add(key)
            deduped.append((ws, we, ivs))
    return deduped


def _first_60s_has_intro_or_music(
    y: np.ndarray,
    sr: int,
    segments: List[Dict[str, Any]],
) -> bool:
    """Checks whether the first 60 seconds contain significant non-speech energy (intro/music)."""
    limit_idx = min(len(y), int(60.0 * sr))
    if limit_idx <= sr * 5:
        return False

    non_speech_mask = np.ones(limit_idx, dtype=bool)
    for seg in segments:
        s0 = max(0, int(round(float(seg.get("start", 0.0)) * sr)))
        s1 = min(limit_idx, int(round(float(seg.get("end", 0.0)) * sr)))
        if s1 > s0:
            non_speech_mask[s0:s1] = False

    non_speech_samples = y[:limit_idx][non_speech_mask]
    speech_samples = y[:limit_idx][~non_speech_mask]
    if len(non_speech_samples) < sr * 2:
        return False

    bg_rms = float(np.sqrt(np.mean(non_speech_samples ** 2)))
    if len(speech_samples) < sr:
        return bg_rms > 0.01

    sp_rms = float(np.sqrt(np.mean(speech_samples ** 2))) + 1e-6
    return bg_rms > 0.015 or (bg_rms / sp_rms) > 0.22


def _quick_energy_score(
    y: np.ndarray,
    sr: int,
    w_start: float,
    w_end: float,
    speech_intervals: List[Tuple[float, float]],
    all_segments: List[Dict[str, Any]],
) -> Tuple[float, Dict[str, float]]:
    """
    Fast numpy pre-scoring for a candidate window:
    rewards speech energy, speech density, and low energy & low variance outside speech.
    """
    i0 = max(0, int(round(w_start * sr)))
    i1 = min(len(y), int(round(w_end * sr)))
    if i1 <= i0:
        return -1.0, {}

    win_dur = (i1 - i0) / sr
    # Build speech mask inside [w_start, w_end] and +/- 2s context outside speech
    ctx_start = max(0.0, w_start - 2.0)
    ctx_end = min(len(y) / sr, w_end + 2.0)
    c0 = int(round(ctx_start * sr))
    c1 = int(round(ctx_end * sr))

    ctx_speech_mask = np.zeros(c1 - c0, dtype=bool)
    for seg in all_segments:
        s0 = max(c0, int(round(float(seg.get("start", 0.0)) * sr))) - c0
        s1 = min(c1, int(round(float(seg.get("end", 0.0)) * sr))) - c0
        if s1 > s0:
            ctx_speech_mask[s0:s1] = True

    sp_chunks = []
    speech_time = 0.0
    for a, b in speech_intervals:
        sa = max(0, int(round(a * sr)))
        sb = min(len(y), int(round(b * sr)))
        if sb > sa:
            sp_chunks.append(y[sa:sb])
            speech_time += (sb - sa) / sr

    if not sp_chunks or speech_time <= 0.5:
        return -1.0, {}

    speech_audio = np.concatenate(sp_chunks)
    speech_rms = float(np.sqrt(np.mean(speech_audio ** 2)))
    speech_density = min(1.0, speech_time / max(0.1, win_dur))

    # Non-speech samples around/within window
    bg_samples = y[c0:c1][~ctx_speech_mask]
    if len(bg_samples) >= int(0.3 * sr):
        # Compute frame-level RMS (25ms frames) outside speech to check energy & variance
        frame_len = max(1, int(0.025 * sr))
        n_frames = len(bg_samples) // frame_len
        if n_frames >= 2:
            frames = bg_samples[: n_frames * frame_len].reshape(n_frames, frame_len)
            frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
            bg_rms = float(np.mean(frame_rms))
            bg_var = float(np.var(frame_rms))
        else:
            bg_rms = float(np.sqrt(np.mean(bg_samples ** 2)))
            bg_var = 0.0
    else:
        bg_rms = 0.002
        bg_var = 0.0

    snr_linear = speech_rms / (bg_rms + 1e-5)
    snr_score = min(1.0, np.log1p(snr_linear) / np.log1p(25.0))
    energy_score = min(1.0, speech_rms / 0.08)
    low_bg_score = max(0.0, 1.0 - min(1.0, bg_rms / 0.04))
    low_var_score = max(0.0, 1.0 - min(1.0, bg_var / 0.0005))
    dur_score = max(0.0, 1.0 - abs(win_dur - 10.0) / 4.0)

    quick_score = (
        0.30 * snr_score
        + 0.25 * speech_density
        + 0.20 * energy_score
        + 0.15 * low_bg_score
        + 0.10 * low_var_score
        + 0.05 * dur_score
    )
    metrics = {
        "speech_rms": speech_rms,
        "bg_rms": bg_rms,
        "bg_var": bg_var,
        "snr_score": snr_score,
        "energy_score": energy_score,
        "low_bg_score": low_bg_score,
        "low_var_score": low_var_score,
        "dur_score": dur_score,
        "speech_density": speech_density,
    }
    return float(quick_score), metrics


def _pyin_quality_score(
    y: np.ndarray,
    sr: int,
    speech_intervals: List[Tuple[float, float]],
) -> Tuple[float, float]:
    """
    Runs librosa.pyin on the window's speech audio to measure voiced ratio and
    pitch stability (single-speaker indicator).
    """
    sp_chunks = []
    for a, b in speech_intervals:
        sa = max(0, int(round(a * sr)))
        sb = min(len(y), int(round(b * sr)))
        if sb > sa:
            sp_chunks.append(y[sa:sb])

    if not sp_chunks:
        return 0.0, 0.0

    speech_audio = np.concatenate(sp_chunks)
    try:
        f0, voiced_flag, _ = librosa.pyin(
            speech_audio,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=sr,
        )
        valid_mask = voiced_flag & ~np.isnan(f0)
        voiced_ratio = float(np.mean(valid_mask)) if len(valid_mask) > 0 else 0.0
        voiced_f0 = f0[valid_mask]
        if len(voiced_f0) >= 8:
            # Penalize wide pitch jumps typical of multi-speaker overlap or music
            q75, q25 = np.percentile(voiced_f0, [75, 25])
            iqr_hz = float(q75 - q25)
            stability_score = max(0.0, 1.0 - min(1.0, iqr_hz / 90.0))
        else:
            stability_score = 0.3
        return voiced_ratio, stability_score
    except Exception:
        return 0.0, 0.0


def select_reference_clip(
    audio_path: Optional[str],
    segments: List[Dict[str, Any]],
    output_dir: str = DEFAULT_REFERENCE_DIR,
    override_clip: Optional[str] = None,
    min_dur: float = 8.0,
    max_dur: float = 12.0,
) -> Tuple[str, float, float]:
    """
    Selects and extracts an 8-12s clean speech reference WAV (24kHz mono) for XTTS-v2.

    Args:
        audio_path: Path to the original extracted audio track (read-only).
        segments: Transcribed segment dicts with 'start' and 'end'.
        output_dir: Destination folder for extracted reference clip
                    (defaults to samples/output/test_run/reference/).
        override_clip: Optional user-provided clip path (--reference-clip).
        min_dur: Minimum preferred reference window duration in seconds (8.0).
        max_dur: Maximum preferred reference window duration in seconds (12.0).

    Returns:
        Tuple of (reference_wav_path, start_time, end_time).
    """
    ref_dir = os.path.abspath(output_dir or DEFAULT_REFERENCE_DIR)
    os.makedirs(ref_dir, exist_ok=True)

    # Manual override path (--reference-clip)
    if override_clip:
        if not os.path.exists(override_clip) or os.path.getsize(override_clip) == 0:
            raise FileNotFoundError(f"Reference clip not found or empty: {override_clip}")
        stem = os.path.splitext(os.path.basename(override_clip))[0]
        out_wav = os.path.join(ref_dir, f"ref_custom_{stem}.wav")
        ref_path = _cut_to_24k_mono_wav(override_clip, out_wav)
        dur = _get_wav_duration(ref_path)
        print(
            f"[voice_ref] Using manual reference clip override: 0.00s - {dur:.2f}s "
            f"(duration: {dur:.2f}s) -> '{ref_path}'",
            flush=True,
        )
        return ref_path, 0.0, dur

    if not audio_path or not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
        raise FileNotFoundError(f"Source audio not found or empty for reference extraction: {audio_path}")

    sr = 16000
    y, sr = librosa.load(audio_path, sr=sr, mono=True)
    total_dur = len(y) / sr
    if total_dur <= 0.5:
        raise ValueError(f"Source audio is too short ({total_dur:.2f}s) for reference extraction.")

    candidates = _build_candidate_windows(segments, total_dur, min_dur=min_dur, max_dur=max_dur)
    if not candidates:
        # Fallback if no segments exist: pick up to 10s from middle of audio
        c_start = 60.0 if total_dur > 75.0 else 0.0
        c_end = min(total_dur, c_start + 10.0)
        candidates = [(c_start, c_end, [(c_start, c_end)])]

    # Avoid first 60s if video is long enough and first 60s contains intro/music
    later_candidates = [c for c in candidates if c[0] >= 60.0]
    avoid_first_60 = total_dur > 75.0 and len(later_candidates) > 0 and _first_60s_has_intro_or_music(y, sr, segments)
    eval_pool = later_candidates if avoid_first_60 else candidates

    # Fast pre-scoring across all candidate windows
    pre_scored: List[Tuple[float, float, float, List[Tuple[float, float]], Dict[str, float]]] = []
    for ws, we, ivs in eval_pool:
        q_score, metrics = _quick_energy_score(y, sr, ws, we, ivs, segments)
        if q_score >= 0.0:
            # Mild preference against first 60s even if intro wasn't obvious when >75s
            if total_dur > 75.0 and ws < 60.0 and later_candidates:
                q_score *= 0.85
            pre_scored.append((q_score, ws, we, ivs, metrics))

    pre_scored.sort(key=lambda item: item[0], reverse=True)
    top_candidates = pre_scored[:15]

    best_score = -1.0
    best_window = (candidates[0][0], candidates[0][1])

    for q_score, ws, we, ivs, metrics in top_candidates:
        voiced_ratio, pitch_stability = _pyin_quality_score(y, sr, ivs)
        final_score = (
            0.35 * voiced_ratio
            + 0.25 * metrics["snr_score"]
            + 0.15 * metrics["energy_score"]
            + 0.10 * metrics["low_var_score"]
            + 0.10 * pitch_stability
            + 0.05 * metrics["dur_score"]
        )
        if total_dur > 75.0 and ws < 60.0 and later_candidates:
            final_score *= 0.85

        if final_score > best_score:
            best_score = final_score
            best_window = (ws, we)

    best_start, best_end = best_window
    src_stem = os.path.splitext(os.path.basename(audio_path))[0]
    out_wav = os.path.join(ref_dir, f"ref_{src_stem}.wav")
    ref_path = _cut_to_24k_mono_wav(
        audio_path,
        out_wav,
        start=best_start,
        duration=max(0.5, best_end - best_start),
    )
    actual_dur = _get_wav_duration(ref_path)

    print(
        f"[voice_ref] Selected clean reference clip: {best_start:.2f}s - {best_end:.2f}s "
        f"(duration: {actual_dur:.2f}s, score: {max(0.0, best_score):.3f}) -> '{ref_path}'",
        flush=True,
    )
    return ref_path, best_start, best_end

"""
remixer.py - Video audio replacement and remuxing module for automatedub.

Stitches all synthesized audio segments into a continuous, time-aligned audio track
(filling pauses and gaps with silence), then replaces the original audio track in the video
without re-encoding the video stream (-c:v copy).
"""

import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def _parse_time_value(val: Any) -> float:
    """Safely converts a timestamp value (float, int, or string) to a float in seconds."""
    if val is None:
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        cleaned = val.strip().rstrip("s").strip()
        try:
            return float(cleaned)
        except ValueError:
            return 0.0
    return 0.0


class RemixError(Exception):
    """Exception raised when audio stitching or video remuxing fails."""
    pass


class BackgroundMixError(RemixError):
    """Exception raised when background mixing fails validation or ffmpeg execution."""
    pass


def _measure_audio_peak_and_duration(media_path: str) -> Tuple[float, float, float]:
    """
    Measures decoded audio peak amplitude (linear 0..1), peak dB, and audio duration (s)
    using ffmpeg volumedetect (with -vn so video is not decoded).
    """
    cmd = ["ffmpeg", "-i", media_path, "-vn", "-af", "volumedetect", "-f", "null", "-"]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    stderr_text = proc.stderr or ""
    max_vol_db = -120.0
    peak_linear = 0.0
    m_vol = re.search(r"max_volume:\s*([-\d.]+|-inf)\s*dB", stderr_text)
    if m_vol:
        val_str = m_vol.group(1)
        if val_str != "-inf":
            try:
                max_vol_db = float(val_str)
                peak_linear = float(10.0 ** (max_vol_db / 20.0))
            except ValueError:
                pass

    audio_dur = 0.0
    time_matches = re.findall(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)", stderr_text)
    if time_matches:
        h, m, s = time_matches[-1]
        audio_dur = float(h) * 3600.0 + float(m) * 60.0 + float(s)
    if audio_dur <= 0.0:
        audio_dur = get_video_duration(media_path)

    return peak_linear, max_vol_db, audio_dur


def get_video_duration(video_path: str) -> float:
    """
    Extracts the duration of a video file in seconds using ffmpeg.

    Args:
        video_path: Path to the video file.

    Returns:
        Duration in seconds (float). Returns 0.0 if duration cannot be detected.
    """
    if not os.path.exists(video_path):
        return 0.0

    cmd = ["ffmpeg", "-i", video_path]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )

    for line in proc.stderr.splitlines():
        if "Duration:" in line:
            try:
                part = line.split("Duration:")[1].split(",")[0].strip()
                h, m, s = part.split(":")
                return float(h) * 3600 + float(m) * 60 + float(s)
            except Exception:
                pass
    return 0.0


def _read_wav_samples(audio_path: str, target_sr: int = 24000) -> np.ndarray:
    """
    Reads audio from a WAV file as a 1D float32 numpy array.
    If sample rate or channels mismatch target_sr or mono, resamples via ffmpeg.
    """
    if not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
        return np.array([], dtype=np.float32)

    needs_conversion = False
    try:
        with wave.open(audio_path, "rb") as wf:
            channels = wf.getnchannels()
            sample_rate = wf.getframerate()
            sampwidth = wf.getsampwidth()
            n_frames = wf.getnframes()
            if channels != 1 or sample_rate != target_sr or sampwidth != 2:
                needs_conversion = True
            else:
                raw_bytes = wf.readframes(n_frames)
                return np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32)
    except Exception:
        needs_conversion = True

    if needs_conversion:
        # Convert to mono 16-bit PCM target_sr via ffmpeg pipe
        try:
            cmd = [
                "ffmpeg",
                "-i",
                audio_path,
                "-f",
                "s16le",
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(target_sr),
                "-ac",
                "1",
                "-",
            ]
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32)
        except Exception:
            return np.array([], dtype=np.float32)

    return np.array([], dtype=np.float32)


def _trim_trailing_silence_samples(
    samples: np.ndarray,
    sample_rate: int,
    threshold: float = 150.0,
) -> np.ndarray:
    """Trims trailing digital silence from a float32 sample array, preserving a 50ms tail."""
    if len(samples) == 0:
        return samples
    active_indices = np.where(np.abs(samples) > threshold)[0]
    if len(active_indices) == 0:
        return samples
    last_active_idx = int(active_indices[-1])
    pad_samples = int(round(0.05 * sample_rate))
    keep_samples = min(len(samples), last_active_idx + 1 + pad_samples)
    if keep_samples < len(samples) - pad_samples:
        return samples[:keep_samples]
    return samples


def _atempo_samples(samples: np.ndarray, sample_rate: int, factor: float) -> np.ndarray:
    """Applies pitch-preserving ffmpeg atempo speed-up to a float32 sample array."""
    if len(samples) == 0 or factor <= 1.001:
        return samples

    temp_dir = tempfile.mkdtemp(prefix="remix_atempo_")
    in_wav = os.path.join(temp_dir, "in.wav")
    out_wav = os.path.join(temp_dir, "out.wav")
    try:
        int16_in = np.clip(samples, -32768.0, 32767.0).astype(np.int16)
        with wave.open(in_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(int16_in.tobytes())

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
                str(sample_rate),
                "-ac",
                "1",
                out_wav,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        sped = _read_wav_samples(out_wav, target_sr=sample_rate)
        return _trim_trailing_silence_samples(sped, sample_rate)
    except Exception:
        return samples
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def stitch_audio_segments(
    segments: List[Dict[str, Any]],
    target_duration: float,
    sample_rate: int = 24000,
    return_stats: bool = False,
) -> Any:
    """
    Stitches individual segment audio clips into a single continuous audio track.

    Guarantees that:
    - Each segment's synthesized audio is placed at its own segment["start"] timestamp on the
      output timeline when there is no overlap, with silence filling any gaps.
    - If a clip would run past the next segment's start, the next segment is delayed just
      enough to begin after the previous clip ends plus an ~80ms gap (delay capped at 2.0s).
    - Delays do not accumulate: as soon as a later segment has enough natural gap, it returns
      to its own original start time.
    - If even the capped 2.0s delay cannot avoid an overlap, a pitch-preserving ffmpeg atempo
      speed-up (up to 1.15x) is applied to the clip without cutting any words.
    - Prints each segment's placement: "[remix] segment at {start}s placed at timeline position {actual_position}s".
    - Silence is strictly placed from 0:00 up to the first segment's start time (lead-in silence).
    - Silence is preserved in any gaps between consecutive segments.
    - Silence is padded after the last segment through to the end of target_duration.

    Args:
        segments: List of segment dicts with 'start', 'end', and 'audio_path'.
        target_duration: Total desired video duration in seconds.
        sample_rate: Audio sample rate (defaults to 24000Hz).
        return_stats: If True, returns a tuple of (audio_array, stats_dict).

    Returns:
        1D numpy array of int16 audio samples, or (audio_array, stats_dict) if return_stats=True.
    """
    max_seg_end = 0.0
    for s in segments:
        s_start = max(0.0, _parse_time_value(s.get("start", 0.0)))
        s_end = max(s_start, _parse_time_value(s.get("end", s_start)))
        if s_end > max_seg_end:
            max_seg_end = s_end

    effective_duration = max(float(target_duration), max_seg_end)
    total_samples = max(1, int(round(effective_duration * sample_rate)))
    buffer = np.zeros(total_samples, dtype=np.float32)
    active_mask = np.zeros(total_samples, dtype=bool)

    # Sort segments chronologically by start time
    sorted_segments = sorted(segments, key=lambda s: _parse_time_value(s.get("start", 0.0)))

    gap_seconds = 0.08
    max_delay_seconds = 2.0
    max_extra_speedup = 1.15

    clips_shifted = 0
    largest_shift = 0.0
    clips_sped_up = 0
    unresolved_overlaps = 0

    scheduled_start: Optional[float] = None
    total_clips = len(sorted_segments)
    last_progress_pct = 0

    for idx, seg in enumerate(sorted_segments):
        raw_start = seg.get("start", 0.0)
        orig_start = max(0.0, _parse_time_value(raw_start))

        placed_start = orig_start if scheduled_start is None else scheduled_start
        shift = max(0.0, placed_start - orig_start)
        if shift > 1e-3:
            clips_shifted += 1
            if shift > largest_shift:
                largest_shift = shift

        start_idx = int(round(placed_start * sample_rate))
        if start_idx >= total_samples:
            seg["placed_start"] = round(placed_start, 4)
            seg["placed_end"] = round(placed_start, 4)
            continue

        actual_position = start_idx / sample_rate

        # Determine display strings to preserve formatting (e.g. 8.0, 25.0, 0.53)
        if isinstance(raw_start, (int, float)):
            start_display = raw_start
            actual_display = raw_start if abs(float(raw_start) - actual_position) < 1e-6 else round(actual_position, 3)
        elif isinstance(raw_start, str):
            clean_str = raw_start.strip().rstrip("s").strip()
            start_display = clean_str
            actual_display = clean_str if abs(float(orig_start) - actual_position) < 1e-6 else round(actual_position, 3)
        else:
            start_display = round(orig_start, 3)
            actual_display = round(actual_position, 3)

        print(
            f"[remix] segment at {start_display}s placed at timeline position {actual_display}s",
            flush=True,
        )

        audio_path = seg.get("audio_path")
        clip = _read_wav_samples(audio_path, target_sr=sample_rate) if audio_path else np.array([], dtype=np.float32)
        clip_dur = len(clip) / sample_rate if len(clip) > 0 else 0.0

        # Check and resolve overlap against the next segment's start
        if idx < len(sorted_segments) - 1:
            next_seg = sorted_segments[idx + 1]
            raw_next_start = next_seg.get("start", 0.0)
            next_orig_start = max(0.0, _parse_time_value(raw_next_start))

            if len(clip) > 0 and (actual_position + clip_dur) > (next_orig_start + 1e-3):
                # Strip trailing digital silence first so silence padding doesn't cause false shifts
                clip = _trim_trailing_silence_samples(clip, sample_rate)
                clip_dur = len(clip) / sample_rate

            if len(clip) > 0 and (actual_position + clip_dur) > (next_orig_start + 1e-3):
                max_next_start = next_orig_start + max_delay_seconds
                max_allowed_end = max_next_start - gap_seconds

                # If even the capped 2.0s delay cannot avoid a clash (or keep the 80ms gap), apply extra speed-up
                if (actual_position + clip_dur) > (max_allowed_end + 1e-3):
                    avail = max_allowed_end - actual_position
                    if avail > 0.1:
                        extra_factor = min(max_extra_speedup, clip_dur / avail)
                    else:
                        extra_factor = max_extra_speedup

                    if extra_factor > 1.005:
                        sped_clip = _atempo_samples(clip, sample_rate, extra_factor)
                        if len(sped_clip) > 0 and len(sped_clip) < len(clip):
                            clip = sped_clip
                            clip_dur = len(clip) / sample_rate
                            clips_sped_up += 1

                placed_end = actual_position + clip_dur
                if placed_end > (next_orig_start + 1e-3):
                    desired_next_start = placed_end + gap_seconds
                    delay = min(max_delay_seconds, desired_next_start - next_orig_start)
                    scheduled_start = next_orig_start + delay

                    if placed_end > (scheduled_start + 1e-3):
                        unresolved_overlaps += 1
                        next_display = (
                            raw_next_start
                            if isinstance(raw_next_start, (int, float))
                            else raw_next_start.strip().rstrip("s")
                            if isinstance(raw_next_start, str)
                            else round(next_orig_start, 3)
                        )
                        warn_msg = (
                            f"[remix] Warning: segment at {start_display}s ends at {placed_end:.2f}s "
                            f"and still overlaps next segment at {next_display}s (delayed to {scheduled_start:.2f}s)"
                        )
                        print(warn_msg, flush=True)
                else:
                    scheduled_start = next_orig_start
            else:
                # Natural gap is sufficient; next segment returns to its original start time
                scheduled_start = next_orig_start

        placed_end = actual_position + clip_dur
        seg["placed_start"] = round(actual_position, 4)
        seg["placed_end"] = round(placed_end, 4)

        if len(clip) > 0:
            end_idx = min(total_samples, start_idx + len(clip))
            valid_clip_len = end_idx - start_idx

            # Mix samples into the buffer and record active speech frames
            buffer[start_idx:end_idx] += clip[:valid_clip_len]
            active_mask[start_idx:end_idx] = True

        if total_clips > 0:
            pct_bucket = (int(((idx + 1) / total_clips) * 100) // 10) * 10
            if pct_bucket >= 10 and pct_bucket > last_progress_pct:
                last_progress_pct = pct_bucket
                print(
                    f"[remix] Stitching progress: {pct_bucket}% ({idx + 1}/{total_clips} clips)...",
                    flush=True,
                )

    # Clip to valid int16 audio bounds
    int16_audio = np.clip(buffer, -32768.0, 32767.0).astype(np.int16)

    if not return_stats:
        return int16_audio

    # Detailed timeline analysis for verification directly from the active speech mask
    active_speech_samples = int(np.sum(active_mask))
    total_speech_sec = active_speech_samples / sample_rate
    total_silence_sec = max(0.0, effective_duration - total_speech_sec)

    if active_speech_samples == 0:
        lead_in_sec = effective_duration
        gap_sec = 0.0
        lead_out_sec = 0.0
    else:
        first_speech_idx = int(np.argmax(active_mask))
        lead_in_sec = first_speech_idx / sample_rate

        last_speech_idx = total_samples - 1 - int(np.argmax(active_mask[::-1]))
        lead_out_sec = max(0.0, (total_samples - 1 - last_speech_idx) / sample_rate)

        # Gap silence is any silent sample between the first and last active speech frames
        gap_samples = int(np.sum(~active_mask[first_speech_idx : last_speech_idx + 1]))
        gap_sec = gap_samples / sample_rate

    stats = {
        "target_duration": effective_duration,
        "dubbed_speech": total_speech_sec,
        "total_silence": total_silence_sec,
        "lead_in_silence": lead_in_sec,
        "gap_silence": gap_sec,
        "lead_out_silence": lead_out_sec,
        "clips_shifted": clips_shifted,
        "largest_shift": largest_shift,
        "clips_sped_up": clips_sped_up,
        "unresolved_overlaps": unresolved_overlaps,
    }

    return int16_audio, stats


def remix(
    video_path: str,
    segments: List[Dict[str, Any]],
    output_path: str,
    background_path: Optional[str] = None,
) -> str:
    """
    Stitches all segment audio clips into one full-length audio track and replaces
    the original audio in video_path, WITHOUT re-encoding the video stream (-c:v copy).

    Guarantees:
    - Lead-in silence from 0:00 up to segments[0]["start"] is preserved.
    - Silence gaps between all segments and trailing silence through video end are preserved.
    - Handles duration differences between video and audio by padding or trimming cleanly.
    - When background_path is provided, mixes stitched dub (0 dB) over background (~-3 dB)
      with light sidechain ducking in one ffmpeg step at 44.1 kHz stereo AAC, and validates
      mixed peak amplitude and duration.

    Args:
        video_path: Path to the original input video.
        segments: List of segment dicts containing 'start', 'end', and 'audio_path'.
        output_path: Path where the final dubbed video will be written.
        background_path: Optional path to separated no_vocals stereo background WAV.

    Returns:
        The absolute path to the written output video.

    Raises:
        RemixError: If input video is missing or ffmpeg remuxing fails.
        BackgroundMixError: If background mixing or post-mix validation fails.
    """
    if not video_path or not os.path.exists(video_path):
        raise RemixError(f"Input video file not found: {video_path}")

    if os.path.getsize(video_path) == 0:
        raise RemixError(f"Input video file is empty: {video_path}")

    abs_output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(abs_output_path), exist_ok=True)

    # 1. Determine video duration
    video_dur = get_video_duration(video_path)
    if video_dur <= 0.0:
        # Fallback to the maximum end timestamp among segments
        if segments:
            video_dur = max(float(s.get("end", 0.0)) for s in segments)
        if video_dur <= 0.0:
            video_dur = 1.0

    sample_rate = 24000
    temp_dir = tempfile.mkdtemp(prefix="remix_")
    stitched_wav = os.path.join(temp_dir, "stitched_dub.wav")

    try:
        # 2. Stitch segments into one full-length audio track with full timeline tracking
        t_stitch_start = time.perf_counter()
        audio_samples, stats = stitch_audio_segments(
            segments=segments,
            target_duration=video_dur,
            sample_rate=sample_rate,
            return_stats=True,
        )

        print(
            f"[remix] Total duration of inserted silence: {stats['total_silence']:.2f}s vs. dubbed speech: {stats['dubbed_speech']:.2f}s "
            f"(lead-in: {stats['lead_in_silence']:.2f}s, gaps: {stats['gap_silence']:.2f}s, lead-out: {stats['lead_out_silence']:.2f}s)",
            flush=True,
        )

        with wave.open(stitched_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(audio_samples.tobytes())
        stitch_elapsed = time.perf_counter() - t_stitch_start

        # 3. Remux into video: replace audio, copy video stream (-c:v copy)
        if background_path is not None:
            if not os.path.exists(background_path) or os.path.getsize(background_path) == 0:
                raise BackgroundMixError(f"Background audio file not found or empty: {background_path}")
            print("[remix] muxing dubbed audio + ducked background track into final video...", flush=True)
            t_mux_start = time.perf_counter()
            filter_complex = (
                "[1:a]aresample=44100,aformat=channel_layouts=stereo,volume=1.0,asplit=2[dub_mix][dub_sc];"
                "[2:a]aresample=44100,aformat=channel_layouts=stereo,apad,volume=-3dB[bg_in];"
                "[bg_in][dub_sc]sidechaincompress=threshold=0.02:ratio=3:attack=20:release=250:makeup=1[bg_ducked];"
                "[dub_mix][bg_ducked]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]"
            )
            ffmpeg_cmd = [
                "ffmpeg",
                "-y",
                "-i",
                video_path,
                "-i",
                stitched_wav,
                "-i",
                background_path,
                "-filter_complex",
                filter_complex,
                "-map",
                "0:v:0",
                "-map",
                "[aout]",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-shortest",
                abs_output_path,
            ]
        else:
            print("[remix] muxing audio into final video...", flush=True)
            t_mux_start = time.perf_counter()

            ffmpeg_cmd = [
                "ffmpeg",
                "-y",
                "-i",
                video_path,
                "-i",
                stitched_wav,
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                abs_output_path,
            ]

        proc = subprocess.run(
            ffmpeg_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        mux_elapsed = time.perf_counter() - t_mux_start

        if proc.returncode != 0:
            if background_path is not None:
                raise BackgroundMixError(f"FFmpeg background mix+mux failed: {proc.stderr.strip()}")
            raise RemixError(f"FFmpeg remuxing failed: {proc.stderr.strip()}")

        if not os.path.exists(abs_output_path) or os.path.getsize(abs_output_path) == 0:
            if background_path is not None:
                raise BackgroundMixError(f"Mixed output video file was not created or is empty: {abs_output_path}")
            raise RemixError(f"Output video file was not created or is empty: {abs_output_path}")

        if background_path is not None:
            peak_linear, max_vol_db, mixed_dur = _measure_audio_peak_and_duration(abs_output_path)
            print(
                f"[remix] Mixed audio check: peak={peak_linear:.4f} ({max_vol_db:.1f} dB), "
                f"duration={mixed_dur:.2f}s (video={video_dur:.2f}s)",
                flush=True,
            )
            if peak_linear < 0.001:
                try:
                    os.remove(abs_output_path)
                except OSError:
                    pass
                raise BackgroundMixError(
                    f"Mixed audio is silent (peak={peak_linear:.6f} < 0.001)"
                )
            if abs(mixed_dur - video_dur) > 1.0:
                try:
                    os.remove(abs_output_path)
                except OSError:
                    pass
                raise BackgroundMixError(
                    f"Mixed audio duration ({mixed_dur:.2f}s) differs from video ({video_dur:.2f}s) by > 1.0s"
                )

        # 4. Confirm output file written with size
        file_size_bytes = os.path.getsize(abs_output_path)
        if file_size_bytes >= 1024 * 1024:
            size_str = f"{file_size_bytes / (1024 * 1024):.2f} MB"
        else:
            size_str = f"{file_size_bytes / 1024:.1f} KB"

        print(
            f"[remix] Dubbed video successfully created: {abs_output_path} ({size_str})",
            flush=True,
        )
        print(
            f"[remix] Overlap summary: {stats['clips_shifted']} clips shifted "
            f"(largest shift: {stats['largest_shift']:.2f}s), "
            f"{stats['clips_sped_up']} clips sped up, "
            f"{stats['unresolved_overlaps']} unresolved overlaps",
            flush=True,
        )
        print(
            f"[remix] Timing: stitching={stitch_elapsed:.3f}s, final mux={mux_elapsed:.3f}s",
            flush=True,
        )

        return abs_output_path

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python remixer.py <video_path> <output_path>")
        sys.exit(1)

    vid_in = sys.argv[1]
    vid_out = sys.argv[2]

    try:
        res = remix(vid_in, [], vid_out)
        print("Remix complete:", res)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

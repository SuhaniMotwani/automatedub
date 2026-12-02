"""
main.py - CLI entry point for the automatedub video dubbing pipeline.

Orchestrates the 4 end-to-end pipeline stages:
1. Downloader: Downloads video and extracts 16kHz mono audio.
2. Transcriber: Speech-to-text and translation into timed English segments via Whisper.
3. Synthesizer: Text-to-speech with gender matching and duration synchronization via edge-tts.
4. Remixer: Precise timeline audio stitching and video remuxing via ffmpeg.
"""

import argparse
import os
import sys
import time
from typing import Any, Dict, List, Optional

import downloader
from downloader import DownloadError
import remixer
from remixer import RemixError
import synthesizer
import transcriber
import utils
from utils import print_stage_header
import voice_cloner


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parses command-line arguments for the automatedub CLI."""
    parser = argparse.ArgumentParser(
        description="Automatedub - End-to-end automated AI video dubbing pipeline."
    )
    parser.add_argument(
        "url",
        nargs="?",
        default=None,
        help="YouTube video URL to download and dub into English.",
    )
    parser.add_argument(
        "--url",
        dest="flag_url",
        default=None,
        help="YouTube video URL (alternative to positional argument).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="samples/output/",
        help="Directory where intermediate assets and the final video will be saved (default: 'samples/output/').",
    )
    parser.add_argument(
        "--voice-gender",
        choices=["male", "female"],
        default=None,
        help="Optional override for dubbed voice gender ('male' or 'female'). If omitted, gender is auto-detected from original audio.",
    )
    parser.add_argument(
        "--tts-concurrency",
        type=int,
        default=8,
        help="Maximum number of concurrent edge-tts synthesis calls (default: 8).",
    )
    parser.add_argument(
        "--fast-transcribe",
        action="store_true",
        default=False,
        help="Opt-in batched transcription via faster-whisper BatchedInferencePipeline (default: off).",
    )
    parser.add_argument(
        "--model-size",
        choices=["tiny", "base", "small", "medium", "large-v3"],
        default="medium",
        help="Whisper model size for transcription/translation (default: 'medium').",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        default=False,
        help="Disable download and transcript caching and force fresh runs.",
    )
    parser.add_argument(
        "--clone-voice",
        action="store_true",
        default=False,
        help="Opt-in zero-shot voice cloning using Coqui XTTS-v2 (default: off, uses edge-tts).",
    )
    parser.add_argument(
        "--reference-clip",
        type=str,
        default=None,
        help="Optional custom speaker reference audio clip path for --clone-voice.",
    )
    return parser.parse_args(argv)


def run_pipeline(
    url: str,
    output_dir: str = "samples/output/",
    voice_gender: Optional[str] = None,
    model_size: str = "medium",
    fast_transcribe: bool = False,
    tts_concurrency: int = 8,
    no_cache: bool = False,
    clone_voice: bool = False,
    reference_clip: Optional[str] = None,
) -> str:
    """
    Executes the full automated dubbing pipeline:
    download -> transcribe -> synthesize -> remix.

    Args:
        url: YouTube video URL.
        output_dir: Directory where outputs and assets are saved.
        voice_gender: Optional manual override for voice gender ('male' or 'female').
                      If None, synthesizer auto-detects gender from original audio.
        model_size: Whisper model size ('small', 'medium', 'large-v3', etc.).
        fast_transcribe: If True, use BatchedInferencePipeline for faster transcription.
        tts_concurrency: Max concurrent edge-tts synthesis calls (default: 8).
        no_cache: If True, bypass download and transcript caches.
        clone_voice: If True, use XTTS-v2 zero-shot voice cloning (falls back to edge-tts).
        reference_clip: Optional user-supplied speaker reference WAV/MP3 path.

    Returns:
        The absolute path to the final dubbed video file.
    """
    total_start_time = time.time()
    abs_output_dir = os.path.abspath(output_dir)
    os.makedirs(abs_output_dir, exist_ok=True)
    stage_timings: Dict[str, float] = {}

    # -------------------------------------------------------------------------
    # STAGE 1: DOWNLOAD
    # -------------------------------------------------------------------------
    print_stage_header(1, "DOWNLOAD")
    stage_start = time.time()
    try:
        download_res = downloader.download_video(url, abs_output_dir, use_cache=not no_cache)
        video_path = download_res["video_path"]
        audio_path = download_res["audio_path"]
        video_duration = download_res.get("duration", 0.0)
    except DownloadError as err:
        print(f"[main] Download failed: {err}", file=sys.stderr, flush=True)
        sys.exit(1)
    except Exception as err:
        print(f"[main] Unexpected error during download: {err}", file=sys.stderr, flush=True)
        sys.exit(1)

    stage_timings["download"] = time.time() - stage_start
    print(
        f"[main] Stage 1 complete in {stage_timings['download']:.2f}s: "
        f"video='{video_path}', audio='{audio_path}' ({video_duration:.2f}s)",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # STAGE 2: TRANSCRIBE
    # -------------------------------------------------------------------------
    print_stage_header(2, "TRANSCRIBE & TRANSLATE")
    stage_start = time.time()
    try:
        segments = transcriber.transcribe(
            audio_path,
            model_size=model_size,
            fast_transcribe=fast_transcribe,
            use_cache=not no_cache,
        )
    except (FileNotFoundError, ValueError) as err:
        print(f"[main] Transcription failed: {err}", file=sys.stderr, flush=True)
        sys.exit(1)
    except Exception as err:
        print(f"[main] Unexpected error during transcription: {err}", file=sys.stderr, flush=True)
        sys.exit(1)

    if not segments:
        print("[main] Warning: No speech segments were detected in the audio.", flush=True)

    stage_timings["transcribe"] = time.time() - stage_start
    print(
        f"[main] Stage 2 complete in {stage_timings['transcribe']:.2f}s: "
        f"transcribed {len(segments)} segments.",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # STAGE 3: SYNTHESIZE
    # -------------------------------------------------------------------------
    print_stage_header(3, "SYNTHESIZE SPEECH")
    stage_start = time.time()
    try:
        if clone_voice:
            print(
                f"[main] Voice mode: clone-voice (XTTS-v2) | "
                f"reference_clip={reference_clip or 'auto-select'}",
                flush=True,
            )
            segments = voice_cloner.clone_and_synthesize(
                segments=segments,
                output_dir=abs_output_dir,
                source_audio_path=audio_path,
                reference_clip=reference_clip,
                gender=voice_gender,
                tts_concurrency=tts_concurrency,
            )
        else:
            print("[main] Voice mode: edge-tts (default)", flush=True)
            synth_kwargs: Dict[str, Any] = {
                "segments": segments,
                "output_dir": abs_output_dir,
                "source_audio_path": audio_path,
                "tts_concurrency": tts_concurrency,
            }
            # When not provided by user, do NOT pass gender so auto-detection is used
            if voice_gender is not None:
                synth_kwargs["gender"] = voice_gender

            segments = synthesizer.synthesize_segments(**synth_kwargs)
    except Exception as err:
        print(f"[main] Speech synthesis failed: {err}", file=sys.stderr, flush=True)
        sys.exit(1)

    stage_timings["synthesize"] = time.time() - stage_start
    print(
        f"[main] Stage 3 complete in {stage_timings['synthesize']:.2f}s: "
        f"synthesized {len(segments)} audio segments.",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # STAGE 4: REMIX
    # -------------------------------------------------------------------------
    print_stage_header(4, "REMIX & MUX")
    stage_start = time.time()

    # Determine output video file name in output_dir
    video_basename = os.path.splitext(os.path.basename(video_path))[0]
    final_video_name = f"{video_basename}_dubbed.mp4"
    final_video_path = os.path.join(abs_output_dir, final_video_name)

    try:
        remixed_path = remixer.remix(video_path, segments, final_video_path)
    except RemixError as err:
        print(f"[main] Remixing failed: {err}", file=sys.stderr, flush=True)
        sys.exit(1)
    except Exception as err:
        print(f"[main] Unexpected error during remixing: {err}", file=sys.stderr, flush=True)
        sys.exit(1)

    stage_timings["remix"] = time.time() - stage_start
    print(
        f"[main] Stage 4 complete in {stage_timings['remix']:.2f}s: "
        f"output='{remixed_path}'",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # SUMMARY & ELAPSED TIME
    # -------------------------------------------------------------------------
    total_elapsed = time.time() - total_start_time
    mins = int(total_elapsed // 60)
    secs = total_elapsed % 60
    print("\n" + "=" * 50, flush=True)
    print("[main] Pipeline finished successfully!", flush=True)
    print(
        f"[main] Stage timings: download={stage_timings.get('download', 0.0):.2f}s, "
        f"transcribe={stage_timings.get('transcribe', 0.0):.2f}s, "
        f"synthesize={stage_timings.get('synthesize', 0.0):.2f}s, "
        f"remix={stage_timings.get('remix', 0.0):.2f}s",
        flush=True,
    )
    print(f"[main] Total elapsed time: {total_elapsed:.2f}s ({mins}m {secs:.2f}s)", flush=True)
    print(f"[main] Final dubbed video: {remixed_path}", flush=True)
    print("=" * 50 + "\n", flush=True)

    return remixed_path


def main() -> None:
    args = parse_args()

    url = (args.url or args.flag_url or "").strip()
    if not url:
        try:
            url = input("Enter YouTube URL: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n[main] Operation cancelled by user.", file=sys.stderr)
            sys.exit(1)

    if not url:
        print("[main] Error: A valid YouTube URL must be provided.", file=sys.stderr)
        sys.exit(1)

    run_pipeline(
        url=url,
        output_dir=args.output_dir,
        voice_gender=args.voice_gender,
        model_size=args.model_size,
        fast_transcribe=args.fast_transcribe,
        tts_concurrency=args.tts_concurrency,
        no_cache=args.no_cache,
        clone_voice=args.clone_voice,
        reference_clip=args.reference_clip,
    )


if __name__ == "__main__":
    main()

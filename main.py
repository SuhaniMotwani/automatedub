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
from remixer import BackgroundMixError, RemixError
import separator
from separator import SeparationError
import synthesizer
import transcriber
import utils
from utils import print_stage_header
import voice_cloner


class _VoiceCloneFallbackSignal(Exception):
    """Internal signal used when voice_cloner triggers a whole-run fallback to edge-tts."""
    pass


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
    parser.add_argument(
        "--keep-background",
        action="store_true",
        default=False,
        help="Separate original vocals/background with Demucs and keep background audio under the dub (default: off).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        default=False,
        help="Stop the run if any optional feature (--clone-voice, --keep-background) fails instead of falling back.",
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
    keep_background: bool = False,
    strict: bool = False,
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
        no_cache: If True, bypass download, transcript, and background separation caches.
        clone_voice: If True, use XTTS-v2 zero-shot voice cloning (falls back to edge-tts).
        reference_clip: Optional user-supplied speaker reference WAV/MP3 path.
        keep_background: If True, preserve original background/music track via Demucs + ducked remix.
        strict: If True, stop with an error instead of falling back when an optional feature fails.

    Returns:
        The absolute path to the final dubbed video file.
    """
    total_start_time = time.time()
    abs_output_dir = os.path.abspath(output_dir)
    os.makedirs(abs_output_dir, exist_ok=True)
    stage_timings: Dict[str, float] = {}
    voice_mode = "default"
    background_mode = "none"
    fallbacks: List[str] = []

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
    synth_kwargs: Dict[str, Any] = {
        "segments": segments,
        "output_dir": abs_output_dir,
        "source_audio_path": audio_path,
        "tts_concurrency": tts_concurrency,
    }
    # When not provided by user, do NOT pass gender so auto-detection is used
    if voice_gender is not None:
        synth_kwargs["gender"] = voice_gender

    try:
        if clone_voice:
            print(
                f"[main] Voice mode: clone-voice (XTTS-v2) | "
                f"reference_clip={reference_clip or 'auto-select'}",
                flush=True,
            )
            orig_vc_fallback = getattr(voice_cloner, "_fallback_edge_tts_whole_run", None)

            def _raise_vc_fallback(*_args: Any, **_kwargs: Any) -> Any:
                raise _VoiceCloneFallbackSignal("XTTS worker unavailable or produced no clips")

            try:
                if orig_vc_fallback is not None:
                    voice_cloner._fallback_edge_tts_whole_run = _raise_vc_fallback
                segments = voice_cloner.clone_and_synthesize(
                    segments=segments,
                    output_dir=abs_output_dir,
                    source_audio_path=audio_path,
                    reference_clip=reference_clip,
                    gender=voice_gender,
                    tts_concurrency=tts_concurrency,
                )
                voice_mode = "cloned"
            except Exception as vc_err:
                if strict:
                    print(f"[main] Strict mode: voice cloning failed: {vc_err}", file=sys.stderr, flush=True)
                    sys.exit(1)
                print(
                    f"[main] WARNING: voice cloning failed: {vc_err}; using the default voice",
                    flush=True,
                )
                voice_mode = "default"
                fallbacks.append("voice")
                segments = synthesizer.synthesize_segments(**synth_kwargs)
            finally:
                if orig_vc_fallback is not None:
                    voice_cloner._fallback_edge_tts_whole_run = orig_vc_fallback
        else:
            print("[main] Voice mode: edge-tts (default)", flush=True)
            voice_mode = "default"
            segments = synthesizer.synthesize_segments(**synth_kwargs)
    except SystemExit:
        raise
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
    # STAGE 4: REMIX (with optional background separation + ducked mix)
    # -------------------------------------------------------------------------
    print_stage_header(4, "REMIX & MUX")
    stage_start = time.time()

    background_path: Optional[str] = None
    if keep_background:
        try:
            background_path = separator.separate_background(
                video_path=video_path,
                output_dir=abs_output_dir,
                use_cache=not no_cache,
            )
        except Exception as sep_err:
            if strict:
                print(
                    f"[main] Strict mode: background preservation failed: {sep_err}",
                    file=sys.stderr,
                    flush=True,
                )
                sys.exit(1)
            print(
                f"[main] WARNING: background preservation failed: {sep_err}; using the plain dub",
                flush=True,
            )
            background_path = None
            fallbacks.append("background")

    # Determine output video file name in output_dir
    video_basename = os.path.splitext(os.path.basename(video_path))[0]
    final_video_name = f"{video_basename}_dubbed.mp4"
    final_video_path = os.path.join(abs_output_dir, final_video_name)

    try:
        if background_path is not None:
            try:
                remixed_path = remixer.remix(
                    video_path,
                    segments,
                    final_video_path,
                    background_path=background_path,
                )
                background_mode = "kept"
            except (BackgroundMixError, RemixError, Exception) as mix_err:
                if strict:
                    print(
                        f"[main] Strict mode: background preservation failed: {mix_err}",
                        file=sys.stderr,
                        flush=True,
                    )
                    sys.exit(1)
                print(
                    f"[main] WARNING: background preservation failed: {mix_err}; using the plain dub",
                    flush=True,
                )
                background_mode = "none"
                if "background" not in fallbacks:
                    fallbacks.append("background")
                remixed_path = remixer.remix(video_path, segments, final_video_path)
        else:
            remixed_path = remixer.remix(video_path, segments, final_video_path)
    except SystemExit:
        raise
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
    fallbacks_str = ",".join(fallbacks) if fallbacks else "none"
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
    print(
        f"[main] Features applied: voice={voice_mode}, background={background_mode}, fallbacks={fallbacks_str}",
        flush=True,
    )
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
        keep_background=args.keep_background,
        strict=args.strict,
    )


if __name__ == "__main__":
    main()

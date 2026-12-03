"""
separator_worker.py - Standalone Demucs separation worker (runs inside venv_demucs).

Separates an input audio track using Demucs (`htdemucs`, `--two-stems vocals`)
into `vocals.wav` and `no_vocals.wav` fully locally and prints progress/status.
"""

import argparse
import os
import sys
import time
from typing import List, Optional


def run_separation(
    audio_path: str,
    output_dir: str,
    model: str = "htdemucs",
    device: Optional[str] = None,
) -> int:
    if not audio_path or not os.path.exists(audio_path):
        print(f"[separator_worker] Error: Input audio not found: {audio_path}", file=sys.stderr, flush=True)
        return 1

    abs_audio = os.path.abspath(audio_path)
    abs_out = os.path.abspath(output_dir)
    os.makedirs(abs_out, exist_ok=True)

    try:
        import torch
        import demucs.separate
    except Exception as err:
        print(f"[separator_worker] Error importing torch/demucs in venv_demucs: {err}", file=sys.stderr, flush=True)
        return 2

    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[separator_worker] Separating '{abs_audio}' with model='{model}' "
        f"(--two-stems vocals, device={target_device})...",
        flush=True,
    )

    t0 = time.perf_counter()
    cli_args = [
        "-n",
        model,
        "--two-stems",
        "vocals",
        "-d",
        target_device,
        "-o",
        abs_out,
        abs_audio,
    ]

    try:
        demucs.separate.main(cli_args)
    except SystemExit as sysexit:
        code = sysexit.code if isinstance(sysexit.code, int) else 1
        if code != 0:
            print(f"[separator_worker] Demucs exited with code {code}", file=sys.stderr, flush=True)
            return code
    except Exception as err:
        print(f"[separator_worker] Demucs failed: {err}", file=sys.stderr, flush=True)
        return 3

    track_stem = os.path.splitext(os.path.basename(abs_audio))[0]
    expected_no_vocals = os.path.join(abs_out, model, track_stem, "no_vocals.wav")
    if not os.path.exists(expected_no_vocals) or os.path.getsize(expected_no_vocals) == 0:
        print(
            f"[separator_worker] Error: Expected output stem missing or empty: {expected_no_vocals}",
            file=sys.stderr,
            flush=True,
        )
        return 4

    print(
        f"[separator_worker] Separation complete in {time.perf_counter() - t0:.2f}s -> '{expected_no_vocals}'",
        flush=True,
    )
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone Demucs background separation worker.")
    parser.add_argument("--audio-path", required=True, help="Path to full-quality input audio WAV.")
    parser.add_argument("--output-dir", required=True, help="Directory for Demucs stem output.")
    parser.add_argument("--model", default="htdemucs", help="Demucs model name (default: htdemucs).")
    parser.add_argument("--device", default=None, help="Device override ('cuda' or 'cpu').")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    sys.exit(
        run_separation(
            audio_path=args.audio_path,
            output_dir=args.output_dir,
            model=args.model,
            device=args.device,
        )
    )

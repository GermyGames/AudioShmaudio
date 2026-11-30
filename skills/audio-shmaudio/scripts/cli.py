import argparse
import glob
import json
import os

import librosa

from spectral_foley import (
    compute_diagnostics,
    measure_pitch,
    phase_pitch,
    save_feedback_spectrogram,
    spectral_center,
    stitch_progression_video,
)


# peak: FFT peak of a steady partial. phase: phase-slope frequency of the
# stronger mode of a slowly beating split pair (bells, bars, glass), where the
# FFT peak wanders with the beat. center: power-weighted centre of a detuned
# unison cluster (chorused pads).
PITCH_METHODS = {"peak": measure_pitch, "phase": phase_pitch, "center": spectral_center}


def cmd_analyze(args: argparse.Namespace) -> None:
    audio, sr = librosa.load(args.wav, sr=args.sr, mono=False)
    audio = audio.T
    out_png = args.out or os.path.splitext(args.wav)[0] + "_spec.png"
    diag = compute_diagnostics(audio, sr, args.wav, out_png)
    if args.target_hz is not None:
        mono = audio.mean(axis=1) if audio.ndim == 2 else audio
        start, end = args.window
        measure = PITCH_METHODS[args.pitch_method]
        measured_hz, cents_err = measure(mono, sr, args.target_hz, start_sec=start, end_sec=end)
        diag["target_hz"] = args.target_hz
        diag["pitch_method"] = args.pitch_method
        diag["measured_hz"] = measured_hz
        diag["pitch_error_cents"] = cents_err
    save_feedback_spectrogram(
        audio=audio,
        sr=sr,
        spec_path=out_png,
        diagnostics=diag,
        pass_label=args.label or "Reference",
    )
    print(json.dumps(diag, indent=2))


def cmd_compare(args: argparse.Namespace) -> None:
    audio_a, sr_a = librosa.load(args.wav_a, sr=args.sr, mono=False)
    audio_b, sr_b = librosa.load(args.wav_b, sr=args.sr, mono=False)
    diag_a = compute_diagnostics(audio_a.T, sr_a, args.wav_a)
    diag_b = compute_diagnostics(audio_b.T, sr_b, args.wav_b)
    deltas = {
        "active_rms_db": round(diag_b["active_rms_db"] - diag_a["active_rms_db"], 2),
        "weighted_centroid_hz": round(
            diag_b["weighted_centroid_hz"] - diag_a["weighted_centroid_hz"], 1
        ),
        "crest_factor_db": round(diag_b["crest_factor_db"] - diag_a["crest_factor_db"], 2),
        "tail_rms_db": round(diag_b["tail_rms_db"] - diag_a["tail_rms_db"], 2),
        "energy_below_180_hz_pct": round(
            diag_b["energy_below_180_hz_pct"] - diag_a["energy_below_180_hz_pct"], 2
        ),
        "band_energy_pct": {
            band: round(
                diag_b["band_energy_pct"][band] - diag_a["band_energy_pct"][band], 2
            )
            for band in diag_a["band_energy_pct"]
        },
    }
    print(json.dumps({"a": diag_a, "b": diag_b, "deltas": deltas}, indent=2))


def cmd_stitch(args: argparse.Namespace) -> None:
    wavs = sorted(glob.glob(os.path.join(args.dir, args.pattern)))
    pairs = []
    for w in wavs:
        p = os.path.splitext(w)[0] + ".png"
        if os.path.exists(p):
            pairs.append((w, p))
    if not pairs:
        raise SystemExit(
            f"No matching {args.pattern} / .png pairs found in {args.dir}"
        )
    out = stitch_progression_video(pairs, args.out, pad_silence=args.pad)
    print(f"Exported {out} ({len(pairs)} passes)")


def main() -> None:
    parser = argparse.ArgumentParser(description="AudioShmaudio CLI utility.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_analyze = sub.add_parser(
        "analyze", help="Render a feedback spectrogram + diagnostics for an existing WAV."
    )
    p_analyze.add_argument("wav", help="Path to input audio file.")
    p_analyze.add_argument("--out", help="Output PNG path.")
    p_analyze.add_argument(
        "--sr", type=int, default=None, help="Target sample rate (defaults to native)."
    )
    p_analyze.add_argument("--label", help="Optional title label.")
    p_analyze.add_argument(
        "--target-hz",
        type=float,
        default=None,
        help="Optional target in Hz (the measured partial: e.g. 2x the strike note for tubular "
        "bells) to measure steady-state pitch and error in cents.",
    )
    p_analyze.add_argument(
        "--pitch-method", choices=sorted(PITCH_METHODS), default="peak",
        help="peak (default), phase (beating split modes), or center (unison clusters).",
    )
    p_analyze.add_argument(
        "--window", type=float, nargs=2, default=(0.45, 1.45), metavar=("START", "END"),
        help="Seconds analysed for pitch; use a window longer than one beat period for split modes.",
    )
    p_analyze.set_defaults(func=cmd_analyze)

    p_compare = sub.add_parser(
        "compare", help="Compare diagnostics and spectral balance between two WAV files."
    )
    p_compare.add_argument("wav_a", help="Baseline WAV file.")
    p_compare.add_argument("wav_b", help="Revised WAV file.")
    p_compare.add_argument(
        "--sr", type=int, default=None, help="Target sample rate (defaults to native)."
    )
    p_compare.set_defaults(func=cmd_compare)

    p_stitch = sub.add_parser(
        "stitch", help="Stitch matching WAV/PNG pass pairs in a folder into an MP4."
    )
    p_stitch.add_argument("dir", help="Directory containing pass WAV and PNG pairs.")
    p_stitch.add_argument(
        "--pattern", default="pass_*.wav", help="Glob pattern for WAV files."
    )
    p_stitch.add_argument("--out", default="progression.mp4", help="Output MP4 path.")
    p_stitch.add_argument(
        "--pad", type=float, default=0.35, help="Silence padding between passes (sec)."
    )
    p_stitch.set_defaults(func=cmd_stitch)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

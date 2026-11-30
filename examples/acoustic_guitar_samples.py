"""Build original acoustic guitar WAVs, SFZs, and SoundFont banks with AudioShmaudio.

Run with --prototypes to inspect the voices, or --full to build the revised pack.
Earlier output folders are preserved; the approved coupled model has its own folder.
All tones are physical models, not recordings or external sample-library material.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/audio-shmaudio-matplotlib")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/audio-shmaudio-numba")

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills/audio-shmaudio/scripts"))
from spectral_foley import (  # noqa: E402
    SpectralCanvas, measure_pitch,
    write_sf2, write_sfz,
)
from coupled_guitar import synthesize as coupled_note  # noqa: E402

SR = 44100
ROOTS = tuple(range(40, 77, 3))
VELOCITIES = ((1, 50, -8.0), (51, 90, -4.5), (91, 127, -1.8))
OPEN_STRINGS = (40, 45, 50, 55, 59, 64)


@dataclass(frozen=True)
class Voice:
    slug: str
    name: str
    nylon: bool = False


VOICES = (
    Voice("steel_fingerstyle", "Coupled Steel"),
    Voice("nylon_fingerstyle", "Coupled Nylon", nylon=True),
)
SAMPLE_COUNT = len(VOICES) * len(ROOTS) * len(VELOCITIES) * 2


def hz(midi: int) -> float:
    return 440.0 * 2.0 ** ((midi - 69) / 12.0)


def note_name(midi: int) -> str:
    return ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")[midi % 12] + str(midi // 12 - 1)


def synthesize(voice: Voice, midi: int, layer: int, take: int) -> np.ndarray:
    """Preserve the approved model; change contact width, take and dynamic level."""
    audio, _ = coupled_note(
        midi, nylon=voice.nylon, pluck=.22 if voice.nylon else .17,
        seed=100 + midi + 1000 * take, duration=6.5,
        contact_width=(.006, .002, 0.0)[layer],
    )
    audio *= 10 ** (VELOCITIES[layer][2] / 20) / max(float(np.max(np.abs(audio))), 1e-9)
    return audio


def render_feedback(audio: np.ndarray, path: Path, label: str, canvas=None) -> dict:
    # The canvas floors seconds * sample rate; round up by one float ULP so
    # concatenated demos cannot lose a frame in the seconds conversion.
    canvas = canvas or SpectralCanvas(float(np.nextafter(len(audio) / SR, np.inf)), sr=SR)
    return canvas.render_mix(audio, str(path.with_suffix(".wav")), str(path.with_suffix(".png")),
                             label, target_peak_db=None, subtype="PCM_24")


def prototypes(out: Path) -> None:
    dest = out / "prototypes"
    dest.mkdir(parents=True, exist_ok=True)
    for voice in VOICES:
        for midi in (40, 55, 76):
            audio = synthesize(voice, midi, 2, 0)
            d = render_feedback(audio, dest / f"{voice.slug}_{note_name(midi)}", voice.name + " " + note_name(midi))
            _, cents = pitch_check(audio, midi)
            print(voice.slug, note_name(midi), cents, d["weighted_centroid_hz"], d["tail_rms_db"], flush=True)


def pitch_check(audio: np.ndarray, midi: int) -> tuple:
    return measure_pitch(audio, SR, hz(midi), start_sec=0.45, end_sec=1.45)


def sample_path(voice: Voice, midi: int, layer: int, take: int) -> str:
    return f"samples/{voice.slug}/{note_name(midi)}_v{layer + 1}_take{take + 1}.wav"


def regions(voice: Voice, take: int) -> list:
    result = []
    for midi in ROOTS:
        for layer, (lo, hi, _) in enumerate(VELOCITIES):
            result.append(dict(sample=sample_path(voice, midi, layer, take),
                               pitch_keycenter=midi, lokey=max(40, midi - 1),
                               hikey=min(76, midi + 1), lovel=lo, hivel=hi))
    return result


def check_mappings(presets: list) -> None:
    for preset in presets:
        coverage = np.zeros((37, 127), dtype=int)
        for r in preset["regions"]:
            coverage[r["lokey"] - 40:r["hikey"] - 39, r["lovel"] - 1:r["hivel"]] += 1
            if max(abs(r["lokey"] - r["pitch_keycenter"]), abs(r["hikey"] - r["pitch_keycenter"])) > 1:
                raise RuntimeError("A sample was mapped more than a semitone from its root")
        if not np.all(coverage == 1):
            raise RuntimeError(f"Missing or overlapping regions in {preset['name']}")


def full_pack(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(synthesis_model="coupled_string_soundboard", sample_rate=SR, bit_depth=24, modeled=True, midi_range=[40, 76],
                    roots=list(ROOTS), velocity_layers=[list(v[:2]) for v in VELOCITIES],
                    samples=[], presets=[])
    for voice in VOICES:
        for midi in ROOTS:
            for layer in range(3):
                for take in range(2):
                    audio = synthesize(voice, midi, layer, take)
                    path = out / sample_path(voice, midi, layer, take)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(path, audio, SR, subtype="PCM_24")
                    # Verify the exported data, including 24-bit quantization.
                    saved, sr = sf.read(path)
                    measured, cents = pitch_check(saved, midi)
                    peak = float(20 * np.log10(np.max(np.abs(saved)) + 1e-12))
                    tail = float(20 * np.log10(np.sqrt(np.mean(saved[-882:] ** 2)) + 1e-12))
                    if sr != SR or not np.all(np.isfinite(saved)) or peak > -1.7 or tail > -60:
                        raise RuntimeError(f"Audio integrity failed: {path}")
                    if cents is None or abs(cents) >= 2:
                        raise RuntimeError(f"Pitch outside tolerance: {path}: {cents}")
                    manifest["samples"].append(dict(path=path.relative_to(out).as_posix(), midi=midi,
                        layer=layer + 1, take=take + 1, pitch_hz=measured, cents=cents,
                        peak_db=round(peak, 2), tail_rms_db=round(tail, 2)))
            print(f"Rendered {voice.name}: {note_name(midi)} ({len(manifest['samples'])}/{SAMPLE_COUNT})", flush=True)
    presets = []
    for program, voice in enumerate(VOICES):
        own_presets = []
        for take in range(2):
            p = dict(name=voice.name + (" Alt" if take else ""), bank=take, program=program,
                     regions=regions(voice, take), attack=0.0007,
                     release=0.18, amp_veltrack=40.0)
            own_presets.append(p)
            presets.append(p)
        check_mappings(own_presets)
        write_sf2(out / f"{voice.slug}.sf2", own_presets, bank_name="AudioShmaudio " + voice.name,
                  comment="Original physical-modeled acoustic guitar. E2-E5, three velocity layers; bank 1 is alternate take.",
                  sample_root=out, bit_depth=24)
        rr = []
        for take in range(2):
            rr.extend({**r, "seq_length": 2, "seq_position": take + 1} for r in regions(voice, take))
        write_sfz(out / f"{voice.slug}.sfz", rr, attack=0.0007,
                  release=0.18, amp_veltrack=40,
                  header_comment=voice.name + ": 3 velocity layers, 2 round robins. MIDI 40-76.")
        manifest["presets"].append(dict(name=voice.name, program=program, banks=[0, 1],
                                        sf2=f"{voice.slug}.sf2", sfz=f"{voice.slug}.sfz"))
    write_sf2(out / "acoustic_guitars.sf2", presets, bank_name="AudioShmaudio Coupled Guitars",
              sample_root=out, bit_depth=24,
              comment="Two coupled string/soundboard acoustic guitars. 3 velocity layers, E2-E5. Bank 0 main / bank 1 alternate take.")
    manifest["validation"] = dict(samples=len(manifest["samples"]),
        max_abs_pitch_cents=max(abs(s["cents"]) for s in manifest["samples"]),
        highest_tail_rms_db=max(s["tail_rms_db"] for s in manifest["samples"]),
        mapping="Every key 40-76 and velocity 1-127 has exactly one region per preset; maximum shift +/-1 semitone.")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    build_demos(out)
    print(json.dumps(manifest["validation"], indent=2), flush=True)


def build_demos(out: Path) -> None:
    """Humanized, dry sample-only performances; no newly synthesized demo notes."""
    demos = out / "demos"
    demos.mkdir(exist_ok=True)
    rng = np.random.default_rng(291129)
    duration = 15.5
    demos_audio = []
    chords = ((40, 47, 52, 55, 59, 64), (48, 52, 55, 60, 64),
              (43, 50, 55, 59, 62, 67), (45, 52, 57, 60, 64))
    for voice in VOICES:
        mix = np.zeros(round(duration * SR))
        cache = {}

        def trigger(midi, when, hold, layer, take, gain):
            root = min(ROOTS, key=lambda k: abs(k - midi))
            key = (root, layer, take)
            if key not in cache:
                cache[key] = sf.read(out / sample_path(voice, root, layer, take))[0]
            source = cache[key]
            ratio = 2 ** ((midi - root) / 12)
            # Rational polyphase resampling provides anti-aliasing for transposed notes.
            denom = 10000
            clip = resample_poly(source, round(denom / ratio), denom) if midi != root else source.copy()
            count = min(len(clip), round((hold + 0.12) * SR))
            clip = clip[:count].copy()
            fade = min(round(0.12 * SR), len(clip))
            clip[-fade:] *= np.linspace(1, 0, fade) ** 2
            start = round(when * SR)
            end = min(len(mix), start + len(clip))
            mix[start:end] += clip[:end - start] * gain

        for bar, chord in enumerate(chords):
            t = 0.1 + bar * 2.8
            pattern = (0, 2, 3, -1, 2, -2, 3, 2)
            for j, pos in enumerate(pattern):
                trigger(chord[pos], t + j * 0.35 + rng.uniform(-0.003, 0.003),
                        2.0, 1 if j % 3 else 2, j % 2, 0.62)
        # Final resolving chord and a full tail.
        for j, midi in enumerate(chords[0]):
            trigger(midi, 11.35 + 0.025 * j, 3.8, 1, j % 2, 0.44)
        mix *= 10 ** (-2.0 / 20) / max(np.max(np.abs(mix)), 1e-9)
        mix[-round(0.6 * SR):] *= np.linspace(1, 0, round(0.6 * SR)) ** 2
        render_feedback(mix, demos / voice.slug, voice.name + " - dry sample-only performance")
        demos_audio.append(mix)
    # The listening reel presents both approved voices sequentially, in README order.
    gap = np.zeros(round(0.65 * SR))
    reel = np.concatenate([part for demo in demos_audio for part in (demo, gap)])
    render_feedback(reel, demos / "acoustic_guitars_demo", "Coupled steel and nylon guitars - dry sample-only reel")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "output/acoustic_guitars_coupled")
    parser.add_argument("--prototypes", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    protected = ("acoustic_guitars", "acoustic_guitars_v2", "acoustic_guitar_coupled_prototype")
    if args.out.resolve() in {(ROOT / "output" / name).resolve() for name in protected}:
        parser.error("The previous set is preserved; choose another output directory")
    if args.prototypes or not args.full:
        prototypes(args.out)
    if args.full:
        full_pack(args.out)


if __name__ == "__main__":
    main()

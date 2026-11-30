"""Verify the generated acoustic SoundFonts through offline libfluidsynth playback.

No audio device is opened. Run after acoustic_guitar_samples.py --full.
Checks every key and all velocity-layer boundaries for all four combined-bank
presets, then loads each individual font and renders a sample-based MIDI demo.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from acoustic_guitar_samples import SR, VOICES, hz, measure_pitch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/audio-shmaudio/scripts"))
from sample_pack import OfflineSynth  # noqa: E402


def checked_note(synth, midi, velocity, duration=0.12):
    """Play one isolated note and reject silent, non-finite, or clipped playback."""
    audio = synth.note(midi, velocity, duration)
    peak = float(np.max(np.abs(audio)))
    if not np.all(np.isfinite(audio)) or peak < 1e-5 or peak >= 0.999:
        raise RuntimeError(f"Silent, nonfinite or clipped playback: {midi=}, {velocity=}, {peak=}")
    return audio


def verify(out):
    synth = OfflineSynth(gain=0.35, polyphony=128)
    report = {"engine": "libfluidsynth, offline, 44.1 kHz, effects disabled", "presets": []}
    try:
        combined = synth.load(out / "acoustic_guitars.sf2")
        # Every playable key, including between roots, at both sides of all layer boundaries.
        for bank in (0, 1):
            for program, voice in enumerate(VOICES):
                synth.select(0, combined, bank, program)
                checks = 0
                for midi in range(40, 77):
                    for velocity in (1, 50, 51, 90, 91, 127):
                        checked_note(synth, midi, velocity)
                        checks += 1
                pitches = []
                for midi in (40, 52, 64, 76):
                    for velocity in (35, 70, 115):
                        duration = 1.5
                        audio = checked_note(synth, midi, velocity, duration).mean(axis=1)
                        _, cents = measure_pitch(audio, SR, hz(midi),
                            start_sec=0.45,
                            end_sec=1.45)
                        if cents is None or abs(cents) >= 2:
                            raise RuntimeError(f"Playback pitch outside tolerance: {voice.name}, {midi}, {cents}")
                        pitches.append(cents)
                report["presets"].append(dict(name=voice.name, bank=bank, program=program,
                    key_velocity_checks=checks, pitch_checks=len(pitches),
                    max_abs_cents=max(abs(c) for c in pitches)))
                print(f"Verified bank {bank}, {voice.name}: {checks} key/velocity checks", flush=True)
        synth.unload(combined)
        clips = []
        for program, voice in enumerate(VOICES):
            font = synth.load(out / f"{voice.slug}.sf2")
            for bank in (0, 1):
                synth.select(0, font, bank, program)
                checked_note(synth, 52, 110)
            synth.select(0, font, 0, program)
            synth.silence(drain=0.0)  # cut the held check note before the demo
            # Audition actual SF2 playback, with staggered chord strums and a melody.
            events = []
            chords = ((40, 47, 52, 55, 59, 64), (48, 52, 55, 60, 64),
                      (43, 50, 55, 59, 62, 67), (45, 52, 57, 60, 64))
            for bar, chord in enumerate(chords):
                for j, midi in enumerate(chord):
                    start = 0.10 + bar * 2.2 + j * 0.19
                    events.extend(((start, True, midi, 108 - j * 4), (start + 1.7, False, midi, 0)))
                for j, midi in enumerate((64, 67, 71)):
                    start = 1.4 + bar * 2.2 + j * 0.19
                    events.extend(((start, True, midi, 72 + 8 * j), (start + 0.34, False, midi, 0)))
            position = 0
            chunks = []
            for when, on, midi, velocity in sorted(events):
                tick = round(when * SR)
                if tick > position:
                    chunks.append(synth.render((tick - position) / SR))
                    position = tick
                if on:
                    synth.note_on(0, midi, velocity)
                else:
                    synth.note_off(0, midi)
            chunks.append(synth.render(1.0))
            clip = np.concatenate(chunks)
            clip[-round(0.1 * SR):] *= np.linspace(1, 0, round(0.1 * SR))[:, None]
            if np.max(np.abs(clip)) >= 0.999:
                raise RuntimeError("SoundFont demo clips")
            sf.write(out / "demos" / f"{voice.slug}_sf2.wav", clip, SR, subtype="PCM_24")
            clips.extend((clip, np.zeros((round(0.5 * SR), 2))))
            synth.unload(font)
        reel = np.concatenate(clips)
        sf.write(out / "demos/acoustic_guitars_sf2_demo.wav", reel, SR, subtype="PCM_24")
        report["total_key_velocity_checks"] = sum(p["key_velocity_checks"] for p in report["presets"])
        report["total_pitch_checks"] = sum(p["pitch_checks"] for p in report["presets"])
        report["individual_fonts_loaded"] = len(VOICES)
        report["passed"] = True
        (out / "soundfont_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        synth.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "output/acoustic_guitars_coupled")
    verify(parser.parse_args().out)

"""Build the AudioShmaudio modal instrument collection: WAV multisamples, SFZ, and SF2.

Every sample is synthesized from modal physics in ``modal_instruments.py``; nothing is
recorded or sampled from external sources.

    .venv/bin/python examples/modal_instrument_pack.py                # build + verify + demos
    .venv/bin/python examples/modal_instrument_pack.py --only marimba kalimba
    .venv/bin/python examples/modal_instrument_pack.py --stage demos  # re-render demos only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/audio-shmaudio-matplotlib")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills/audio-shmaudio/scripts"))

import modal_instruments as mi  # noqa: E402
from instruments import write_sf2  # noqa: E402
from sample_pack import (  # noqa: E402
    SR, Instrument, OfflineSynth, VelocityLayer, preset, render_instrument, verify_soundfont,
    write_instrument, write_json,
)
from spatial import soft_limit  # noqa: E402
from spectral_foley import SpectralCanvas  # noqa: E402

OUT = ROOT / "output" / "modal_instruments"
BANK = "AudioShmaudio Modal Instruments"
COMBINED = "audioshmaudio_modal_instruments.sf2"

# Baked layer levels stay close; the sampler's velocity tracking supplies the
# overall dynamic slope, so layer boundaries change timbre without a level jump.
MALLET = (VelocityLayer(1, 48, 0.2, -6.5), VelocityLayer(49, 96, 0.55, -4.0),
          VelocityLayer(97, 127, 0.92, -1.5))
KEYS = (VelocityLayer(1, 40, 0.1, -7.5), VelocityLayer(41, 80, 0.38, -5.5),
        VelocityLayer(81, 108, 0.68, -3.5), VelocityLayer(109, 127, 0.95, -1.5))
SUSTAIN = (VelocityLayer(1, 80, 0.3, -3.0), VelocityLayer(81, 127, 0.85, -1.5))
MALLET_VELTRACK, KEYS_VELTRACK, SUSTAIN_VELTRACK = 55.0, 50.0, 45.0


def ombak_offsets(midi: int) -> tuple:
    beat = mi.ombak_beat_hz(midi)
    return (-0.5 * beat, 0.5 * beat)


STRUCK = dict(layers=MALLET, amp_veltrack=MALLET_VELTRACK)
HELD = dict(layers=SUSTAIN, amp_veltrack=SUSTAIN_VELTRACK, takes=1)

INSTRUMENTS = (
    Instrument("marimba", "Marimba", 0, mi.marimba, 34, 96, **STRUCK, release=5.0, pan_width=0.35,
               description="Rosewood bars tuned 1:4:10 over tube resonators, yarn mallets."),
    Instrument("vibraphone", "Vibraphone", 1, mi.vibraphone, 53, 91, **STRUCK, release=0.35, pan_width=0.3,
               description="Aluminium bars with resonators, motor off. Use the sustain pedal for ring."),
    Instrument("vibraphone_tremolo", "Vibraphone Tremolo", 2, mi.vibraphone_tremolo, 53, 91, **STRUCK,
               release=0.35, pan_width=0.3, description="Vibraphone with 4.8 Hz resonator-disc tremolo."),
    Instrument("glockenspiel", "Glockenspiel", 3, mi.glockenspiel, 79, 108, **STRUCK, release=4.5,
               pan_width=0.25, pitch_method="phase", pitch_window=(0.3, 1.3),
               description="Steel bars, brass mallets. Mapped at sounding pitch (G5-C8)."),
    Instrument("celesta", "Celesta", 4, mi.celesta, 60, 107, **STRUCK, release=0.3, pan_width=0.25,
               description="Steel plates on wooden resonators, felt-hammer key action with dampers."),
    Instrument("tubular_bells", "Tubular Bells", 5, mi.tubular_bell, 57, 80, **STRUCK, release=5.0,
               pitch_ratio=2.0, pitch_method="phase", pitch_window=(0.3, 4.0),
               description="Brass chimes; strike note is the virtual pitch of the 4th-6th tube modes."),
    Instrument("kalimba", "Kalimba", 6, mi.kalimba, 55, 90, **STRUCK, release=5.0, pan_width=0.2,
               description="Steel cantilever tines on a hollow box, thumb plucks."),
    Instrument("music_box", "Music Box", 7, mi.music_box, 60, 98, **STRUCK, release=4.0, pan_width=0.2,
               description="Pin-plucked steel comb with lead-weighted bass teeth on a wooden case."),
    Instrument("handpan", "Handpan", 8, mi.handpan, 48, 77, **STRUCK, release=6.0,
               pitch_method="phase", pitch_window=(0.3, 3.0),
               description="Steel note fields tuned 1:2:3 with split mode pairs over a Helmholtz cavity."),
    Instrument("tine_piano", "Tine Electric Piano", 9, mi.tine_piano, 28, 102, KEYS, takes=1,
               amp_veltrack=KEYS_VELTRACK, release=0.16, pan_width=0.15,
               description="Hammered tine and tone bar read by a nonlinear magnetic pickup; bark at high velocity."),
    Instrument("glass_harmonica", "Glass Harmonica", 10, mi.glass_harmonica, 55, 93, **HELD,
               attack=0.02, release=3.0, loop=mi.GLASS_LOOP, pitch_method="phase", pitch_window=(2.6, 6.0),
               pan_width=0.2,
               description="Wet-finger friction on spinning glass bowls; looped sustain with doublet beating."),
    Instrument("ombak_bronze", "Ombak Bronze", 11, mi.ombak_bronze, 48, 86, **STRUCK, release=3.0,
               pitch_method="phase", pitch_window=(0.3, 2.5), channel_offsets=ombak_offsets,
               family="artificial",
               description="Paired bronze keys detuned a few Hz (left/right) for a shimmering ombak beat."),
    Instrument("water_glass", "Water Glass Drops", 12, mi.water_glass, 48, 98, **STRUCK, release=4.0,
               pan_width=0.3, family="artificial",
               description="Droplets into tuned glasses: a bubble chirps up into a ringing glass note."),
    Instrument("aurora_pad", "Aurora Pad", 13, mi.aurora_pad, 36, 95, **HELD, attack=0.25, release=5.0,
               loop=mi.PAD_LOOP, pitch_method="center", pitch_window=(3.5, 8.5), pitch_tolerance=3.0,
               family="artificial",
               description="Drifting six-voice stereo pad morphing between two spectral bodies, with glints."),
)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build(instruments, workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for inst in instruments:
        start = time.time()
        samples = render_instrument(inst, OUT, workers=workers)
        files = write_instrument(inst, samples, OUT, BANK)
        cents = [abs(c) for s in samples for c in s["pitch_cents"]]
        manifest[inst.slug] = dict(name=inst.name, program=inst.program, family=inst.family,
                                   description=inst.description, keys=[inst.lokey, inst.hikey],
                                   roots=list(inst.roots), takes=inst.takes,
                                   velocity_layers=[[l.lovel, l.hivel] for l in inst.layers],
                                   looped=inst.loop is not None, files=files,
                                   max_abs_pitch_cents=round(max(cents), 3), samples=samples)
        print(f"{inst.slug:20s} {len(samples):4d} samples  max |pitch| {max(cents):.2f} c  "
              f"{time.time() - start:5.1f} s", flush=True)
        write_json(manifest_path, manifest)
    write_combined(manifest)


def write_combined(manifest: dict) -> None:
    presets = [preset(inst, manifest[inst.slug]["samples"]) for inst in INSTRUMENTS if inst.slug in manifest]
    write_sf2(OUT / COMBINED, presets, bank_name=BANK, bit_depth=24, sample_root=OUT,
              comment="Synthesized modal-physics instruments. No recorded audio.")
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob("*.sf2"))}
    write_json(OUT / "soundfont_sha256.json", digests)


def verify(instruments) -> None:
    report = dict(engine="libfluidsynth offline, 44.1 kHz, effects off", combined=COMBINED,
                  presets=verify_soundfont(OUT / COMBINED, instruments))
    for inst in instruments:
        verify_soundfont(OUT / f"{inst.slug}.sf2", [inst])
    write_json(OUT / "soundfont_verification.json", report)
    for r in report["presets"]:
        print(f"verified {r['preset']:20s} pitch {[c['cents'] for c in r['playback_pitch']]} "
              f"layer jumps {r['layer_boundary_jumps_db']} dB"
              + (f" loop {r['loop_sustain_change_db']} dB" if "loop_sustain_change_db" in r else ""), flush=True)


# ---------------------------------------------------------------------------
# Demos: original phrases performed by the SoundFont itself
# ---------------------------------------------------------------------------

def notes(seq, bpm, channel=0):
    """seq of (beat, beats, key, velocity) -> on/off events in seconds."""
    spb = 60.0 / bpm
    events = []
    for beat, beats, key, vel in seq:
        events.append((beat * spb, "on", channel, key, vel))
        events.append(((beat + beats) * spb, "off", channel, key, 0))
    return events


def pedal(channel, down_beats, bpm):
    spb = 60.0 / bpm
    return [(b * spb, "cc", channel, 64, 127 if down else 0) for b, down in down_beats]


def chord(beat, beats, keys, vel, spread=0.0):
    return [(beat + i * spread, beats - i * spread, k, vel - 3 * (i % 3)) for i, k in enumerate(keys)]


def demo_marimba():
    seq, prog = [], [(38, (62, 66, 69, 73)), (35, (62, 66, 69, 71)), (43, (59, 62, 66, 67)), (45, (61, 64, 66, 69))]
    for bar, (bass, tones) in enumerate(prog):
        b = bar * 4
        seq.append((b, 1, bass, 96))
        pattern = tones + tones[::-1][1:3] + (tones[1] + 12, tones[2] + 12)
        for i in range(16):
            key = pattern[i % len(pattern)] + (12 if i in (6, 7, 13) else 0)
            seq.append((b + i * 0.25, 0.25, key, 70 + 24 * (i % 4 == 0) + (i * 7) % 11))
    seq += [(16, 2, 38, 100), (16, 2, 62, 110), (16, 2, 66, 104), (16, 2, 69, 104), (16, 2, 74, 112)]
    return notes(seq, 96), 12.5


def demo_vibes(bpm=84):
    seq = chord(0, 4, (55, 58, 62, 65, 69), 80, 0.03) + chord(4, 4, (55, 58, 64, 69, 70), 84, 0.03)
    seq += chord(8, 7, (57, 60, 64, 67, 72), 88, 0.04)
    melody = [(1, 0.5, 74), (1.5, 0.5, 77), (2, 1, 81), (3, 1, 79), (5, 0.5, 76), (5.5, 0.5, 79), (6, 1, 82),
              (7, 0.75, 81), (7.75, 0.25, 79), (8.5, 3, 77)]
    seq += [(b, d, k, 100 + (k % 5)) for b, d, k in melody]
    return notes(seq, bpm) + pedal(0, [(0, True), (3.9, False), (4.0, True), (7.9, False), (8.0, True), (14, False)], bpm), 12.0


def demo_vibes_tremolo(bpm=60):
    seq = chord(0, 4, (63, 67, 70, 74, 81), 78, 0.05) + chord(4, 4, (61, 65, 68, 72, 79), 72, 0.05)
    seq += [(1, 2, 86, 92), (5, 2.5, 84, 88)]
    return notes(seq, bpm) + pedal(0, [(0, True), (3.95, False), (4.0, True), (8.5, False)], bpm), 10.0


def demo_glock():
    tune = [(0, 72), (0.5, 76), (1, 79), (1.5, 84), (2, 83), (3, 79), (4, 81), (4.5, 79), (5, 77), (5.5, 76),
            (6, 74), (7, 79), (8, 72), (8.5, 74), (9, 76), (9.5, 79), (10, 77), (11, 74), (12, 72)]
    seq = [(b, 0.5, k + 12, 90 + (int(b * 2) % 3) * 12) for b, k in tune]
    return notes(seq, 112), 9.0


def demo_celesta():
    tune = [(0, 76), (1, 79), (1.5, 78), (2, 76), (3, 83), (4, 81), (4.5, 79), (5, 78), (6, 76), (7, 71),
            (8, 72), (9, 76), (10, 75), (11, 71), (12, 76)]
    seq = [(b, 1, k + 12, 80 + (k % 4) * 8) for b, k in tune]
    for bar in range(4):
        seq += [(bar * 3, 1, (64, 69, 66, 64)[bar] + 12, 64), (bar * 3 + 1, 1, (71, 72, 71, 67)[bar] + 12, 56),
                (bar * 3 + 2, 1, (71, 72, 71, 67)[bar] + 12, 56)]
    return notes(seq, 132) + pedal(0, [(0, True), (2.9, False), (3, True), (5.9, False), (6, True), (8.9, False),
                                       (9, True), (13, False)], 132), 8.5


def demo_bells():
    seq = [(i * 1.2, 2.4, k, 100 - i * 3) for i, k in enumerate((77, 76, 74, 72, 70, 69, 67, 65))]
    seq += [(10, 8, 65, 120), (10, 8, 72, 110), (10, 8, 77, 115)]
    return notes(seq, 60), 21.0


def demo_kalimba():
    left, right = (60, 64, 67, 64, 62, 65, 69, 65), (72, 76, 79, 84, 74, 77, 81, 86)
    seq = []
    for i in range(32):
        hand = (left if i % 2 == 0 else right)[(i // 2) % 8]
        seq.append((i * 0.5, 0.5, hand, 70 + 20 * (i % 4 == 0) + (i * 5) % 9))
    seq += [(16, 2, 60, 100), (16.05, 2, 67, 90), (16.1, 2, 76, 96), (16.15, 2, 84, 104)]
    return notes(seq, 110), 13.0


def demo_music_box():
    tune = [(0, 77), (1, 81), (2, 84), (3, 82), (4, 81), (5, 79), (6, 77), (7, 79), (8, 81), (9, 77), (10, 76),
            (11, 74), (12, 72), (13, 74), (14, 76), (15, 77)]
    seq = [(b, 1, k + 12, 92) for b, k in tune]
    for bar in range(6):
        root = (65, 70, 72, 65, 70, 65)[bar]
        seq += [(bar * 3, 1, root, 70), (bar * 3 + 1, 1, root + 7, 60), (bar * 3 + 2, 1, root + 12, 60)]
    return notes(seq, 150), 9.0


def demo_handpan():
    scale = (50, 57, 58, 60, 62, 64, 65, 67, 69)
    pattern = [(0, 0, 112), (1, 3, 88), (1.5, 4, 80), (2, 1, 96), (3, 6, 92), (3.5, 5, 84), (4, 0, 108),
               (5, 7, 90), (5.5, 8, 86), (6, 2, 94), (7, 4, 84), (7.5, 3, 78)]
    seq = []
    for rep in range(2):
        seq += [(rep * 8 + b, 1.5, scale[i], v - rep * 4) for b, i, v in pattern]
    seq.append((16, 3, 50, 104))
    return notes(seq, 100), 14.0


def demo_tine_piano(bpm=80):
    prog = [((45, 57), (61, 64, 68, 71)), ((42, 54), (64, 69, 71, 76)), ((38, 50), (61, 66, 69, 73)),
            ((40, 52), (62, 66, 69, 73))]
    seq = []
    for bar, (bass, voicing) in enumerate(prog):
        b = bar * 4
        seq += [(b, 3.5, bass[0], 96), (b + 3.5, 0.5, bass[1], 78)]
        seq += chord(b, 1.5, voicing, 70 + bar * 6, 0.02) + chord(b + 2.5, 1.4, voicing, 58, 0.02)
    lick = [(1.5, 0.5, 76), (2, 0.5, 80), (2.5, 1, 81), (5.5, 0.5, 83), (6, 1.5, 80), (9.5, 0.5, 78),
            (10, 0.5, 81), (10.5, 0.5, 85), (11, 1, 81), (13.5, 0.5, 78), (14, 2, 81)]
    seq += [(b, d, k, 112 + (k % 3) * 5) for b, d, k in lick]
    return notes(seq, bpm), 13.5


def demo_glass(bpm=50):
    seq = chord(0, 3, (50, 57, 62, 65), 80) + chord(3, 3, (55, 58, 62, 67), 76) + chord(6, 3, (57, 61, 64, 69), 84)
    seq += [(0.5, 2.5, 74, 90), (3.5, 2.5, 74, 86), (6.5, 3.5, 73, 96)]
    return [e for e in notes(seq, bpm) if e[3] >= 55], 15.0


def demo_ombak():
    cells = (64, 65, 67, 71, 72, 76, 77, 79)
    seq = []
    for i in range(48):
        k = cells[(i * 3 + (i // 8)) % len(cells)]
        seq.append((i * 0.25, 0.25, k, 76 + 30 * (i % 4 == 0)))
    seq += [(0, 4, 52, 100), (4, 4, 55, 96), (8, 4, 52, 100), (12, 4, 64, 112), (12, 4, 76, 104)]
    return notes(seq, 116), 11.5


def demo_water():
    rng = np.random.default_rng(5)
    scale = (62, 64, 67, 69, 71, 74, 76, 79, 81, 83, 86)
    seq, t = [], 0.0
    while t < 14:
        seq.append((t, 0.4, int(rng.choice(scale)), int(rng.integers(55, 120))))
        t += float(rng.choice((0.25, 0.5, 0.5, 0.75, 1.0)))
    seq += [(14.5, 2, 50, 90), (14.5, 2, 62, 100), (14.5, 2, 69, 96)]
    return notes(seq, 120), 10.5


def demo_aurora(bpm=40):
    seq = chord(0, 2.9, (38, 50, 57, 64, 66, 73), 92) + chord(3, 2.9, (47, 50, 54, 59, 64, 69), 76)
    seq += chord(6, 2.9, (43, 50, 55, 61, 66, 71), 96) + chord(9, 3.5, (45, 52, 57, 62, 64, 71), 88)
    return notes(seq, bpm), 22.0


DEMOS = dict(marimba=demo_marimba, vibraphone=demo_vibes, vibraphone_tremolo=demo_vibes_tremolo,
             glockenspiel=demo_glock, celesta=demo_celesta, tubular_bells=demo_bells, kalimba=demo_kalimba,
             music_box=demo_music_box, handpan=demo_handpan, tine_piano=demo_tine_piano,
             glass_harmonica=demo_glass, ombak_bronze=demo_ombak, water_glass=demo_water, aurora_pad=demo_aurora)


def ensemble():
    """A short arrangement: pad, EP, marimba, kalimba, handpan, vibes, glass, water drops, bells."""
    bpm, spb = 88, 60 / 88
    ch = dict(pad=0, ep=1, marimba=2, kalimba=3, vibes=4, glass=5, drops=6, handpan=7, bells=8, ombak=10)
    events = []
    progression = [(38, (62, 66, 69, 73)), (35, (62, 66, 69, 71)), (31, (59, 62, 66, 69)), (33, (61, 64, 67, 69))]
    for rep in range(2):
        for bar, (bass, tones) in enumerate(progression):
            b = (rep * 4 + bar) * 4
            events += notes(chord(b, 3.95, (bass + 12, bass + 24) + tones[1:], 70), bpm, ch["pad"])
            events += notes(chord(b, 1.6, tones, 74 + rep * 18, 0.015) + chord(b + 2.5, 1.2, tones, 66, 0.015)
                            + [(b, 3.5, bass, 92)], bpm, ch["ep"])
            if rep:
                events += notes([(b + i * 0.5, 0.5, tones[(i * 2) % 4] + 12 * (i % 3 == 2), 72 + (i % 2) * 18)
                                 for i in range(8)], bpm, ch["marimba"])
                events += notes([(b + 0.25 + i, 0.5, tones[(i + 1) % 4] + 12, 88) for i in range(4)], bpm, ch["kalimba"])
            else:
                events += notes([(b + i, 1, (50, 57, 58, 62, 57, 60, 62, 64)[(i + bar * 2) % 8], 84 + 16 * (i == 0))
                                 for i in range(4)], bpm, ch["handpan"])
    melody = [(16, 2, 81), (18, 1, 78), (19, 1, 76), (20, 3, 78), (24, 1.5, 74), (25.5, 0.5, 76), (26, 2, 78),
              (28, 3.5, 73)]
    events += notes([(b, d, k, 100) for b, d, k in melody], bpm, ch["vibes"])
    events += pedal(ch["vibes"], [(16, True), (31.5, False)], bpm)
    events += notes([(0, 15.5, 74, 72), (16, 15.5, 81, 78)], bpm, ch["glass"])
    rng = np.random.default_rng(11)
    events += notes([(4 + i * 0.75 + float(rng.uniform(0, 0.2)), 0.4, int(rng.choice((86, 88, 90, 93, 95))),
                      int(rng.integers(50, 90))) for i in range(14)], bpm, ch["drops"])
    events += notes([(32, 3, 74, 110), (32, 3, 62, 100)], bpm, ch["bells"])
    events += notes([(32, 4, 38, 100), (32, 4, 50, 90), (32, 4, 57, 90), (32, 4, 66, 90)], bpm, ch["pad"])
    events += notes(chord(32, 4, (62, 66, 69, 73, 76), 96), bpm, ch["ep"])
    events += notes([(32, 3, 74, 100), (32.5, 3, 78, 92), (33, 3, 81, 88)], bpm, ch["ombak"])
    volumes = dict(pad=78, ep=104, marimba=96, kalimba=84, vibes=96, glass=58, drops=60, handpan=100, bells=70, ombak=66)
    pans = dict(pad=64, ep=58, marimba=40, kalimba=88, vibes=78, glass=64, drops=96, handpan=34, bells=70, ombak=64)
    for name, c in ch.items():
        events += [(0.0, "cc", c, 7, volumes[name]), (0.0, "cc", c, 10, pans[name])]
    return events, ch, 36 * spb + 5.0


def render_demo(audio: np.ndarray, stem: str, label: str) -> dict:
    audio = soft_limit(audio * (10 ** (-3 / 20) / (np.max(np.abs(audio)) + 1e-12)), ceiling_db=-1.0)
    canvas = SpectralCanvas(float(np.nextafter(len(audio) / SR, np.inf)), sr=SR)
    dest = OUT / "demos"
    diag = canvas.render_mix(audio, str(dest / f"{stem}.wav"), str(dest / f"{stem}.png"), label,
                             target_peak_db=-1.0, subtype="PCM_24")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(dest / f"{stem}.wav"), "-codec:a",
                    "libmp3lame", "-q:a", "2", str(dest / f"{stem}.mp3")], check=False)
    return diag


def demos(instruments) -> None:
    (OUT / "demos").mkdir(parents=True, exist_ok=True)
    summary = {}
    with OfflineSynth(reverb=True, gain=0.3) as synth:
        synth.set_reverb(0.55, 0.35, 0.8, 0.28)
        font = synth.load(OUT / COMBINED)
        for inst in instruments:
            synth.silence()
            synth.select(0, font, 0, inst.program)
            synth.cc(0, 7, 110)
            synth.cc(0, 10, 64)
            events, seconds = DEMOS[inst.slug]()
            audio = synth.perform(events, seconds)
            diag = render_demo(audio, inst.slug, f"{inst.name} - SoundFont playback")
            summary[inst.slug] = {k: diag[k] for k in ("peak_db", "active_rms_db", "weighted_centroid_hz",
                                                        "band_energy_pct", "stereo_correlation")}
            print(f"demo {inst.slug:20s} centroid {diag['weighted_centroid_hz']:7.0f} Hz", flush=True)
        if len(instruments) == len(INSTRUMENTS):
            synth.silence()
            events, ch, seconds = ensemble()
            programs = dict(pad=13, ep=9, marimba=0, kalimba=6, vibes=1, glass=10, drops=12, handpan=8, bells=5, ombak=11)
            for name, c in ch.items():
                synth.select(c, font, 0, programs[name])
            audio = synth.perform(events, seconds)
            diag = render_demo(audio, "ensemble", "Ensemble - all SoundFont playback")
            summary["ensemble"] = {k: diag[k] for k in ("peak_db", "active_rms_db", "weighted_centroid_hz",
                                                         "stereo_correlation")}
    path = OUT / "demos" / "demo_diagnostics.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(summary)
    write_json(path, old)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", help="instrument slugs to (re)build")
    parser.add_argument("--stage", choices=("all", "build", "verify", "demos"), default="all")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    chosen = [i for i in INSTRUMENTS if not args.only or i.slug in args.only]
    if args.only and len(chosen) != len(args.only):
        parser.error(f"unknown slug; choose from {[i.slug for i in INSTRUMENTS]}")
    if args.stage in ("all", "build"):
        build(chosen, args.workers)
    if args.stage in ("all", "verify"):
        verify(chosen)
    if args.stage in ("all", "demos"):
        demos(chosen)


if __name__ == "__main__":
    main()

"""Breath-driven modal wind instruments; no audio assets, wavetables or measured IRs.

The reed/lip flow and bore pressure are coupled inside the sample loop. A note
is an instruction to change breath and tube length, not a trigger for a stored
waveform. ``perform`` keeps that system running through slurred notes.

These are reduced physical models, not measured replicas of particular makes.
Numba compiles the oversampled feedback loop; all parameters remain in Python.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Sequence
import zlib

import numpy as np
from numba import njit
from scipy.signal import butter, resample_poly, sosfilt

from instruments import measure_pitch

SR = 44100


@dataclass(frozen=True)
class Wind:
    name: str
    family: str
    keys: tuple
    pressure: tuple
    opening: float
    reed_hz: float
    loss: float
    upper_loss: float
    radiation: float
    cutoff: float
    breath: float
    attack: float
    release: float
    vibrato_cents: float


VOICES = {
    "tenor_sax": Wind("Tenor Saxophone", "reed", (44, 80), (.52, .76), .40, 1850,
                      .018, .004, .82, 8500, .006, .027, .065, 13),
    "alto_sax": Wind("Alto Saxophone", "reed", (49, 85), (.51, .77), .37, 2400,
                     .019, .0038, .90, 10000, .005, .023, .060, 12),
    "clarinet": Wind("Clarinet", "cylinder", (50, 89), (.49, .72), .35, 2400,
                     .015, .0025, .52, 9000, .003, .025, .055, 3),
    "oboe": Wind("Oboe", "double_reed", (58, 89), (.50, .76), .27, 3600,
                 .022, .003, 1.05, 9500, .003, .023, .055, 8),
    "bassoon": Wind("Bassoon", "double_reed", (34, 73), (.51, .77), .30, 2300,
                    .020, .004, .92, 6500, .004, .037, .075, 7),
    "flute": Wind("Concert Flute", "jet", (60, 96), (.50, .85), .06, 0,
                  .018, .006, .38, 10000, .022, .055, .095, 9),
    "trumpet": Wind("Trumpet", "lip", (54, 82), (.78, 1.10), .80, .80,
                    .015, .002, 1.08, 10500, .002, .026, .055, 5),
    "french_horn": Wind("French Horn", "lip", (41, 77), (.78, 1.08), .80, .80,
                        .015, .002, .68, 3600, .002, .055, .100, 3),
    "trombone": Wind("Trombone", "lip", (40, 75), (.78, 1.10), .80, .80,
                     .015, .002, .90, 7200, .003, .033, .075, 5),
}


@dataclass(frozen=True)
class Note:
    """Concert-pitch MIDI key, start and gate duration in seconds.

    ``tongue=False`` slurs from a preceding note whose gate reaches this start.
    ``bend`` is an initial pitch scoop in cents, settling in about 70 ms.
    """
    start: float
    duration: float
    midi: int
    dynamic: float = .65
    tongue: bool = True
    bend: float = 0.
    end_dynamic: Optional[float] = None


def midi_hz(midi: float) -> float:
    return 440. * 2. ** ((midi - 69.) / 12.)


@njit(cache=True)
def _bore(frequency, pressure, turbulence, sr, ratios, loss, upper_loss,
          radiation, reed_hz, opening_scale, family):
    """ZOH modal impedance driven by Bernoulli volume flow.

    Z(s)/Zc = sum(A*s/(s*s + 2*sigma*s + omega*omega)).
    A=4*f0 for a cone/open pipe and 8*f0 for a closed cylindrical pipe.
    Each passive bore pole lies inside the unit circle. Breath supplies energy
    through a closing reed, an outward lip, or the jet's saturating feedback.
    Readout weights approximate frequency-dependent bell/tone-hole radiation;
    the unweighted pressure, rather than the microphone signal, feeds the reed.
    """
    n = len(frequency)
    nm = len(ratios)
    p1 = np.zeros(nm)
    p2 = np.zeros(nm)
    a = np.zeros(nm)
    b = np.zeros(nm)
    c = np.zeros(nm)
    weights = ratios ** radiation
    out = np.zeros(n)
    p = 0.
    old_flow = 0.
    gap = .08 if family == 2 else 1.
    lip_velocity = 0.
    for i in range(n):
        f0 = frequency[i]
        if i % 32 == 0:
            for k in range(nm):
                omega = 2. * np.pi * f0 * ratios[k]
                if omega >= 2. * np.pi * min(18000., .4 * sr):
                    a[k] = 0.
                    b[k] = 0.
                    c[k] = 0.
                    continue
                sigma = 2. * np.pi * f0 * (loss + upper_loss * ratios[k] ** 1.4)
                pole = np.exp(-sigma / sr)
                a[k] = 2. * pole * np.cos(omega / sr)
                b[k] = -pole * pole
                strength = (8. if family == 1 else 4.) * f0
                c[k] = strength * pole * np.sin(omega / sr) / omega
        dp = pressure[i] - p
        if family == 2:  # lip mass/spring, outward striking, with inelastic closure
            omega_lip = 2. * np.pi * f0 * reed_hz
            lip_velocity += (omega_lip ** 2 * (.08 + .7 * dp - gap)
                             - omega_lip / 5. * lip_velocity) / sr
            gap += lip_velocity / sr
            if gap < 0.:
                gap = 0.
                lip_velocity = max(0., lip_velocity) * .1
            flow = opening_scale * gap * np.sign(dp) * np.sqrt(abs(dp))
        elif family == 3:  # jet deflection driven by the fundamental bore mode
            offset = .12 + .22 * pressure[i]
            flow = opening_scale * pressure[i] * np.tanh(5. * p1[0] + offset + turbulence[i])
        else:  # damped reed mass/spring; double reeds have opposing openings
            omega_reed = 2. * np.pi * reed_hz
            lip_velocity += (omega_reed ** 2 * (1. - dp - gap)
                             - 1.5 * omega_reed * lip_velocity) / sr
            gap += lip_velocity / sr
            if gap < 0.:
                gap = 0.
                lip_velocity = max(0., lip_velocity) * .05
            effective_gap = gap ** (1.35 if family == 4 else 1.)
            flow = opening_scale * effective_gap * np.sign(dp) * np.sqrt(abs(dp))
        flow += turbulence[i] * pressure[i] * .012
        p = 0.
        mic = 0.
        for k in range(nm):
            q = a[k] * p1[k] + b[k] * p2[k] + c[k] * (flow - old_flow)
            p2[k] = p1[k]
            p1[k] = q
            p += q
            mic += q * weights[k]
        old_flow = flow
        out[i] = mic
    return out


def _family(voice: Wind) -> int:
    return {"reed": 0, "cylinder": 1, "lip": 2, "jet": 3, "double_reed": 4}[voice.family]


def _raw(voice: Wind, frequency, pressure, noise, sr: int):
    # Modes above the radiating band are lossy and omitted. Keep one common
    # mode bank throughout a phrase so legato never resets a resonator.
    ratios = np.arange(48, dtype=float) * (2 if voice.family == "cylinder" else 1) + 1.
    return _bore(frequency, pressure, noise, sr, ratios, voice.loss, voice.upper_loss,
                 voice.radiation, voice.reed_hz, voice.opening, _family(voice))


def _highpass(audio, sr, cutoff=35.):
    return sosfilt(butter(2, cutoff, btype="highpass", fs=sr, output="sos"), audio)


@lru_cache(maxsize=512)
def _tuning(slug: str, midi: int, dynamic: float, sr: int) -> tuple:
    """Calibrate the coupled system, not the nominal unloaded bore frequency.

    Lip/reed loading changes pitch. A short deterministic pressure probe finds
    a bore-length correction and reference radiation level. It is discarded;
    no waveform is cached or reused to make subsequent notes.
    """
    voice = VOICES[slug]
    rate = sr * 4
    t = np.arange(round(.95 * rate)) / rate
    target = midi_hz(midi)
    p = (voice.pressure[0] + dynamic * (voice.pressure[1] - voice.pressure[0]))
    pressure = p * (1. - np.exp(-t / voice.attack)) ** 1.5
    noise = np.zeros(len(t))
    correction = 1.
    for _ in range(3):
        raw = _raw(voice, np.full(len(t), target * correction), pressure, noise, rate)
        audio = resample_poly(_highpass(raw, rate), 1, 4)
        hz, _ = measure_pitch(audio, sr, target, start_sec=.40, end_sec=.90,
                              tolerance_ratio=.28)
        if hz is None or not np.all(np.isfinite(audio)):
            raise RuntimeError(f"{slug} {midi}: coupled model failed to speak")
        error = 1200. * np.log2(hz / target)
        if abs(error) < .3:
            break
        correction *= target / hz
    rms = float(np.std(audio[round(.45 * sr):round(.90 * sr)]))
    if rms < 1e-4 or abs(error) > 4.:
        raise RuntimeError(f"{slug} {midi}: unstable register or tuning ({error:.1f} cents, RMS {rms})")
    return correction, rms


def _validate(slug, notes, sr, seed, vibrato):
    if slug not in VOICES:
        raise ValueError(f"Unknown wind voice: {slug}; choose {', '.join(VOICES)}")
    if not isinstance(sr, (int, np.integer)) or not 22050 <= sr <= 96000:
        raise ValueError("sr must be an integer in 22050..96000")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not np.isfinite(vibrato) or not 0 <= vibrato <= 2:
        raise ValueError("vibrato must be in [0, 2]")
    if not notes:
        raise ValueError("Provide at least one Note")
    previous = -1.
    voice = VOICES[slug]
    for note in notes:
        if not isinstance(note, Note):
            raise ValueError("notes must contain Note objects")
        if not (np.isfinite(note.start) and note.start >= 0 and note.start > previous):
            raise ValueError("Notes must have distinct, increasing, nonnegative starts")
        if not np.isfinite(note.duration) or not .06 <= note.duration <= 30:
            raise ValueError("Note duration must be in [.06, 30] seconds")
        if not isinstance(note.midi, (int, np.integer)) or not voice.keys[0] <= note.midi <= voice.keys[1]:
            raise ValueError(f"{slug} concert-pitch MIDI range is {voice.keys}")
        if not np.isfinite(note.dynamic) or not 0 <= note.dynamic <= 1:
            raise ValueError("dynamic must be in [0, 1]")
        if note.end_dynamic is not None and (not np.isfinite(note.end_dynamic)
                                             or not 0 <= note.end_dynamic <= 1):
            raise ValueError("end_dynamic must be in [0, 1]")
        if not np.isfinite(note.bend) or not -100 <= note.bend <= 100:
            raise ValueError("bend must be in [-100, 100] cents")
        previous = note.start
    if notes[-1].start + notes[-1].duration > 180:
        raise ValueError("Render phrases of at most 180 seconds")
    for a, b in zip(notes, notes[1:]):
        if a.start + a.duration > b.start + .025:
            raise ValueError("Monophonic note gates may overlap by at most 25 ms")


def perform(slug: str, notes: Sequence[Note], *, sr: int = SR, seed: int = 7,
            vibrato: float = 1.) -> np.ndarray:
    """Synthesize one monophonic performance, including a 0.45-second release tail.

    Pressure, instrument motion, turbulence and pitch drift are synthesized at
    4x the output rate. Dynamic changes affect reed closure and harmonic balance
    as well as level. A slur preserves breath, reed and every bore mode.
    The return is dry mono floating audio with conservative fixed gain, not
    independently peak-normalized notes. No files are read.
    """
    notes = tuple(notes)
    _validate(slug, notes, sr, seed, vibrato)
    voice = VOICES[slug]
    rate = sr * 4
    n = round((notes[-1].start + notes[-1].duration + .45) * rate)
    t = np.arange(n) / rate
    rng = np.random.default_rng(zlib.crc32(slug.encode()) + int(seed))
    frequency = np.full(n, midi_hz(notes[0].midi))
    pressure = np.zeros(n)
    loudness = np.zeros(n)
    breath_age = np.zeros(n)
    correction_level = np.ones(n)
    bend = np.zeros(n)
    breath_start = notes[0].start
    for index, note in enumerate(notes):
        begin = round(note.start * rate)
        end = round((note.start + note.duration) * rate)
        next_begin = round(notes[index + 1].start * rate) if index + 1 < len(notes) else n
        correction, level = _tuning(slug, note.midi, round(note.dynamic, 3), sr)
        f = midi_hz(note.midi) * correction
        slur = (index > 0 and not note.tongue
                and notes[index - 1].start + notes[index - 1].duration >= note.start - .005)
        if not slur:
            breath_start = note.start
        frequency[begin:] = f
        if slur:
            length = min(round(.016 * rate), next_begin - begin)
            old = midi_hz(notes[index - 1].midi) * _tuning(
                slug, notes[index - 1].midi, round(notes[index - 1].dynamic, 3), sr)[0]
            frequency[begin:begin + length] = np.geomspace(old, f, length)
        local = np.arange(max(0, next_begin - begin)) / rate
        end_dynamic = note.dynamic if note.end_dynamic is None else note.end_dynamic
        progress = np.clip(local / note.duration, 0., 1.)
        progress = progress * progress * (3. - 2. * progress)
        dynamics = note.dynamic + (end_dynamic - note.dynamic) * progress
        end_correction, end_level = _tuning(slug, note.midi, round(end_dynamic, 3), sr)
        frequency[begin:next_begin] *= 1. + (end_correction / correction - 1.) * progress
        envelope = np.ones(len(local)) if slur else (1. - np.exp(-local / voice.attack)) ** 1.5
        # Continuous pressure over slurs; tongued transitions briefly close the flow.
        to_slur = (index + 1 < len(notes) and not notes[index + 1].tongue
                   and end >= next_begin - round(.005 * rate))
        if not to_slur:
            release_t = np.maximum(local - note.duration + min(.02, .15 * note.duration), 0.)
            envelope *= np.exp(-release_t / (voice.release / 5.))
        p = voice.pressure[0] + dynamics * (voice.pressure[1] - voice.pressure[0])
        pressure[begin:next_begin] = p * envelope
        # Separate player dynamics from changing radiation efficiency of registers.
        loudness[begin:next_begin] = .13 * (.32 + .68 * dynamics) * envelope ** .4
        correction_level[begin:next_begin] = level + (end_level - level) * progress
        if slur:
            # No gain or breath discontinuity when fingering changes the bore.
            for curve in (pressure, loudness, correction_level):
                curve[begin:begin + length] = np.linspace(curve[begin - 1],
                                                          curve[begin + length - 1], length)
        breath_age[begin:next_begin] = np.maximum(t[begin:next_begin] - breath_start, 0.)
        bend[begin:next_begin] = note.bend * np.exp(-local / .035)
    # A few control knots per second, not a repeated sample/LFO cycle.
    def motion(hz):
        knots = rng.standard_normal(max(5, round(t[-1] * hz) + 3))
        curve = np.interp(t, np.linspace(0., t[-1], len(knots)), knots)
        return sosfilt(butter(2, hz, fs=rate, output="sos"), curve)
    pressure *= 1. + .007 * motion(7.) + .012 * motion(1.7)
    onset = np.clip((breath_age - .25) / .5, 0., 1.)
    vib_phase = 2. * np.pi * (5.05 * t + .06 * np.cumsum(motion(1.2)) / rate)
    cents = bend + 1.2 * motion(3.) + vibrato * voice.vibrato_cents * onset * np.sin(vib_phase)
    frequency *= 2. ** (cents / 1200.)
    noise = rng.standard_normal(n)
    noise = sosfilt(butter(2, min(11000., .4 * rate), fs=rate, output="sos"), noise)
    # Smaller aerodynamic fluctuations excite the bore; air escaping at the
    # mouthpiece/embouchure also radiates directly, with pressure-dependent level.
    raw = _raw(voice, frequency, pressure, .035 * noise, rate)
    raw = _highpass(raw, rate)
    radiation = sosfilt(butter(2, min(voice.cutoff, .4 * rate), fs=rate, output="sos"), raw)
    air = sosfilt(butter(2, (750., min(9000., .4 * rate)), btype="bandpass", fs=rate,
                         output="sos"), noise)
    audio = radiation / correction_level * loudness
    audio += voice.breath * pressure ** 1.4 * air * (.5 + loudness / .13)
    audio = resample_poly(audio, 1, 4)
    # Very quiet generated key/valve motion. It accompanies a change of fingering,
    # rather than repeating as an identical attack sound on every note.
    for before, after in zip(notes, notes[1:]):
        if before.midi == after.midi:
            continue
        begin = max(0, round((after.start - .004) * sr))
        count = min(round(.032 * sr), len(audio) - begin)
        local = np.arange(count) / sr
        click = rng.standard_normal(count) * np.exp(-local / .0035)
        click += .4 * np.sin(2. * np.pi * (850 + rng.uniform(-120, 120)) * local) * np.exp(-local / .008)
        click *= 1. - np.exp(-local / .0004)
        audio[begin:begin + count] += .0012 * click
    # Smooth endpoints only; physical breath release already ends well before this.
    edge = min(round(.012 * sr), len(audio) // 2)
    ramp = .5 - .5 * np.cos(np.linspace(0., np.pi, edge))
    audio[:edge] *= ramp
    audio[-edge:] *= ramp[::-1]
    if not np.all(np.isfinite(audio)) or np.max(np.abs(audio)) > 4.:
        raise RuntimeError(f"{slug}: physical model diverged")
    return audio


def synthesize(slug: str, midi: int, *, dynamic: float = .65, duration: float = 2.,
               seed: int = 7, vibrato: float = 1., bend: float = 0.) -> np.ndarray:
    """Convenience note render; duration is the gate, followed by 0.45 s of tail."""
    return perform(slug, [Note(0., duration, midi, dynamic, bend=bend)], sr=SR,
                   seed=seed, vibrato=vibrato)

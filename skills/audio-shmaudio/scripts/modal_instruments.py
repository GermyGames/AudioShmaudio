"""Modal-physics voices for sample packs: mallets, tines, bells, glass, and pads.

Every voice is computed from synthesized mechanical parameters (beam and plate
mode ratios, decay laws, contact forces, resonator coupling). No recorded audio,
measured impulse responses, or external sample material is used.

A voice is called as ``voice(midi, dynamic, take, sr=SR)``:

- ``dynamic`` in ``[0, 1]`` is the playing strength. It changes contact time,
  contact stiffness, and nonlinear response, so loud notes are brighter for
  physical reasons rather than through an EQ.
- ``take`` selects performance variation (strike position, timing) while the
  instrument itself (bar tuning errors, mode splits) stays fixed per note.

Voices return float64 audio at an arbitrary level: mono ``(n,)`` or stereo
``(n, 2)``. ``sample_pack.build_pack`` adds the lead-in, normalizes layers, and
handles loops.
"""
from __future__ import annotations

import math
import zlib
from functools import lru_cache
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, fftconvolve, lfilter, resample_poly, sosfilt

from instruments import resonant_lowpass, saturate
from procedural import FoleyLayer, modal_filter

SR = 44100
LN_1000 = 6.907755278982137  # T60 -> exponential rate

# (frequency_hz, t60_sec, amplitude, phase_rad)
Partial = Tuple[float, float, float, float]

# Roots of the Euler-Bernoulli frequency equations: cos(b)cosh(b) = 1 (free-free)
# and cos(b)cosh(b) = -1 (clamped-free). Mode n frequency scales with b_n ** 2.
_BETA = {
    "free": (4.730041, 7.853205, 10.995608, 14.137165, 17.278760, 20.420352, 23.561945, 26.703538),
    "clamped": (1.875104, 4.694091, 7.854757, 10.995541, 14.137168, 17.278760),
}


def midi_hz(midi: float) -> float:
    return 440.0 * 2.0 ** ((float(midi) - 69.0) / 12.0)


def beam_ratios(kind: str, count: int) -> Tuple[float, ...]:
    """Frequency ratios of a uniform beam ('free' = free-free bar, 'clamped' = cantilever tine)."""
    beta = _BETA[kind]
    if not 1 <= count <= len(beta):
        raise ValueError(f"count must be in 1..{len(beta)}")
    return tuple((b / beta[0]) ** 2 for b in beta[:count])


def _raw_shape(kind: str, index: int, x: np.ndarray) -> np.ndarray:
    b = _BETA[kind][index]
    bx = b * np.asarray(x, dtype=np.float64)
    if kind == "free":
        s = (math.cosh(b) - math.cos(b)) / (math.sinh(b) - math.sin(b))
        return np.cosh(bx) + np.cos(bx) - s * (np.sinh(bx) + np.sin(bx))
    s = (math.cosh(b) + math.cos(b)) / (math.sinh(b) + math.sin(b))
    return np.cosh(bx) - np.cos(bx) - s * (np.sinh(bx) - np.sin(bx))


@lru_cache(maxsize=None)
def _shape_scale(kind: str, index: int) -> float:
    return float(np.max(np.abs(_raw_shape(kind, index, np.linspace(0.0, 1.0, 4001)))))


def beam_shape(kind: str, index: int, x: float) -> float:
    """Signed mode shape (max |shape| = 1) of beam mode ``index`` at position ``x`` in [0, 1]."""
    if not 0.0 <= x <= 1.0:
        raise ValueError("Beam position must be in [0, 1]")
    return float(_raw_shape(kind, index, np.array([x]))[0] / _shape_scale(kind, index))


def contact_pulse(contact_sec: float, sharpness: float = 1.5, sr: int = SR, rise: float = 0.4) -> np.ndarray:
    """Unit-area contact force pulse lasting ``contact_sec``.

    Felt, yarn, rubber, and skin are hysteretic: force rises faster than it
    falls (``rise`` is the fraction of contact spent compressing). The
    asymmetry fills in the exact spectral zeros a symmetric pulse would cut
    into the upper modes. ``sharpness`` > 1 concentrates force at the peak.
    Unit area keeps low frequencies level-independent, so the pulse acts
    purely as the mallet's spectral filter.
    """
    if not np.isfinite(contact_sec) or contact_sec <= 0.0:
        raise ValueError("Contact time must be positive")
    if not np.isfinite(sharpness) or sharpness <= 0.0:
        raise ValueError("Sharpness must be positive")
    if not 0.05 <= rise <= 0.95:
        raise ValueError("Rise fraction must be in [0.05, 0.95]")
    length = contact_sec * sr
    count = max(1, int(math.ceil(length)))
    t = (np.arange(count) + 0.5) / length
    up = np.sin(0.5 * np.pi * np.clip(t / rise, 0.0, 1.0))
    down = np.cos(0.5 * np.pi * np.clip((t - rise) / (1.0 - rise), 0.0, 1.0))
    pulse = np.where(t < rise, up, np.where(t < 1.0, down, 0.0)) ** sharpness
    if pulse.sum() <= 0.0:
        pulse = np.ones(1)
    return pulse / pulse.sum()


def decaying_partials(partials: Iterable[Partial], n: int, sr: int = SR) -> np.ndarray:
    """Sum exponentially decaying sinusoids; each stops computing below -120 dB."""
    out = np.zeros(n, dtype=np.float64)
    ceiling = 0.47 * sr
    for freq, t60, amp, phase in partials:
        if amp == 0.0 or not 0.0 < freq < ceiling:
            continue
        if not np.isfinite(t60) or t60 <= 0.0:
            raise ValueError("Partial T60 must be positive")
        taper = min(1.0, (ceiling - freq) / (0.06 * sr))
        count = min(n, int(math.ceil(2.0 * t60 * sr)) + 1)
        t = np.arange(count) / sr
        out[:count] += amp * taper * np.exp(-LN_1000 * t / t60) * np.sin(2.0 * np.pi * freq * t + phase)
    return out


def struck(partials: Sequence[Partial], pulse: np.ndarray, n: int, sr: int = SR) -> np.ndarray:
    """Response of decaying modes to a finite contact force (exact convolution)."""
    return fftconvolve(decaying_partials(partials, n, sr), pulse)[:n]


def doublet(freq: float, split_hz: float, t60: float, amp: float, phase: float,
            partner: float) -> Tuple[Partial, Partial]:
    """A mode at ``freq`` plus a weaker split partner ``split_hz`` above it.

    Real bars, tubes, and shells split degenerate modes slightly, so they beat
    slowly. With slow beats the ear follows the stronger component, so it stays
    exactly on ``freq`` (``partner`` < 1 is the relative partner amplitude).
    """
    if not 0.0 <= partner < 1.0:
        raise ValueError("Partner amplitude must be in [0, 1)")
    return (freq, t60, amp, phase), (freq + split_hz, t60, amp * partner, phase)


def tail_fade(audio: np.ndarray, sr: int, fade_sec: float) -> np.ndarray:
    """Raised-cosine fade over the last ``fade_sec`` seconds (in place, returns audio)."""
    count = min(int(round(fade_sec * sr)), audio.shape[0] // 2)
    if count >= 2:
        ramp = 0.5 + 0.5 * np.cos(np.pi * (np.arange(count) + 1) / count)
        audio[-count:] *= ramp if audio.ndim == 1 else ramp[:, None]
    return audio


def highpass(audio: np.ndarray, sr: int, hz: float, order: int = 2) -> np.ndarray:
    return sosfilt(butter(order, hz, btype="highpass", fs=sr, output="sos"), audio, axis=0)


def lowpass(audio: np.ndarray, sr: int, hz: float, order: int = 2) -> np.ndarray:
    return sosfilt(butter(order, min(hz, 0.45 * sr), btype="lowpass", fs=sr, output="sos"), audio, axis=0)


def _seed(*parts: object) -> int:
    return zlib.crc32(repr(parts).encode())


def _rng(*parts: object) -> np.random.Generator:
    return np.random.default_rng(_seed(*parts))


def _db(value: float) -> float:
    return 10.0 ** (value / 20.0)


def _noise_strike(n: int, sr: int, seed: int, *, duration: float, band: Tuple[float, float],
                  level: float, time: float = 0.0, modes: Sequence = ()) -> np.ndarray:
    layer = FoleyLayer(n, sr, seed)
    layer.contact(time, duration, band=band, gain=level, modes=modes)
    return layer.audio.astype(np.float64)


def _slow_noise(rng: np.random.Generator, n: int, sr: int, hz: float) -> np.ndarray:
    """Zero-mean, unit-std noise band-limited below ``hz`` (for drift and pressure)."""
    count = max(4, int(n * hz * 4 / sr) + 4)
    knots = rng.standard_normal(count)
    x = np.interp(np.arange(n) * (count - 1) / max(n - 1, 1), np.arange(count), knots)
    x = lowpass(x, sr, hz, order=2)
    x -= x.mean()
    return x / max(float(np.std(x)), 1e-9)


# ---------------------------------------------------------------------------
# Struck bars with tuned resonators
# ---------------------------------------------------------------------------

def _bar_partials(f0: float, ratios: Sequence[float], levels_db: Sequence[float], t60s: Sequence[float],
                  strike_x: float, ref_x: float, shape_index: Sequence[Optional[int]]) -> list:
    """Bar mode list; each mode's level follows its mode shape at the strike point."""
    partials = []
    for ratio, level, t60, index in zip(ratios, levels_db, t60s, shape_index):
        weight = 1.0
        if index is not None:
            ref = abs(beam_shape("free", index, ref_x))
            weight = beam_shape("free", index, strike_x) / max(ref, 0.05)
            weight = float(np.clip(weight, -2.5, 2.5))
        partials.append((f0 * ratio, t60, _db(level) * weight, 0.0))
    return partials


def _tube(signal: np.ndarray, sr: int, f0: float, q: float, max_t60: float) -> np.ndarray:
    """Tuned resonator driven by the bar fundamental (tube pressure blooms over ~T60/7)."""
    t60 = float(np.clip(2.2 * q / f0, 0.03, max_t60))
    return modal_filter(signal, sr, ((f0, t60, 1.0),))


def marimba(midi: int, dynamic: float, take: int, sr: int = SR) -> np.ndarray:
    """Rosewood marimba bar (undercut tuning 1:4:10) over a tuned tube, yarn mallet."""
    f0 = midi_hz(midi)
    reg = f0 / 261.63
    bar = _rng("marimba-bar", midi)
    play = _rng("marimba-play", midi, take, round(dynamic, 3))
    t60 = float(np.clip(1.3 * reg ** -0.72, 0.17, 3.6))
    n = int(round(float(np.clip(1.1 * t60 + 0.35, 0.9, 4.2)) * sr))
    # Undercutting tunes mode 2 to 4x and mode 3 to ~10x; the top octave's
    # third mode is left wherever the short bar puts it.
    r2 = 3.98 + bar.uniform(-0.025, 0.025)
    r3 = (9.9 + bar.uniform(-0.12, 0.12)) if midi <= 84 else (8.9 + bar.uniform(-0.4, 0.4))
    r4 = 16.8 + bar.uniform(-0.7, 0.7)
    ratios = (1.0, r2, r3, r4, 2.93 + bar.uniform(-0.1, 0.1), 6.4 + bar.uniform(-0.3, 0.3))
    levels = (0.0, -1.5, -5.0, -14.0, -25.0, -29.0)
    t60s = (t60, t60 * r2 ** -0.95, t60 * r3 ** -0.95, t60 * r4 ** -1.0, 0.045, 0.025)
    strike_x = (0.455, 0.405)[take % 2] + play.uniform(-0.008, 0.008)
    partials = _bar_partials(f0, ratios, levels, t60s, strike_x, 0.43, (0, 1, 2, 3, None, None))

    contact = 1.0e-3 * reg ** -0.32 * (1.85 - 1.15 * dynamic)
    pulse = contact_pulse(contact, 1.5, sr)
    fundamental = struck(partials[:1], pulse, n, sr)
    upper = struck(partials[1:], pulse, n, sr)
    tube_gain = 1.25 * float(np.clip((96 - midi) / 30.0, 0.35, 1.0))
    tube = _tube(fundamental, sr, f0 * (1.0 + bar.uniform(-0.002, 0.002)), 32.0, 0.42)
    audio = 0.42 * fundamental + upper + tube_gain * tube
    peak_ref = float(np.max(np.abs(audio))) + 1e-12
    knock = _noise_strike(n, sr, _seed("marimba-knock", midi, take), duration=0.007 + 0.006 / reg ** 0.3,
                          band=(min(180 * reg ** 0.5, 2000), min(2600 * reg ** 0.4, 9000)),
                          level=peak_ref * 0.018 * (0.35 + dynamic))
    audio += knock
    return tail_fade(highpass(audio, sr, 25.0), sr, min(0.5, 0.25 * n / sr))


def vibraphone(midi: int, dynamic: float, take: int, sr: int = SR, motor_hz: float = 0.0) -> np.ndarray:
    """Aluminium vibraphone bar (1:4:10) with resonator; ``motor_hz`` > 0 adds disc tremolo."""
    f0 = midi_hz(midi)
    reg = f0 / 349.23
    bar = _rng("vibe-bar", midi)
    play = _rng("vibe-play", midi, take, round(dynamic, 3))
    t60 = float(np.clip(10.0 * reg ** -0.65, 3.0, 15.0))
    dur = float(np.clip(t60 * 0.75, 3.6, 8.5))
    n = int(round(dur * sr))
    r2 = 3.99 + bar.uniform(-0.02, 0.02)
    r3 = (9.85 + bar.uniform(-0.15, 0.15)) if midi <= 77 else (9.2 + bar.uniform(-0.3, 0.3))
    r4 = 15.9 + bar.uniform(-0.6, 0.6)
    strike_x = (0.46, 0.415)[take % 2] + play.uniform(-0.006, 0.006)
    ratios = (1.0, r2, r3, r4, 2.88)
    levels = (0.0, -3.5, -10.0, -22.0, -32.0)
    t60s = (t60, t60 * 0.15, t60 * 0.045, t60 * 0.012, 0.08)
    partials = _bar_partials(f0, ratios, levels, t60s, strike_x, 0.43, (0, 1, 2, 3, None))
    # Mode 2 is a split pair: slow shimmer in the bell partial.
    p2 = partials[1]
    partials[1:2] = doublet(p2[0], 0.3 + 0.25 * bar.random(), p2[1], p2[2], 0.0, 0.45)

    contact = 0.75e-3 * reg ** -0.35 * (1.9 - 1.2 * dynamic)
    pulse = contact_pulse(contact, 1.5, sr)
    fundamental = struck(partials[:1], pulse, n, sr)
    upper = struck(partials[1:], pulse, n, sr)
    tube = _tube(fundamental, sr, f0, 55.0, 0.55)
    if motor_hz > 0.0:
        # Rotating butterfly discs open and close the resonator tops.
        t = np.arange(n) / sr
        phase = (0.15, 0.62)[take % 2] * 2 * np.pi
        tube *= 1.0 - 0.82 * (0.5 - 0.5 * np.cos(2 * np.pi * motor_hz * t + phase))
    audio = 0.4 * fundamental + upper + 1.1 * tube
    peak_ref = float(np.max(np.abs(audio))) + 1e-12
    audio += _noise_strike(n, sr, _seed("vibe-clink", midi, take), duration=0.003,
                           band=(2500.0, 10000.0), level=peak_ref * 0.012 * dynamic ** 1.5)
    return tail_fade(highpass(audio, sr, 30.0), sr, min(1.8, 0.3 * dur))


def vibraphone_tremolo(midi: int, dynamic: float, take: int, sr: int = SR) -> np.ndarray:
    return vibraphone(midi, dynamic, take, sr, motor_hz=4.8)


def glockenspiel(midi: int, dynamic: float, take: int, sr: int = SR) -> np.ndarray:
    """Rectangular steel bar (thick-beam ratios 1 : 2.71 : 5.15 : 8.43), brass mallet."""
    f0 = midi_hz(midi)
    reg = f0 / 783.99
    bar = _rng("glock-bar", midi)
    play = _rng("glock-play", midi, take, round(dynamic, 3))
    t60 = float(np.clip(3.3 * reg ** -0.7, 0.9, 4.6))
    n = int(round(float(np.clip(t60 + 0.4, 1.4, 4.6)) * sr))
    ratios = (1.0, 2.71 + bar.uniform(-0.03, 0.03), 5.15 + bar.uniform(-0.06, 0.06),
              8.43 + bar.uniform(-0.1, 0.1), 3.62 + bar.uniform(-0.1, 0.1))
    levels = (0.0, -4.0, -9.0, -16.0, -24.0)
    t60s = tuple(t60 * r ** -0.6 for r in ratios[:4]) + (0.12,)
    strike_x = (0.47, 0.43)[take % 2] + play.uniform(-0.006, 0.006)
    partials = _bar_partials(f0, ratios, levels, t60s, strike_x, 0.44, (0, 1, 2, 3, None))
    partials[0:1] = doublet(f0, 0.18 + 0.2 * bar.random(), t60, partials[0][2], 0.0, 0.25)
    pulse = contact_pulse(0.22e-3 * (1.7 - 0.9 * dynamic), 1.4, sr)
    audio = struck(partials, pulse, n, sr)
    peak_ref = float(np.max(np.abs(audio))) + 1e-12
    audio += _noise_strike(n, sr, _seed("glock-tick", midi, take), duration=0.0018,
                           band=(4000.0, 14000.0), level=peak_ref * 0.03 * dynamic ** 1.3)
    return tail_fade(highpass(audio, sr, 120.0), sr, 0.35)


def celesta(midi: int, dynamic: float, take: int, sr: int = SR) -> np.ndarray:
    """Steel plates over wooden resonator boxes, struck by felt hammers through a key action."""
    f0 = midi_hz(midi)
    reg = f0 / 523.25
    bar = _rng("celesta-plate", midi)
    play = _rng("celesta-play", midi, take, round(dynamic, 3))
    t60 = float(np.clip(2.5 * reg ** -0.6, 0.6, 3.6))
    n = int(round(float(np.clip(t60 + 0.45, 1.2, 4.0)) * sr))
    ratios = (1.0, 2.76 + bar.uniform(-0.04, 0.04), 5.40 + bar.uniform(-0.08, 0.08), 3.7)
    levels = (0.0, -9.0, -17.0, -28.0)
    t60s = (t60, t60 * 0.45, t60 * 0.22, 0.06)
    strike_x = (0.45, 0.42)[take % 2] + play.uniform(-0.006, 0.006)
    partials = _bar_partials(f0, ratios, levels, t60s, strike_x, 0.44, (0, 1, 2, None))
    contact = 0.85e-3 * reg ** -0.3 * (1.6 - 0.8 * dynamic)
    pulse = contact_pulse(contact, 2.0 + 0.6 * dynamic, sr)
    fundamental = struck(partials[:1], pulse, n, sr)
    upper = struck(partials[1:], pulse, n, sr)
    box = _tube(fundamental, sr, f0, 22.0, 0.25)
    audio = 0.5 * fundamental + upper + 0.9 * box
    peak_ref = float(np.max(np.abs(audio))) + 1e-12
    # Wooden key action: soft thock with two key-lever modes.
    audio += _noise_strike(n, sr, _seed("celesta-action", midi, take), duration=0.009,
                           band=(120.0, 1100.0), level=peak_ref * 0.025 * (0.4 + dynamic),
                           modes=((185.0, 0.05, 0.5), (430.0, 0.03, 0.3)))
    return tail_fade(highpass(audio, sr, 60.0), sr, 0.35)


def tubular_bell(midi: int, dynamic: float, take: int, sr: int = SR) -> np.ndarray:
    """Brass chime: free-free tube modes; the strike note is half the 4th mode's frequency."""
    strike_note = midi_hz(midi)
    reg = strike_note / 261.63
    tube = _rng("chime-tube", midi)
    play = _rng("chime-play", midi, take, round(dynamic, 3))
    ratios = beam_ratios("free", 8)
    f4 = 2.0 * strike_note
    freqs = [f4 * r / ratios[3] for r in ratios]
    levels = (-34.0, -17.0, -6.0, 0.0, -1.5, -4.0, -8.0, -13.0)
    t60_4 = float(np.clip(13.0 * reg ** -0.5, 7.0, 16.0))
    dur = 9.0
    n = int(round(dur * sr))
    partials = []
    for k, (freq, level) in enumerate(zip(freqs, levels)):
        t60 = float(min(t60_4 * (freq / f4) ** -0.8, 24.0))
        split = 0.2 + 0.9 * tube.random()
        partials.extend(doublet(freq, split, t60, _db(level), tube.uniform(0, 0.3), 0.5))
    contact = 0.5e-3 * (1.7 - 0.9 * dynamic) * (1.0 + play.uniform(-0.05, 0.05))
    pulse = contact_pulse(contact, 1.5, sr)
    audio = struck(partials, pulse, n, sr)
    peak_ref = float(np.max(np.abs(audio))) + 1e-12
    audio += _noise_strike(n, sr, _seed("chime-clank", midi, take), duration=0.004,
                           band=(1500.0, 9000.0), level=peak_ref * 0.025 * dynamic ** 1.5)
    return tail_fade(highpass(audio, sr, 40.0), sr, 2.6)


# ---------------------------------------------------------------------------
# Plucked tines and combs on soundboxes
# ---------------------------------------------------------------------------

def _released_tine(f0: float, ratios: Sequence[float], levels: Sequence[float], t60s: Sequence[float],
                   release_sec: float, n: int, sr: int) -> np.ndarray:
    """Tine released from static deflection: cosine-phase modes, onset smoothed by a one-pole
    with time constant ``release_sec`` (the finger or pin slipping off the tip)."""
    partials = [(f0 * r, t, a, np.pi / 2) for r, a, t in zip(ratios, levels, t60s)]
    pole = math.exp(-1.0 / max(release_sec * sr, 1e-3))
    return lfilter([1.0 - pole], [1.0, -pole], decaying_partials(partials, n, sr))


def kalimba(midi: int, dynamic: float, take: int, sr: int = SR) -> np.ndarray:
    """Steel cantilever tine (1 : 6.27 : 17.55) on a hollow wooden box, thumb pluck."""
    f0 = midi_hz(midi)
    reg = f0 / 261.63
    tine = _rng("kalimba-tine", midi)
    play = _rng("kalimba-play", midi, take, round(dynamic, 3))
    cant = beam_ratios("clamped", 3)
    r2 = cant[1] * (1.0 + tine.uniform(-0.03, 0.05))
    r3 = cant[2] * (1.0 + tine.uniform(-0.03, 0.03))
    t60 = float(np.clip(3.8 * reg ** -0.55, 1.3, 5.0))
    n = int(round(float(np.clip(t60 + 0.4, 1.8, 5.0)) * sr))
    level2 = _db(-11.0 + 7.0 * dynamic + play.uniform(-1.5, 1.5))
    level3 = _db(-33.0 + 8.0 * dynamic)
    t60s = (t60, float(np.clip(0.32 * reg ** -0.4, 0.08, 0.45)), 0.05)
    release = (0.25 - 0.17 * dynamic) * 1e-3 * (1.0 + play.uniform(-0.1, 0.1))
    tine_sig = _released_tine(f0, (1.0, r2, r3), (1.0, level2, level3), t60s, release, n, sr)
    peak_ref = float(np.max(np.abs(tine_sig))) + 1e-12
    thump = _noise_strike(n, sr, _seed("kalimba-thumb", midi, take), duration=0.012,
                          band=(60.0, 520.0), level=peak_ref * 0.05 * (0.35 + dynamic))
    click = _noise_strike(n, sr, _seed("kalimba-click", midi, take), duration=0.0015,
                          band=(2500.0, 9000.0), level=peak_ref * 0.012 * dynamic)
    drive = tine_sig + thump
    box = modal_filter(drive, sr, ((228.0, 0.06, 1.0), (472.0, 0.035, 0.55), (835.0, 0.028, 0.45),
                                   (1340.0, 0.02, 0.32), (2120.0, 0.014, 0.2)))
    audio = tine_sig + 0.55 * box + click
    return tail_fade(highpass(audio, sr, 45.0), sr, 0.45)


def music_box(midi: int, dynamic: float, take: int, sr: int = SR) -> np.ndarray:
    """Steel comb tooth plucked by a cylinder pin on a resonant wooden case."""
    f0 = midi_hz(midi)
    reg = f0 / 523.25
    tooth = _rng("musicbox-tooth", midi)
    play = _rng("musicbox-play", midi, take, round(dynamic, 3))
    # Lead weights under the low teeth lower mode 1 more than mode 2.
    weighted = float(np.clip((76 - midi) / 16.0, 0.0, 1.0))
    r2 = (6.27 + 2.1 * weighted) * (1.0 + tooth.uniform(-0.02, 0.02))
    r3 = (17.55 + 4.0 * weighted) * (1.0 + tooth.uniform(-0.02, 0.02))
    t60 = float(np.clip(2.6 * reg ** -0.45, 0.9, 3.4))
    n = int(round(float(np.clip(t60 + 0.35, 1.5, 3.8)) * sr))
    t60s = (t60, float(np.clip(0.4 * reg ** -0.3, 0.1, 0.5)), 0.06)
    release = (0.07 - 0.04 * dynamic) * 1e-3
    tooth_sig = _released_tine(f0, (1.0, r2, r3), (1.0, _db(-11.0 + 5.0 * dynamic), _db(-26.0 + 5 * dynamic)),
                               t60s, release, n, sr)
    peak_ref = float(np.max(np.abs(tooth_sig))) + 1e-12
    tick = _noise_strike(n, sr, _seed("musicbox-pin", midi, take), duration=0.0016,
                         band=(2200.0, 9500.0), level=peak_ref * 0.03 * (0.4 + dynamic))
    case = modal_filter(tooth_sig + tick, sr, ((395.0, 0.05, 0.6), (760.0, 0.04, 1.0), (1290.0, 0.03, 0.8),
                                                (2150.0, 0.022, 0.6), (3350.0, 0.016, 0.4)))
    audio = 0.8 * tooth_sig + 0.7 * case + 0.5 * tick
    return tail_fade(highpass(audio, sr, 120.0), sr, 0.4)


def handpan(midi: int, dynamic: float, take: int, sr: int = SR) -> np.ndarray:
    """Nitrided steel note field tuned 1 : 2 : 3 (split pairs) over a Helmholtz cavity."""
    f0 = midi_hz(midi)
    reg = f0 / 220.0
    field = _rng("handpan-field", midi)
    play = _rng("handpan-play", midi, take, round(dynamic, 3))
    t60 = float(np.clip(5.2 * reg ** -0.4, 2.4, 7.0))
    n = int(round(float(np.clip(0.85 * t60 + 0.6, 2.6, 6.5)) * sr))
    cents = field.uniform(-2.5, 2.5, size=2)
    spec = ((1.0, 0.0, t60), (2.0 * 2 ** (cents[0] / 1200), -5.0 - 2.0 * (1 - dynamic), t60 * 0.55),
            (3.0 * 2 ** (cents[1] / 1200), -11.0 - 3.0 * (1 - dynamic), t60 * 0.35))
    partials = []
    for ratio, level, decay in spec:
        partials.extend(doublet(f0 * ratio, 0.15 + 0.55 * field.random(), decay, _db(level), 0.0, 0.55))
    for ratio, level in ((1.47, -30.0), (2.41, -31.0), (4.3, -34.0)):
        partials.append((f0 * ratio * (1 + field.uniform(-0.02, 0.02)), 0.35, _db(level), 0.0))
    contact = (3.2 - 1.8 * dynamic) * 1e-3 * reg ** -0.2 * (1.0 + play.uniform(-0.08, 0.08))
    pulse = contact_pulse(contact, 1.6, sr)
    audio = struck(partials, pulse, n, sr)
    peak_ref = float(np.max(np.abs(audio))) + 1e-12
    audio += _noise_strike(n, sr, _seed("handpan-skin", midi, take), duration=0.006,
                           band=(250.0, 2600.0), level=peak_ref * 0.03 * (0.3 + dynamic))
    cavity = modal_filter(audio, sr, ((92.0, 0.22, 1.0),))
    audio = audio + 0.35 * cavity
    return tail_fade(highpass(audio, sr, 40.0), sr, 0.9)


# ---------------------------------------------------------------------------
# Electromechanical tine piano
# ---------------------------------------------------------------------------

def tine_piano(midi: int, dynamic: float, take: int, sr: int = SR) -> np.ndarray:
    """Hammered tine + tone-bar fork read by a nonlinear electromagnetic pickup.

    The pickup voltage is d/dt of the flux, a nonlinear function of the tine
    tip's offset from the pole piece. Harder strikes swing the tip further
    into the nonlinearity, producing the characteristic 'bark' physically.
    """
    f0 = midi_hz(midi)
    reg = f0 / 261.63
    fork = _rng("tine-fork", midi)
    play = _rng("tine-play", midi, take, round(dynamic, 3))
    os_factor = 4
    osr = sr * os_factor
    t60 = float(np.clip(8.5 * reg ** -0.6, 1.4, 16.0))
    dur = float(np.clip(0.8 * t60, 2.2, 8.0))
    n = int(round(dur * sr))
    on = n * os_factor
    r2 = 6.6 + fork.uniform(-0.25, 0.25)
    r3 = 18.2 + fork.uniform(-0.6, 0.6)
    t60s = (t60, float(np.clip(0.55 * reg ** -0.45, 0.07, 0.8)), 0.04)
    # Displacement in units of the pickup gap. The hammer strikes near the clamp,
    # so the second cantilever mode gets proportionally more displacement.
    amp = 0.35 + 0.95 * dynamic ** 1.4
    ding = 0.05 * (0.45 + dynamic) * reg ** 0.25
    partials = list(doublet(f0, 0.22 + 0.25 * fork.random(), t60, 1.0, 0.0, 0.12))
    partials += [(f0 * r2, t60s[1], ding, 0.0), (f0 * r3, t60s[2], 0.012 * (0.4 + dynamic), 0.0)]
    contact = (1.7 - 0.8 * dynamic) * 1e-3 * reg ** -0.4 * (1.0 + play.uniform(-0.05, 0.05))
    pulse = contact_pulse(contact, 2.0 + 0.5 * dynamic, osr)
    x = struck(partials, pulse, on, osr)
    x *= amp / (float(np.max(np.abs(x))) + 1e-12)
    # Flux 1/sqrt((x - x0)^2 + h^2): offset x0 voices the fundamental vs 2nd harmonic.
    x0 = 0.62 + fork.uniform(-0.06, 0.06)
    flux = 1.0 / np.sqrt((x - x0) ** 2 + 1.0)
    volts = np.gradient(flux) * osr
    slope0 = abs(x0) / (x0 ** 2 + 1.0) ** 1.5
    volts /= 2.0 * np.pi * f0 * slope0
    audio = resample_poly(volts, 1, os_factor)[:n]
    audio = resonant_lowpass(audio, sr, min(5000.0, 0.4 * sr), q=0.8)
    audio = saturate(audio, sr, drive=1.15, bias=0.09, dc_block_hz=12.0)
    # A faint acoustic hammer knock leaks into the pickup.
    peak_ref = float(np.max(np.abs(audio))) + 1e-12
    audio += _noise_strike(n, sr, _seed("tine-knock", midi, take), duration=0.006,
                           band=(150.0, 1500.0), level=peak_ref * 0.006 * (0.3 + dynamic))
    return tail_fade(highpass(audio, sr, 22.0), sr, min(1.5, 0.3 * dur))


# ---------------------------------------------------------------------------
# Sustained voices (looped by sample_pack)
# ---------------------------------------------------------------------------

# Loop regions (start, end, crossfade in seconds from the voice's first sample).
# Sustained voices quantize every deterministic component to whole cycles over
# the loop length, so the loop is periodic by construction and only their
# noise layers rely on the crossfade.
GLASS_LOOP = (2.6, 6.9, 1.2)
PAD_LOOP = (3.4, 9.2, 1.8)


def loop_period(loop: Tuple[float, float, float], sr: int = SR) -> float:
    """Loop length in seconds exactly as ``sample_pack.bake_loop`` rounds it to samples."""
    return (round(loop[1] * sr) - round(loop[0] * sr)) / sr


def whole_cycles(freq: float, period: float) -> float:
    """Nearest frequency completing an integer number of cycles in ``period``."""
    return max(1.0, round(freq * period)) / period


def periodic_wobble(rng: np.random.Generator, n: int, sr: int, period: float,
                    cycles: Sequence[int] = (1, 2, 3, 5)) -> np.ndarray:
    """Smooth, zero-mean, unit-std modulation that repeats exactly every ``period``."""
    t = np.arange(n) / sr
    out = np.zeros(n)
    for k in cycles:
        out += rng.uniform(0.5, 1.0) / k ** 0.5 * np.sin(2 * np.pi * k * t / period + rng.uniform(0, 2 * np.pi))
    return out / max(float(np.std(out)), 1e-9)


def _onset(t: np.ndarray, attack: float) -> np.ndarray:
    """Exponential-like swell that reaches exactly 1 at ``4 * attack`` (and stays there)."""
    x = np.clip(t / (4.0 * attack), 0.0, 1.0)
    return 1.0 - (1.0 - x) ** 4


def glass_harmonica(midi: int, dynamic: float, take: int, sr: int = SR) -> np.ndarray:
    """Wet-finger friction on a spinning glass bowl: self-sustained (2,0) mode with doublet beating."""
    f0 = midi_hz(midi)
    bowl = _rng("glass-bowl", midi)
    play = _rng("glass-play", midi, take, round(dynamic, 3))
    period = loop_period(GLASS_LOOP, sr)
    n = int(round((GLASS_LOOP[1] + 0.3) * sr))
    t = np.arange(n) / sr
    onset = _onset(t, 0.16 + 0.12 * (1.0 - dynamic) + 0.05 * (f0 < 300))
    pressure = 1.0 + 0.05 * periodic_wobble(play, n, sr, period)
    drift = 0.6 / 1200 * np.log(2) * periodic_wobble(play, n, sr, period, (2, 3, 4))
    partner = 0.4
    split = 0.55 + 0.9 * bowl.random()
    base = whole_cycles(f0, period)
    upper = whole_cycles(f0 + split, period)
    phase_a = 2 * np.pi * np.cumsum(base * (1.0 + drift)) / sr
    phase_b = 2 * np.pi * np.cumsum(upper * (1.0 + drift)) / sr + bowl.uniform(0, 2 * np.pi)
    tone = (np.sin(phase_a) + partner * np.sin(phase_b)) / (1 + partner)
    # Stick-slip is locked to the mode: exact weak harmonics.
    tone += _db(-31.0 + 8.0 * dynamic) * np.sin(2 * phase_a + 0.4) + _db(-40.0 + 6.0 * dynamic) * np.sin(3 * phase_a + 1.1)
    audio = tone * onset * pressure
    # Rubbing noise rings the bowl's own (2,0), (3,0), (4,0) modes.
    rub = FoleyLayer(n, sr, _seed("glass-rub", midi, take))
    rub.friction(0.0, n / sr, band=(max(80.0, 0.6 * f0), min(6.5 * f0, 15000.0)),
                 pressure=((0.0, 0.0), (0.03, 1.0), (0.1, 0.55), (1.0, 0.5)), roughness=0.3, gain=1.0)
    singing = modal_filter(rub.audio.astype(np.float64), sr,
                           ((f0, 1.8, 1.0), (f0 * 2.62, 1.0, 0.5), (f0 * 4.86, 0.6, 0.25)))
    singing *= _db(-27.0) / (float(np.std(singing[n // 3:])) * 1.414 + 1e-12)
    shh = FoleyLayer(n, sr, _seed("glass-shh", midi, take))
    shh.friction(0.0, n / sr, band=(2500.0, 9000.0), pressure=((0.0, 0.0), (0.04, 1.0), (0.2, 0.4), (1.0, 0.35)),
                 roughness=0.5, gain=_db(-44.0 + 6.0 * dynamic))
    audio = audio + singing * onset + shh.audio
    return highpass(audio, sr, 40.0)


def _harmonic_amps(f0: float, count: int, center: float, width_oct: float, tilt: float,
                   boost: float, ceiling: float) -> np.ndarray:
    k = np.arange(1, count + 1, dtype=np.float64)
    freq = k * f0
    formant = 1.0 + boost * np.exp(-0.5 * (np.log2(freq / center) / width_oct) ** 2)
    return k ** -tilt * formant * np.exp(-(freq / ceiling) ** 2)


def aurora_pad(midi: int, dynamic: float, take: int, sr: int = SR) -> np.ndarray:
    """Artificial stereo pad: six drifting unison voices morphing between two spectral bodies,
    slow octave/twelfth glints, and harmonic-comb breath. Returns ``(n, 2)``."""
    f0 = midi_hz(midi)
    play = _rng("aurora", midi, take, round(dynamic, 3))
    period = loop_period(PAD_LOOP, sr)
    n = int(round((PAD_LOOP[1] + 0.3) * sr))
    t = np.arange(n) / sr
    bright = 0.55 + 0.45 * dynamic
    ceiling = min(9500.0, (2500.0 + 5500.0 * bright) * (f0 / 260.0) ** 0.25)
    count = max(1, int(min(0.42 * sr, 2.2 * ceiling) / f0))
    warm = _harmonic_amps(f0, count, 650.0, 0.45, 1.25, 1.3, ceiling)
    airy = _harmonic_amps(f0, count, 2300.0 * bright, 0.55, 0.95, 1.8, ceiling)
    delta = airy - warm
    k = np.arange(1, count + 1)[:, None]
    out = np.zeros((n, 2))
    detunes = ((-7.0, -1.5, 5.0), (-4.5, 2.0, 8.0))
    block = 32768
    for ch in range(2):
        morph = 0.5 - 0.5 * np.cos(2 * np.pi * t / period + ch * 1.7 + play.uniform(0, 2 * np.pi))
        acc_a = np.zeros(n)
        acc_b = np.zeros(n)
        for cents in detunes[ch]:
            freq = whole_cycles(f0 * 2.0 ** (cents / 1200.0), period)
            drift = 1.2 / 1200 * np.log(2) * periodic_wobble(play, n, sr, period, (1, 2, 3))
            base = 2 * np.pi * np.cumsum(freq * (1.0 + drift)) / sr
            phases = play.uniform(0, 2 * np.pi, size=(count, 1))
            for lo in range(0, n, block):
                s = np.sin(k * base[None, lo:lo + block] + phases)
                acc_a[lo:lo + block] += warm @ s
                acc_b[lo:lo + block] += delta @ s
        body = (acc_a + morph * acc_b) / len(detunes[ch])
        glint = np.zeros(n)
        for ratio, cycles, level in ((2.0, 1, 0.10), (3.0, 2, 0.06), (4.0, 3, 0.035)):
            swell = (0.5 - 0.5 * np.cos(2 * np.pi * cycles * t / period + play.uniform(0, 2 * np.pi))) ** 2
            glint_f = whole_cycles(ratio * f0 * 2 ** (play.uniform(-3, 3) / 1200), period)
            glint += level * swell * np.sin(2 * np.pi * glint_f * t + play.uniform(0, 2 * np.pi))
        breath = FoleyLayer(n, sr, _seed("aurora-breath", midi, take, ch))
        breath.friction(0.0, n / sr, band=(max(300.0, 2 * f0), min(12000.0, 0.45 * sr)), roughness=0.25,
                        pressure=((0.0, 0.0), (0.25, 1.0), (1.0, 1.0)), gain=1.0)
        modes = tuple((j * f0, 0.35, 1.0 / j) for j in range(1, 9) if j * f0 < 0.45 * sr)
        comb = highpass(modal_filter(breath.audio.astype(np.float64), sr, modes), sr, 700.0)
        comb *= 0.05 * bright * float(np.std(body)) / (float(np.std(comb)) + 1e-12)
        out[:, ch] = body + glint * float(np.std(body)) * 4.0 + comb
    if f0 < 262.0:
        out += (0.22 * float(np.std(out)) * 1.414 * np.sin(2 * np.pi * whole_cycles(f0, period) * t))[:, None]
    out *= _onset(t, 0.55 - 0.25 * dynamic)[:, None]
    # A little cross-blend keeps the image wide (correlation ~0.4) but not diffuse.
    out = out + 0.2 * out[:, ::-1]
    return highpass(out, sr, 30.0)


# ---------------------------------------------------------------------------
# Artificial / hybrid percussion
# ---------------------------------------------------------------------------

def ombak_bronze(midi: int, dynamic: float, take: int, sr: int = SR) -> np.ndarray:
    """Paired bronze keys tuned a few Hz apart (Balinese ombak), panned L/R. Returns ``(n, 2)``.

    Each channel is one key: left is tuned ``beat_hz / 2`` low, right ``beat_hz / 2``
    high. Summed to mono they shimmer at ``ombak_beat_hz(midi)``.
    """
    f0 = midi_hz(midi)
    reg = f0 / 392.0
    keys = _rng("ombak-keys", midi)
    play = _rng("ombak-play", midi, take, round(dynamic, 3))
    beat = ombak_beat_hz(midi)
    t60 = float(np.clip(6.0 * reg ** -0.5, 2.6, 8.0))
    n = int(round(float(np.clip(t60 + 0.6, 3.0, 7.5)) * sr))
    ratios = (1.0, 2.71 + keys.uniform(-0.05, 0.05), 5.03 + keys.uniform(-0.1, 0.1), 7.9 + keys.uniform(-0.2, 0.2))
    levels = (0.0, -6.0, -12.0, -20.0)
    out = np.zeros((n, 2))
    for ch, sign in enumerate((-0.5, 0.5)):
        key_f = f0 + sign * beat
        strike_x = (0.44, 0.40)[(take + ch) % 2] + play.uniform(-0.01, 0.01)
        t60s = tuple(t60 * r ** -0.8 for r in ratios)
        partials = _bar_partials(key_f, ratios, levels, t60s, strike_x, 0.42, (0, 1, 2, 3))
        contact = (1.35 - 0.6 * dynamic) * 1e-3 * reg ** -0.3 * (1 + play.uniform(-0.06, 0.06))
        pulse = contact_pulse(contact, 1.6, sr)
        fundamental = struck(partials[:1], pulse, n, sr)
        upper = struck(partials[1:], pulse, n, sr)
        bamboo = _tube(fundamental, sr, key_f, 20.0, 0.3)
        sig = 0.5 * fundamental + upper + 0.8 * bamboo
        lag = int(round(play.uniform(0.0, 0.003) * sr)) if ch else 0
        out[lag:, ch] = sig[: n - lag]
    peak_ref = float(np.max(np.abs(out))) + 1e-12
    for ch in range(2):
        out[:, ch] += _noise_strike(n, sr, _seed("ombak-tap", midi, take, ch), duration=0.004,
                                    band=(800.0, 6000.0), level=peak_ref * 0.02 * (0.3 + dynamic))
    return tail_fade(highpass(out, sr, 40.0), sr, 0.9)


def ombak_beat_hz(midi: int) -> float:
    return float(np.clip(0.014 * midi_hz(midi), 1.2, 6.5))


def water_glass(midi: int, dynamic: float, take: int, sr: int = SR) -> np.ndarray:
    """Artificial: a droplet falls into a tuned glass of water. A Minnaert bubble chirps
    up into the note and hands over to a ringing glass, with a smaller second drop."""
    f0 = midi_hz(midi)
    reg = f0 / 523.25
    glass = _rng("waterglass", midi)
    play = _rng("waterglass-play", midi, take, round(dynamic, 3))
    t60 = float(np.clip(2.3 * reg ** -0.5, 0.9, 3.6))
    n = int(round(float(np.clip(t60 + 0.45, 1.5, 4.0)) * sr))
    t = np.arange(n) / sr
    # Bubble rising toward the surface: frequency climbs and settles on the note.
    depth = 0.15 + 0.1 * dynamic
    glide_tau = 0.010 + 0.007 * (1.0 - dynamic)
    freq = f0 * (1.0 - depth * np.exp(-t / glide_tau))
    phase = 2 * np.pi * np.cumsum(freq) / sr
    env = np.exp(-LN_1000 * t / t60) * (1.0 - np.exp(-t / 0.0008))
    tone = env * np.sin(phase)
    pulse = contact_pulse(0.3e-3, 2.0, sr)
    ring = struck([(f0 * 2.62 * (1 + glass.uniform(-0.01, 0.01)), t60 * 0.4, _db(-12.0 + 4 * dynamic), 0.0),
                   (f0 * 4.86 * (1 + glass.uniform(-0.01, 0.01)), t60 * 0.2, _db(-21.0 + 4 * dynamic), 0.0),
                   (f0 * 7.6, t60 * 0.1, _db(-30.0 + 4 * dynamic), 0.0)], pulse, n, sr)
    audio = tone + ring
    delay = (0.052, 0.083)[take % 2] + play.uniform(-0.006, 0.006)
    start = int(round(delay * sr))
    if start < n:
        tt = t[: n - start]
        f2 = 2.0 * f0 * (1.0 - 0.12 * np.exp(-tt / 0.006))
        blip = np.exp(-LN_1000 * tt / 0.28) * (1 - np.exp(-tt / 0.0006)) * np.sin(2 * np.pi * np.cumsum(f2) / sr)
        audio[start:] += 0.16 * (0.5 + dynamic) * blip
    splash = FoleyLayer(n, sr, _seed("waterglass-splash", midi, take))
    splash.granular(0.0, 0.03, density=1400, band=(3000.0, 10000.0), grain_duration=(0.0008, 0.004),
                    pressure=((0.0, 1.0), (0.3, 0.6), (1.0, 0.0)), gain=0.05 * (0.3 + dynamic))
    audio += splash.audio
    return tail_fade(highpass(audio, sr, 60.0), sr, 0.4)

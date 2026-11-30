"""Acoustic bridge-force strings and soundboard radiation, without an amp model."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from procedural import modal_filter


def acoustic_guitar(
    duration: float,
    sr: int,
    pitch_hz: float,
    *,
    nylon: bool = False,
    picked: bool = False,
    muted: bool = False,
    pluck_pos: float = 0.2,
    stiffness: float = 2e-5,
    velocity: float = 0.7,
    seed: int = 0,
) -> np.ndarray:
    """Render an unnormalized mono acoustic note with a 3 ms lead-in.

    A triangular displaced string has displacement partials proportional to
    sin(n*pi*pluck_pos)/n**2. The bridge measures slope/force, giving a 1/n
    envelope instead. Each stiff-string partial has separate material loss
    and two polarization decays. This avoids the shared lowpass feedback
    response of the electric-guitar waveguide. Broad stationary plate/air
    resonances then radiate the bridge force, together with a brief contact
    transient. The soundboard is fixed across notes and takes.
    """
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")
    if not isinstance(sr, (int, np.integer)) or sr < 16000:
        raise ValueError("sr must be an integer of at least 16000 Hz")
    if not np.isfinite(pitch_hz) or not 40 <= pitch_hz < sr * 0.20:
        raise ValueError("pitch_hz must be in [40, sr * 0.20)")
    if not np.isfinite(pluck_pos) or not 0.04 <= pluck_pos <= 0.45:
        raise ValueError("pluck_pos must be in [0.04, 0.45]")
    if not np.isfinite(stiffness) or not 0 <= stiffness <= 5e-4:
        raise ValueError("stiffness must be in [0, 5e-4]")
    if not np.isfinite(velocity) or not 0 < velocity <= 1:
        raise ValueError("velocity must be in (0, 1]")

    rng = np.random.default_rng(seed)
    count = round(duration * sr)
    attack = min(round(0.003 * sr), count)
    if count <= attack:
        raise ValueError("duration must be longer than the 3 ms lead-in")
    t = np.arange(count - attack) / sr
    force = np.zeros_like(t)
    fundamental_t60 = (5.0 if nylon else 6.2) * (82.4069 / pitch_hz) ** 0.14
    if muted:
        fundamental_t60 = 0.48 * (82.4069 / pitch_hz) ** 0.1
    cutoff = (4600 if nylon else (9500 if picked else 7000)) * (0.72 + 0.28 * velocity)
    detune = rng.uniform(0.25, 0.55)
    # The integral of a small exponentially settling tension change; no vibrato.
    glide_integral = (2.0 if nylon else 4.5) * velocity * np.log(2) / 1200 * 0.022 * (1 - np.exp(-t / 0.022))
    for n in range(1, min(160, int(sr * 0.43 / pitch_hz)) + 1):
        f = n * pitch_hz * np.sqrt((1 + stiffness * n * n) / (1 + stiffness))
        if f >= sr * 0.43:
            break
        amplitude = np.sin(n * np.pi * pluck_pos) / n
        amplitude *= np.exp(-(f / cutoff) ** 1.6) * rng.uniform(0.91, 1.09)
        # Loss is evaluated per partial in physical frequency, not by passing
        # every loop return through a bass-heavy integrator.
        loss = 1 / fundamental_t60 + (0.00032 if nylon else 0.00017) * max(0, f - pitch_hz) ** 0.96
        if muted:
            loss += 0.0010 * max(0, f - pitch_hz)
        slow = np.exp(-6.907755 * loss * t)
        fast = np.exp(-6.907755 * loss * (1.8 if nylon else 2.2) * t)
        phase = 2 * np.pi * f * (t + glide_integral)
        force += amplitude * (0.73 * fast * np.cos(phase)
            + 0.27 * slow * np.cos(phase * 2 ** (detune / 1200) + 0.16))
    ramp = min(len(force), max(1, round((0.0008 if picked else 0.0018) * sr)))
    force[:ramp] *= np.sin(np.linspace(0, np.pi / 2, ramp)) ** 2

    # Low air/top modes plus a much denser, irregular upper soundboard spectrum.
    # Mode decay is T60, as used by the skill's modal_filter primitive.
    scale = 0.93 if nylon else 1.0
    frequencies = (102, 193, 286, 374, 465, 587, 724, 871, 1043, 1227,
                   1439, 1661, 1913, 2197, 2491, 2827, 3191, 3593,
                   4049, 4547, 5099, 5701, 6353, 7079, 7867)
    modes = []
    for freq in frequencies:
        if freq * scale >= sr * 0.44:
            continue
        decay = 0.085 / (1 + (freq / 550) ** 0.72)
        # Plate radiation becomes more effective above the lowest body modes.
        level = (0.65 + 1.9 * min(freq / 1800, 1)) / (1 + (freq / 7500) ** 2)
        modes.append((freq * scale, decay, level))
    bridge = np.zeros(count)
    bridge[attack:] = force
    # A broad radiation component represents overlapping high-order plate
    # modes. It is highpassed before mixing with the resolved soundboard modes.
    radiation = sosfilt(butter(1, 310 if nylon else 390, btype="highpass", fs=sr, output="sos"), bridge)
    out = 0.24 * radiation + 4.8 * modal_filter(bridge, sr, modes)

    # Audible pick/flesh contact is a short aperiodic event through the same
    # body. It is not a repeating noise excitation embedded in string sustain.
    noise = rng.standard_normal(count)
    noise = sosfilt(butter(2, [650, min(10500, sr * 0.43)], btype="bandpass", fs=sr, output="sos"), noise)
    noise /= max(float(np.max(np.abs(noise))), 1e-12)
    contact_t = np.maximum(np.arange(count) / sr - 0.0022, 0)
    contact = noise * np.exp(-contact_t / (0.006 if picked else 0.010))
    contact[:round(0.0022 * sr)] = 0
    string_peak = max(float(np.max(np.abs(out))), 1e-12)
    contact *= string_peak * (0.24 if picked else (0.06 if nylon else 0.11)) * velocity
    out += contact + 1.5 * modal_filter(contact, sr, modes)
    out = sosfilt(butter(2, 48, btype="highpass", fs=sr, output="sos"), out)
    fade = min(round((0.18 if muted else 0.5) * sr), count // 3)
    if fade:
        out[-fade:] *= np.sin(np.linspace(np.pi / 2, 0, fade)) ** 2
    return out

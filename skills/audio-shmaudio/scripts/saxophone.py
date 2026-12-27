"""Saxophone geometry and the dry tenor listening prototype.

The user described revision 02 as more natural. Keep that listening baseline
while extending register coverage. This is a design, not a measured replica.
Nominal cone angle: https://phys.unsw.edu.au/jw/bore-angle.html
"""
from __future__ import annotations
from functools import lru_cache, partial
from fractions import Fraction
import numpy as np
from scipy.signal import resample_poly
from reed_acoustics import (Bore, ReedVoice, MODES, RHO, C, solve_bore,
                            harmonic_fraction, render as render_network, perform, with_aperture_losses)

@lru_cache(maxsize=64)
def bore(key: int, alto: bool = False) -> Bore:
    """Design one fingering of the same instrument, using SI acoustic units.

    C_i=V_i/(rho*c*c); L_ij=rho*length/area. K is the positive graph
    Laplacian of inverse inertances, plus open-aperture shunts. Closed holes
    retain their chimney volume. The mesh, chamber and compliances stay fixed
    across fingerings, allowing pressure and velocity to be projected when a
    player changes keys instead of restarting independent note oscillators.
    """
    low, high = (49, 77) if alto else (44, 72)
    if not low <= key <= high:
        raise ValueError(f"Saxophone revision supports concert MIDI {low}..{high}")
    scale = 2. ** (-5 / 12) if alto else 1.
    sounding = key - (5 if alto else 0)
    register = int(sounding >= 60)
    finger = sounding - 12 * register
    length = 1.4 * scale
    r0 = .0065 * scale
    slope = np.tan(np.deg2rad(1.52))
    x = np.linspace(0., length, 281)
    dx = x[1] - x[0]
    radius = r0 + slope * x + .025 * scale * np.clip((x / length - .84) / .16, 0., 1.) ** 2
    area = np.pi * radius ** 2
    volume = area * dx
    volume[[0, -1]] *= .5
    virtual_length = r0 / slope
    chamber = np.pi * r0 * r0 * virtual_length / 3.
    # Reed displacement adds acoustic compliance separately in the feedback
    # loop: do not count that virtual volume twice in the fluid chamber.
    volume[0] += chamber - C * np.pi * r0 * r0 * (1.6e-5 * scale)
    compliance = volume / (RHO * C * C)
    inertance = RHO * dx / ((area[:-1] + area[1:]) / 2.)
    # Mouthpiece baffle/throat: a cavity alone has the wrong high-frequency
    # admittance. Its connecting duct supplies a series acoustic mass.
    inertance[0] += RHO * .025 * scale / (np.pi * (.7 * r0) ** 2)
    diagonal = np.zeros(len(x))
    diagonal[:-1] += 1. / inertance
    diagonal[1:] += 1. / inertance
    # Every physical aperture keeps a row, including closed ones. This gives
    # radiation fixed locations and propagation delays throughout a phrase.
    openings = []
    for note in range(45, 69):
        hz = 440. * 2. ** ((note - 69) / 12.)
        position = (C / (2. * hz) - virtual_length / scale - .014) * scale
        index = int(np.argmin(abs(x - position)))
        b = .38 * radius[index]
        chimney = .003 * scale
        compliance[index] += np.pi * b * b * chimney / (RHO * C * C)
        mass = RHO * (chimney + 1.6 * b) / (np.pi * b * b)
        opened = note <= finger
        if opened:
            diagonal[index] += 1. / mass
        openings.append((index, mass, b, position, opened))
    # Two fixed octave-vent locations; choose the nearer one to the pressure
    # node of the second register. The vent changes the network itself.
    base_hz = 440. * 2. ** ((finger - 69) / 12.)
    node_position = C / (4. * base_hz) - virtual_length / scale
    selected = int(abs(node_position - .30) < abs(node_position - .14))
    for index, location in enumerate((.14, .30)):
        vent_position = location * scale
        vi = int(np.argmin(abs(x - vent_position)))
        b = .0011 * scale
        mass = RHO * (.002 * scale + 1.6 * b) / (np.pi * b * b)
        opened = bool(register and selected == index)
        if opened:
            diagonal[vi] += 1. / mass
        openings.append((vi, mass, b, vent_position, opened))
    # Unflanged end mass on a flared bell.
    b = radius[-1]
    mass = RHO * .61 * b / (np.pi * b * b)
    diagonal[-1] += 1. / mass
    openings.append((len(x) - 1, mass, b, length, True))
    return solve_bore(x, radius, compliance, inertance, diagonal, openings, register, chamber)


def source(key: int, alto: bool = False):
    register = bore(key, alto).register
    return (2600., .20, 1.0e-5) if register else (2400., .27, 1.6e-5)


@lru_cache(maxsize=2)
def voice(alto=False):
    return ReedVoice('alto_sax' if alto else 'tenor_sax',
                     (67, 74) if alto else (60, 69), partial(bore, alto=alto),
                     partial(source, alto=alto), scale=2. ** (-5 / 12) if alto else 1.)


def render(frequency, pressure, noise, sr: int, keys, *, alto=False):
    return render_network(voice(alto), frequency, pressure, noise, sr, keys)


def prototype_phrase(notes, *, alto=False, seed=7):
    """Listening prototype: tenor 60..69 / alto 67..74, concert pitch, 44.1 kHz."""
    return perform(voice(alto), notes, seed=seed)


def _sampler_source(key, alto=False):
    sounding = key - (5 if alto else 0)
    if sounding >= 60:
        return source(key, alto)
    # The fundamental has less input gain than the second mode in the low
    # register. Lower breath pressure and opening avoid driving that second
    # mode; the lowest fingerings also use a softer lip-loaded reed resonance.
    reed_hz = min(2400., 1500. + 150.*(sounding-44))
    return (reed_hz, .20, 1.6e-5)


@lru_cache(maxsize=96)
def _sampler_bore(key, alto=False):
    low, high = (67, 74) if alto else (60, 69)
    model = bore(key, alto)
    return model if low <= key <= high else with_aperture_losses(model)


@lru_cache(maxsize=4)
def _sampler_voice(alto, lower):
    return ReedVoice('alto_sax' if alto else 'tenor_sax',
                     (49, 77) if alto else (44, 72), partial(_sampler_bore, alto=alto),
                     partial(_sampler_source, alto=alto),
                     pressure=(.58, 0.) if lower else (.64, .20),
                     scale=2.**(-5/12) if alto else 1.,
                     breath_variation=0. if lower else 1.)


def sampler_note(key, dynamic, *, alto=False, duration=3.6, seed=23):
    """Generate the expanded acoustic source range; the pack adds extensions."""
    from wind_instruments import Note
    if alto and not 67 <= key <= 74:
        # Geometric scaling of the stable tenor voicing supplies the lower
        # alto/edge material; native alto fingerings retain their own model.
        from instruments import resynthesize_periodic
        base = sampler_note(key-5, dynamic, duration=duration, seed=seed)
        return resynthesize_periodic(base, 44100, 440.*2.**((key-5-69)/12.),
                                     440.*2.**((key-69)/12.), duration=duration)
    sounding = key - (5 if alto else 0)
    # A few low fingerings are not stable in the free-running model. Use a
    # neighbouring generated fingering within three semitones, as in ordinary
    # multisampling, rather than importing the rejected generic sax engine.
    anchor = 45 if sounding == 44 else (50 if 51 <= sounding <= 53 else
                                       56 if 54 <= sounding <= 55 else sounding)
    source_key = anchor + (5 if alto else 0)
    audio = perform(_sampler_voice(alto, anchor < 60),
                    [Note(.1, duration, source_key, dynamic)], seed=seed)[4410:]
    if source_key != key:
        ratio = Fraction(2.**((source_key-key)/12.)).limit_denominator(4096)
        audio = resample_poly(audio, ratio.numerator, ratio.denominator)
    if anchor < 60:
        # Quiet fundamental oscillation has a long cold-start growth time.
        # Prepare a playable sampler attack from its settled generated body,
        # rather than baking that calibration latency into every key press.
        audio = audio[round(1.35*44100):]
        attack = round(.027*44100)
        audio[:attack] *= .5-.5*np.cos(np.linspace(0., np.pi, attack))
        # The steady playing pitch can differ slightly from the cold-start
        # probe while oscillation grows. Tune the actual prepared body.
        from instruments import measure_pitch
        _, cents = measure_pitch(audio, 44100, 440.*2.**((key-69)/12.),
                                 start_sec=.7, end_sec=1.8)
        if cents is None:
            raise RuntimeError('No saxophone fundamental in the prepared body')
        if abs(cents) > 1.:
            ratio = Fraction(2.**(cents/1200.)).limit_denominator(4096)
            audio = resample_poly(audio, ratio.numerator, ratio.denominator)
    return audio

"""Shared passive air-column networks, reed coupling and dry performance control.

Geometry and source parameters belong to each instrument. The common renderer
conserves the air field during fingering changes and reads radiated aperture
pressure, rather than an arbitrary weighted internal waveform. No audio inputs.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Callable, NamedTuple
import numpy as np
from numba import njit
from scipy.linalg import eigh_tridiagonal
from scipy.signal import butter, resample_poly, sosfilt

RHO = 1.21
C = 343.
VISCOSITY = 1.84e-5
MODES = 64

@dataclass(frozen=True)
class ReedVoice:
    name: str
    keys: tuple
    bore: Callable
    source: Callable
    pressure: tuple = (.64, .20)  # base and dynamic span, in reed-closing pressure units
    scale: float = 1.
    key_time: float = 0.
    breath_variation: float = 1.


class ReedSource(NamedTuple):
    frequency_hz: float
    opening: float
    displacement_flow: float
    viscous_loss: float = 0.

@dataclass(frozen=True)
class AcousticNetwork:
    x: np.ndarray
    radius: np.ndarray
    compliance: np.ndarray
    inertance: np.ndarray
    openings: tuple


@dataclass(frozen=True)
class Bore:
    frequency: np.ndarray
    damping: np.ndarray
    residue: np.ndarray
    radiation: np.ndarray
    distances: np.ndarray
    phi: np.ndarray
    compliance: np.ndarray
    reference: float
    register: int
    chamber: float
    network: AcousticNetwork


def solve_bore(x, radius, compliance, inertance, diagonal, openings, register, chamber, *, modes=MODES):
    """Solve a positive acoustic network and its physical radiation readouts."""
    dx = x[1] - x[0]
    length = x[-1]
    r0 = radius[0]
    area = np.pi * radius ** 2
    root = np.sqrt(compliance)
    values, vectors = eigh_tridiagonal(diagonal / compliance,
                                      -1. / (inertance * root[:-1] * root[1:]),
                                      select='i', select_range=(0, modes - 1))
    if np.min(values) <= 0.:
        raise RuntimeError("Reed acoustic network is not positive definite")
    frequency = np.sqrt(values) / (2. * np.pi)
    omega = 2. * np.pi * frequency
    phi = vectors / root[:, None]
    gradient = np.diff(phi, axis=0)
    mid_radius = (radius[:-1] + radius[1:]) / 2.
    mid_area = (area[:-1] + area[1:]) / 2.
    damping = np.zeros(modes)
    for k, w in enumerate(omega):
        # Viscous/thermal boundary loss and radiating-aperture loss, expressed
        # as nonnegative modal energy dissipation; no arbitrary modal EQ table.
        attenuation = np.sqrt(VISCOSITY * w / (2. * RHO)) * (1. + .4 / np.sqrt(.71)) / (mid_radius * C)
        resistance = 2. * attenuation * RHO * C * dx / mid_area
        damping[k] = .5 * np.sum(resistance * (gradient[:, k] / (w * inertance)) ** 2)
        for index, mass, b, _, opened in openings:
            if opened:
                kr = w * b / C
                rr = RHO * C / (np.pi * b * b) * kr * kr / (2. + kr * kr)
                damping[k] += .5 * rr * (phi[index, k] / (w * mass)) ** 2
    zc = RHO * C / (np.pi * r0 * r0)
    residue = phi[0] ** 2 / zc
    radiation = np.zeros((len(openings), modes))
    distances = []
    for h, (index, mass, _, position, opened) in enumerate(openings):
        distance = np.hypot(.7 + length - position, .35)
        distances.append(distance)
        if opened:
            # Far-field pressure is rho/(4*pi*r) times volume acceleration.
            # Hole acceleration = local bore pressure / aperture inertance.
            radiation[h] = RHO / (4. * np.pi * distance) * phi[index] / (mass * phi[0])
    distances = np.array(distances)
    for arr in (frequency, damping, residue, radiation, phi, compliance, distances, x, radius, inertance):
        arr.setflags(write=False)
    network = AcousticNetwork(x, radius, compliance, inertance, tuple(openings))
    return Bore(frequency, damping, residue, radiation, distances, phi,
                compliance, float(frequency[register]), register, chamber, network)


def morph_bore(before, after, amount):
    """Move keys by interpolating passive aperture admittances on one body.

    Pressure/velocity projection happens in the renderer after each small
    movement. This avoids an instantaneous closed/open radiation discontinuity.
    """
    if not np.isfinite(amount) or not 0. <= amount <= 1.:
        raise ValueError('Key opening must be in [0, 1]')
    if amount == 0.:
        return before
    if amount == 1.:
        return after
    a, b = before.network, after.network
    if before.register != after.register or any(not np.array_equal(x, y) for x, y in
            ((a.x, b.x), (a.radius, b.radius), (a.compliance, b.compliance), (a.inertance, b.inertance))):
        raise ValueError('Continuous key motion needs one body and one register')
    if len(a.openings) != len(b.openings):
        raise ValueError('Aperture layouts differ')
    diagonal = np.zeros(len(a.x))
    diagonal[:-1] += 1./a.inertance
    diagonal[1:] += 1./a.inertance
    openings = []
    for old, new in zip(a.openings, b.openings):
        index, mass, radius, position, opened = old
        if (index, radius, position) != (new[0], new[2], new[3]):
            raise ValueError('Aperture locations differ')
        inverse_mass = (1.-amount) * (1./mass if opened else 0.) + amount * (1./new[1] if new[4] else 0.)
        active = inverse_mass > 0.
        mass = 1./inverse_mass if active else mass
        if active:
            diagonal[index] += inverse_mass
        openings.append((index, mass, radius, position, active))
    return solve_bore(a.x, a.radius, a.compliance, a.inertance, diagonal, openings,
                     before.register, before.chamber, modes=len(before.frequency))


def with_aperture_losses(bore):
    """Include viscothermal chimney loss, crucial for small register vents.

    The earlier prototypes included main-tube and radiation loss but omitted
    dissipation inside side-hole chimneys. A small vent can otherwise shift a
    low resonance while leaving it unrealistically strong. Add positive modal
    dissipation using the existing aperture flows; preserve the tube geometry.
    """
    damping = bore.damping.copy()
    omega = 2.*np.pi*bore.frequency
    for index, mass, radius, _, opened in bore.network.openings:
        if not opened:
            continue
        area = np.pi*radius**2
        length = max(0., mass*area/RHO - 1.6*radius)
        if length == 0.:
            continue
        dc = 8.*VISCOSITY*length/(np.pi*radius**4)
        attenuation = (np.sqrt(VISCOSITY*omega/(2.*RHO))
                       * (1.+.4/np.sqrt(.71))/(radius*C))
        boundary = 2.*attenuation*RHO*C*length/area
        resistance = np.hypot(dc, boundary)
        damping += .5*resistance*(bore.phi[index]/(omega*mass))**2
    damping.setflags(write=False)
    return replace(bore, damping=damping)


def vent_register(base, register, radius, chimney):
    """Select an upper mode using lossy vents at its internal pressure nodes.

    This is an effective fingering model, not a mechanism replica. Vents near
    nodes leave the desired resonance while damping lower-register air motion.
    """
    net = base.network
    nodes = np.flatnonzero(base.phi[:-1, register]*base.phi[1:, register] < 0.)
    nodes = [i for i in nodes if .035 < net.x[i] < .9*net.x[-1]][:register]
    if len(nodes) != register:
        raise RuntimeError('Not enough internal pressure nodes for register vents')
    compliance = net.compliance.copy()
    diagonal = np.zeros(len(net.x))
    diagonal[:-1] += 1./net.inertance
    diagonal[1:] += 1./net.inertance
    openings = list(net.openings)
    mass = RHO*(chimney+1.6*radius)/(np.pi*radius**2)
    for index in nodes:
        compliance[index] += np.pi*radius**2*chimney/(RHO*C*C)
        openings.append((index, mass, radius, float(net.x[index]), True))
    for index, mass, _, _, opened in openings:
        if opened:
            diagonal[index] += 1./mass
    return with_aperture_losses(solve_bore(net.x, net.radius, compliance, net.inertance,
                                          diagonal, openings, register, base.chamber,
                                          modes=len(base.frequency)))


@njit(cache=True)
def slit_flow(dp, gap, opening, viscous_loss):
    """Series viscous and inertial loss through a rectangular reed slit.

    Normalized pressure loss is a*u + b*u*abs(u), with a=lambda/gap**3
    (Poiseuille flow) and b=1/(opening*gap)**2 (jet separation). The stable
    quadratic root is continuous at closure and approaches cubic gap scaling
    in the narrow-gap limit. Returned turbulent fraction is inertial pressure
    loss / total pressure loss, for driving flow-correlated turbulence.
    """
    if gap <= 0. or dp == 0.:
        return 0., 0.
    linear = viscous_loss / (gap * gap * gap)
    quadratic = 1. / ((opening * gap) ** 2)
    flow = 2. * dp / (linear + np.sqrt(linear * linear + 4. * quadratic * abs(dp)))
    turbulent = min(1., quadratic * flow * flow / abs(dp))
    return flow, turbulent


@njit(cache=True)
def _render(frequency, pressure, noise, selector, ratios, damping, residues,
            radiation, projections, delays, delay_fractions, sr, scale, source):
    nm = ratios.shape[1]
    nh = radiation.shape[1]
    buffer_length = int(np.max(delays)) + 3
    buffers = np.zeros((nh, buffer_length))
    q1 = np.zeros(nm)
    q2 = np.zeros(nm)
    a = np.zeros(nm)
    b = np.zeros(nm)
    c = np.zeros(nm)
    temp1 = np.zeros(nm)
    temp2 = np.zeros(nm)
    out = np.zeros(len(frequency))
    p = 0.
    old_flow = 0.
    gap = 1.
    velocity = 0.
    previous = int(selector[0])
    head = 0
    for i in range(len(frequency)):
        row = int(selector[i])
        if row != previous:
            # Preserve the physical air field through a change of basis.
            for k in range(nm):
                temp1[k] = 0.
                temp2[k] = 0.
                for j in range(nm):
                    transform = projections[row, k, j]
                    temp1[k] += transform * q1[j]
                    temp2[k] += transform * q2[j]
            q1[:] = temp1
            q2[:] = temp2
            p = np.sum(q1)
        if i % 16 == 0 or row != previous:
            f0 = frequency[i]
            for k in range(nm):
                w = 2. * np.pi * f0 * ratios[row, k]
                sigma = f0 * damping[row, k]
                wd = np.sqrt(max(w * w - sigma * sigma, 1.))
                decay = np.exp(-sigma / sr)
                a[k] = 2. * decay * np.cos(wd / sr)
                b[k] = -decay * decay
                c[k] = f0 * residues[row, k] * decay * np.sin(wd / sr) / wd
        previous = row
        # Lip pressure reduces the effective vibrating reed area and opening in
        # the second register. This is performer embouchure, not a new waveform.
        wr = 2. * np.pi * source[row, 0] / scale
        zeta = source[row, 1]
        displacement_flow = source[row, 2] * scale
        dp = pressure[i] - p
        velocity += (wr * wr * (1. - dp - gap) - 1.4 * wr * velocity) / sr
        gap += velocity / sr
        if gap < 0.:
            gap = 0.
            velocity = max(0., velocity) * .03
        if source[row, 3] > 0.:
            flow, turbulent = slit_flow(dp, gap, zeta, source[row, 3])
            # Small gaps become laminar. Positive flow fluctuations preserve
            # the direction of the pressure-driven jet and vanish at closure.
            flow *= max(.6, 1. + .05 * noise[i] * turbulent * min(1., 2. * pressure[i]))
        else:
            # Preserve the previously preferred saxophone excitation exactly.
            flow = zeta * gap * np.sign(dp) * np.sqrt(abs(dp))
            flow += .02 * noise[i] * gap * np.sqrt(abs(dp)) * min(1., 2. * pressure[i])
        flow -= displacement_flow * velocity
        p = 0.
        for k in range(nm):
            q = a[k] * q1[k] + b[k] * q2[k] + c[k] * (flow - old_flow)
            q2[k] = q1[k]
            q1[k] = q
            p += q
        old_flow = flow
        mic = 0.
        for h in range(nh):
            signal = 0.
            for k in range(nm):
                signal += radiation[row, h, k] * q1[k]
            buffers[h, head] = signal
            read = (head - delays[h]) % buffer_length
            frac = delay_fractions[h]
            mic += (1. - frac) * buffers[h, read] + frac * buffers[h, (read - 1) % buffer_length]
        out[i] = mic * 1000.  # fixed microphone preamp, before performance gain
        head = (head + 1) % buffer_length
    return out


def render(voice, frequency, pressure, noise, sr: int, keys):
    """Render the actual radiated field from a running coupled reed/bore."""
    keys = np.broadcast_to(np.asarray(keys, dtype=np.int16), frequency.shape)
    changes = np.flatnonzero(keys[1:] != keys[:-1]) + 1
    systems = [voice.bore(int(keys[0]))]
    sources = [ReedSource(*voice.source(int(keys[0])))]
    selector = np.zeros(len(keys), dtype=np.int32)
    ends = list(changes[1:]) + [len(keys)]
    paths = {}
    for begin, end in zip(changes, ends):
        old_key, new_key = int(keys[begin-1]), int(keys[begin])
        before, after = voice.bore(old_key), voice.bore(new_key)
        duration = min(round(voice.key_time*sr), end-begin)
        if duration > 0:
            pair = old_key, new_key
            if pair not in paths:
                paths[pair] = [(morph_bore(before, after, .5-.5*np.cos(np.pi*j/16.)),
                                .5-.5*np.cos(np.pi*j/16.)) for j in range(1,17)]
            path = paths[pair]
        else:
            path = [(after, 1.)]
        old_source = ReedSource(*voice.source(old_key))
        new_source = ReedSource(*voice.source(new_key))
        for j, (system, amount) in enumerate(path):
            start = begin + round(j*duration/len(path))
            stop = begin + round((j+1)*duration/len(path)) if j+1 < len(path) else end
            if stop <= start:
                continue
            systems.append(system)
            if amount == 1. or old_source == new_source:
                sources.append(new_source)
            else:
                # Embouchure/flow loading moves with the fingering; a sudden
                # source-parameter step would undo the gradual acoustic path.
                sources.append(ReedSource(*(a+(b-a)*amount for a,b in zip(old_source,new_source))))
            selector[start:stop] = len(systems)-1
    source = np.array(sources, dtype=float)
    ratios = np.array([s.frequency / s.reference for s in systems])
    damping = np.array([s.damping / s.reference for s in systems])
    residues = np.array([s.residue / s.reference for s in systems])
    radiation = np.array([s.radiation for s in systems])
    modes = len(systems[0].frequency)
    # The path is ordered: only consecutive bases can meet. Store the actual
    # transitions, rather than a quadratic table of every possible pair.
    projection = np.empty((len(systems), modes, modes))
    projection[0] = np.eye(modes)
    for row in range(1, len(systems)):
        n, o = systems[row], systems[row-1]
        overlap = (n.phi.T * n.compliance) @ o.phi
        projection[row] = overlap * n.phi[0, :, None] / o.phi[0, None, :]
    delay = systems[0].distances / C * sr
    return _render(frequency, pressure, noise, selector, ratios, damping,
                   residues, radiation, projection, delay.astype(np.int64), delay % 1.,
                   sr, voice.scale, source)


@dataclass(frozen=True)
class RegisterReport:
    harmonic_fraction: float
    dominant_multiple: int


def register_report(audio, sr, fundamental, *, start=.45, end=.9):
    """Check harmonic alignment and whether the actual period is shorter.

    A peak near the target alone can be a harmonic of a different note. Reject
    an undertone or a simultaneous wrong register even when that peak is tuned.
    This is a register check, not a realism score.
    """
    x = np.asarray(audio)[round(start * sr):round(end * sr)]
    if not np.isfinite(fundamental) or not 0. < fundamental < sr / 2.:
        raise ValueError("fundamental must be positive and below Nyquist")
    if len(x) < max(128, int(np.ceil(8. * sr / fundamental))):
        raise ValueError("Harmonic check needs at least eight periods and 128 frames")
    power = abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freq = np.fft.rfftfreq(len(x), 1. / sr)
    in_band = (freq > 40.) & (freq < 7000.)
    nearest = np.maximum(1., np.rint(freq / fundamental))
    # Include the Hann window's main lobe (two FFT bins on either side).
    # A fixed 6 Hz mask rejects even a pure tone in short articulation windows.
    bandwidth = np.maximum(max(6., 2. * sr / len(x)), .007 * nearest * fundamental)
    on_lattice = abs(freq - nearest * fundamental) < bandwidth
    tonal = in_band & on_lattice
    tonal_power = float(power[tonal].sum())
    fraction = tonal_power / max(float(power[in_band].sum()), 1e-30)
    multiple = 1
    for factor in range(2, 9):
        # A purely overblown note still lies on the requested harmonic lattice.
        # Require energy in a primitive set of harmonics, not only 2f,4f,6f...
        share = float(power[tonal & (nearest % factor == 0)].sum()) / max(tonal_power, 1e-30)
        if share > .98:
            multiple = factor
            break
    return RegisterReport(fraction, multiple)


def harmonic_fraction(audio, sr, fundamental, *, start=.45, end=.9):
    """Fraction of in-band power aligned with the requested harmonic lattice."""
    return register_report(audio, sr, fundamental, start=start, end=end).harmonic_fraction


@lru_cache(maxsize=128)
def _tune(voice, key, dynamic):
    """Discarded probe; only scalar tuning/radiation corrections are cached."""
    from instruments import measure_pitch
    rate = 176400
    time = np.arange(round(1.8 * rate)) / rate
    p = (voice.pressure[0] + voice.pressure[1] * dynamic) * (1. - np.exp(-time / .027)) ** 1.5
    target = 440. * 2. ** ((key - 69) / 12.)
    correction = 1.
    for _ in range(4):
        raw = render(voice, np.full(len(time), target * correction), p, np.zeros(len(time)),
                     rate, key)
        audio = resample_poly(raw, 1, 4)
        hz, cents = measure_pitch(audio, 44100, target, start_sec=.6, end_sec=1.6)
        report = register_report(audio, 44100, hz, start=.6, end=1.6) if hz is not None else None
        if report is None or report.harmonic_fraction < .97 or report.dominant_multiple != 1:
            raise RuntimeError(f"{voice.name} {key}: wrong, mixed or overblown register")
        if abs(cents) < .5:
            break
        correction *= target / hz
    if abs(cents) > 3.:
        raise RuntimeError(f"{voice.name} {key}: tuning did not settle")
    level = float(np.std(audio[round(.6 * 44100):round(1.6 * 44100)]))
    if level < 1e-4:
        raise RuntimeError(f'{voice.name} {key}: no sustained phonation in the tuning probe')
    return correction, level


def perform(voice, notes, *, seed=7):
    """Render a directly generated mono phrase through a coupled reed network.

    ``Note`` events come from wind_instruments. The voice owns its physical
    geometry, excitation and supported range. The running air/reed state is
    preserved across slurs. No audio assets or regularly cycling vibrato.
    """
    from wind_instruments import _validate
    notes = tuple(notes)
    _validate(voice.name, notes, 44100, seed, 0.)
    low, high = voice.keys
    if any(not low <= n.midi <= high for n in notes):
        raise ValueError(f"This listening prototype supports concert MIDI {low}..{high}")
    rate = 176400
    count = round((notes[-1].start + notes[-1].duration + .6) * rate)
    time = np.arange(count) / rate
    frequency = np.full(count, 440. * 2. ** ((notes[0].midi - 69) / 12.))
    keys = np.full(count, notes[0].midi, np.int16)
    pressure = np.zeros(count)
    gain = np.zeros(count)
    for index, note in enumerate(notes):
        begin = round(note.start * rate)
        stop = round(notes[index + 1].start * rate) if index + 1 < len(notes) else count
        local = np.arange(stop - begin) / rate
        c, level = _tune(voice, note.midi, round(note.dynamic, 3))
        end_dynamic = note.dynamic if note.end_dynamic is None else note.end_dynamic
        ec, el = _tune(voice, note.midi, round(end_dynamic, 3))
        u = np.clip(local / note.duration, 0., 1.)
        u = u * u * (3. - 2. * u)
        dynamic = note.dynamic + (end_dynamic - note.dynamic) * u
        slur = (index > 0 and not note.tongue
                and notes[index - 1].start + notes[index - 1].duration >= note.start - .005)
        envelope = np.ones(len(local)) if slur else (1. - np.exp(-local / .027)) ** 1.5
        to_slur = (index + 1 < len(notes) and not notes[index + 1].tongue
                   and note.start + note.duration >= notes[index + 1].start - .005)
        if not to_slur:
            envelope *= np.exp(-np.maximum(local - note.duration + .015, 0.) / .016)
        target = 440. * 2. ** ((note.midi - 69) / 12.)
        old_frequency = frequency[begin - 1] if begin else target * c
        frequency[begin:stop] = target * (c + (ec - c) * u)
        pressure[begin:stop] = (voice.pressure[0] + voice.pressure[1] * dynamic) * envelope
        gain[begin:stop] = .11 * (.4 + .6 * dynamic) * envelope ** .25 / (level + (el - level) * u)
        keys[begin:stop] = note.midi
        if slur:
            length = min(round(.014 * rate), stop - begin)
            frequency[begin:begin + length] = np.geomspace(old_frequency, frequency[begin + length - 1], length)
            for curve in (pressure, gain):
                curve[begin:begin + length] = np.linspace(curve[begin - 1], curve[begin + length - 1], length)
        frequency[begin:stop] *= 2. ** (note.bend * np.exp(-local / .035) / 1200.)
    rng = np.random.default_rng(seed)
    # Aperiodic pressure motion and turbulent slit flow; no note-wide sine LFO.
    knots = rng.normal(size=max(6, round(time[-1] * 4) + 3))
    motion = np.interp(time, np.linspace(0., time[-1], len(knots)), knots)
    motion = sosfilt(butter(2, 3., fs=rate, output='sos'), motion)
    pressure *= 1. + .004 * voice.breath_variation * motion
    noise = voice.breath_variation * sosfilt(butter(2, 11000., fs=rate, output='sos'), rng.standard_normal(count))
    raw = render(voice, frequency, pressure, noise, rate, keys)
    audio = resample_poly(raw * gain, 1, 4)
    audio = sosfilt(butter(2, 30., btype='highpass', fs=44100, output='sos'), audio)
    fade = round(.02 * 44100)
    ramp = .5 - .5 * np.cos(np.linspace(0., np.pi, fade))
    audio[:fade] *= ramp
    audio[-fade:] *= ramp[::-1]
    if not np.all(np.isfinite(audio)) or np.max(np.abs(audio)) > 4.:
        raise RuntimeError("Reed performance diverged")
    from instruments import measure_pitch
    for note in notes:
        if note.duration < .35:
            continue
        begin = note.start + min(.32, .45 * note.duration)
        end = note.start + note.duration - .04
        target = 440. * 2. ** ((note.midi - 69) / 12.)
        hz, cents = measure_pitch(audio, 44100, target, start_sec=begin, end_sec=end)
        report = register_report(audio, 44100, hz, start=begin, end=end) if hz is not None else None
        if report is None or abs(cents) > 10. or report.harmonic_fraction < .94 or report.dominant_multiple != 1:
            raise RuntimeError(f"Reed performance key {note.midi}: unstable register in this performance")
    return audio


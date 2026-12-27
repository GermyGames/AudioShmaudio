"""Generated clarinet study using the shared reed and radiating-tube model.

This is a separate cylindrical instrument design. No saxophone waveform,
recorded samples, measured impulse responses or sampler playback are used.
"""
from functools import lru_cache
import numpy as np

from reed_acoustics import RHO, C, VISCOSITY, ReedSource, ReedVoice, solve_bore, perform, vent_register

INLET_RADIUS = .0075
MOUTHPIECE_VOLUME = 3.0e-6
THROAT_LENGTH = .030
THROAT_RADIUS = .0055


@lru_cache(maxsize=24)
def bore(key: int):
    """Chalumeau fingering of a largely cylindrical B-flat clarinet, SI units."""
    if not 50 <= key <= 69:
        raise ValueError('Clarinet first register supports concert MIDI 50..69')
    length = .570
    x = np.linspace(0., length, 241)
    dx = x[1] - x[0]
    radius = INLET_RADIUS + .0225 * np.clip((x/length - .88)/.12, 0., 1.)**2
    area = np.pi * radius**2
    volume = area * dx
    volume[[0, -1]] *= .5
    # The reed feeds a cavity through a narrower passage into the barrel.
    # A cavity directly on the cylinder leaves the upper resonances too close
    # to an ideal odd-harmonic pipe, especially for throat-register fingerings.
    # These are effective design dimensions, not a measured mouthpiece replica.
    volume[0] += MOUTHPIECE_VOLUME  # reed-motion compliance is separate
    compliance = volume / (RHO*C*C)
    inertance = RHO * dx / ((area[:-1] + area[1:])/2.)
    inertance[0] += RHO*THROAT_LENGTH/(np.pi*THROAT_RADIUS**2)
    diagonal = np.zeros(len(x))
    diagonal[:-1] += 1./inertance
    diagonal[1:] += 1./inertance
    openings = []
    for note in range(51, 70):
        f = 440. * 2.**((note-69)/12.)
        position = C/(4.*f) - .018
        index = int(np.argmin(abs(x-position)))
        b = .42 * radius[index]
        chimney = .003
        compliance[index] += np.pi*b*b*chimney/(RHO*C*C)
        mass = RHO*(chimney+1.6*b)/(np.pi*b*b)
        opened = note <= key
        if opened:
            diagonal[index] += 1./mass
        openings.append((index, mass, b, position, opened))
    b = radius[-1]
    mass = RHO*.61*b/(np.pi*b*b)
    diagonal[-1] += 1./mass
    openings.append((len(x)-1, mass, b, length, True))
    # This shorter cylindrical tube has twice the mode spacing of a cone.
    # Keep longitudinal modes below its first transverse-mode cutoff rather
    # than extending this approximation beyond the tube's plane-wave band.
    return solve_bore(x, radius, compliance, inertance, diagonal, openings, 0, MOUTHPIECE_VOLUME, modes=32)


def source(key):
    # Effective lip-loaded slit: 0.5 mm rest gap, 11 mm width, 0.7 mm flow path.
    # Unlike an ideal Bernoulli valve, its viscous resistance rises as h**-3.
    impedance = RHO*C/(np.pi*INLET_RADIUS**2)
    gap, width, channel = .0005, .011, .0007
    viscous = 12.*VISCOSITY*channel/(width*gap**3*impedance)
    # Revision 02 ran even soft notes in a saturated, nearly flat odd-harmonic
    # regime. Benchmarking against the published UNSW E3 pp/mp spectra exposed
    # that mismatch. Use a lower-feedback effective embouchure, and compensate
    # for the input loading of each fingering rather than applying one opening
    # to every key. These are model coefficients, not captured audio/spectra.
    reference = bore(50)
    current = bore(key)
    reference_gain = reference.residue[0]/(2.*reference.damping[0])
    current_gain = current.residue[0]/(2.*current.damping[0])
    loading = reference_gain/current_gain
    return ReedSource(2800., .12*loading, 3e-6*loading, viscous)


@lru_cache(maxsize=1)
def voice():
    # Keep the quiet end above the modeled phonation threshold, while giving
    # soft notes a less strongly driven source than revision 01.
    return ReedVoice('clarinet', (50, 67), bore, source, pressure=(.50, .10), key_time=.014)


def prototype_phrase(notes, *, seed=7):
    """Dry generated chalumeau study; use wind_instruments.Note events."""
    return perform(voice(), notes, seed=seed)


@lru_cache(maxsize=48)
def _sampler_bore(key):
    if not 50 <= key <= 89:
        raise ValueError('Clarinet sampler source supports concert MIDI 50..89')
    if key < 70:
        return bore(key)
    # Clarinet overblows at the twelfth. Its register vent suppresses the
    # fundamental while selecting the next longitudinal cylinder mode.
    base = bore(min(key-19, 69))
    return vent_register(base, 1, .0009, .004)


def _sampler_source(key):
    if key < 70:
        return source(key)
    base, current = bore(50), _sampler_bore(key)
    k = current.register
    loading = (base.residue[0]/base.damping[0])/(current.residue[k]/current.damping[k])
    reed_hz = 2800. + 100.*max(0, key-80)
    return ReedSource(reed_hz, .12*loading, 3e-6*loading, source(50).viscous_loss)


@lru_cache(maxsize=2)
def _sampler_voice(upper=False):
    return ReedVoice('clarinet', (50, 89), _sampler_bore, _sampler_source,
                     pressure=(.56, .10) if upper else (.50, .10))


def sampler_note(key, dynamic, *, duration=3.6, seed=23):
    """Generate a first/clarion-register sampler note; preserve the prototype."""
    from wind_instruments import Note
    audio = perform(_sampler_voice(key >= 81), [Note(.1, duration, key, dynamic)], seed=seed)
    return audio[4410:]

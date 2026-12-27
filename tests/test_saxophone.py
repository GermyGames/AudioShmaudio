"""Physical/register invariants for the experimental sax, not realism ratings."""
import numpy as np
import pytest

from instruments import measure_pitch
from saxophone import MODES, bore, harmonic_fraction, prototype_phrase
from wind_instruments import Note, midi_hz


def test_acoustic_network_is_passive_and_modes_are_mass_orthonormal():
    for key in (50, 57, 62, 69):
        b = bore(key)
        assert np.all(np.diff(b.frequency) > 0)
        assert np.all(b.damping > 0) and np.all(b.residue > 0)
        assert np.all(b.compliance > 0)
        gram = (b.phi.T * b.compliance) @ b.phi
        assert np.max(abs(gram - np.eye(MODES))) < 1e-10
        assert not b.frequency.flags.writeable and not b.distances.flags.writeable


def test_key_changes_preserve_the_body_and_projection_does_not_add_pressure_energy():
    a, b = bore(62), bore(69)
    assert np.array_equal(a.compliance, b.compliance)
    overlap = (b.phi.T * b.compliance) @ a.phi
    state = np.random.default_rng(9).normal(size=MODES)
    assert np.linalg.norm(overlap @ state) <= np.linalg.norm(state) * (1 + 1e-10)
    # More holes open for the higher fingering, changing radiation and poles.
    assert np.count_nonzero(np.any(b.radiation != 0, axis=1)) > np.count_nonzero(np.any(a.radiation != 0, axis=1))
    assert not np.allclose(a.frequency / a.reference, b.frequency / b.reference)


def test_tuned_upper_partial_is_not_mistaken_for_the_requested_fundamental():
    sr = 44100
    t = np.arange(sr) / sr
    wrong = .4 * np.sin(2*np.pi*220*t) + .15 * np.sin(2*np.pi*440*t)
    _, cents = measure_pitch(wrong, sr, 440., start_sec=.1, end_sec=.9)
    assert abs(cents) < .1  # the old target-peak check alone accepts this
    assert harmonic_fraction(wrong, sr, 440., start=.1, end=.9) < .2
    assert harmonic_fraction(wrong, sr, 220., start=.1, end=.9) > .99


@pytest.mark.parametrize('duration', [.12, .18, .45])
def test_register_check_accounts_for_short_window_spectral_resolution(duration):
    sr = 44100
    t = np.arange(round(duration * sr)) / sr
    tone = np.sin(2*np.pi*392*t) + .3*np.sin(2*np.pi*784*t)
    assert harmonic_fraction(tone, sr, 392., start=0., end=duration) > .995


@pytest.mark.parametrize('alto,key', [(False, 62), (True, 72)])
def test_middle_register_candidate_keeps_its_actual_note_and_releases(alto, key):
    a = prototype_phrase([Note(.1, 3., key, .55)], alto=alto, seed=23)
    assert np.all(np.isfinite(a)) and np.max(abs(a)) < .95
    for begin, end in [(.6, 1.4), (2., 2.9)]:
        hz, cents = measure_pitch(a, 44100, midi_hz(key), start_sec=begin, end_sec=end)
        assert abs(cents) < 10.
        assert harmonic_fraction(a, 44100, hz, start=begin, end=end) > .97
    assert np.std(a[-882:]) < 1e-5


def test_unresolved_lower_register_is_not_exposed_as_a_finished_voice():
    with pytest.raises(ValueError, match='prototype supports'):
        prototype_phrase([Note(0., 1., 50)])

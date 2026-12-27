import numpy as np
import pytest

import clarinet
import saxophone
from instruments import measure_pitch
from reed_acoustics import register_report, slit_flow, morph_bore, with_aperture_losses
from wind_instruments import Note, midi_hz


@pytest.mark.parametrize('dp', [-.8, -.15, .15, .8])
@pytest.mark.parametrize('gap', [.02, .4, 1.])
def test_viscous_slit_obeys_the_pressure_loss_equation_and_dissipates_energy(dp, gap):
    opening, viscous = .32, .05
    flow, turbulent = slit_flow(dp, gap, opening, viscous)
    linear = viscous/gap**3
    quadratic = 1./(opening*gap)**2
    assert linear*flow + quadratic*flow*abs(flow) == pytest.approx(dp, rel=1e-12)
    assert flow*dp > 0 and 0 < turbulent < 1


def test_slit_transitions_from_jet_flow_to_smooth_laminar_closure():
    jet, fraction = slit_flow(.6, .4, .32, 0.)
    assert jet == pytest.approx(.32*.4*np.sqrt(.6)) and fraction == pytest.approx(1.)
    narrow, _ = slit_flow(.6, .01, .32, .05)
    wider, _ = slit_flow(.6, .02, .32, .05)
    assert wider/narrow == pytest.approx(8., rel=.01)  # cubic, not a sharp linear valve edge
    assert slit_flow(.6, 0., .32, .05) == (0., 0.)


def test_a_tuned_octave_cannot_pass_as_the_requested_lower_note():
    sr = 44100
    t = np.arange(sr)/sr
    upper = np.sin(2*np.pi*440*t) + .2*np.sin(2*np.pi*880*t)
    report = register_report(upper, sr, 220., start=.1, end=.9)
    assert report.harmonic_fraction > .99
    assert report.dominant_multiple == 2
    # A missing fundamental with both 2f and 3f retains the lower period.
    missing = np.sin(2*np.pi*440*t) + .3*np.sin(2*np.pi*660*t)
    assert register_report(missing, sr, 220., start=.1, end=.9).dominant_multiple == 1


def test_clarinet_geometry_is_cylindrical_and_not_a_repitched_saxophone():
    cylinder = clarinet.bore(57)
    cone = saxophone.bore(57)
    assert 2.7 < cylinder.frequency[1]/cylinder.frequency[0] < 3.2
    assert 1.7 < cone.frequency[1]/cone.frequency[0] < 2.2
    assert cylinder.chamber != cone.chamber
    assert cylinder.radiation.shape[0] != cone.radiation.shape[0]
    first_transverse_hz = 1.841 * 343. / (2*np.pi*.0075)
    for key in (50, 67):
        assert clarinet.bore(key).frequency[-1] < first_transverse_hz


def test_key_motion_opens_passive_ports_gradually_on_the_same_body():
    before, after = clarinet.bore(57), clarinet.bore(62)
    middle = morph_bore(before, after, .5)
    assert np.array_equal(before.compliance, middle.compliance)
    assert before.frequency[0] < middle.frequency[0] < after.frequency[0]
    assert np.all(middle.damping > 0.) and np.all(middle.residue > 0.)
    # A newly opened port has half its final admittance, not a full step.
    old = before.network.openings[7]
    new = after.network.openings[7]
    half = middle.network.openings[7]
    assert not old[4] and new[4] and half[4]
    assert 1./half[1] == pytest.approx(.5/new[1])


def test_key_motion_cannot_interpolate_between_different_instrument_bodies():
    with pytest.raises(ValueError, match='one body'):
        morph_bore(clarinet.bore(62), saxophone.bore(62), .5)


@pytest.mark.parametrize('key,dynamic', [(k, d) for k in (50, 60, 67) for d in (0., .2, .9, 1.)])
def test_clarinet_first_register_speaks_at_both_dynamics_and_releases(key, dynamic):
    a = clarinet.prototype_phrase([Note(.1, 2., key, dynamic)], seed=23)
    assert np.all(np.isfinite(a)) and .02 < max(abs(a)) < .95
    hz, cents = measure_pitch(a, 44100, midi_hz(key), start_sec=.6, end_sec=1.9)
    report = register_report(a, 44100, hz, start=.6, end=1.9)
    assert abs(cents) < 10.
    assert report.harmonic_fraction > .97 and report.dominant_multiple == 1
    assert np.std(a[-882:]) < 1e-5


def test_clarinet_phrase_changes_keys_without_resetting_the_air_column():
    a = clarinet.prototype_phrase([Note(0, 1., 57, .6), Note(1., 1.2, 62, .6, tongue=False)], seed=23)
    assert min(np.std(a[round(t*44100):round((t+.02)*44100)]) for t in np.arange(.96, 1.08, .02)) > .015
    for key, start, end in [(57, .5, .9), (62, 1.4, 2.1)]:
        hz, cents = measure_pitch(a, 44100, midi_hz(key), start_sec=start, end_sec=end)
        assert abs(cents) < 10.
        assert register_report(a, 44100, hz, start=start, end=end).dominant_multiple == 1


def test_clarinet_low_note_does_not_overblow_after_the_tuning_probe():
    a = clarinet.prototype_phrase([Note(.1, 6., 50, .55)], seed=23)
    hz, cents = measure_pitch(a, 44100, midi_hz(50), start_sec=4., end_sec=5.9)
    report = register_report(a, 44100, hz, start=4., end=5.9)
    assert abs(cents) < 10. and report.harmonic_fraction > .97
    assert report.dominant_multiple == 1


def test_aperture_losses_are_passive_and_preserve_the_air_column():
    base = clarinet.bore(62)
    lossy = with_aperture_losses(base)
    assert np.all(lossy.damping >= base.damping)
    assert np.any(lossy.damping > base.damping)
    assert lossy.network is base.network and lossy.phi is base.phi
    assert np.array_equal(lossy.frequency, base.frequency)
    assert not lossy.damping.flags.writeable


@pytest.mark.parametrize('key', [70, 80, 89])
def test_clarinet_vent_favours_the_playing_mode_over_the_lower_register(key):
    b = clarinet._sampler_bore(key)
    gain = b.residue/(2*b.damping)
    assert b.register == 1 and gain[1] > gain[0]
    assert np.all(b.damping > 0.)
    assert np.max(abs((b.phi.T*b.compliance)@b.phi-np.eye(len(b.frequency)))) < 1e-10


@pytest.mark.parametrize('key,dynamic', [(70, .6), (71, .8), (89, .6)])
def test_clarion_sampler_material_keeps_the_requested_primitive_period(key, dynamic):
    a = clarinet.sampler_note(key, dynamic)
    hz, cents = measure_pitch(a, 44100, midi_hz(key), start_sec=1., end_sec=2.)
    r = register_report(a, 44100, hz, start=1., end=2.)
    assert abs(cents) < 8. and r.harmonic_fraction > .97 and r.dominant_multiple == 1

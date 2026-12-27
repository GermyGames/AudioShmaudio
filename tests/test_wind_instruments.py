"""Acoustic and performance invariants, not a subjective realism score."""
import numpy as np
import pytest
from instruments import measure_pitch
import wind_instruments as w


@pytest.mark.parametrize('slug', list(w.VOICES))
@pytest.mark.parametrize('dynamic', [.2, .9])
def test_register_extremes_speak_in_tune_and_release(slug, dynamic):
    voice = w.VOICES[slug]
    for key in voice.keys:
        a = w.perform(slug, [w.Note(0., 1.5, key, dynamic)], vibrato=0., seed=19)
        assert np.all(np.isfinite(a)) and a.ndim == 1
        assert .02 < np.max(np.abs(a)) < .95
        assert np.std(a[22050:57330]) > .008
        assert np.max(np.abs(a[-882:])) < 1e-5
        _, cents = measure_pitch(a, w.SR, w.midi_hz(key), start_sec=.55, end_sec=1.4)
        assert cents is not None and abs(cents) < 8.


def harmonic_shares(audio, key):
    seg = audio[22050:52920]
    power = abs(np.fft.rfft(seg * np.hanning(len(seg))))**2
    freqs = np.fft.rfftfreq(len(seg), 1/w.SR)
    harmonics = np.array([power[abs(freqs - w.midi_hz(key)*h) < 5].sum() for h in range(1, 11)])
    return harmonics / harmonics.sum()


def test_conical_sax_radiates_even_modes_while_cylindrical_clarinet_suppresses_them():
    sax = harmonic_shares(w.synthesize('tenor_sax', 67, duration=1.3, vibrato=0), 67)
    clarinet = harmonic_shares(w.synthesize('clarinet', 67, duration=1.3, vibrato=0), 67)
    assert sax[1] > .1 and clarinet[1] < .015
    assert clarinet[2] > .1  # not just a sine tone with everything suppressed


def test_sax_pressure_changes_spectrum_and_level_not_only_gain():
    soft = w.synthesize('tenor_sax', 62, dynamic=.2, duration=1.3, vibrato=0)
    loud = w.synthesize('tenor_sax', 62, dynamic=.9, duration=1.3, vibrato=0)
    assert np.std(loud[22050:52920]) > 1.5*np.std(soft[22050:52920])
    assert sum(abs(harmonic_shares(soft, 62) - harmonic_shares(loud, 62))) > .15


def test_sax_slur_keeps_air_column_sounding_and_reaches_both_notes():
    a = w.perform('tenor_sax', [w.Note(0, .9, 57), w.Note(.9, .9, 64, tongue=False)], vibrato=0)
    # No new breath ramp or silent gap at the fingering change.
    window_rms = [np.std(a[round(t*w.SR):round((t+.02)*w.SR)]) for t in np.arange(.86, .98, .02)]
    assert min(window_rms) > .02
    for key, start, end in [(57, .5, .8), (64, 1.2, 1.65)]:
        _, cents = measure_pitch(a, w.SR, w.midi_hz(key), start_sec=start, end_sec=end)
        assert abs(cents) < 8


def test_performance_seed_is_repeatable_but_not_a_repeating_loop():
    notes = [w.Note(0, 1.3, 62)]
    a = w.perform('tenor_sax', notes, seed=4)
    assert np.array_equal(a, w.perform('tenor_sax', notes, seed=4))
    assert not np.array_equal(a, w.perform('tenor_sax', notes, seed=5))
    assert np.std(a[22050:26460] - a[26460:30870]) > .01


def test_sax_pressure_swell_has_a_clean_decay():
    a = w.perform('tenor_sax', [w.Note(.1, 1.8, 62, .2, end_dynamic=.9)], vibrato=0)
    assert np.std(a[round(1.5*w.SR):round(1.7*w.SR)]) > 1.5*np.std(a[round(.4*w.SR):round(.6*w.SR)])
    assert np.max(np.abs(a[-882:])) < 1e-5


@pytest.mark.parametrize('slug,key', [('tenor_sax', 62), ('alto_sax', 67),
                                     ('trumpet', 68), ('french_horn', 59), ('trombone', 57)])
def test_long_tones_do_not_switch_register_after_the_tuning_probe(slug, key):
    a = w.perform(slug, [w.Note(0, 6, key, .55)], seed=19, vibrato=0)
    for begin, end in [(.55, 1.4), (4., 5.5)]:
        _, cents = measure_pitch(a, w.SR, w.midi_hz(key), start_sec=begin, end_sec=end)
        assert cents is not None and abs(cents) < 8


@pytest.mark.parametrize('slug,notes,kwargs', [
    ('unknown', [w.Note(0, 1, 60)], {}),
    ('tenor_sax', [], {}),
    ('tenor_sax', [w.Note(0, 1, 20)], {}),
    ('tenor_sax', [w.Note(0, np.nan, 62)], {}),
    ('tenor_sax', [w.Note(0, 1, 62, end_dynamic=2)], {}),
    ('tenor_sax', [w.Note(1, 1, 62), w.Note(0, 1, 64)], {}),
    ('tenor_sax', [w.Note(0, 2, 62), w.Note(1, 1, 64)], {}),
    ('tenor_sax', [w.Note(0, 1, 62)], {'sr': 8000}),
    ('tenor_sax', [w.Note(0, 1, 62)], {'vibrato': np.inf}),
])
def test_invalid_scores_fail_before_rendering(slug, notes, kwargs):
    with pytest.raises(ValueError):
        w.perform(slug, notes, **kwargs)

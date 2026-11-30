import numpy as np
import pytest

from coupled_guitar import SR, mechanical_modes, render_modes, synthesize
from instruments import measure_pitch


def test_modal_recurrence_matches_analytic_mechanical_response():
    pitch, length = 110.0, 0.648
    density = 72 / (2 * length * pitch) ** 2
    poles, weights, least_damped = mechanical_modes(pitch, length, density, 0.17, 0.0013)
    assert least_damped < 0 and np.all(poles.real < 0)
    time = np.arange(12000) / SR
    exact = sum(2 * np.real(weight * np.exp(pole * time)) for pole, weight in zip(poles, weights))
    rendered = render_modes(poles, weights, 1.0, len(time))
    assert np.max(np.abs(exact - rendered)) < np.max(np.abs(exact)) * 1e-7


@pytest.mark.parametrize("midi,nylon", [(40, False), (55, False), (64, True), (76, True)])
def test_coupled_notes_are_tuned_and_have_clean_edges(midi, nylon):
    audio, diagnostics = synthesize(midi, nylon=nylon, duration=2.2, seed=100 + midi, fade_out=0.3)
    assert len(audio) == round(2.2 * SR)
    assert np.all(np.isfinite(audio))
    assert np.max(np.abs(audio)) < 1
    assert np.all(audio[:round(0.004 * SR)] == 0)
    assert audio[-1] == 0
    assert diagnostics["least_damped_pole"] < 0
    _, cents = measure_pitch(audio, SR, 440 * 2 ** ((midi - 69) / 12))
    assert cents is not None and abs(cents) < 0.5


def test_coupled_takes_repeat_and_change_pluck_contact():
    first, _ = synthesize(52, seed=7, duration=2.0)
    repeated, _ = synthesize(52, seed=7, duration=2.0)
    alternate, _ = synthesize(52, seed=8, duration=2.0)
    assert np.array_equal(first, repeated)
    assert not np.array_equal(first, alternate)


@pytest.mark.parametrize("kwargs", [
    {"midi": 39}, {"midi": 77}, {"duration": float("nan")},
    {"pluck": 0}, {"contact_width": -0.1}, {"fade_out": -1},
])
def test_coupled_rejects_invalid_instrument_inputs(kwargs):
    params = dict(midi=52)
    params.update(kwargs)
    with pytest.raises(ValueError):
        synthesize(**params)

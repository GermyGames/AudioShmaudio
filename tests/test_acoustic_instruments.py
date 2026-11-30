import numpy as np
import pytest

from acoustic_instruments import acoustic_guitar
from instruments import measure_pitch


@pytest.mark.parametrize("pitch,nylon", [(82.4069, False), (195.9977, True), (659.2551, False)])
def test_acoustic_registers_keep_tuning_and_decay(pitch, nylon):
    sr = 22050
    audio = acoustic_guitar(3.0, sr, pitch, nylon=nylon, seed=31)
    assert audio.shape == (3 * sr,)
    assert np.all(np.isfinite(audio))
    assert np.max(np.abs(audio)) > 0.01
    assert np.max(np.abs(audio[:round(0.002 * sr)])) == 0
    _, cents = measure_pitch(audio, sr, pitch)
    assert cents is not None and abs(cents) < 2
    attack_rms = np.sqrt(np.mean(audio[round(0.01 * sr):round(0.15 * sr)] ** 2))
    tail_rms = np.sqrt(np.mean(audio[-round(0.1 * sr):] ** 2))
    assert tail_rms < attack_rms * 0.01


def test_acoustic_seed_and_hand_damping():
    sr = 22050
    sustained = acoustic_guitar(1.5, sr, 110, picked=True, seed=12)
    repeated = acoustic_guitar(1.5, sr, 110, picked=True, seed=12)
    alternate = acoustic_guitar(1.5, sr, 110, picked=True, seed=13)
    muted = acoustic_guitar(1.5, sr, 110, picked=True, muted=True, seed=12)
    assert np.array_equal(sustained, repeated)
    assert not np.array_equal(sustained, alternate)
    late = slice(round(0.65 * sr), round(0.95 * sr))
    assert np.mean(muted[late] ** 2) < np.mean(sustained[late] ** 2) * 0.001


@pytest.mark.parametrize("kwargs", [
    {"duration": float("nan")}, {"duration": 0.001}, {"sr": 8000},
    {"pitch_hz": float("inf")}, {"pitch_hz": 10}, {"velocity": 0},
    {"velocity": 1.1}, {"stiffness": -0.1}, {"pluck_pos": 0.9},
])
def test_acoustic_rejects_invalid_physical_inputs(kwargs):
    params = dict(duration=0.3, sr=22050, pitch_hz=110)
    params.update(kwargs)
    with pytest.raises(ValueError):
        acoustic_guitar(**params)

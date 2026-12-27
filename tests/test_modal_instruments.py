import ctypes.util
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import modal_instruments as mi
from sample_pack import (
    Instrument, OfflineSynth, VelocityLayer, bake_loop, check_mapping, loop_seam_report, measure_cents,
    render_sample, sf2_regions, sfz_groups,
)
from instruments import phase_pitch, write_sf2, resynthesize_periodic, measure_pitch

SR = mi.SR
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_beam_ratios_match_euler_bernoulli_theory():
    free = mi.beam_ratios("free", 4)
    clamped = mi.beam_ratios("clamped", 3)
    assert free[1] == pytest.approx(2.7565, abs=1e-3) and free[2] == pytest.approx(5.4039, abs=1e-3)
    assert clamped[1] == pytest.approx(6.2669, abs=1e-3) and clamped[2] == pytest.approx(17.547, abs=1e-2)
    # Antisymmetric mode 2 of a free bar has a node at the centre; free ends are antinodes.
    assert abs(mi.beam_shape("free", 1, 0.5)) < 1e-6
    assert abs(mi.beam_shape("free", 0, 0.0)) == pytest.approx(1.0)
    assert abs(mi.beam_shape("clamped", 0, 0.0)) < 1e-9


def test_contact_pulse_is_unit_area_and_hysteretic():
    pulse = mi.contact_pulse(1.2e-3, 1.5, SR, rise=0.4)
    assert pulse.sum() == pytest.approx(1.0)
    assert np.argmax(pulse) < len(pulse) / 2  # compresses faster than it recovers
    # Shorter contact passes more high-frequency energy.
    hard, soft = mi.contact_pulse(0.4e-3), mi.contact_pulse(2.0e-3)
    spectrum = lambda p: np.abs(np.fft.rfft(p, 4096))[int(3000 / SR * 4096)]
    assert spectrum(hard) > 3 * spectrum(soft)


def test_phase_pitch_follows_the_stronger_mode_of_a_beating_pair():
    t = np.arange(3 * SR) / SR
    for split in (0.3, 0.8, 1.5):
        main, partner = mi.doublet(196.0, split, 2.0, 1.0, 0.0, 0.55)
        x = sum(a * np.exp(-6.9 * t / t60) * np.sin(2 * np.pi * f * t) for f, t60, a, _ in (main, partner))
        _, cents = phase_pitch(x, SR, 196.0, start_sec=0.3, end_sec=2.8)
        assert abs(cents) < 1.5


def test_whole_cycles_make_sustained_voices_loop_periodic():
    period = mi.loop_period(mi.GLASS_LOOP)
    for f in (196.0, 440.0, 1567.98):
        q = mi.whole_cycles(f, period)
        assert abs(q * period - round(q * period)) < 1e-9
        assert abs(1200 * np.log2(q / f)) < 1.2
    wobble = mi.periodic_wobble(np.random.default_rng(1), round(3 * period * SR), SR, period)
    n = round(period * SR)
    assert np.max(np.abs(wobble[:n] - wobble[n:2 * n])) < 1e-9


ONE_SHOTS = [
    (mi.marimba, 60), (mi.vibraphone, 65), (mi.glockenspiel, 91), (mi.celesta, 72), (mi.kalimba, 67),
    (mi.music_box, 79), (mi.handpan, 62), (mi.tine_piano, 52), (mi.water_glass, 72),
]


@pytest.mark.parametrize("voice,midi", ONE_SHOTS, ids=[v.__name__ for v, _ in ONE_SHOTS])
def test_one_shot_voices_are_tuned_finite_and_fade_out(voice, midi):
    soft, loud = voice(midi, 0.2, 0, SR), voice(midi, 0.9, 0, SR)
    for audio in (soft, loud):
        assert audio.ndim == 1 and np.all(np.isfinite(audio))
        assert abs(audio[-1]) < 1e-6 * np.max(np.abs(audio))
    _, cents = phase_pitch(loud, SR, mi.midi_hz(midi), start_sec=0.2, end_sec=0.9)
    assert abs(cents) < 1.5
    # A harder strike is brighter, not merely louder: more power above the fundamental.
    def upper_share(audio):
        power = np.abs(np.fft.rfft(audio[:SR // 4] * np.hanning(SR // 4))) ** 2
        return power[np.fft.rfftfreq(SR // 4, 1 / SR) > 1.5 * mi.midi_hz(midi)].sum() / power.sum()
    assert upper_share(loud) > 1.5 * upper_share(soft)


def test_same_bar_keeps_its_tuning_across_takes_but_strike_varies():
    a, b = mi.marimba(60, 0.6, 0, SR), mi.marimba(60, 0.6, 1, SR)
    assert not np.allclose(a, b)
    for audio in (a, b):
        _, cents = phase_pitch(audio, SR, mi.midi_hz(60), start_sec=0.2, end_sec=1.0)
        assert abs(cents) < 0.5


def test_tubular_bell_strike_note_is_half_the_fourth_mode():
    audio = mi.tubular_bell(67, 0.6, 0, SR)
    _, cents = phase_pitch(audio, SR, 2 * mi.midi_hz(67), start_sec=0.3, end_sec=4.0)
    assert abs(cents) < 1.0


def test_ombak_pair_is_detuned_symmetrically_around_the_note():
    audio = mi.ombak_bronze(67, 0.6, 0, SR)
    assert audio.shape[1] == 2
    beat = mi.ombak_beat_hz(67)
    for ch, sign in ((0, -0.5), (1, 0.5)):
        hz, _ = phase_pitch(audio[:, ch], SR, mi.midi_hz(67) + sign * beat, start_sec=0.3, end_sec=2.5)
        assert hz == pytest.approx(mi.midi_hz(67) + sign * beat, abs=0.05)


def test_bake_loop_on_glass_harmonica_is_seamless():
    audio = mi.glass_harmonica(69, 0.6, 0, SR)
    baked, start, end = bake_loop(audio, SR, *mi.GLASS_LOOP)
    assert end - start == round(mi.loop_period(mi.GLASS_LOOP) * SR)
    assert np.array_equal(baked[end:end + 64], audio[start:start + 64])
    report = loop_seam_report(baked, start, end, SR, round(mi.GLASS_LOOP[2] * SR), audio)
    assert report["seam_step_ratio"] < 1.5
    assert report["seam_level_excess_db"] < 0.5
    assert report["crossfade_dip_db"] < 1.0


def test_bake_loop_rejects_a_crossfade_that_does_not_fit():
    with pytest.raises(ValueError):
        bake_loop(np.zeros(SR), SR, 0.1, 0.9, 0.2)


@pytest.mark.parametrize('key', [0, 127])
def test_generated_keyboard_extensions_keep_pitch_and_a_prompt_attack(key):
    t = np.arange(3*SR)/SR
    source = .5*np.sin(2*np.pi*440*t)+.2*np.sin(2*np.pi*1320*t)
    target = mi.midi_hz(key)
    audio = resynthesize_periodic(source, SR, 440., target)
    _, cents = measure_pitch(audio, SR, target, start_sec=1., end_sec=2.)
    assert abs(cents) < .25
    assert np.max(abs(audio[:round(.1*SR)])) > .1
    assert np.max(abs(audio[-round(.1*SR):])) == 0.
    if key == 0:
        baked, start, end = bake_loop(audio, SR, .65, 2.1, .15, search=1./target)
        report = loop_seam_report(baked, start, end, SR, round(.15*SR), audio)
        assert report['seam_step_ratio'] < 1.5 and report['crossfade_dip_db'] < 2.
    else:
        segment = audio[SR:2*SR]*np.hanning(SR)
        spectrum = abs(np.fft.rfft(segment))**2
        frequencies = np.fft.rfftfreq(SR, 1/SR)
        assert spectrum[abs(frequencies-target)<10].sum()/spectrum.sum() > .999


def _tiny_instrument(**overrides):
    layers = (VelocityLayer(1, 64, 0.3, -6.0), VelocityLayer(65, 127, 0.8, -1.5))
    fields = dict(slug="kal", name="Test Kalimba", program=0, voice=mi.kalimba, lokey=66, hikey=71,
                  layers=layers, takes=2, release=2.0)
    fields.update(overrides)
    return Instrument(**fields)


def test_mapping_tiles_keys_and_velocities_within_a_semitone():
    inst = _tiny_instrument()
    inst.validate()
    samples = [dict(midi=m, layer=l, take=t, sample=f"s{m}{l}{t}.wav", channels=1)
               for m in inst.roots for l in (1, 2) for t in (1, 2)]
    check_mapping(inst, sf2_regions(inst, samples))
    groups = sfz_groups(inst, samples)
    assert [g["opcodes"]["seq_position"] for g in groups] == [1, 2]
    with pytest.raises(ValueError):
        _tiny_instrument(hikey=70).validate()


def test_rendered_samples_load_and_play_in_a_soundfont(tmp_path):
    inst = _tiny_instrument(takes=1)
    samples = [render_sample(inst, m, layer, 0, str(tmp_path)) for m in inst.roots for layer in range(2)]
    for s in samples:
        audio, sr = sf.read(tmp_path / s["sample"])
        assert sr == SR and s["peak_db"] <= -1.4 and s["tail_rms_db"] < -60
        assert np.all(audio[:round(0.004 * SR) - 4] == 0)
    sf2 = write_sf2(tmp_path / "t.sf2", [dict(name=inst.name, program=0, regions=sf2_regions(inst, samples),
                                              release=inst.release)], sample_root=tmp_path)
    if ctypes.util.find_library("fluidsynth") is None:
        pytest.skip("libfluidsynth not installed")
    with OfflineSynth() as synth:
        synth.select(0, synth.load(sf2), 0, 0)
        played = synth.note(68, 100, 1.5).mean(axis=1)
    assert max(abs(c) for c in measure_cents(inst, played, 68, window=(0.3, 1.3))) < 1.0


@pytest.mark.parametrize('low,high', [(60, 69), (67, 74), (50, 67), (69, 69)])
def test_per_key_mapping_covers_arbitrary_ranges_without_transposition(low, high):
    inst = _tiny_instrument(lokey=low, hikey=high, root_step=1)
    inst.validate()
    samples = [dict(midi=m, layer=l, take=t, sample=f's{m}{l}{t}.wav', channels=1)
               for m in inst.roots for l in (1, 2) for t in (1, 2)]
    regions = sf2_regions(inst, samples)
    check_mapping(inst, regions)
    assert inst.roots == tuple(range(low, high + 1))
    assert all(r['lokey'] == r['hikey'] == r['pitch_keycenter'] for r in regions)
    assert len(sfz_groups(inst, samples)[0]['regions']) == 2 * (high - low + 1)


@pytest.mark.parametrize('low,high', [(44, 80), (49, 85), (50, 89), (69, 69)])
def test_keyboard_extensions_cover_every_key_and_velocity_without_changing_core(low, high):
    roots = tuple(sorted({0, 127, *range(low, high+1), *range(low-12, -1, -12),
                          *range(high+12, 128, 12)}))
    inst = _tiny_instrument(lokey=0, hikey=127, root_keys=roots, max_transpose=6)
    inst.validate()
    samples = [dict(midi=m, layer=l, take=t, sample=f's{m}{l}{t}.wav', channels=1)
               for m in inst.roots for l in (1, 2) for t in (1, 2)]
    regions = sf2_regions(inst, samples)
    check_mapping(inst, regions)
    for key in range(128):
        for velocity in (1, 64, 65, 127):
            matches = [r for r in regions if r['lokey'] <= key <= r['hikey']
                       and r['lovel'] <= velocity <= r['hivel']]
            assert len(matches) == 1
            assert abs(matches[0]['pitch_keycenter']-key) <= 6
            if low <= key <= high:
                assert matches[0]['pitch_keycenter'] == key
    broken = [r for r in regions if r['pitch_keycenter'] != low]
    with pytest.raises(RuntimeError, match='missing or overlapping'):
        check_mapping(inst, broken)


def test_example_instrument_table_is_valid():
    sys.path.insert(0, str(EXAMPLES))
    import modal_instrument_pack as pack
    programs = set()
    for inst in pack.INSTRUMENTS:
        inst.validate()
        assert inst.slug in pack.DEMOS
        programs.add(inst.program)
        if inst.loop is not None:
            assert inst.loop in (mi.GLASS_LOOP, mi.PAD_LOOP)
    assert len(programs) == len(pack.INSTRUMENTS)


def _run_cli(tmp_path, wav, *args):
    import json
    import os
    import subprocess
    cli = Path(__file__).resolve().parents[1] / "skills/audio-shmaudio/scripts/cli.py"
    res = subprocess.run([sys.executable, str(cli), "analyze", str(wav), "--out", str(tmp_path / "a.png"), *args],
                         env={**os.environ, "MPLCONFIGDIR": str(tmp_path / "mpl")},
                         capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def test_cli_pitch_methods_handle_split_modes_and_unison_clusters(tmp_path):
    t = np.arange(3 * SR) / SR
    pair = sum(a * np.exp(-t / 2.5) * np.sin(2 * np.pi * f * t) for f, a in ((220.0, 0.5), (220.45, 0.28)))
    sf.write(tmp_path / "pair.wav", pair, SR, subtype="PCM_24")
    out = _run_cli(tmp_path, tmp_path / "pair.wav", "--target-hz", "220", "--pitch-method", "phase",
                   "--window", "0.3", "2.8")
    assert out["pitch_method"] == "phase" and abs(out["pitch_error_cents"]) < 0.5

    cluster = sum(0.25 * np.sin(2 * np.pi * 220.0 * 2 ** (c / 1200) * t + c) for c in (-6.0, 0.0, 6.0))
    sf.write(tmp_path / "cluster.wav", cluster, SR, subtype="PCM_24")
    out = _run_cli(tmp_path, tmp_path / "cluster.wav", "--target-hz", "220", "--pitch-method", "center",
                   "--window", "0.3", "2.8")
    assert abs(out["pitch_error_cents"]) < 0.5


def test_write_sf2_velocity_tracking_defaults_to_match_write_sfz(tmp_path):
    import struct
    sf.write(tmp_path / "s.wav", 0.5 * np.sin(2 * np.pi * 440 * np.arange(SR) / SR), SR, subtype="PCM_24")
    region = dict(sample="s.wav", pitch_keycenter=69, lokey=68, hikey=70)
    data = write_sf2(tmp_path / "d.sf2", [dict(name="Default", regions=[region])], sample_root=tmp_path).read_bytes()
    # 45 % of the 960 cB velocity-to-attenuation modulator, as write_sfz's amp_veltrack=45.
    assert struct.pack("<HHhHH", 0x0502, 48, 432, 0, 0) in data

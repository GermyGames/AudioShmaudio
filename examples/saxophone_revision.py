"""Focused, dry tenor listening candidate after the first saxophone set was rejected.

    .venv/bin/python examples/saxophone_revision.py

Everything is synthesized. The original pack is left untouched. The new model
currently supports a middle register only; these are candidates for listening,
not a claim of a finished realistic instrument collection.
"""
from pathlib import Path
import json
import os
import sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/audio-shmaudio-matplotlib')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'skills/audio-shmaudio/scripts'))

import numpy as np
import soundfile as sf
from wind_instruments import Note, perform, midi_hz
from saxophone import prototype_phrase, harmonic_fraction
from instruments import measure_pitch
from spectral_foley import SpectralCanvas

OUT = ROOT / 'output/sax_revision_02'


def score():
    keys = (62, 64, 65, 69, 67, 65, 62)
    return [Note(.20, 1.8, keys[0], .55, end_dynamic=.70),
            Note(2., .55, keys[1], .68, tongue=False),
            Note(2.55, .55, keys[2], .72, tongue=False),
            Note(3.1, 1.4, keys[3], .76, tongue=False),
            Note(4.85, .4, keys[4], .70),
            Note(5.25, .55, keys[5], .64, tongue=False),
            Note(5.80, 1.8, keys[6], .62, tongue=False, end_dynamic=.35)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {'status': 'Unheard tenor revision candidate; original saxophones rejected in listening',
              'source': 'Generated reed/chamber/throat/cone/tone holes/bell; no audio inputs',
              'limitation': 'Middle-register prototype, not a complete playable replacement',
              'candidates': {}}
    slug = 'tenor'
    notes = score()
    print(f'Rendering {slug} candidate...', flush=True)
    audio = prototype_phrase(notes, seed=23)
    canvas = SpectralCanvas(duration=(len(audio) + .25)/44100, sr=44100, seed=23)
    # Re-render the rejected model from equations for an aligned comparison;
    # no existing WAV becomes an input to either synthesizer.
    old = perform('tenor_sax', notes, seed=23, vibrato=0)
    old = np.pad(old, (0, max(0, len(audio)-len(old))))[:len(audio)]
    canvas.render_mix(old, str(OUT/f'{slug}_rejected_comparison.wav'),
                      str(OUT/f'{slug}_rejected_comparison_spec.png'),
                      f'{slug.title()} — rejected harmonic bore', target_peak_db=-3., subtype='PCM_24')
    metrics = canvas.render_mix(audio, str(OUT/f'{slug}_candidate.wav'),
                                str(OUT/f'{slug}_candidate_spec.png'),
                                f'{slug.title()} — geometry and aperture radiation candidate',
                                target_peak_db=-3., subtype='PCM_24')
    written, rate = sf.read(OUT/f'{slug}_candidate.wav')
    checks = []
    for note in notes:
        if note.duration < .5:
            continue
        # Skip the settling part of each fingering transition.
        begin = note.start + min(.32, .45*note.duration)
        end = note.start + note.duration - .04
        hz, cents = measure_pitch(written, rate, midi_hz(note.midi), start_sec=begin, end_sec=end)
        fraction = harmonic_fraction(written, rate, hz, start=begin, end=end)
        if abs(cents) > 10. or fraction < .94:
            raise RuntimeError(f'{slug} key {note.midi}: wrong/mixed register or tuning: {cents}, {fraction}')
        checks.append(dict(midi=note.midi, start=begin, end=end, cents=cents,
                           harmonic_fraction=round(fraction, 5)))
    if np.max(abs(written)) >= .999 or np.std(written[-882:]) > 1e-3:
        raise RuntimeError('Clipping or an unfinished release')
    report['candidates'][slug] = dict(metrics=metrics, checks=checks,
                                      score=[n.__dict__ for n in notes])
    canvas.export_progression_video(str(OUT/f'{slug}_comparison.mp4'))
    print(f'{slug}: written PCM, note lattice, headroom and tail checked', flush=True)
    (OUT/'verification.json').write_text(json.dumps(report, indent=2)+'\n')
    (OUT/'README.txt').write_text(
        'Saxophone listening revision 02\n\n'
        'Listen to tenor_candidate.wav first. It is dry,\n'
        'with no regular vibrato, reverb or saturation. Everything is generated.\n'
        'The rejected-comparison files are re-synthesized from the previous model\n'
        'on the same score, without its regular vibrato, at the same peak level.\n\n'
        'The new model derives poles and residues from a mouthpiece cavity and\n'
        'throat, a conical bore, closed key cavities, open holes, and a flared bell.\n'
        'The reed and its displaced volume act inside the feedback loop. The mic\n'
        'receives individual, delayed aperture radiation, not weighted internal\n'
        'pressure. There are no recorded samples or measured impulse responses.\n\n'
        'This is a limited tenor middle-register prototype. Lower-register stability,\n'
        'alto phrasing and a complete fingering range remain development work. The original\n'
        'pack is unchanged. The agent cannot audition these files and makes no\n'
        'claim that numerical or spectral checks establish realism.\n\n'
        'Source: skills/audio-shmaudio/scripts/saxophone.py\n'
        'Rebuild: .venv/bin/python examples/saxophone_revision.py\n')


if __name__ == '__main__':
    main()

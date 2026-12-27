"""Render original wind performances directly from breath/reed/jet/lip synthesis.

    .venv/bin/python examples/wind_instrument_set.py
    .venv/bin/python examples/wind_instrument_set.py --only tenor_sax alto_sax

No recorded audio, sampled instruments, MIDI synthesizers, or measured IRs.
WAVs are final renders, never inputs to synthesis. All pitches are concert pitch.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

os.environ.setdefault('MPLCONFIGDIR', '/tmp/audio-shmaudio-matplotlib')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'skills/audio-shmaudio/scripts'))

import numpy as np
import soundfile as sf
from wind_instruments import VOICES, Note, perform, midi_hz
from instruments import measure_pitch
from spatial import add_room
from spectral_foley import SpectralCanvas

SR = 44100


def score(slug):
    """Original little studies with long exposed tones, slurs, and tongued runs."""
    if slug in ('tenor_sax', 'alto_sax'):
        transpose = 0 if slug == 'tenor_sax' else 7
        rows = [(.20, 2.2, 50, .30, True, -16, .72),
                (2.40, .45, 57, .68, False, 0, None),
                (2.85, .45, 60, .70, False, 0, None),
                (3.30, 1.65, 62, .74, False, 0, .56),
                (5.20, .33, 64, .73, True, -8, None),
                (5.53, .34, 65, .80, False, 0, None),
                (5.87, .42, 67, .84, False, 0, None),
                (6.29, 1.35, 69, .80, False, 0, .58),
                (7.95, .30, 67, .73, True, 0, None),
                (8.25, .30, 64, .70, False, 0, None),
                (8.55, .40, 62, .62, False, 0, None),
                (8.95, .45, 60, .56, False, 0, None),
                (9.40, 2.1, 57, .60, False, 0, .23)]
        return [Note(s, d, k + transpose, v, tongue, bend, end) for s,d,k,v,tongue,bend,end in rows]
    roots = {'flute': 74, 'clarinet': 62, 'oboe': 69, 'bassoon': 45,
             'trumpet': 62, 'french_horn': 53, 'trombone': 50}
    root = roots[slug]
    return [Note(.20, 1.7, root, .35, end_dynamic=.70),
            Note(1.90, .55, root + 4, .65, False),
            Note(2.45, .55, root + 7, .72, False),
            Note(3.00, 1.25, root + 9, .76, False, end_dynamic=.60),
            Note(4.55, .38, root + 7, .72),
            Note(4.93, .38, root + 5, .68, False),
            Note(5.31, .38, root + 4, .62, False),
            Note(5.69, .65, root + 2, .58, False),
            Note(6.55, 2., root, .56, end_dynamic=.24)]


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n')


def export(audio, base, label, *, target=None, canvas=None):
    if canvas is None:
        canvas = SpectralCanvas(duration=(len(audio)+.25)/SR, sr=SR, seed=7)
    metrics = canvas.render_mix(audio, str(base.with_suffix('.wav')),
                                str(base.parent / (base.name + '_spec.png')), label,
                                target_peak_db=target, subtype='PCM_24')
    # Verify the actual written PCM, rather than only the floating-point buffer.
    pcm, sr = sf.read(base.with_suffix('.wav'))
    if sr != SR or not np.all(np.isfinite(pcm)) or np.max(np.abs(pcm)) >= .999:
        raise RuntimeError(f'Invalid or clipping output: {base}')
    if np.sqrt(np.mean(pcm[-882:] ** 2)) > 1e-3:
        raise RuntimeError(f'Unfinished release: {base}')
    dump(base.parent / (base.name + '_diagnostics.json'), metrics)
    return metrics


def build(slugs, out):
    out.mkdir(parents=True, exist_ok=True)
    (out / 'dry').mkdir(exist_ok=True)
    (out / 'room').mkdir(exist_ok=True)
    (out / 'note_studies').mkdir(exist_ok=True)
    manifest = {'source': 'Generated breath-driven coupled modal synthesis, no audio inputs',
                'sample_rate': SR, 'format': 'PCM_24', 'pitch': 'concert, A4=440 Hz',
                'listening_status': 'Not auditioned by the agent; spectral and numerical QA only',
                'instruments': {}}
    reel = []
    for index, slug in enumerate(slugs):
        voice = VOICES[slug]
        notes = score(slug)
        print(f'Rendering {voice.name}...', flush=True)
        dry = perform(slug, notes, seed=212 + index)
        # One constant performance gain: the internal dynamics survive mastering.
        gain = 10 ** (-3. / 20.) / max(np.max(np.abs(dry)), 1e-12)
        dry *= gain
        metrics = export(dry, out / 'dry' / slug, voice.name + ' — dry direct synthesis')
        room = add_room(np.pad(dry, (0, round(.45*SR))), SR, size=.29, damping=.65,
                        wet=.15, seed=41)
        metrics_room = export(room, out / 'room' / slug, voice.name + ' — small generated room', target=-3.)
        reel.extend([dry, np.zeros(round(.7 * SR))])
        report = []
        lo, hi = voice.keys
        for key in (lo, (lo + hi)//2, hi):
            for dynamic in (.2, .55, .9):
                a = perform(slug, [Note(.04, 1.5, key, dynamic)], seed=19, vibrato=0.)
                path = out / 'note_studies' / f'{slug}_m{key}_d{round(dynamic*100):02}.wav'
                sf.write(path, a, SR, subtype='PCM_24')
                a, rate = sf.read(path)
                hz, cents = measure_pitch(a, rate, midi_hz(key), start_sec=.55, end_sec=1.4)
                rms = float(np.sqrt(np.mean(a[round(.55*SR):round(1.4*SR)]**2)))
                if cents is None or abs(cents) > 8 or rms < .008 or np.max(np.abs(a)) >= .95:
                    raise RuntimeError(f'Note QA failed: {path.name}, {cents} cents, RMS {rms}')
                report.append({'file': str(path.relative_to(out)), 'midi': key, 'dynamic': dynamic,
                               'pitch_hz': hz, 'pitch_error_cents': cents,
                               'peak_db': round(float(20*np.log10(max(abs(a)))), 2),
                               'tail_rms_db': round(float(20*np.log10(np.sqrt(np.mean(a[-882:]**2))+1e-12)),2)})
        manifest['instruments'][slug] = {'name': voice.name, 'model': asdict(voice),
                                         'score': [asdict(n) for n in notes],
                                         'dry': metrics, 'room': metrics_room, 'notes': report}
        dump(out / 'manifest.json', manifest)
        print(f'  {len(dry)/SR:.1f}s performance, register/dynamic checks passed', flush=True)
    export(np.concatenate(reel), out / 'wind_instruments_listening_reel',
           'Generated winds — tenor, alto, woodwinds, brass')
    readme = '''Generated wind instruments — AudioShmaudio

Start with dry/tenor_sax.wav and dry/alto_sax.wav. Dry files expose the tone;
room/ adds only a small procedurally synthesized room. The listening reel
plays each dry performance in the order listed in manifest.json.

No recorded samples, sound libraries, measured impulse responses, SoundFonts,
or MIDI synthesizers were used. Every waveform is computed from pressure,
nonlinear reed/lip/jet excitation and resonating air-column modes. WAVs are
exports of the generated performances; none is an input or a synthesis cache.
The calibration cache contains two numbers per pitch/dynamic, never audio.

Slurs preserve the running resonators and reed/lip state. Pressure changes
alter excitation as well as level. Scores include swells, tongue attacks,
breath gaps, pitch scoops, delayed vibrato and quiet generated key motion.
Pitches and documented key ranges are sounding/concert pitch.

note_studies/ contains low/middle/high notes at three dynamics for exposed QA,
not a sampler instrument. manifest.json records tuning, release, headroom,
model parameters, and the exact original scores. These are reduced physical
models, not instrument-specific measured replicas. Numerical and spectrogram
checks cannot establish acoustic realism; the agent has not auditioned them.

Rebuild: install requirements.txt; python examples/wind_instrument_set.py
Python API: see skills/audio-shmaudio/scripts/wind_instruments.py (Note,
perform, synthesize). Numba compiles the oversampled coupled feedback loop.
'''
    (out / 'README.txt').write_text(readme)
    # Include the portable skill/runtime so the supplied sources rebuild locally.
    source_paths = [ROOT / 'requirements.txt', ROOT / 'pyproject.toml', ROOT / 'README.md',
                    ROOT / 'LICENSE', ROOT / 'examples/wind_instrument_set.py',
                    ROOT / 'tests/test_wind_instruments.py']
    source_paths += sorted((ROOT / 'skills/audio-shmaudio').rglob('*.py'))
    source_paths += [ROOT / 'skills/audio-shmaudio/SKILL.md']
    source_paths += sorted((ROOT / 'skills/audio-shmaudio/references').glob('*.md'))
    for path in source_paths:
        target = out / 'source' / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    dump(out / 'sha256.json', {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(out.rglob('*.wav')) if 'development' not in p.parts})
    archive = out.parent / 'audioshmaudio_generated_winds.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for path in sorted(out.rglob('*')):
            if path.is_file() and 'development' not in path.relative_to(out).parts:
                z.write(path, Path('audioshmaudio_generated_winds') / path.relative_to(out))
    print(f'Wrote {archive}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--only', nargs='+', choices=list(VOICES), default=list(VOICES))
    p.add_argument('--out', type=Path, default=ROOT / 'output/wind_instruments')
    args = p.parse_args()
    build(args.only, args.out)

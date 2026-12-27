"""Generate, package and sampler-verify nine wind SoundFonts.

    .venv/bin/python examples/wind_soundfont_pack.py --workers 4
    .venv/bin/python examples/wind_soundfont_pack.py --stage verify

SF2 embeds newly synthesized waveforms. No recordings or existing audio are
used to create them. Every preset covers MIDI 0..127. Extension roots use
band-limited transposition of generated steady sound with fresh attacks.
"""
from __future__ import annotations

import argparse
from functools import partial, lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import zipfile

os.environ.setdefault('MPLCONFIGDIR', '/tmp/audio-shmaudio-matplotlib')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'skills/audio-shmaudio/scripts'))

import numpy as np
import soundfile as sf
import clarinet
import saxophone
import wind_instruments as winds
from instruments import write_sf2, resynthesize_periodic
from sample_pack import (SR, Instrument, OfflineSynth, VelocityLayer, note_name, preset,
                         render_instrument, verify_soundfont, write_instrument, write_json)

OUT = ROOT / 'output/wind_soundfonts_full'
BANK = 'AudioShmaudio Generated Winds'
COMBINED = 'audioshmaudio_winds.sf2'
LAYERS = (VelocityLayer(1, 50, .4, -7.), VelocityLayer(51, 95, .6, -6.),
          VelocityLayer(96, 127, .8, -5.))


@lru_cache(maxsize=64)
def _core_note(slug, midi, dynamic, take):
    # Start from the same silent lead-in as the isolated-note model checks;
    # remove only that silence before adding the pack's standard 4 ms lead.
    note = winds.Note(.1, 3.6, midi, dynamic)
    if slug == 'clarinet':
        return clarinet.sampler_note(midi, dynamic, seed=23 + take)
    elif slug in ('tenor_sax', 'alto_sax'):
        return saxophone.sampler_note(midi, dynamic, alto=slug == 'alto_sax', seed=23 + take)
    else:
        audio = winds.perform(slug, [note], seed=23 + take, vibrato=0.)
    return audio[round(.1*SR):]


def render_wind(slug, midi, dynamic, take, sr):
    if sr != SR:
        raise ValueError('Wind models require 44100 Hz output')
    low, high = RANGES[slug]
    anchor = min(high, max(low, midi))
    audio = _core_note(slug, anchor, dynamic, take)
    if anchor == midi:
        return audio
    return resynthesize_periodic(audio, SR, winds.midi_hz(anchor), winds.midi_hz(midi))


NAMES = {'tenor_sax': 'Tenor Sax', 'alto_sax': 'Alto Sax',
         'clarinet': 'Clarinet', 'flute': 'Concert Flute', 'oboe': 'Oboe',
         'bassoon': 'Bassoon', 'trumpet': 'Trumpet', 'french_horn': 'French Horn',
         'trombone': 'Trombone'}
PROGRAMS = {'tenor_sax': 66, 'alto_sax': 65, 'clarinet': 71, 'flute': 73,
            'oboe': 68, 'bassoon': 70, 'trumpet': 56, 'french_horn': 60, 'trombone': 57}
RANGES = {slug: voice.keys for slug, voice in winds.VOICES.items()}
RANGES.update(tenor_sax=(44, 72), alto_sax=(49, 77))


def roots_for(slug):
    low, high = RANGES[slug]
    return tuple(sorted({0, 127, *range(low, high+1), *range(low-12, -1, -12),
                         *range(high+12, 128, 12)}))
STATUS = {slug: 'Original generated model; no positive listening validation recorded'
          for slug in NAMES}
STATUS.update(tenor_sax='Revised geometry with low and upper register sampler material; extended notes not auditioned',
              alto_sax='Native revised geometry for 67-74; other core notes use the generated tenor voicing scaled up five semitones',
              clarinet='Accepted revision 04 source plus register-vent clarion material; upper material not auditioned')
INSTRUMENTS = tuple(
    Instrument(slug, NAMES[slug], PROGRAMS[slug], partial(render_wind, slug), 0, 127,
               LAYERS, takes=1, attack=.001, release=.16, amp_veltrack=45.,
               loop=(.65, 2.1, .15), pitch_window=(1., 2.), pitch_tolerance=8.,
               family='wind', root_step=1, root_keys=roots_for(slug), max_transpose=6,
               description=STATUS[slug])
    for slug in NAMES)


def build(instruments, workers):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'manifest.json'
    manifest = json.loads(path.read_text()) if path.exists() else {}
    for inst in instruments:
        begin = time.time()
        print(f'Generating {inst.name}: {len(inst.roots)} keys, three dynamics...', flush=True)
        samples = render_instrument(inst, OUT, workers=workers)
        files = write_instrument(inst, samples, OUT, BANK)
        manifest[inst.slug] = dict(name=inst.name, bank=0, program_zero_based=inst.program,
                                   program_one_based=inst.program + 1,
                                   keys=[inst.lokey, inst.hikey], core_keys=list(RANGES[inst.slug]),
                                   roots=list(inst.roots),
                                   sounding_range=[note_name(inst.lokey), note_name(inst.hikey)],
                                   source_status=STATUS[inst.slug], files=files,
                                   velocity_layers=[[l.lovel, l.hivel] for l in inst.layers],
                                   looped=True, root_step=inst.root_step,
                                   samples=samples)
        write_json(path, manifest)
        print(f'  {len(samples)} generated waveforms checked in {time.time()-begin:.1f}s', flush=True)
    available = [i for i in INSTRUMENTS if i.slug in manifest]
    write_sf2(OUT / COMBINED, [preset(i, manifest[i.slug]['samples']) for i in available],
              bank_name=BANK, sample_root=OUT, bit_depth=24,
              comment='All audio generated. All presets play MIDI 0..127. See README.txt for core/extension ranges.')


def verify(instruments):
    print('Verifying combined bank through offline FluidSynth...', flush=True)
    combined = verify_soundfont(OUT / COMBINED, instruments)
    individual = {}
    for inst in instruments:
        individual[inst.slug] = verify_soundfont(OUT / f'{inst.slug}.sf2', [inst])
        print(f'  {inst.name}: combined and individual SF2 playback passed', flush=True)
    write_json(OUT / 'soundfont_verification.json', dict(
        engine='Offline libfluidsynth; no reverb or chorus',
        checks='All 128 keys at every layer boundary; pitch of every key, velocity response, 16-second sustain and note-off',
        combined=combined, individual=individual,
        sf2_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [OUT / COMBINED] + [OUT / f'{i.slug}.sf2' for i in instruments]}))


def demos(instruments):
    (OUT / 'demos').mkdir(exist_ok=True)
    reel = []
    with OfflineSynth(gain=.5) as synth:
        font = synth.load(OUT / COMBINED)
        for inst in instruments:
            synth.select(0, font, 0, inst.program)
            synth.silence()
            low, high = RANGES[inst.slug]
            root = max(low, min(high - 7, (low + high) // 2 - 3))
            keys = [root, min(root + 4, high), min(root + 7, high), min(root + 2, high), root]
            if inst.slug == 'tenor_sax':
                keys = [44, 50, 60, 67, 72, 84]
            elif inst.slug == 'alto_sax':
                keys = [49, 56, 67, 74, 77, 89]
            elif inst.slug == 'clarinet':
                keys = [50, 57, 62, 70, 80, 89]
            events = []
            for index, (key, velocity) in enumerate(zip(keys, [45, 70, 105, 85, 60, 100])):
                start = .2 + index * .85
                events.extend([(start, 'on', 0, key, velocity),
                               (start + .72, 'off', 0, key, 0)])
            audio = synth.perform(events, .2+len(keys)*.85+.45)
            if not np.all(np.isfinite(audio)) or np.max(abs(audio)) >= .999:
                raise RuntimeError(f'{inst.slug}: invalid sampler demo')
            sf.write(OUT / 'demos' / f'{inst.slug}.wav', audio, SR, subtype='PCM_24')
            reel.extend([audio, np.zeros((round(.4*SR), 2))])
    sf.write(OUT / 'demos' / 'all_winds_sf2.wav', np.concatenate(reel), SR, subtype='PCM_24')


def collect():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    if set(manifest) != set(NAMES):
        raise RuntimeError('All nine instruments must be built before collecting the set')
    if any(m.get('keys') != [0,127] for m in manifest.values()):
        raise RuntimeError('Every preset must cover the full MIDI 0..127 keyboard')
    if not (OUT / 'soundfont_verification.json').exists():
        raise RuntimeError('Verify the SoundFonts before collecting the set')
    verification = json.loads((OUT / 'soundfont_verification.json').read_text())
    expected_fonts = {COMBINED} | {f'{slug}.sf2' for slug in NAMES}
    hashes = verification.get('sf2_sha256', {})
    if set(hashes) != expected_fonts or set(verification['individual']) != set(NAMES):
        raise RuntimeError('Verify all nine current SoundFonts before collecting the set')
    reports = verification['combined'] + [r for rows in verification['individual'].values() for r in rows]
    if len(reports) != 18 or any(
            r.get('playable_keys') != [0,127]
            or {p['key'] for p in r.get('playback_pitch', [])} != set(range(128))
            or r.get('key_velocity_checks', 0) < 128*6 for r in reports):
        raise RuntimeError('Every MIDI key must pass pitch and velocity-layer playback checks')
    for name, digest in hashes.items():
        if hashlib.sha256((OUT / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'{name} changed since sampler verification; verify again')
    lines = ['AudioShmaudio wind SoundFonts — full 128-key keyboard', '',
             'Load audioshmaudio_winds.sf2 for all nine presets, or an individual .sf2.',
             'SF2 files are self-contained. SFZ files require the adjacent samples/ folder.',
             'All embedded waveforms were synthesized from equations. No recorded audio,',
             'external sample libraries or measured impulse responses were used.', '',
             'Every instrument plays all 128 MIDI keys, 0..127, at three velocity layers.',
             'The core ranges below use per-key WAVs. Some low sax fingerings use',
             'nearby generated notes transposed by at most three semitones.',
             'Native alto geometry is used for MIDI 67-74; other alto core notes',
             're-synthesize the generated tenor voicing five semitones higher.',
             'Beyond each core, octave-spaced extension roots are generated by',
             'band-limited transposition of its steady sound with a fresh attack.',
             'Between extension roots the sampler transposes by at most six semitones.',
             'Loops sustain held notes; MIDI note-off controls release. Bank 0 uses the',
             'standard GM program positions shown below. Note ranges are concert pitch;',
             'middle C is MIDI 60 (C4 here). No keys are intentionally silent.', '',
             'Generated instrument ranges and listening status (all extend to MIDI 0..127):']
    for inst in INSTRUMENTS:
        lo, hi = RANGES[inst.slug]
        lines.append(f'{inst.name}: core {note_name(lo)}-{note_name(hi)} '
                     f'(MIDI {lo}-{hi}); plays MIDI 0-127; program {inst.program+1} '
                     f'(zero-based {inst.program}). {STATUS[inst.slug]}.')
    lines += ['', 'The revised reeds include new register material. This package does not',
              'revert to the rejected saxophone or clarinet engines. The other six winds',
              'retain their original models. Keyboard extensions are synthetic pitch',
              'extensions, not a claim that an acoustic wind can play all 128 notes.',
              'The accepted clarinet phrase and preferred tenor WAVs are preserved.',
              'Sampler notes restart their own excitation; SF2 does not reproduce the',
              'continuous air/reed state of the direct-synthesis slurred previews.', '',
              'demos/ contains actual SoundFont playback, with effects disabled.',
              'soundfont_verification.json records technical sampler checks, not realism.',
              'Rebuild from the project: .venv/bin/python examples/wind_soundfont_pack.py', '']
    (OUT / 'README.txt').write_text('\n'.join(lines))
    source_dir = OUT / 'source'
    for path in [ROOT / 'examples/wind_soundfont_pack.py', ROOT / 'requirements.txt', ROOT / 'LICENSE',
                 *sorted((ROOT / 'skills/audio-shmaudio/scripts').glob('*.py'))]:
        target = source_dir / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    digests = {str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(OUT.rglob('*')) if p.is_file() and p.name != 'sha256.json'}
    write_json(OUT / 'sha256.json', digests)
    # SF2 contains its waveforms, so the archive need not duplicate the raw WAVs.
    archive = OUT.parent / 'audioshmaudio_wind_soundfonts_full.zip'
    files = list(OUT.glob('*.sf2')) + [OUT/'README.txt', OUT/'manifest.json',
            OUT/'soundfont_verification.json', OUT/'sha256.json']
    files += sorted((OUT/'demos').glob('*.wav')) + sorted(p for p in source_dir.rglob('*') if p.is_file())
    # This checksum list describes precisely the archive, rather than absent SFZ assets.
    archived_digests = {str(p.relative_to(OUT)): digests[str(p.relative_to(OUT))]
                        for p in files if p.name != 'sha256.json'}
    write_json(OUT/'sf2_bundle_sha256.json', archived_digests)
    files.remove(OUT/'sha256.json')
    files.append(OUT/'sf2_bundle_sha256.json')
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for path in files:
            z.write(path, Path('audioshmaudio_wind_soundfonts_full') / path.relative_to(OUT))
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise RuntimeError('Archive integrity check failed')
    print(f'Collected and checked {archive} ({archive.stat().st_size/1024**2:.1f} MiB)', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--stage', choices=['all', 'build', 'verify', 'demos', 'collect'], default='all')
    parser.add_argument('--only', nargs='+', choices=list(NAMES))
    args = parser.parse_args()
    selected = [i for i in INSTRUMENTS if args.only is None or i.slug in args.only]
    if args.stage in ('all', 'build'):
        build(selected, args.workers)
    if args.stage in ('all', 'verify'):
        verify(selected)
    if args.stage in ('all', 'demos'):
        demos(selected)
    if args.stage in ('all', 'collect'):
        collect()

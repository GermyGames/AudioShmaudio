"""Clarinet revision 04: mouthpiece loading for the upper first register.

    .venv/bin/python examples/clarinet_revision.py

No audio inputs. The user accepted this recipe as "Close enough." Preserve the
revision-04 baseline and use a new revision directory for further sound changes.
This demonstrated first-register phrase is not a completed full-range library.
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
from clarinet import prototype_phrase, source, voice
from wind_instruments import Note, midi_hz
from reed_acoustics import register_report
from instruments import measure_pitch
from spectral_foley import SpectralCanvas

OUT = ROOT / 'output/clarinet_revision_04'


def score():
    return [Note(.20, 1.7, 50, .40, end_dynamic=.75),
            Note(1.90, .60, 57, .65, tongue=False),
            Note(2.50, .60, 60, .68, tongue=False),
            Note(3.10, .80, 62, .72, tongue=False),
            Note(4.20, .50, 65, .75),
            Note(4.70, .60, 64, .70, tongue=False),
            Note(5.30, .60, 67, .68, tongue=False),
            Note(5.90, 1.7, 62, .60, tongue=False, end_dynamic=.30)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    notes = score()
    print('Rendering clarinet mouthpiece-loading study...', flush=True)
    audio = prototype_phrase(notes, seed=23)
    canvas = SpectralCanvas(duration=(len(audio)+.25)/44100, sr=44100, seed=23)
    # Match the previous study's phrase RMS using a single performance gain.
    # No previous audio is used to generate this performance.
    active = slice(round(notes[0].start*44100), round((notes[-1].start+notes[-1].duration)*44100))
    audio *= .09 / np.sqrt(np.mean(audio[active]**2))
    headroom = min(1., 10**(-3./20.) / np.max(abs(audio)))
    audio *= headroom
    metrics = canvas.render_mix(audio, str(OUT/'clarinet_candidate.wav'),
                                str(OUT/'clarinet_candidate_spec.png'),
                                'Clarinet revision 04 — mouthpiece cavity and connecting passage',
                                target_peak_db=None, subtype='PCM_24')
    written, sr = sf.read(OUT/'clarinet_candidate.wav')
    checks = []
    for note in notes:
        start = note.start + min(.32, .45*note.duration)
        end = note.start + note.duration - .04
        hz, cents = measure_pitch(written, sr, midi_hz(note.midi), start_sec=start, end_sec=end)
        report = register_report(written, sr, hz, start=start, end=end)
        if abs(cents) > 10. or report.harmonic_fraction < .94 or report.dominant_multiple != 1:
            raise RuntimeError(f'Clarinet {note.midi}: wrong or mixed register')
        checks.append(dict(midi=note.midi, cents=cents, harmonic_fraction=report.harmonic_fraction,
                           dominant_multiple=report.dominant_multiple))
    if np.max(abs(written)) >= .999 or np.std(written[-882:]) > 1e-3:
        raise RuntimeError('Clipping or an unfinished release')
    canvas.export_progression_video(str(OUT/'clarinet_study.mp4'))
    (OUT/'verification.json').write_text(json.dumps(dict(
        status='Revision 04 recipe accepted by user as "Close enough" for the demonstrated first-register phrase',
        source='Generated clarinet with viscous/inertial slit flow and flow-linked turbulence',
        viscous_slit_coefficient=source(60).viscous_loss,
        pressure_range=[voice().pressure[0], sum(voice().pressure)], key_motion_seconds=voice().key_time,
        range='Concert D3-G4, first register only', metrics=metrics, checks=checks,
        comparison=dict(phrase_rms_db=float(20*np.log10(.09*headroom)), headroom_gain=headroom,
                        baseline='../clarinet_revision_03/clarinet_candidate.wav'),
        score=[n.__dict__ for n in notes]), indent=2)+'\n')
    (OUT/'README.txt').write_text(
        'Clarinet acoustic revision 04\n\n'
        'User listening feedback: "Close enough." Accepted phrase baseline.\n'
        'clarinet_candidate.wav is entirely generated, dry and without regular vibrato.\n'
        'Revision 03 opening was good in listening; higher notes still sounded\n'
        'electronic. Upper-note UNSW G4/A4 plots show weaker third harmonics and\n'
        'a changing odd/even balance rather than a uniformly odd-harmonic tone.\n'
        'This revision gives the mouthpiece a 3 cm^3 cavity and an effective\n'
        '30 mm connecting passage of 5.5 mm radius. This changes the coupled\n'
        'resonances, rather than applying a spectral envelope to rendered audio.\n'
        'These are model design dimensions, not a measured instrument replica.\n'
        'The reed recipe, pressure, cylinder, holes, bell, score and microphone\n'
        'remain unchanged; fingering-loading compensation follows the new bore.\n'
        'No samples or measured IRs are inputs; no EQ or room masks the dry source.\n\n'
        'Air/reed state survives slurs; pressure changes excite the model rather than\n'
        'only changing output level. The score, seed and phrase RMS match revision\n'
        '03. That baseline and the preferred tenor files remain intact. The\n'
        'opening is not spliced from that file; the whole phrase is generated.\n\n'
        'This covers concert D3-G4, first register only. Numerical checks establish\n'
        'register, pitch, headroom and releases. The agent has not auditioned the tone.\n'
        'The user accepted this demonstrated phrase; a full-range library is unfinished.\n'
        'Preserve this baseline and use a new revision directory for sound changes.\n\n'
        'Rebuild: .venv/bin/python examples/clarinet_revision.py\n')
    print('Clarinet study exported; written PCM and every phrase note verified.', flush=True)


if __name__ == '__main__':
    main()

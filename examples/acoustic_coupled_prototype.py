"""Listening prototype: a passive coupled string/soundboard mechanical system.

No recorded audio or measured impulse responses. This deliberately exports a
short audition rather than another complete SoundFont before timbre feedback.
"""
from __future__ import annotations

import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/audio-shmaudio-matplotlib')
os.environ.setdefault('NUMBA_CACHE_DIR','/tmp/audio-shmaudio-numba')
import json
from pathlib import Path
import sys
import numpy as np
import soundfile as sf

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'skills/audio-shmaudio/scripts'))
from spectral_foley import SpectralCanvas

SR=44100


from coupled_guitar import mechanical_modes, synthesize as _coupled_note


def synthesize(midi, *, nylon=False, pluck=.18, seed=7):
    # Preserve the approved audition's length, point pluck, level, and fade.
    duration=(round(4.5*SR)+round(.004*SR))/SR
    return _coupled_note(midi,nylon=nylon,pluck=pluck,seed=seed,duration=duration,
                         calibrate=False,fade_out=.3)


def main():
    out=ROOT/'output/acoustic_guitar_coupled_prototype'
    out.mkdir(parents=True,exist_ok=True)
    # Brief single notes followed by the same E-minor fingerpicked phrase.
    sections=[]
    notes=[]
    for nylon,label in ((False,'steel'),(True,'nylon')):
        mix=np.zeros(round(12.5*SR))
        cache={}
        events=[(0,40,.68),(1.7,55,.64),(3.1,64,.6),
                (5.1,40,.62),(5.45,52,.54),(5.8,55,.56),(6.15,59,.58),
                (6.5,64,.56),(6.85,59,.52),(7.2,55,.53),(7.55,52,.54)]
        for i,(when,midi,gain) in enumerate(events):
            key=midi
            if key not in cache:
                audio,d=synthesize(midi,nylon=nylon,pluck=.22 if nylon else .17,seed=100+midi)
                cache[key]=audio
                notes.append(d)
            audio=cache[key]
            start=round(when*SR)
            count=min(len(audio),len(mix)-start)
            mix[start:start+count]+=audio[:count]*gain
        mix[-round(.4*SR):]*=np.linspace(1,0,round(.4*SR))**2
        mix*=10**(-2/20)/max(np.max(np.abs(mix)),1e-12)
        canvas=SpectralCanvas((len(mix)+.25)/SR,sr=SR)
        diag=canvas.render_mix(mix,str(out/f'{label}_coupled.wav'),str(out/f'{label}_coupled.png'),
                               f'Coupled mechanical prototype: {label}',target_peak_db=None,subtype='PCM_24')
        print(label,json.dumps(diag),flush=True)
        sections.extend((mix,np.zeros(round(.65*SR))))
    reel=np.concatenate(sections)
    sf.write(out/'coupled_guitar_prototype.wav',reel,SR,subtype='PCM_24')
    (out/'mechanical_diagnostics.json').write_text(json.dumps(notes,indent=2)+'\n')


if __name__=='__main__':
    main()

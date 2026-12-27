"""Generated-only diagnostic sweep against approximate published plot readings.

No recorded sound is loaded. Reference harmonic levels are rough visual readings
of UNSW E3 pp/mp plots, with several-dB uncertainty. This diagnoses the operating
range; it does not establish perceived realism or fit every clarinet/register.
"""
import sys,json
from dataclasses import replace
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'skills/audio-shmaudio/scripts'))
from clarinet import voice,source
from reed_acoustics import render,ReedSource,register_report
from instruments import measure_pitch
sr=176400;t=np.arange(round(2.5*sr))/sr
f0=146.8323839587038;frequency=np.full(len(t),f0);silence=np.zeros(len(t))
rows=[]
for zeta in [.12,.20,.32,.45]:
 for displacement in [3e-6,9e-6]:
  trial=replace(voice(),source=lambda k,z=zeta,v=displacement: ReedSource(2800.,z,v,source(k).viscous_loss))
  group=[]
  for gamma in [.38,.40,.42,.46,.50,.55,.60]:
   p=gamma*(1-np.exp(-t/.027))**1.5
   x=resample_poly(render(trial,frequency,p,silence,sr,50),1,4)
   hz,cents=measure_pitch(x,44100,f0,start_sec=.9,end_sec=2.4)
   if hz is None:continue
   r=register_report(x,44100,hz,start=.9,end=2.4)
   if r.harmonic_fraction<.98 or r.dominant_multiple!=1:continue
   seg=x[round(.9*44100):round(2.4*44100)]
   spectrum=abs(np.fft.rfft(seg*np.hanning(len(seg))));freq=np.fft.rfftfreq(len(seg),1/44100)
   h=np.array([max(spectrum[abs(freq-k*hz)<max(2.,.004*k*hz)]) for k in [1,3,5,7,9]])
   db=20*np.log10(h/h[0]);row=dict(opening=zeta,displacement=displacement,gamma=gamma,h3=float(db[1]),h5=float(db[2]),h7=float(db[3]),h9=float(db[4]),cents=cents)
   group.append(row);rows.append(row)
  pairs=[]
  for pp in group:
   for mp in group:
    if pp['gamma']>=mp['gamma']:continue
    error=(pp['h3']+21)**2+(pp['h5']+31)**2+(mp['h3']+7)**2+(mp['h5']+6)**2
    pairs.append((error,pp,mp))
  if pairs:
   best=min(pairs,key=lambda p:p[0]);print(zeta,displacement,'best approximate pp/mp feature error RMS',round((best[0]/4)**.5,2),'pp', {k:round(best[1][k],1) for k in ['gamma','h3','h5']},'mp',{k:round(best[2][k],1) for k in ['gamma','h3','h5']},flush=True)
(ROOT/'output').mkdir(parents=True, exist_ok=True)
(ROOT/'output/clarinet_source_audit.json').write_text(json.dumps(dict(note='Generated-model sweep; reference levels are approximate visual readings of UNSW published plots, not analysis or playback of recorded audio',reference='https://phys.unsw.edu.au/music/clarinet/E3.html',rows=rows),indent=2)+'\n')

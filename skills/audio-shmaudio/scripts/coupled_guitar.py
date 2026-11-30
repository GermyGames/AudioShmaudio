"""Coupled acoustic guitar approved by listening: strings and yielding soundboard.

All mechanical parameters are synthesized. No recorded audio or measured IRs.
"""
from __future__ import annotations

from functools import lru_cache
import numpy as np
from scipy.linalg import eig, solve
from scipy.signal import butter, lfilter, sosfilt
from instruments import measure_pitch

SR=44100

@lru_cache(maxsize=32)
def _system(pitch, length, density, nylon):
    """Mass/stiffness/damping matrices for two string polarizations and body.

    Fixed-end string modes use an additional x/L times bridge-displacement
    term. Integrating kinetic energy gives a symmetric string/body mass
    coupling. Positive mass, stiffness and damping make the system passive.
    This bridge is yielding: the body changes the string's modal frequencies
    and decay rates instead of being a post-processing EQ.
    """
    ns=min(74,int(11000/pitch))
    harmonic=np.arange(1,ns+1,dtype=float)
    body_f=np.array([98,188,274,356,448,565,695,837,1006,1193,1409,1645,
                     1904,2197,2503,2849,3217,3623,4057,4529,5041,5591,6187,6833],float)
    if nylon:
        body_f*=.95
    nb=len(body_f)
    # Equal-mass plate coordinates with independently shaped bridge and
    # microphone participation. Radiation and bridge admittance share poles,
    # but have different zeros (no dry string in the microphone output).
    mode_index=np.arange(nb,dtype=float)
    bridge=np.cos(.91*mode_index+.12)*(.72+.28*np.cos(.37*mode_index))
    bridge[:3]=[.55,1,.65]
    radiation=(np.cos(1.71*mode_index+.2)+.35*np.sin(.69*mode_index))
    radiation*=np.exp(-(body_f/6500)**1.5)/(1+(body_f/1600)**.65)
    radiation[:3]=[-.9,1,.5]
    masses=.035*(1+.25*np.sin(.63*mode_index))
    total_string_mass=density*length
    sm=total_string_mass/2
    bare_f=harmonic*pitch*np.sqrt((1+2.3e-5*harmonic**2)/(1+2.3e-5))
    if nylon:
        bare_f=harmonic*pitch*np.sqrt((1+7e-6*harmonic**2)/(1+7e-6))
    frequencies=np.concatenate((bare_f,bare_f*2**(.55/1200),body_f))
    mass_diag=np.concatenate((np.full(2*ns,sm),masses))
    M=np.diag(mass_diag)
    K=np.diag(mass_diag*(2*np.pi*frequencies)**2)
    # Two polarization directions have different access to top-plate motion.
    for pol,weight in ((0,1.0),(1,.16)):
        cross=total_string_mass*((-1.)**(harmonic+1))/(harmonic*np.pi)
        coupling=cross[:,None]*(weight*bridge[None,:])
        sl=slice(pol*ns,(pol+1)*ns)
        M[sl,2*ns:]=coupling
        M[2*ns:,sl]=coupling.T
        M[2*ns:,2*ns:]+=total_string_mass/3*weight**2*np.outer(bridge,bridge)
        tension=density*(2*length*pitch)**2
        K[2*ns:,2*ns:]+=tension/length*weight**2*np.outer(bridge,bridge)
    string_t60=(8.0 if not nylon else 5.0)/(1+(bare_f/2100)**1.35)
    body_t60=.12/(1+(body_f/850)**.65)
    sigma=np.concatenate((6.907755/string_t60,6.907755/(string_t60*1.8),6.907755/body_t60))
    C=np.diag(2*mass_diag*sigma)
    # A positive definite mass matrix and nonnegative stiffness/damping are
    # mechanical energy invariants, independent of subjective tone quality.
    np.linalg.cholesky(M)
    nd=len(M)
    A=np.zeros((2*nd,2*nd))
    A[:nd,nd:]=np.eye(nd)
    A[nd:,:nd]=-solve(M,K,assume_a='pos')
    A[nd:,nd:]=-solve(M,C,assume_a='pos')
    # Radiated pressure follows surface acceleration at the microphone.
    output=np.zeros(2*nd)
    output[2*ns:nd]=radiation
    readout=output@A@A
    poles,vectors=eig(A)
    if np.max(poles.real)>=0:
        raise RuntimeError('Mechanical model gained energy')
    selected=poles.imag>0
    inverse=solve(vectors,np.eye(2*nd))
    gain=(readout@vectors)[selected,None]*inverse[selected,:nd]
    static_body=solve(K[2*ns:,2*ns:],bridge,assume_a='pos')
    return poles[selected],gain,ns,static_body,float(np.max(poles.real))


def mechanical_modes(pitch, length, density, pluck, height, *, nylon=False, contact_width=0.0):
    """Excite cached passive mechanics with a finite-width triangular pluck."""
    poles,gain,ns,static_body,least_damped=_system(pitch,length,density,nylon)
    harmonic=np.arange(1,ns+1,dtype=float)
    displaced=2*height*np.sin(harmonic*np.pi*pluck)/(harmonic**2*np.pi**2*pluck*(1-pluck))
    displaced*=np.sinc(harmonic*contact_width)**2
    tension=density*(2*length*pitch)**2
    static_force=tension*height/(length*(1-pluck))
    initial=np.concatenate((displaced,.44*displaced,static_force*static_body))
    return poles.copy(),gain@initial,least_damped


def render_modes(poles, weights, ratio, count, sr=SR):
    """Render the exact real damped-mode response with compiled IIR recurrences."""
    impulse=np.zeros(count)
    impulse[0]=1
    audio=np.zeros(count)
    for pole,weight in zip(poles,weights):
        step=np.exp(pole*ratio/sr)
        # 2*Re(weight*step**n) as a real second-order resonator.
        b=[2*weight.real,-2*np.real(weight*np.conj(step))]
        a=[1,-2*step.real,abs(step)**2]
        audio+=lfilter(b,a,impulse)
    return audio


def synthesize(midi, *, nylon=False, pluck=.18, seed=7, duration=6.5,
               contact_width=0.0, calibrate=True, fade_out=.75):
    """Render a guitar note, with total duration including the 4 ms lead-in.

    contact_width is the fraction of string touched by the plucking finger/pick.
    Zero retains the approved point-pluck spectrum. Pitch calibration adjusts
    the complete stable modal response by a small constant rate correction.
    """
    if not isinstance(midi,(int,np.integer)) or not 40<=midi<=76:
        raise ValueError('midi must be an integer in the guitar range 40..76')
    if not np.isfinite(duration) or duration<=.1:
        raise ValueError('duration must be finite and greater than 0.1 seconds')
    if not np.isfinite(pluck) or not .04<=pluck<=.45:
        raise ValueError('pluck must be in [.04,.45]')
    if not np.isfinite(contact_width) or not 0<=contact_width<=.02:
        raise ValueError('contact_width must be in [0,.02]')
    if not np.isfinite(fade_out) or not 0<=fade_out<duration:
        raise ValueError('fade_out must be nonnegative and shorter than duration')
    if calibrate and duration<1.8:
        raise ValueError('calibrated notes need at least 1.8 seconds')
    pitch=440*2**((midi-69)/12)
    opening=max(n for n in (40,45,50,55,59,64) if n<=midi)
    length=.648*2**(-(midi-opening)/12)
    tension=58 if nylon else 72
    density=tension/(2*length*pitch)**2
    rng=np.random.default_rng(seed)
    pluck=float(np.clip(pluck+rng.uniform(-.009,.009),.08,.36))
    poles,weights,least_damped=mechanical_modes(pitch,length,density,pluck,.0013,
                                               nylon=nylon,contact_width=contact_width)
    candidates=np.flatnonzero(abs(poles.imag/(2*np.pi)-pitch)<pitch*.08)
    if not len(candidates):
        raise RuntimeError('No coupled string fundamental near the requested pitch')
    fundamental=candidates[np.argmax(abs(weights[candidates])*np.exp(poles[candidates].real*.65))]
    measured=poles[fundamental].imag/(2*np.pi)
    ratio=pitch/measured
    lead=round(.004*SR)
    count=round(duration*SR)-lead
    bandpass=butter(2,[55,10500],btype='bandpass',fs=SR,output='sos')
    correction=0.0
    if calibrate:
        # Measure an audible mixture of both polarizations, not just one pole.
        for iteration in range(4):
            probe=sosfilt(bandpass,render_modes(poles,weights,ratio,round(1.55*SR)))
            _,cents=measure_pitch(probe,SR,pitch,start_sec=.446,end_sec=1.446)
            if cents is None:
                raise RuntimeError('Could not measure the coupled fundamental')
            if abs(cents)<.25:
                break
            ratio*=2**(-cents/1200)
            correction-=cents
        else:
            raise RuntimeError(f'Coupled pitch calibration failed: {midi}, {cents} cents')
    audio=sosfilt(bandpass,render_modes(poles,weights,ratio,count))
    audio[:44]*=np.linspace(0,1,44)
    fade=min(round(fade_out*SR),len(audio)//3)
    if fade:
        audio[-fade:]*=np.linspace(1,0,fade)**2
    audio*=10**(-4/20)/max(np.max(np.abs(audio)),1e-12)
    audio=np.pad(audio,(lead,0))
    if not np.all(np.isfinite(audio)):
        raise RuntimeError('Non-finite coupled guitar output')
    return audio,dict(midi=int(midi),nylon=bool(nylon),coupled_fundamental_hz=float(measured),
        time_scale=float(ratio),least_damped_pole=float(least_damped),
        calibration_cents=float(correction),contact_width=float(contact_width))

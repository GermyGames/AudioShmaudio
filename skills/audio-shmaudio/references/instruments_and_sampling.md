# Physical Instruments, Amps, and DAW Sampling

## Directly generated winds (especially saxophones)

**Listening correction:** The initial tenor/alto saxophones were rejected as
game-console-like. Their technical checks did not establish realism. Preserve
the old output for comparison, and do not describe it as an accepted saxophone
set. `saxophone.py` now contains a separate experimental acoustic network with
a mouthpiece chamber and throat, finite-volume cone/tone-hole modes, dynamic
reed displacement flow, and independently delayed aperture radiation. Run
`examples/saxophone_revision.py` for a dry tenor middle-register candidate and an
aligned comparison. `prototype_phrase` accepts `Note` events in concert MIDI
60..69 (tenor) or 67..74 (alto); its lower register and full fingering coverage
remain unfinished. Alto phrasing is also unstable and is not included in the
listening preview. This is a candidate for listening, not a finished replacement.
`harmonic_fraction` catches wrong fundamentals beneath tuned upper partials;
it is a register check, not a realism score.

The user subsequently described the dry tenor revision as more natural. That
is a useful listening direction, not validation of its unfinished range. Its
rendering is now factored into `reed_acoustics.py`: positive acoustic networks,
dynamic reed coupling, air-field projection during fingering changes, separate
aperture radiation and phrase control. `saxophone.py` owns sax geometry/source
parameters; `clarinet.py` supplies a cylindrical tube, mouthpiece cavity,
tone-hole lattice and bell instead. The first clarinet study was rejected in
listening as too artificial. Its revision 02 uses series viscous/inertial slit
loss, turbulence tied to the inertial flow share, a softer pressure range and
14 ms key opening. Intermediate passive networks move the ports gradually;
air state is projected through those bases instead of stepping radiation from
closed to fully open. The score, main tube and microphone remain the same.
Revision 02 was also rejected as still extremely artificial. An acoustic audit
using the published [UNSW E3 plots](https://phys.unsw.edu.au/music/clarinet/E3.html)
found that its generated soft opening kept harmonics 3 and 5 near the strength
of the fundamental. Revision 03 reduces effective reed feedback, compensates
for each fingering's input loading and recalibrates breath pressure. Its first
opening has a much steeper harmonic falloff, which is a necessary correction,
not validation of realism. The user found revision 03's opening good but its
higher notes still electronic. Inspecting the published
[G4](https://phys.unsw.edu.au/music/clarinet/G4.html) and
[A4](https://phys.unsw.edu.au/music/clarinet/A4.html) plots exposed an excessive
third harmonic and too uniform an odd/even balance in those generated notes.
`examples/clarinet_revision.py` now exports revision 04, a D3-G4 candidate
with a 3 cm³ mouthpiece cavity connected through an effective 30 mm passage
of 5.5 mm radius. These are design parameters, not measured replica dimensions.
The resulting coupled resonances differ most in the upper first register;
the reed recipe, score and RMS remain the same. No output EQ is applied.
The user accepted revision 04 as "Close enough." Preserve its WAV and
`accepted_source/` snapshot as the demonstrated clarinet phrase baseline;
this does not establish full-range library behavior. The source sweeps use
generated signals and approximate plot readings; they load no reference
recordings. Preserve the preferred tenor, partially approved clarinet revision
03, rejected clarinets and source snapshots during experiments.

`register_report` additionally rejects energy confined to an upper subset of
harmonics: a pure 440 Hz tone cannot be accepted as a 220 Hz note just because
it lies on that lower harmonic lattice. A missing fundamental with significant
2f and 3f components remains valid. These checks establish the sounding note,
not whether a listener finds the tone convincing.

For other winds and reproducing the rejected saxophones, the original
[wind_instruments.py](../scripts/wind_instruments.py) contains `tenor_sax`,
`alto_sax`, `clarinet`, `oboe`, `bassoon`, `flute`, `trumpet`, `french_horn`,
and `trombone`. `examples/wind_instrument_set.py` exports original dry and room
performances, exposed note studies, spectrograms, JSON checks, and a source archive.
No audio file is read by these voices. No sampled playback or measured IR is used.

The model couples Bernoulli volume flow through a nonlinear reed/lip to passive
air-column resonances at 4x sample rate, then decimates with an anti-alias filter.
Conical reed bores admit every harmonic; the cylindrical clarinet emphasizes odd
modes. Reed mass, spring, damping and inelastic closure are inside the feedback
loop. Brass uses an outward lip oscillator. Flute uses a reduced saturating jet
feedback model driven by the fundamental bore mode, rather than a full jet-flow
simulation. Frequency-dependent radiation and generated breath complete the dry
microphone signal. These are reduced models, not measured instrument replicas.

```python
from wind_instruments import Note, perform

audio = perform("tenor_sax", [
    Note(.1, 1.5, 50, .3, bend=-15, end_dynamic=.75),
    Note(1.6, .5, 57, .7, tongue=False),
    Note(2.1, 1.5, 62, .7, tongue=False, end_dynamic=.3),
], seed=7)  # 44.1 kHz dry mono, includes 0.45 s release tail
```

`Note` uses concert-pitch MIDI keys, seconds and dynamics in `[0, 1]`.
`tongue=False` preserves air-column and excitation state when the preceding gate
reaches the new note. Separate notes with a gap for a new breath. `bend` specifies
an initial scoop in cents. `end_dynamic` shapes a pressure swell or diminuendo,
changing spectral balance as well as level. `perform(..., vibrato=0)` disables
delayed vibrato for tuning checks. `synthesize(slug, midi, dynamic=.65,
duration=2., seed=7)` renders one note. `VOICES[slug].keys` gives supported sounding
ranges; brass deliberately covers comfortable registers rather than pedal tones.

Numba compiles the sample feedback loop. A calibration probe corrects reed/lip
loading by adjusting tube length. Only scalar corrections and radiation levels
are cached, never audio. Export through `SpectralCanvas.render_mix`, optionally
using `add_room` for a generated space. Compare dry sax performances first: room
effects cannot establish a convincing reed tone. Check register extremes,
pressure changes, legato transitions, tuning and tails; do not call numerical
checks proof of realism or claim listening unless audio was actually auditioned.

Use [instruments.py](../scripts/instruments.py) (re-exported by [spectral_foley.py](../scripts/spectral_foley.py) and exposed on `FoleyLayer`) when building realistic plucked strings, tube amplification, speaker cabinets, and DAW-ready multisample packs.

## Core instrument & amp API

- `canvas.foley.pluck(time, duration, *, pitch, t60_low=6.0, t60_hi=1.35, stiffness=5e-5, pluck_pos=0.18, pickup_pos=((0.24, 0.52), (0.155, 0.48)), pickup_comb_depth=0.76, pulse_ms=0.22, pick_lp_hz=5600.0, noise_amount=0.24, wound_ripple=0.0, pitch_drop_cents=10.0, pitch_drop_tau=0.06, gain=0.35)` synthesizes a coupled dual-polarization stiff digital waveguide string with exact loop phase-delay compensation, passive symmetric bridge coupling, plectrum release shaping, and optional pickup comb readout (`pickup_pos=None` for acoustic bridge readout).
- `plucked_string(duration, sr, pitch_hz, ..., attack_time=0.004, return_polarizations=False)` is the standalone buffer function; pass `return_polarizations=True` to access vertical/horizontal displacement (`buf_v`, `buf_h`) for velocity-gated fret buzz before pickup/amp processing.
- `resonant_lowpass(audio, sr, freq_hz, q=1.8)` models 2-pole magnetic pickup RLC coil peaks (`~2.8–3.4 kHz` for single coils, `~2.1–2.7 kHz` for humbuckers).
- `canvas.foley.saturate(*, drive=2.0, bias=0.14, sag=0.0, sag_release=0.12, oversample=4, dc_block_hz=45.0, gain=1.0)` (standalone `saturate(...)`) applies alias-free oversampled $C^\infty$ asymmetric tube saturation, inter-stage coupling-cap DC removal, and envelope-following power-amp sag.
- `canvas.foley.cabinet(*, preset="guitar_1x12", lp_hz=None, hp_hz=None, micro_reflections=True, gain=1.0)` (standalone `cabinet_filter(...)` / `build_cabinet_ir(...)`) convolves with a zero-latency speaker cabinet IR (`"guitar_1x12"`, `"guitar_4x12"`, `"bass_1x15"`, or `"radio"`).
- `measure_pitch(audio, sr, target_hz, *, start_sec=0.45, end_sec=1.45, min_hz=None)` measures steady-state fundamental and cents error after the initial tension pitch-drop settles (also exposed via `cli.py analyze --target-hz ...`). Pass `min_hz` (e.g. `90.0`) for sub-bass notes behind a cabinet or high-pass: the pitch is read from the lowest harmonic at or above it.
- `write_sfz(path, regions=None, *, groups=None, attack=0.001, release=0.14, amp_veltrack=45.0, global_opcodes=None)` writes DAW/sampler-ready `.sfz` instruments, including `<group>` keyswitch blocks (`sw_lokey`/`sw_hikey`/`sw_last`) and round-robin `seq_length`/`seq_position` opcodes.
- `write_sf2(path, presets, *, bank_name="AudioShmaudio", bit_depth=24, sample_root=None)` packs multi-preset SoundFont 2.04 (`.sf2`) banks directly from WAV region lists (full 24-bit via `smpl` + `sm24` or 16-bit via `smpl`). Presets take `attack`, `release`, and `amp_veltrack` (default `45`, matching `write_sfz`). Regions take keys, velocities, `tune`, `pan` (`-1..1`), and `loop_mode` (`1` continuous, `3` until release) with `loop_start`/`loop_end`. The SF2 loop end is exclusive and SFZ `loop_end` is inclusive, so map one region dict to both formats only after converting.

```python
from spectral_foley import SpectralCanvas, resonant_lowpass

canvas = SpectralCanvas(duration=4.0, sr=44100, seed=42)
layer = canvas.new_layer()
layer.pluck(
    0.004, 3.99,
    pitch=164.8138,  # E3
    t60_low=7.2, t60_hi=1.28, stiffness=5.7e-5,
    pluck_pos=0.20, pickup_pos=((0.27, 0.48), (0.17, 0.52)),
    pulse_ms=0.19, pick_lp_hz=5860.0, noise_amount=0.28, wound_ripple=0.14,
    gain=0.9,
)
layer.audio = resonant_lowpass(layer.audio, canvas.sr, 3350.0, q=1.95).astype("float32")
layer.saturate(drive=3.15, bias=0.18, sag=0.55)
layer.cabinet(preset="guitar_1x12")
canvas.render_mix(layer.audio, "e3_edge.wav", "e3_edge_spec.png", "E3 Edge", subtype="PCM_24")
```

## Unamplified acoustic guitars

Use `synthesize` from [coupled_guitar.py](../scripts/coupled_guitar.py) for the
acoustic timbre accepted in listening feedback. It models two string
polarizations and a yielding soundboard as one passive mechanical system.
String and body exchange energy. The microphone reads body acceleration with
different modal participation from the bridge. All physical parameters and
excitation are synthesized; no recorded samples or measured IRs are used.

`synthesize(midi, nylon=False, pluck=.18, seed=7, duration=6.5,
contact_width=0.0, calibrate=True, fade_out=.75)` returns a 44.1 kHz mono buffer
and model diagnostics. A zero contact width retains the approved point-pluck
spectrum; wider contact slightly softens the excitation for quieter velocity
layers. Calibration measures the mixture of both polarizations and corrects
small pitch errors while retaining the coupled response. `render_modes` uses
compiled second-order recurrences equivalent to the original complex modal
solution. The prototype script remains available for reproduction.

The original waveguide acoustic pack was heard as amplified electric. The
uncoupled partial/body-filter revision in `acoustic_instruments.py` was heard
as electronic. Keep those outputs intact; do not substitute either earlier
model for the accepted coupled timbre. Pitch/headroom/mapping tests establish
playability, while listener feedback establishes the desired sound character.

`examples/acoustic_guitar_samples.py --full` now builds steel and nylon in
`output/acoustic_guitars_coupled`, with three velocity layers and two takes.
The original two output folders and approved prototype are protected from
accidental overwrite. Earlier generator sources are archived with the outputs.

## Electric/plucked-string realism principles (avoiding cheap MIDI timbre)

1. **Model real fretboard geometry.** Compute effective speaking length `L_eff = L_scale * 2**(-fret / 12)` (e.g., `L_scale = 647.7 mm` for 25.5" Strat scale), scale stiffness `B = min(B0 * 2**(fret / 6), 8e-4)` (`B0 ~ 3e-5` to `8e-5`), and derive fractional `pluck_pos = d_pick / L_eff` and `pickup_pos = d_pickup / L_eff` from fixed millimeter bridge distances. Apply mild finger-fret damping (`~0.90x` `t60_low`, `~0.92x` `t60_hi`) when `fret > 0`.
2. **Decouple pick-release width from string period.** Never scale the pick-slip pulse duration inversely with `f0` on bass strings: a `1.8 ms` Gaussian pulse plus a low-cutoff leaky integrator crushes `1–4 kHz` energy and turns `E2` into a rubber thump. Keep `pulse_ms` in `0.12–0.46 ms` across the neck (`vel_cutoff_hz ~ 145–540 Hz`) so wound low strings keep steel snap.
3. **Use passive symmetric bridge coupling, never rotation matrices.** Skew-symmetric 2x2 rotation between vertical and horizontal polarizations shifts loop eigenfrequencies by `±theta/(2*pi)` and causes `-2` to `-3.5` cent pitch drift plus deep phase-cancellation notches on high strings. Keep `bridge_coupling` symmetric (`0.001–0.002`) with `cross_pol_mix ~ 0.18–0.25` and slight positive detuning (`0.4–0.75 cents`).
4. **Preserve upper-register (`G4–E5`) harmonics.** A neck-heavy pickup blend near `mu ~ 0.48` at fret 12 notches out even harmonics (`2nd, 4th`), making upper notes sound flute- or bell-like. Balance neck + middle blends (`~50/50`, `pickup_comb_depth ~ 0.72–0.78`), keep plain-string `t60_hi` generous (`1.35–1.75 s`), and scale pre-amp drive slightly upward across MIDI `40–76` so high notes push warm tube overtones.
5. **Layer mechanical foley before the pickup and amp.** Place pre-pluck `friction` wound scrapes (`1900–5600 Hz`), pick-edge bevel `contact` transients, fret-finger thumps, solid-body wood `modal_filter` (~10% wet), sympathetic open-string modes (~1.5% wet), and subtle velocity-gated fret buzz *before* `resonant_lowpass`, `saturate`, and `cabinet_filter` so string and mechanics share one amp and speaker cone.

## Starting parameter recipes

| Instrument voice | `t60_low` / `t60_hi` | `pulse_ms` / `pick_lp_hz` | `pickup_pos` | `saturate` / `cabinet` |
| --- | --- | --- | --- | --- |
| **Clean Electric Guitar (`v1`)** | `4.0–8.5 s` / `1.1–1.75 s` | `0.24–0.46 ms` / `3300–4900 Hz` | Neck+Mid `((mu_neck, 0.54), (mu_mid, 0.46))` | `drive=1.28, bias=0.11, sag=0.45` + `"guitar_1x12"` |
| **Edge-of-Breakup Guitar (`v2`)** | `3.9–8.5 s` / `1.28–1.75 s` | `0.12–0.24 ms` / `5400–7600 Hz` | Neck+Mid `((mu_neck, 0.48), (mu_mid, 0.52))` | `drive=3.15, bias=0.18, sag=0.55` + `"guitar_1x12"` |
| **Palm-Muted Guitar (`pm`)** | `0.28–0.52 s` / `0.13–0.19 s` | `0.14–0.26 ms` / `4000–5600 Hz` | Bridge+Mid `((mu_mid, 0.50), (mu_brg, 0.50))` | `drive=3.35, bias=0.17, sag=0.55` + `"guitar_1x12"` |
| **Acoustic / Finger Bass** | `5.0–9.0 s` / `0.85–1.50 s` | `0.35–0.75 ms` / `2400–4200 Hz` | `pickup_pos=None` (or P-bass `0.28`) | Acoustic body `modal_filter` (or `drive=1.4` + `"bass_1x15"`) |

## Building DAW-ready multisample packs

[sample_pack.py](../scripts/sample_pack.py) automates the steps below for any voice function `voice(midi, dynamic, take, sr)`.

- `Instrument(slug, name, program, voice, lokey, hikey, layers, takes=2, release=..., loop=None, pitch_method="peak" | "phase" | "center", pitch_ratio=1.0, ...)` with `VelocityLayer(lovel, hivel, dynamic, peak_db)`. The key span must be a multiple of three.
- `render_instrument(inst, out_dir, workers)` renders all roots, layers, and takes in parallel, bakes loops (`bake_loop`), normalizes, writes, and re-verifies each file (`loop_seam_report` for loops).
- `write_instrument(...)` writes the `.sfz` and a single-preset `.sf2`. `preset(...)` feeds `write_sf2` for multi-preset banks.
- `OfflineSynth` plays SoundFonts through libfluidsynth without an audio device (`note`, `perform` for timed note/CC events). `verify_soundfont(sf2, instruments)` runs the playback checks in step 7.

1. **Multisample grid & format.** Export `44.1 kHz` / `PCM_24` WAVs with roots every minor third, each centred in a three-key zone, so samplers pitch-shift at most ±1 semitone. Keep onset tight (`~4 ms` pre-attack room) for crisp grid alignment and fade tails cleanly (`tail_rms_db < -60 dB`).
2. **One physical instrument, several performances.** Seed per-note instrument properties (tuning errors, mode splits, bar dimensions) from the note alone and performance properties (strike or pluck position, timing) from note + take. Round robins then sound like one instrument played twice. Drive velocity layers through physics (contact time, felt hardening, pickup or string nonlinearity) so loud layers are brighter, not just louder.
3. **Velocity staging.** Keep baked layer peaks within ~5 dB (e.g. `-6.5 / -4 / -1.5 dB`) and let `amp_veltrack` (`45–55`) supply the dynamic slope. Wider baked spacing produced `5–7 dB` jumps at layer boundaries. Separate layers by timbre more than by level.
4. **Release behaviour.** SF2 release is the time to reach `-100 dB`, so a `1–2 s` release kills a freely ringing bar or tine within a fraction of a second. Give undamped instruments (marimba, glockenspiel, kalimba, handpan, bells) `4–6 s`. Give dampered instruments (vibraphone, celesta, electric piano) `0.15–0.35 s`, and tell the user to use the sustain pedal.
5. **Loops for sustained voices.** Make the voice periodic over the loop: quantize every deterministic component to whole cycles over the loop length, make drift and LFOs periodic, and let onsets settle before the crossfade. Only noise layers then rely on the crossfade. In a plain crossfaded loop, pitch drift decorrelates the two crossfade zones and caused `5–9 dB` dips. SFZ `loop_end` is inclusive and the SF2 loop end is exclusive. Repeat a few samples of the loop start after the loop end for interpolating samplers.
6. **Mapping.** Use `write_sfz(...)` with `seq_length`/`seq_position` groups for round robin (and `groups` keyswitches if needed). Use `write_sf2(..., bit_depth=24)` for SoundFont banks: SF2 has no portable round robin, so ship the first take.
7. **Verify the written files, then the sampler.** Re-read every WAV and check pitch, peak, tail, and DC. Choose the pitch measure by source: `measure_pitch` (FFT peak) for steady partials, `phase_pitch` for slowly beating split modes, `spectral_center` for unison clusters (see `cli.py analyze --pitch-method`). Then play the actual `.sf2` offline with `OfflineSynth` / `verify_soundfont`. Check that every key sounds at each layer edge, that keys outside the range are silent, and that playback pitch is right. Check the velocity curve and each layer seam (measure sustained voices in the hold, not the swell), and hold looped notes long enough to prove the loop. Finish with a musical demo performed by the SoundFont itself and inspect its spectrogram.
8. **Be honest about what tests prove.** Pitch, mapping, headroom, and loop checks establish playability. Realism and appeal are established only by listening. Without audio inspection, use physically grounded parameters and spectrogram review, and say the result is unheard.

## Modal mallets, tines, bells, glass, and pads

[modal_instruments.py](../scripts/modal_instruments.py) holds playable voices built from beam/plate mode physics: `marimba`, `vibraphone` (`motor_hz` for disc tremolo), `glockenspiel`, `celesta`, `tubular_bell`, `kalimba`, `music_box`, `handpan`, `tine_piano`, `glass_harmonica`, `ombak_bronze`, `water_glass`, and `aurora_pad`. `examples/modal_instrument_pack.py` builds them into a verified 14-preset SF2/SFZ collection.

Building blocks for new voices:

- `beam_ratios("free" | "clamped", n)` and `beam_shape(kind, index, x)` give Euler–Bernoulli mode ratios (free bar `1 : 2.756 : 5.404`, cantilever tine `1 : 6.267 : 17.55`) and signed mode shapes for strike-position weighting. Undercut bars (marimba/vibes `1 : 4 : 10`) override the ratios but keep the shapes. Struck near the centre, a bar loses its antisymmetric modes.
- `contact_pulse(contact_sec, sharpness, sr, rise=0.4)` is a unit-area, hysteretic force pulse: shorter contact = harder mallet. Symmetric pulses cut exact spectral zeros into upper modes, so whole partials vanish at some notes. Keep the rise faster than the fall.
- `struck(partials, pulse, n, sr)` convolves `(freq, t60, amp, phase)` modes with the pulse. Tines released from a static deflection use cosine-phase modes smoothed by a one-pole release; a Hann release window also puts nulls on the `6.27x` tine partial.
- `doublet(freq, split_hz, t60, amp, phase, partner)` splits a mode for slow beating. Keep the stronger component exactly on pitch: with slow beats the ear tracks the stronger mode, so centring the pair on the weighted mean reads 2–3 cents flat.
- Resonators (tubes, boxes, bamboo) are `modal_filter` driven by the bar fundamental; the tube's T60 sets the audible bloom.
- Tubular bells have no fundamental at the strike note. It is the virtual pitch of modes 4–6 (`≈ 2 : 3 : 4.17` times the strike note), so verify the strike note by measuring mode 4 at `2x`.
- Electromagnetic pickups: read displacement through a nonlinear flux curve (`1 / sqrt((x - x0)^2 + h^2)`) and differentiate (4x oversampled). An offset `x0` keeps the fundamental; at `x0 = 0` the output doubles in frequency. Velocity then controls the bark.
- `whole_cycles`, `loop_period`, and `periodic_wobble` build loop-periodic sustained voices (`GLASS_LOOP`, `PAD_LOOP`).

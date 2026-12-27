---
name: audio-shmaudio
description: Generate original sound effects, procedural foley, and physical-modeled instruments from a description, including saxophones, woodwinds, brass, plucked strings, tube/cab chains, mallet percussion, tines, bells, glass, sustained pads, vocalizations, and layered ambience. Synthesize locally, refine with waveform, pitch, and spectrogram feedback, and export audio or verified SFZ/SoundFont sample packs.
---

# AudioShmaudio

Synthesize effects and playable instruments from scratch with [the engine](scripts/spectral_foley.py). Use procedural events, physical string/amp models, spectral brushes, spatial scenes, or newly generated local signals. The analysis CLI accepts a local reference WAV when the user explicitly requests reference analysis.

**Saxophone status:** The first saxophones in `wind_instruments.py` were rejected
in listening as sounding like a game console. Do not present that pack's saxes
as realistic or accepted. `saxophone.py` and `examples/saxophone_revision.py`
provide a separate middle-register listening prototype. Full-range
stability is unfinished. Hear a dry candidate before rebuilding a whole set;
pitch/headroom tests cannot establish acoustic realism.

The user subsequently described the revised tenor as more natural. Preserve
`output/sax_revision_02/tenor_candidate.wav` as that listening baseline; it is
not approval of full-range behavior or the alto. `reed_acoustics.py` now shares
the passive network, reed coupling, air-field projection and aperture radiation
across the revised saxophone and the separate `clarinet.py` cylindrical design.
Clarinet revisions 01 and 02 were both rejected as artificial. Reusing the
solver is not evidence of convincing instrument tone. A comparison with the
published UNSW E3 spectral plots exposed a nearly flat odd-harmonic spectrum
even in the generated soft opening. `examples/clarinet_revision.py` exported
revision 03: lower-feedback reed voicing, fingering-dependent loading
compensation and a recalibrated operating range. `audit_clarinet_source.py`
reproduces the generated-only parameter sweep; no reference recordings are
used in the synthesis. The user found revision 03's opening good but its
higher notes still electronic. Preserve that partial-positive baseline.
Revision 04 adds a mouthpiece connecting inertance and a larger cavity: the
upper resonances depart further from an ideal odd-harmonic pipe, reducing the
excess third harmonic increasingly toward the throat register. The opening's
main harmonics change much less. The phrase and reed recipe stay the same.
The user accepted revision 04 as "Close enough." Preserve
`output/clarinet_revision_04/clarinet_candidate.wav` and its `accepted_source/`
snapshot as the accepted clarinet listening baseline. This acceptance covers
the demonstrated first-register phrase, not a finished full-range library.
Use a new revision directory for further changes. Preserve the preferred tenor
and rejected studies too; do not generalize acceptance to the other winds.

The user rejected the restricted SoundFonts as incomplete and explicitly asked
for all 128 MIDI keys, including extended notes. `examples/wind_soundfont_pack.py`
now targets MIDI 0–127 for all nine voices, with individual/combined SF2s,
SFZ mappings, three velocity layers and baked sustain loops. Saxophone source
cores are expanded to 44–72/49–77, with nearby generated low fingerings where
needed; clarinet adds a lossy nodal register vent through 89. Extensions use
phase-aligned cycles of generated edge tones, with band limitation and fresh
attacks, and octave-spaced roots; no external recordings are used. Validate
every MIDI key at layer boundaries, extremes' pitch and sustain/note-off through
the sampler. Do not call a restricted note-range pack complete. The replacement
archive is `output/audioshmaudio_wind_soundfonts_full.zip`; the earlier archive
is superseded. Physical full-range direct-synthesis slurs remain unfinished.
Its sampler demos are distinct from the direct-synthesis phrase previews:
independent SF2 note-ons cannot preserve the running air state through slurs.

## Build and refine an effect or sample pack

1. **Plan the source and its perspective.** Sketch how it starts, changes under load, and stops. Identify what makes the sound recognizable, such as a burst of grains, pitch-gliding modes, sustained tonal friction, plectrum release into resonant strings/cabinets, or the phrasing of a voice. Pick a listening perspective and room feel for layered scenes. Leave room for the lead-in and tail.
2. **Build the sound from reusable parts.** Use `canvas.foley.contact` for impacts and damped or pitch-gliding modes, `granular` for clustered micro-events, `friction` for continuous or band-swept motion, `stick_slip` for geared tracks, ratchets, and slow mechanical catches exciting a coherent body, `tonal` for whistles, chimes, and insects, `pluck` (`plucked_string`) + `saturate` + `cabinet` for realistic stringed instruments, the modal mallet/tine/bell/glass/pad voices in `modal_instruments.py` for keyboard percussion and sustained tones, and `resonate` (or `modal_filter`) to route any layer through a stationary physical body. Use `wind_instruments.perform` for directly generated saxophone, woodwind, and brass phrases: its coupled excitation/bore state survives slurs, with pressure-driven dynamics and generated breath/key motion. See [primitive API and material recipes](references/acoustic_recipes.md) and [physical instruments and DAW sampling](references/instruments_and_sampling.md). Use `vocalize` for voiced calls and `canvas.new_layer()` / `canvas.new_scene()` (`StereoScene`) with `render_mix` for spatialized mono or stereo scenes. See [voices and scenes](references/voices_and_scenes.md). Use spectral brushes for broad noise beds and tonal sweeps, setting `spectral_gain` explicitly when mixing with waveform events.
3. **Render and inspect.** Start with timing and recognizable source behavior. Inspect the WAV directly (listen when audio inspection is available) alongside the dual waveform + spectrogram PNG and diagnostics (`crest_factor_db`, `band_energy_pct`, `tail_rms_db`, and `measure_pitch` / `cli.py analyze --target-hz` for pitched samples; use `--pitch-method phase` for beating split modes and `center` for chorused unisons). Call `canvas.reset()` between passes when revising earlier events while preserving progression history, and use `scripts/cli.py compare` to measure changes between passes. Keep the seed and playback level comparable while tuning. The [critique checklist](references/critique_checklist.md) suggests edits for common problems. Metrics prove tuning, headroom, and playability, not realism. Without audio inspection, keep parameters physically grounded, review spectrograms, and say the result has not been listened to.
4. **Export.** Deliver the final WAV (`PCM_24` when helpful), its feedback spectrogram, and a short account of the meaningful revisions. For DAW sample packs, export minor-third multisamples with `.sfz` (`write_sfz`) and/or SoundFont 2.04 `.sf2` (`write_sf2`) mappings and verify with a sample-only demo; `sample_pack.py` automates rendering, seamless loops, both mappings, and offline SoundFont playback checks (`verify_soundfont`). Verify through the sampler itself, then check layer seams and release times on undamped instruments (see [pack building](references/instruments_and_sampling.md#building-daw-ready-multisample-packs)). Export a progression MP4 when `ffmpeg` is available. Save each pass under a distinct name and render through the same canvas to retain pass order. Check final timing, headroom, tail decay, and stereo fold-down.

Run scripts locally with NumPy, SciPy, librosa, SoundFile, and Matplotlib (`SpectralCanvas` defaults to `sr=44100`, `n_fft=2048`, `hop_length=256`). Author differences in timing, contour, and strength separately across passes.

```python
from spectral_foley import SpectralCanvas  # add the skill's scripts directory to sys.path

canvas = SpectralCanvas(duration=0.65, sr=44100, seed=23)
canvas.foley.contact(0.055, 0.018, band=(350, 3400), gain=0.22, modes=((190, 0.14, 0.45, 110),))
canvas.foley.granular(0.059, 0.22, density=330, band=(600, 6400), gain=0.13)
canvas.render("effect.wav", "effect_spec.png", "Initial pass", subtype="PCM_24")
```

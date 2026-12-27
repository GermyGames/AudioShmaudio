"""Build and verify DAW multisample packs (WAV + SFZ + SF2) from synthesized voices.

``build_pack`` renders a voice over a minor-third root grid, velocity layers,
and round-robin takes; bakes seamless loops for sustained voices; normalizes
each layer; writes 24-bit WAVs; checks pitch, headroom, and tails on the
written files; and writes SFZ (with round robin) and SoundFont 2.04 mappings.

``OfflineSynth`` drives libfluidsynth without an audio device so the exported
SoundFonts can be verified and auditioned exactly as a sampler plays them.
"""
from __future__ import annotations

import ctypes as ct
import ctypes.util
import json
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import correlate

from instruments import measure_pitch, phase_pitch, spectral_center, write_sf2, write_sfz
from modal_instruments import midi_hz

SR = 44100
LEAD_SEC = 0.004
NOTE_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")


def note_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


@dataclass(frozen=True)
class VelocityLayer:
    lovel: int
    hivel: int
    dynamic: float   # playing strength passed to the voice, 0..1
    peak_db: float   # normalized sample peak for this layer


@dataclass(frozen=True)
class Instrument:
    """A playable instrument: a voice function plus its mapping and verification rules.

    By default roots sit at the centre of three-key zones, with at most a
    semitone of transposition. ``root_step=1`` renders every key separately,
    including instrument ranges that do not divide into three-key zones.
    ``root_keys`` supports a mixed grid (dense acoustic core, sparse keyboard
    extensions); ``max_transpose`` bounds the distance from every mapped key.
    """
    slug: str
    name: str
    program: int
    voice: Callable[..., np.ndarray]
    lokey: int
    hikey: int
    layers: Tuple[VelocityLayer, ...]
    takes: int = 2
    attack: float = 0.001
    release: float = 0.3
    amp_veltrack: float = 40.0
    # (start, end, crossfade) seconds from the voice's first sample; None = one-shot.
    loop: Optional[Tuple[float, float, float]] = None
    # Pitch verification: partial ratio measured against the note, method, window.
    # "peak" = FFT peak, "phase" = phase-slope frequency of the stronger mode of a
    # beating pair, "center" = power-weighted centre of a unison cluster.
    pitch_ratio: float = 1.0
    pitch_method: str = "peak"
    pitch_window: Tuple[float, float] = (0.45, 1.45)
    pitch_tolerance: float = 2.0
    # Optional per-channel offsets in Hz for intentionally detuned stereo pairs.
    channel_offsets: Optional[Callable[[int], Tuple[float, float]]] = None
    pan_width: float = 0.0
    description: str = ""
    family: str = "realistic"
    root_step: int = 3
    root_keys: Optional[Tuple[int, ...]] = None
    max_transpose: int = 1

    @property
    def roots(self) -> Tuple[int, ...]:
        if self.root_keys is not None:
            return self.root_keys
        return tuple(range(self.lokey + self.root_step // 2, self.hikey + 1, self.root_step))

    def validate(self) -> None:
        if self.root_step not in (1, 3):
            raise ValueError(f"{self.slug}: root_step must be 1 or 3")
        if not 0 <= self.lokey <= self.hikey <= 127:
            raise ValueError(f"{self.slug}: invalid MIDI key range")
        if not 0 <= self.max_transpose <= 127:
            raise ValueError(f'{self.slug}: invalid transposition limit')
        if self.root_keys is not None and (not self.root_keys or tuple(sorted(set(self.root_keys))) != self.root_keys
                or not all(isinstance(k, int) and self.lokey <= k <= self.hikey for k in self.root_keys)):
            raise ValueError(f'{self.slug}: roots must be unique increasing keys inside the playing range')
        if self.root_keys is None and (self.hikey - self.lokey + 1) % self.root_step:
            raise ValueError(f"{self.slug}: key span must be a multiple of three")
        if len(self.name) > 19:
            raise ValueError(f"{self.slug}: SF2 names are limited to 19 characters")
        edges = [layer.lovel for layer in self.layers] + [self.layers[-1].hivel + 1]
        if edges[0] != 1 or edges[-1] != 128 or any(
                layer.hivel + 1 != nxt for layer, nxt in zip(self.layers, edges[1:])):
            raise ValueError(f"{self.slug}: velocity layers must tile 1..127")
        if self.pitch_method not in ("peak", "center", "phase"):
            raise ValueError(f"{self.slug}: unknown pitch method {self.pitch_method}")


# ---------------------------------------------------------------------------
# Loops
# ---------------------------------------------------------------------------

def bake_loop(audio: np.ndarray, sr: int, start: float, end: float, crossfade: float,
              *, search: float = 0.02, guard: int = 64) -> Tuple[np.ndarray, int, int]:
    """Bake a seamless forward loop ``[loop_start, loop_end)`` into ``audio``.

    The audio just before ``loop_start`` is crossfaded into the end of the
    loop, so playback wrapping from ``loop_end - 1`` to ``loop_start`` is the
    original continuous signal. The end point moves by up to ``search``
    seconds only to a clearly better-correlated alignment (voices built
    periodic over the loop keep it exactly), and the crossfade gain follows
    the measured correlation so the seam keeps constant power. ``guard``
    samples after the loop repeat the loop start for interpolating samplers.
    Returns ``(audio, loop_start, loop_end)`` with the audio truncated after
    the guard.
    """
    x = np.asarray(audio, dtype=np.float64)
    stereo = x.ndim == 2
    mono = x.mean(axis=1) if stereo else x
    ls, le, length = int(round(start * sr)), int(round(end * sr)), int(round(crossfade * sr))
    shift = int(round(search * sr))
    if length < 16 or ls - length < 0 or le > x.shape[0] or le - shift - length <= ls:
        raise ValueError("Loop does not fit: need crossfade before start and room before end")
    reference = mono[ls - length:ls]
    ref_norm = float(np.linalg.norm(reference)) + 1e-12

    # Evaluate the same normalized sliding correlations in one FFT, rather
    # than thousands of separate dot products for a sub-bass period search.
    search_audio = mono[le-shift-length:le]
    dot = correlate(search_audio, reference, mode='valid', method='fft')
    squared = np.r_[0., np.cumsum(search_audio**2)]
    norms = np.sqrt(np.maximum(0., squared[length:]-squared[:-length]))
    scores = dot/(ref_norm*(norms+1e-12))
    nominal = float(scores[-1])
    best, best_score = le, nominal
    if shift:
        index = int(np.argmax(scores[:-1]))
        if scores[index] > nominal + .01:
            best, best_score = le-shift+index, float(scores[index])
    le = best
    rho = float(np.clip(best_score, 0.0, 1.0))
    w = np.linspace(0.0, 1.0, length)
    fade_in, fade_out = np.sin(0.5 * np.pi * w), np.cos(0.5 * np.pi * w)
    norm = np.sqrt(fade_in ** 2 + fade_out ** 2 + 2.0 * rho * fade_in * fade_out)
    fade_in, fade_out = fade_in / norm, fade_out / norm
    if stereo:
        fade_in, fade_out = fade_in[:, None], fade_out[:, None]
    out = x[:le].copy()
    out[le - length:le] = x[le - length:le] * fade_out + x[ls - length:ls] * fade_in
    out = np.concatenate((out, x[ls:ls + guard]), axis=0)
    return out, ls, le


def loop_seam_report(audio: np.ndarray, loop_start: int, loop_end: int, sr: int, crossfade: int,
                     original: np.ndarray) -> dict:
    """Play the loop twice and check the wrap and the crossfade against the unlooped audio.

    ``original`` is the same audio before ``bake_loop`` (same sample indices).
    ``seam_step_ratio`` is the largest sample step at the wrap over the loop's
    99.9th-percentile step. With 50 ms RMS blocks, ``seam_level_excess_db`` is
    the change across the wrap beyond the largest change inside the loop, and
    ``crossfade_dip_db`` is how far the crossfade zone falls below the quieter
    of the two original passages it blends. Natural beating, tremolo, or slow
    morphing is therefore not mistaken for a seam.
    """
    mono = lambda a: np.asarray(a, dtype=np.float64).mean(axis=1) if np.ndim(a) == 2 else np.asarray(a, np.float64)
    x, raw = mono(audio), mono(original)
    body = x[loop_start:loop_end]
    played = np.concatenate((body, body))
    seam = body.size
    diff = np.abs(np.diff(played))
    interior = float(np.percentile(diff[: seam - 64], 99.9)) + 1e-12
    jump = float(np.max(diff[seam - 4: seam + 4]))
    block = int(0.05 * sr)

    def env(seg: np.ndarray) -> np.ndarray:
        usable = seg[: (seg.size // block) * block].reshape(-1, block)
        return 20 * np.log10(np.sqrt(np.mean(usable ** 2, axis=1)) + 1e-12)

    first = seam % block
    levels = env(played[first:])
    wrap = (seam - first) // block
    changes = np.abs(np.diff(levels))
    interior_changes = np.delete(changes, [wrap - 1]) if 0 < wrap <= changes.size else changes
    baked = env(x[loop_end - crossfade:loop_end])
    reference = np.minimum(env(raw[loop_end - crossfade:loop_end]), env(raw[loop_start - crossfade:loop_start]))
    return dict(seam_step_ratio=round(jump / interior, 3),
                seam_level_excess_db=round(float(changes[wrap - 1] - np.max(interior_changes)), 2),
                crossfade_dip_db=round(max(float(np.max(reference - baked)), 0.0), 2),
                loop_seconds=round(body.size / sr, 3))


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def sample_relpath(inst: Instrument, midi: int, layer: int, take: int) -> str:
    return f"samples/{inst.slug}/{inst.slug}_{note_name(midi)}_v{layer + 1}_t{take + 1}.wav"


def measure_cents(inst: Instrument, audio: np.ndarray, midi: int, sr: int = SR,
                  window: Optional[Tuple[float, float]] = None) -> List[Optional[float]]:
    """Pitch error in cents of each verified channel (one entry for mono mixes)."""
    start, end = window or inst.pitch_window
    target = midi_hz(midi) * inst.pitch_ratio
    x = np.asarray(audio, dtype=np.float64)
    if inst.channel_offsets is not None:
        offsets = inst.channel_offsets(midi)
        chans = [(x[:, ch], target + offsets[ch]) for ch in range(2)]
    else:
        chans = [(x.mean(axis=1) if x.ndim == 2 else x, target)]
    result = []
    for signal, hz in chans:
        if inst.pitch_method == "center":
            _, cents = spectral_center(signal, sr, hz, start_sec=start, end_sec=end)
        elif inst.pitch_method == "phase":
            _, cents = phase_pitch(signal, sr, hz, start_sec=start, end_sec=end)
        else:
            _, cents = measure_pitch(signal, sr, hz, start_sec=start, end_sec=end)
        result.append(cents)
    return result


def _db(x: np.ndarray) -> float:
    return 20.0 * math.log10(float(np.sqrt(np.mean(np.square(x)))) + 1e-12)


def render_sample(inst: Instrument, midi: int, layer_index: int, take: int, out_dir: str) -> dict:
    """Render, normalize, write, re-read, and verify one sample. Raises on any failure."""
    layer = inst.layers[layer_index]
    audio = np.asarray(inst.voice(midi, layer.dynamic, take, SR), dtype=np.float64)
    if not np.all(np.isfinite(audio)):
        raise RuntimeError(f"{inst.slug} {midi}: voice produced non-finite audio")
    lead = int(round(LEAD_SEC * SR))
    loop_start = loop_end = None
    pad = ((lead, 0),) + (((0, 0),) if audio.ndim == 2 else ())
    original = np.pad(audio, pad)
    if inst.loop is not None:
        audio, loop_start, loop_end = bake_loop(audio, SR, *inst.loop,
                                               search=max(.02, 1./midi_hz(midi)))
        loop_start += lead
        loop_end += lead
    audio = np.pad(audio, pad)
    gain = 10.0 ** (layer.peak_db / 20.0) / (float(np.max(np.abs(audio))) + 1e-12)
    audio *= gain
    original *= gain
    rel = sample_relpath(inst, midi, layer_index, take)
    path = Path(out_dir) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, SR, subtype="PCM_24")

    saved, sr = sf.read(path, dtype="float64")
    mono = saved.mean(axis=1) if saved.ndim == 2 else saved
    peak_db = 20.0 * math.log10(float(np.max(np.abs(saved))) + 1e-12)
    problems = []
    if sr != SR or not np.all(np.isfinite(saved)):
        problems.append("bad file")
    if peak_db > -0.9:
        problems.append(f"peak {peak_db:.2f} dB")
    tail_db = _db(mono[-int(0.02 * SR):])
    if inst.loop is None and tail_db > -60.0:
        problems.append(f"tail {tail_db:.1f} dB")
    # At sub-bass pitches an incomplete onset cycle has a nonzero finite
    # average even when the oscillator has no DC. Check the sustained loop.
    dc_body = mono[loop_start:loop_end] if loop_start is not None else mono
    if abs(float(np.mean(dc_body))) > 2e-3:
        problems.append("dc offset")
    cents = measure_cents(inst, saved[lead:], midi)
    if any(c is None or abs(c) > inst.pitch_tolerance for c in cents):
        problems.append(f"pitch {cents}")
    info = dict(sample=rel, midi=midi, note=note_name(midi), layer=layer_index + 1, take=take + 1,
                channels=1 if saved.ndim == 1 else saved.shape[1], seconds=round(len(saved) / SR, 3),
                peak_db=round(peak_db, 2), tail_rms_db=round(tail_db, 1), pitch_cents=cents,
                attack_rms_db=round(_db(mono[lead:lead + int(0.25 * SR)]), 2),
                attack_centroid_hz=round(_centroid(mono[lead:lead + int(0.25 * SR)]), 1))
    if loop_start is not None:
        info.update(loop_start=int(loop_start), loop_end=int(loop_end),
                    **loop_seam_report(saved, loop_start, loop_end, SR, int(round(inst.loop[2] * SR)),
                                      original[:len(saved)]))
        if (info["seam_step_ratio"] > 1.5 or info["seam_level_excess_db"] > 0.5
                or info["crossfade_dip_db"] > 2.0):
            problems.append(f"loop seam {info['seam_step_ratio']} / {info['seam_level_excess_db']} dB / "
                            f"dip {info['crossfade_dip_db']} dB")
    if problems:
        raise RuntimeError(f"{rel}: " + "; ".join(problems))
    return info


def _centroid(x: np.ndarray) -> float:
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), 1.0 / SR)
    return float((freqs * spec).sum() / (spec.sum() + 1e-12))


def _render_job(args: tuple) -> dict:
    try:
        return render_sample(*args)
    except Exception as exc:
        inst, key, layer, take, _ = args
        raise RuntimeError(f'{inst.slug} MIDI {key}, layer {layer+1}, take {take+1}: {exc}') from exc


def render_instrument(inst: Instrument, out_dir: Path, workers: int = 8) -> List[dict]:
    inst.validate()
    jobs = [(inst, midi, layer, take, str(out_dir))
            for midi in inst.roots for layer in range(len(inst.layers)) for take in range(inst.takes)]
    if workers <= 1:
        return [_render_job(job) for job in jobs]
    # Spawn is portable and does not fork an initialized numerical/audio runtime
    # or require the Unix socket used by Python 3.14's default forkserver.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        return list(pool.map(_render_job, jobs, chunksize=1))


# ---------------------------------------------------------------------------
# Mapping
# ---------------------------------------------------------------------------

def _zones(inst: Instrument) -> List[Tuple[int, int, int]]:
    roots = inst.roots
    boundaries = [inst.lokey] + [(a+b)//2+1 for a,b in zip(roots, roots[1:])] + [inst.hikey+1]
    return [(root, boundaries[i], boundaries[i+1]-1) for i,root in enumerate(roots)]


def _pan(inst: Instrument, root: int) -> float:
    if inst.pan_width == 0.0 or inst.hikey == inst.lokey:
        return 0.0
    return inst.pan_width * (2.0 * (root - inst.lokey) / (inst.hikey - inst.lokey) - 1.0)


def sf2_regions(inst: Instrument, samples: Sequence[dict], take: int = 0) -> List[dict]:
    lookup = {(s["midi"], s["layer"], s["take"]): s for s in samples}
    regions = []
    for root, lo, hi in _zones(inst):
        for index, layer in enumerate(inst.layers):
            s = lookup[(root, index + 1, take + 1)]
            region = dict(sample=s["sample"], pitch_keycenter=root, lokey=lo, hikey=hi,
                          lovel=layer.lovel, hivel=layer.hivel)
            if "loop_start" in s:
                region.update(loop_mode=1, loop_start=s["loop_start"], loop_end=s["loop_end"])
            if inst.pan_width and s["channels"] == 1:
                region["pan"] = round(_pan(inst, root), 3)
            regions.append(region)
    return regions


def sfz_groups(inst: Instrument, samples: Sequence[dict]) -> List[dict]:
    lookup = {(s["midi"], s["layer"], s["take"]): s for s in samples}
    groups = []
    for take in range(inst.takes):
        regions = []
        for root, lo, hi in _zones(inst):
            for index, layer in enumerate(inst.layers):
                s = lookup[(root, index + 1, take + 1)]
                region = dict(sample=s["sample"], pitch_keycenter=root, lokey=lo, hikey=hi,
                              lovel=layer.lovel, hivel=layer.hivel)
                if "loop_start" in s:
                    # SFZ loop_end is inclusive; the SF2 end point is exclusive.
                    region.update(loop_mode="loop_continuous", loop_start=s["loop_start"],
                                  loop_end=s["loop_end"] - 1)
                if inst.pan_width and s["channels"] == 1:
                    region["pan"] = round(100.0 * _pan(inst, root), 1)
                regions.append(region)
        opcodes = {"seq_length": inst.takes, "seq_position": take + 1} if inst.takes > 1 else {}
        groups.append(dict(opcodes=opcodes, regions=regions))
    return groups


def check_mapping(inst: Instrument, regions: Sequence[dict]) -> None:
    """Cover every key/velocity once; only explicit keyboard extensions may stretch."""
    low, high = inst.lokey, inst.hikey
    keys = high - low + 1
    coverage = np.zeros((keys, 127), dtype=int)
    for r in regions:
        if not (low <= r['lokey'] <= r['hikey'] <= high and 1 <= r['lovel'] <= r['hivel'] <= 127):
            raise RuntimeError(f'{inst.slug}: region outside the declared key/velocity range')
        if max(abs(r['lokey']-r['pitch_keycenter']), abs(r['hikey']-r['pitch_keycenter'])) > inst.max_transpose:
            raise RuntimeError(f'{inst.slug}: sample exceeds its transposition limit')
        coverage[r["lokey"] - low:r["hikey"] - low + 1, r["lovel"] - 1:r["hivel"]] += 1
    if not np.all(coverage == 1):
        raise RuntimeError(f"{inst.slug}: missing or overlapping regions")


def preset(inst: Instrument, samples: Sequence[dict]) -> dict:
    regions = sf2_regions(inst, samples)
    check_mapping(inst, regions)
    return dict(name=inst.name, bank=0, program=inst.program, regions=regions, attack=inst.attack,
                release=inst.release, amp_veltrack=inst.amp_veltrack)


def write_instrument(inst: Instrument, samples: Sequence[dict], out_dir: Path, bank_name: str) -> dict:
    sfz = write_sfz(out_dir / f"{inst.slug}.sfz", groups=sfz_groups(inst, samples), attack=inst.attack,
                    release=inst.release, amp_veltrack=inst.amp_veltrack,
                    header_comment=f"{inst.name} - {inst.description}\nSynthesized with AudioShmaudio; "
                                   f"no recorded audio. Keep the samples/ folder next to this file.")
    sf2 = write_sf2(out_dir / f"{inst.slug}.sf2", [preset(inst, samples)], bank_name=f"{bank_name}: {inst.name}",
                    comment=inst.description, bit_depth=24, sample_root=out_dir)
    return dict(sfz=sfz.name, sf2=sf2.name)


# ---------------------------------------------------------------------------
# Offline SoundFont playback (libfluidsynth, no audio device)
# ---------------------------------------------------------------------------

def _bind(lib, name, result, *args):
    function = getattr(lib, name)
    function.restype = result
    function.argtypes = list(args)
    return function


class OfflineSynth:
    """Minimal libfluidsynth wrapper: load SoundFonts, play notes, render float stereo."""

    def __init__(self, *, reverb: bool = False, chorus: bool = False, gain: float = 0.35,
                 polyphony: int = 256):
        library = ctypes.util.find_library("fluidsynth")
        if library is None:
            raise RuntimeError("libfluidsynth is required for SoundFont playback")
        lib = ct.CDLL(library)
        ptr, integer, number, string = ct.c_void_p, ct.c_int, ct.c_double, ct.c_char_p
        drivers = (string * 2)(b"file", None)
        if _bind(lib, "fluid_audio_driver_register", integer, ct.POINTER(string))(drivers) != 0:
            raise RuntimeError("Could not select the offline FluidSynth driver")
        self.settings = _bind(lib, "new_fluid_settings", ptr)()
        self._delete_settings = _bind(lib, "delete_fluid_settings", None, ptr)
        setnum = _bind(lib, "fluid_settings_setnum", integer, ptr, string, number)
        setint = _bind(lib, "fluid_settings_setint", integer, ptr, string, integer)
        for key, val in ((b"synth.sample-rate", float(SR)), (b"synth.gain", float(gain))):
            if setnum(self.settings, key, val) != 0:
                raise RuntimeError("Could not configure FluidSynth")
        for key, val in ((b"synth.reverb.active", int(reverb)), (b"synth.chorus.active", int(chorus)),
                         (b"synth.cpu-cores", 1), (b"synth.polyphony", int(polyphony))):
            if setint(self.settings, key, val) != 0:
                raise RuntimeError("Could not configure FluidSynth")
        self.synth = _bind(lib, "new_fluid_synth", ptr, ptr)(self.settings)
        if not self.synth:
            raise RuntimeError("Could not create offline FluidSynth")
        self._delete_synth = _bind(lib, "delete_fluid_synth", None, ptr)
        self._load = _bind(lib, "fluid_synth_sfload", integer, ptr, string, integer)
        self._unload = _bind(lib, "fluid_synth_sfunload", integer, ptr, integer, integer)
        self._program = _bind(lib, "fluid_synth_program_select", integer, ptr, integer, integer, integer, integer)
        self._on = _bind(lib, "fluid_synth_noteon", integer, ptr, integer, integer, integer)
        self._off = _bind(lib, "fluid_synth_noteoff", integer, ptr, integer, integer)
        self._cc = _bind(lib, "fluid_synth_cc", integer, ptr, integer, integer, integer)
        self._silence = _bind(lib, "fluid_synth_all_sounds_off", integer, ptr, integer)
        self._write = _bind(lib, "fluid_synth_write_float", integer, ptr, integer,
                            ptr, integer, integer, ptr, integer, integer)
        self._reverb = None
        if reverb:
            self._reverb = _bind(lib, "fluid_synth_set_reverb", integer, ptr, number, number, number, number)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        if self.synth:
            self._delete_synth(self.synth)
            self._delete_settings(self.settings)
            self.synth = None

    def set_reverb(self, room: float, damping: float, width: float, level: float) -> None:
        if self._reverb is None or self._reverb(self.synth, room, damping, width, level) != 0:
            raise RuntimeError("Reverb is not active on this synth")

    def load(self, path: os.PathLike) -> int:
        identifier = self._load(self.synth, str(path).encode(), 0)
        if identifier < 0:
            raise RuntimeError(f"Could not load {path}")
        return identifier

    def unload(self, font: int) -> None:
        if self._unload(self.synth, font, 0) != 0:
            raise RuntimeError(f"Could not unload SoundFont {font}")

    def select(self, channel: int, font: int, bank: int, program: int) -> None:
        if self._program(self.synth, channel, font, bank, program) != 0:
            raise RuntimeError(f"Missing bank {bank}, program {program}")

    def note_on(self, channel: int, key: int, velocity: int) -> None:
        if self._on(self.synth, channel, key, velocity) != 0:
            raise RuntimeError(f"Note-on failed: {channel=}, {key=}, {velocity=}")

    def note_off(self, channel: int, key: int) -> None:
        self._off(self.synth, channel, key)

    def cc(self, channel: int, number: int, value: int) -> None:
        self._cc(self.synth, channel, number, value)

    def silence(self, drain: float = 0.005) -> None:
        """Stop every voice, then render ``drain`` seconds (more than one 64-sample
        FluidSynth block) so nothing from the previous note reaches the next render."""
        for channel in range(16):
            self._silence(self.synth, channel)
        if drain > 0.0:
            self.render(drain)

    def render(self, seconds: float) -> np.ndarray:
        count = int(round(seconds * SR))
        left = np.zeros(count, np.float32)
        right = np.zeros(count, np.float32)
        if count and self._write(self.synth, count, left.ctypes.data, 0, 1, right.ctypes.data, 0, 1) != 0:
            raise RuntimeError("FluidSynth rendering failed")
        return np.column_stack((left, right)).astype(np.float64)

    def note(self, key: int, velocity: int, seconds: float, *, hold: Optional[float] = None,
             channel: int = 0) -> np.ndarray:
        """Play one isolated note; ``hold`` (default: whole render) is the note-on time."""
        self.silence()
        self.note_on(channel, key, velocity)
        hold = seconds if hold is None else min(hold, seconds)
        audio = self.render(hold)
        self.note_off(channel, key)
        if seconds > hold:
            audio = np.concatenate((audio, self.render(seconds - hold)))
        return audio

    def perform(self, events: Sequence[Tuple[float, str, int, int, int]], seconds: float) -> np.ndarray:
        """Render ``(time, 'on'|'off'|'cc', channel, key_or_cc, velocity_or_value)`` events."""
        blocks, now = [], 0.0
        for when, kind, channel, key, value in sorted(events, key=lambda e: (e[0], e[1] != "off")):
            if when > now:
                blocks.append(self.render(when - now))
                now = when
            if kind == "on":
                self.note_on(channel, key, value)
            elif kind == "off":
                self.note_off(channel, key)
            else:
                self.cc(channel, key, value)
        blocks.append(self.render(max(0.0, seconds - now)))
        return np.concatenate(blocks)


def verify_soundfont(sf2_path: Path, instruments: Sequence[Instrument]) -> List[dict]:
    """Play every key and layer boundary, check pitch, velocity response, and loop sustain."""
    reports = []
    with OfflineSynth() as synth:
        font = synth.load(sf2_path)
        for inst in instruments:
            synth.select(0, font, 0, inst.program)
            low, high = inst.lokey, inst.hikey
            report = dict(preset=inst.name, program=inst.program, playable_keys=[low, high])
            velocities = sorted({v for layer in inst.layers for v in (layer.lovel, layer.hivel)})
            probe_seconds = max(.25, 3. * inst.attack)
            min_peak, max_peak = float('inf'), 0.
            for key in range(low, high + 1):
                # Downward keyboard extension slows the stored attack along
                # with pitch. Allow that real onset to finish before checking.
                probe = probe_seconds * max(1., 2.**((inst.lokey-key)/12.))
                for velocity in velocities:
                    peak = float(np.max(np.abs(synth.note(key, velocity, probe))))
                    if not np.isfinite(peak) or peak < 1e-5 or peak >= 0.999:
                        raise RuntimeError(f"{inst.name}: bad playback {key=} {velocity=} {peak=}")
                    min_peak, max_peak = min(min_peak,peak), max(max_peak,peak)
            report['key_velocity_checks'] = (high-low+1)*len(velocities)
            report['tested_velocities'] = velocities
            report['minimum_tested_peak'] = min_peak
            report['maximum_tested_peak'] = max_peak
            outside = [k for k in (low - 1, high + 1) if 0 <= k <= 127]
            for key in outside:
                if float(np.max(np.abs(synth.note(key, 100, probe_seconds)))) > 1e-6:
                    raise RuntimeError(f"{inst.name}: key {key} outside the range sounds")
            hold = 6.0 if inst.loop is not None else 3.0
            checks = []
            for key in range(low, high+1):
                audio = synth.note(key, 100, hold)
                window = (2.0, 5.0) if inst.loop is not None else inst.pitch_window
                cents = measure_cents(inst, audio if inst.channel_offsets else audio.mean(axis=1), key,
                                      window=window)
                if any(c is None or abs(c) > inst.pitch_tolerance + 0.5 for c in cents):
                    raise RuntimeError(f"{inst.name}: playback pitch {key=} {cents}")
                checks.append(dict(key=key, cents=cents))
            report["playback_pitch"] = checks
            middle = min(inst.hikey, inst.roots[len(inst.roots) // 2] + 1)
            # Struck notes: loudness of the first half second. Sustained notes: the
            # held level, so a softer, slower swell is not mistaken for a level seam.
            span = (2.0, 3.0) if inst.loop is not None else (0.0, 0.5)

            def level(velocity: int) -> float:
                audio = synth.note(middle, velocity, span[1]).mean(axis=1)
                return _db(audio[int(span[0] * SR):])

            curve = [round(level(velocity), 2) for velocity in range(8, 128, 8)]
            steps = np.diff(curve)
            if np.any(steps < -0.75):
                raise RuntimeError(f"{inst.name}: loudness falls as velocity rises: {curve}")
            report["velocity_rms_db"] = dict(zip(range(8, 128, 8), curve))
            jumps = []
            for lower, upper in zip(inst.layers, inst.layers[1:]):
                jumps.append(round(level(upper.lovel) - level(lower.hivel), 2))
            if any(j < -0.5 or j > 3.5 for j in jumps):
                raise RuntimeError(f"{inst.name}: velocity layer boundary jumps {jumps} dB")
            report["layer_boundary_jumps_db"] = jumps
            report["largest_velocity_step_db"] = round(float(np.max(steps)), 2)
            if inst.loop is not None:
                audio = synth.note(middle, 100, 16.0).mean(axis=1)
                early, late = _db(audio[int(3 * SR):int(5 * SR)]), _db(audio[int(12 * SR):int(15 * SR)])
                if abs(late - early) > 4.0:
                    raise RuntimeError(f"{inst.name}: loop does not sustain ({early:.1f} -> {late:.1f} dB)")
                report["loop_sustain_change_db"] = round(late - early, 2)
            released = synth.note(middle, 100, 1.0 + inst.release + .15, hold=1.0).mean(axis=1)
            release_tail = _db(released[-round(.05 * SR):])
            if release_tail > -65.0:
                raise RuntimeError(f"{inst.name}: note-off did not release ({release_tail:.1f} dB)")
            report["release_tail_rms_db"] = round(release_tail, 2)
            reports.append(report)
    return reports


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

"""Synthetic RNS data with known ground truth.

Modelling assumptions (all deliberate simplifications):

* Background: Gaussian noise whose one-sided PSD is ``psd10 * (f/10)**(-exponent)``
  (synthesised in the frequency domain, so the exponent is recovered exactly in expectation).
* Device filters: 2nd-order Butterworth high-pass then low-pass, each -3 dB at the setting,
  applied causally (forward only, ``scipy.signal.sosfilt``), because the device filters
  causally. Bursts and background pass through the same filters, so ``amp_ratio`` is
  preserved. A start-up segment is generated and discarded to remove filter transients.
* ``make_clip`` filter convention: ``None`` means *no filter applied* (and unknown metadata).
  ``SyntheticSource`` convention: ``None`` means the setting is *unknown in the Clip metadata*
  while the data are still filtered at the device defaults (low-pass 90 Hz, high-pass 4 Hz).
* Burst: Hann-windowed sinusoid. ``amp_ratio`` is the burst's mean-square power over its own
  window divided by the expected background mean-square power in ``freq_hz +/- 2 Hz``.
* Stimulation: charge-balanced biphasic pulses (derivative-of-Gaussian, sigma 1 ms) at
  ``freq_hz``, generated at ~2 kHz and decimated to ``fs`` *without* anti-alias filtering,
  so e.g. 200 Hz aliases to 50 Hz. Added after the device filters, identical on all channels.
* Saturation: hard clipping at +/- the rail.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np
import pandas as pd
import scipy.signal

from rnsbursts.types import ChannelInfo, Clip, FilterSettings

TZ = "America/New_York"
_PSD10 = 10.0  # background one-sided PSD at 10 Hz, uV^2/Hz
_WARMUP_S = 5.0
_STIM_SIGMA_S = 1e-3
_STIM_FINE_HZ = 2000.0
DEVICE_DEFAULT_LOWPASS = 90.0
DEVICE_DEFAULT_HIGHPASS = 4.0


@dataclass(frozen=True)
class PlantedBurst:
    channel: int
    onset_s: float
    n_cycles: float
    freq_hz: float
    amp_ratio: float


@dataclass(frozen=True)
class StimSpec:
    freq_hz: float
    onset_s: float
    dur_s: float
    amp_uv: float


def _band_power(exponent: float, lo: float, hi: float) -> float:
    """Expected background mean-square (uV^2) in [lo, hi] Hz."""
    lo = max(lo, 1e-3)
    k = _PSD10 * 10.0**exponent
    if abs(exponent - 1.0) < 1e-12:
        return k * np.log(hi / lo)
    return k * (hi ** (1 - exponent) - lo ** (1 - exponent)) / (1 - exponent)


def _background(rng, n, fs, exponent):
    freqs = np.fft.rfftfreq(n, 1 / fs)
    df = fs / n
    psd = np.zeros_like(freqs)
    psd[1:] = _PSD10 * (freqs[1:] / 10.0) ** (-exponent)
    w = (rng.standard_normal(len(freqs)) + 1j * rng.standard_normal(len(freqs))) / np.sqrt(2)
    spec = n * np.sqrt(psd * df / 2.0) * w
    spec[0] = 0.0
    return np.fft.irfft(spec, n)


def _stim_waveform(spec: StimSpec, n, fs):
    ovs = max(1, int(round(_STIM_FINE_HZ / fs)))
    fine_fs = fs * ovs
    out = np.zeros(n * ovs)
    sig = _STIM_SIGMA_S
    half = int(np.ceil(6 * sig * fine_fs))
    scale = spec.amp_uv * np.sqrt(np.e)
    t_k = spec.onset_s + sig  # first lobe's peak (+amp_uv) falls on each nominal pulse time
    end = spec.onset_s + spec.dur_s + sig
    while t_k < end:
        c = int(round(t_k * fine_fs))
        idx = np.arange(max(c - half, 0), min(c + half + 1, len(out)))
        t = idx / fine_fs - t_k
        out[idx] += -scale * (t / sig) * np.exp(-(t**2) / (2 * sig**2))
        t_k += 1.0 / spec.freq_hz
    return out[::ovs]  # decimate with no anti-alias filter


def make_clip(
    rng: np.random.Generator,
    *,
    exponent: float,
    bursts: Sequence[PlantedBurst] = (),
    lowpass_hz: float | None = 90,
    highpass_hz: float | None = 4,
    stim: Sequence[StimSpec] = (),
    saturate_at_uv: float | None = None,
    dur_s: float = 90,
    n_channels: int = 4,
    fs: float = 250,
    trigger: str = "scheduled",
    timestamp: pd.Timestamp | None = None,
    patient: str = "SYN000",
    clip_id: str | None = None,
    reported_filters: FilterSettings | None = None,
) -> tuple[Clip, dict]:
    """Make one synthetic clip; returns ``(clip, truth)``.

    ``truth`` holds ``bursts`` (list), ``stim_mask`` (bool, n_samples), ``saturation_mask``,
    and ``true_filters`` (what was actually applied; None = not applied).
    ``reported_filters`` overrides what the ChannelInfo metadata says (default: the true ones).
    """
    n = int(round(dur_s * fs))
    warm = int(round(_WARMUP_S * fs))
    bursts = list(bursts)
    for b in bursts:
        if not 0 <= b.channel < n_channels:
            raise ValueError(f"burst channel {b.channel} out of range")
    x = np.stack([_background(rng, n + warm, fs, exponent) for _ in range(n_channels)])

    for b in bursts:
        dur = b.n_cycles / b.freq_hz
        m = int(round(dur * fs))
        i0 = warm + int(round(b.onset_s * fs))
        t = np.arange(m) / fs
        power = b.amp_ratio * _band_power(exponent, b.freq_hz - 2, b.freq_hz + 2)
        amp = np.sqrt(power * 16.0 / 3.0)  # Hann-windowed sine mean-square = A^2/2 * 3/8
        phase = rng.uniform(0, 2 * np.pi)
        seg = amp * np.hanning(m) * np.sin(2 * np.pi * b.freq_hz * t + phase)
        i1 = min(i0 + m, x.shape[1])
        x[b.channel, i0:i1] += seg[: i1 - i0]

    if highpass_hz is not None:
        sos = scipy.signal.butter(2, highpass_hz, btype="highpass", fs=fs, output="sos")
        x = scipy.signal.sosfilt(sos, x, axis=-1)
    if lowpass_hz is not None:
        if lowpass_hz >= fs / 2:
            raise ValueError("lowpass_hz must be below Nyquist")
        sos = scipy.signal.butter(2, lowpass_hz, btype="lowpass", fs=fs, output="sos")
        x = scipy.signal.sosfilt(sos, x, axis=-1)
    x = x[:, warm:]

    stim_mask = np.zeros(n, dtype=bool)
    for s in stim:
        x = x + _stim_waveform(s, n, fs)[None, :]
        i0 = int(round(s.onset_s * fs))
        stim_mask[i0 : min(n, int(round((s.onset_s + s.dur_s) * fs)))] = True

    sat_mask = np.zeros(x.shape, dtype=bool)
    if saturate_at_uv is not None:
        sat_mask = np.abs(x) >= saturate_at_uv
        x = np.clip(x, -saturate_at_uv, saturate_at_uv)

    true_filters = FilterSettings(lowpass_hz, highpass_hz)
    meta = reported_filters if reported_filters is not None else true_filters
    if timestamp is None:
        timestamp = pd.Timestamp("2026-05-04 12:00", tz=TZ)
    channels = [ChannelInfo(f"CH{i + 1}", "unknown", meta) for i in range(n_channels)]
    clip = Clip(patient, clip_id or f"{patient}_0000", timestamp, trigger, float(fs), x, channels)  # type: ignore[arg-type]
    truth = {
        "bursts": bursts,
        "stim_mask": stim_mask,
        "saturation_mask": sat_mask,
        "true_filters": true_filters,
    }
    return clip, truth


def _per_patient(value, n, name):
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) != n:
            raise ValueError(f"{name} list must have one entry per patient")
        return list(value)
    return [value] * n


def _is_night(ts: pd.Timestamp) -> bool:
    h = ts.tz_convert(TZ).hour
    return h >= 19 or h < 7


class SyntheticSource:
    """Synthetic multi-patient ClipSource with retrievable ground truth.

    ``lowpass_hz`` / ``highpass_hz``: one value for all patients or a per-patient list.
    ``None`` = unknown in the Clip metadata, while data are filtered at the device defaults
    (90 / 4 Hz). ``night_rate_ratio`` multiplies the planted beta rate in clips whose local
    time (America/New_York) is 19:00-07:00. ``frac_long_episode`` of each patient's clips are
    long-episode (non-scheduled) clips with 3x the beta rate; scheduled clips are spread
    across ``n_days`` days and all clock hours.
    """

    naive_timestamp_tz = None  # all synthetic times are timezone-aware

    def __init__(
        self,
        n_patients: int,
        clips_per_patient: int,
        seed: int,
        *,
        night_rate_ratio: float = 1.0,
        beta_rate_per_s: float = 0.1,
        lowpass_hz=90.0,
        highpass_hz=4.0,
        exponent_range: tuple = (1.0, 2.5),
        frac_long_episode: float = 0.1,
        n_seizures: int = 3,
        n_days: int = 4,
        dur_s: float = 90.0,
        n_channels: int = 4,
    ):
        self.seed = seed
        self.night_rate_ratio = night_rate_ratio
        self.beta_rate_per_s = beta_rate_per_s
        self.dur_s = dur_s
        self.n_channels = n_channels
        lps = _per_patient(lowpass_hz, n_patients, "lowpass_hz")
        hps = _per_patient(highpass_hz, n_patients, "highpass_hz")
        rng = np.random.default_rng([seed, 0])
        base = pd.Timestamp("2026-05-04", tz=TZ)  # no DST change in the window
        self._specs: list[dict] = []
        seiz, evs = [], []
        for p in range(n_patients):
            patient = f"SYN{p:03d}"
            expo = float(rng.uniform(*exponent_range))
            n_long = min(clips_per_patient, int(round(frac_long_episode * clips_per_patient)))
            n_sched = clips_per_patient - n_long
            offset = rng.uniform(0, 24)
            times = []
            for i in range(n_sched):
                hour = (offset + i * 24.0 / max(n_sched, 1)) % 24.0
                day = int(rng.integers(0, n_days))
                times.append((base + pd.Timedelta(days=day) + pd.Timedelta(hours=hour), "scheduled"))
            for _ in range(n_long):
                t = base + pd.Timedelta(hours=float(rng.uniform(0, 24 * n_days)))
                times.append((t, "long_episode"))
                evs.append({"patient": patient, "time": t, "kind": "long_episode"})
            times.sort(key=lambda x: x[0])
            for c, (ts, trig) in enumerate(times):
                self._specs.append(
                    dict(
                        patient=patient, clip_id=f"{patient}_{c:04d}", idx=(p, c), timestamp=ts,
                        trigger=trig, exponent=expo,
                        true_lp=DEVICE_DEFAULT_LOWPASS if lps[p] is None else lps[p],
                        true_hp=DEVICE_DEFAULT_HIGHPASS if hps[p] is None else hps[p],
                        meta=FilterSettings(lps[p], hps[p]),
                    )
                )
            for _ in range(n_seizures):
                seiz.append({"patient": patient, "time": base + pd.Timedelta(hours=float(rng.uniform(0, 24 * n_days)))})
        self._events = pd.DataFrame(evs, columns=["patient", "time", "kind"])
        self._seizures = pd.DataFrame(seiz, columns=["patient", "time"])
        self._cache: dict[str, tuple[Clip, dict]] = {}

    def _bursts_for(self, rng, spec) -> list[PlantedBurst]:
        rate = self.beta_rate_per_s
        if _is_night(spec["timestamp"]):
            rate *= self.night_rate_ratio
        if spec["trigger"] == "long_episode":
            rate *= 3.0
        out: list[PlantedBurst] = []
        for ch in range(self.n_channels):
            taken: list[tuple[float, float]] = []
            for _ in range(int(rng.poisson(rate * self.dur_s))):
                f = float(rng.uniform(15, 25))
                cyc = float(rng.uniform(4, 8))
                d = cyc / f
                amp = float(rng.uniform(4, 12))
                for _try in range(20):
                    on = float(rng.uniform(1.0, self.dur_s - d - 1.0))
                    if all(on + d + 0.5 < a or on > b + 0.5 for a, b in taken):
                        taken.append((on, on + d))
                        out.append(PlantedBurst(ch, on, cyc, f, amp))
                        break
        return out

    def _build(self, spec) -> tuple[Clip, dict]:
        cid = spec["clip_id"]
        if cid not in self._cache:
            rng = np.random.default_rng([self.seed, 1, *spec["idx"]])
            clip, truth = make_clip(
                rng, exponent=spec["exponent"], bursts=self._bursts_for(rng, spec),
                lowpass_hz=spec["true_lp"], highpass_hz=spec["true_hp"],
                dur_s=self.dur_s, n_channels=self.n_channels, trigger=spec["trigger"],
                timestamp=spec["timestamp"], patient=spec["patient"], clip_id=cid,
                reported_filters=spec["meta"],
            )
            truth["exponent"] = spec["exponent"]
            self._cache[cid] = (clip, truth)
        return self._cache[cid]

    def clips(self) -> Iterator[Clip]:
        for spec in self._specs:
            yield self._build(spec)[0]

    def truth(self, clip_id: str) -> dict:
        for spec in self._specs:
            if spec["clip_id"] == clip_id:
                return self._build(spec)[1]
        raise KeyError(clip_id)

    def events(self) -> pd.DataFrame | None:
        return self._events.copy()

    def seizure_labels(self) -> pd.DataFrame | None:
        return self._seizures.copy()

    def programming(self) -> pd.DataFrame | None:
        return None

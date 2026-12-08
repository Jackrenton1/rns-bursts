# RNS Beta-Burst Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An offline Python/R pipeline that turns chronic NeuroPace RNS clips into validated beta (and, where allowed, low-gamma) burst features and day/night statistics for the Chan Lab.

**Architecture:** A `src/rnsbursts` package of small stage modules (loader adapter → QC → bandwidth gate → aperiodic fit + burst detection → feature table → statistics/coupling/figures), driven by one YAML config, with a synthetic data generator that doubles as the validation harness. Statistics run in R (`glmmTMB`) through a thin Python wrapper with a Python fallback.

**Tech Stack:** Python 3.11, numpy, scipy, pandas, pyarrow, MNE-Python, specparam, pactools, matplotlib, PyYAML, pytest; R with glmmTMB and DHARMa; conda for the locked environment.

**Spec:** `docs/superpowers/specs/2026-12-07-rns-beta-burst-pipeline-design.md` (also the Claude Doc "RNS Beta-Burst Pipeline: Design"). Read it before any task.

## Global Constraints

- Sampling rate 250 samples/s; 4 differential channels per RNS clip, but no code may assume 4 channels.
- RNS low-pass settings {30, 60, 90, 120} Hz (default 90); high-pass settings {4, 8, 12} Hz (default 4); unknown is `None`, never a guessed value.
- Usable range per channel: `f_low = highpass + 2`, `f_high = min(lowpass − 10, 115)`; unknown high-pass treated as 4 Hz, unknown low-pass as 90 Hz for the range.
- Beta 13–30 Hz; dropped if its overlap with the usable range is narrower than 10 Hz.
- Low gamma `(30, f_high)` only when low-pass is known and ≥ 90 Hz; a known 60 Hz low-pass gives a separate band `low_gamma_narrow` = 30–50 Hz, never pooled; unknown low-pass: no gamma, no coupling.
- Morlet wavelets, 7 cycles, 1 Hz frequency steps.
- Welch spectra: 2 s Hann windows, 50% overlap, unmasked samples only.
- specparam `fixed` aperiodic mode by default (`knee` configurable).
- Burst: power > k × aperiodic fit, ≥ 3 cycles of its peak frequency, peak inside the band; k calibrated as the smallest value giving ≤ 0.05 false bursts/s per band on pure 1/f synthetic clips, then frozen in config.
- Day = 07:00–19:00 local, night = 19:00–07:00 local; timezone from config (default `America/New_York`).
- Peri-ictal exclusion 2 h before to 6 h after a seizure; sensitivity rerun at 1 h / 1 h.
- Minimum usable length after masking: 30 s per channel.
- Scheduled clips are the primary set; other triggers are descriptive only (pre-trigger first 30 s).
- No patient identifiers in code, committed configs, logs or figures. No network access at run time.
- Every run writes a run record: config hash, code version (from `src/rnsbursts/_version.py`), package versions, timestamp.
- Leave-one-patient-out is the only allowed cross-validation for patient-level prediction.

## Review Focus

1. A clip whose channels are entirely masked (stimulation throughout, or saturation) → that channel is dropped with reason `too_short`, the run continues.
2. A flat or disconnected channel (all zeros or constant) → specparam is not called, channel dropped with reason `flat_signal`, no exception.
3. A patient with zero scheduled clips left after exclusion → excluded from models with a logged reason; models still fit on the rest.
4. Device timestamps stored in UTC (or naive) around a daylight-saving change → converted to the configured local timezone before day/night assignment; a 06:30 local clip on a DST transition day is "night".
5. Filter settings that change within a patient over time → settings are read per clip and per channel, never cached per patient.

---

## File Structure

```
rns-bursts/
  pyproject.toml                      # package metadata, pytest config
  environment.yml                     # conda env incl. r-base, r-glmmtmb, r-dharma
  config/default.yaml                 # every tunable value; k written here after calibration
  src/rnsbursts/
    __init__.py
    _version.py                       # __version__ written at release
    config.py                         # load/validate YAML, config hash
    runrecord.py                      # run record writer
    types.py                          # FilterSettings, ChannelInfo, Clip, Burst
    io/base.py                        # ClipSource protocol
    io/synthetic.py                   # generator + SyntheticSource + ground truth
    bandwidth.py                      # usable range, band plan, roll-off
    qc/masks.py                       # saturation, stimulation, usable seconds
    qc/periictal.py                   # seizure source priority, exclusion, epochs, audit
    timeofday.py                      # local time, night flag, design rule
    spectral.py                       # Welch, aperiodic fit, Morlet power
    bursts.py                         # detection, k calibration
    features.py                       # feature rows per clip × channel × band
    coupling.py                       # gated PAC
    descriptive.py                    # non-scheduled clip summaries
    stats/models.R                    # glmmTMB models
    stats/run_models.py               # R wrapper, fallback, permutation test, BH
    figures.py
    validate.py                       # acceptance tests as a runnable report
    cli.py                            # `rnsbursts validate|calibrate|run`
  tests/ (mirrors src)
```

---

### Task 1: Scaffold, config, types, run record

**Files:**
- Create: `pyproject.toml`, `environment.yml`, `config/default.yaml`, `src/rnsbursts/{__init__,_version,config,runrecord,types}.py`, `tests/conftest.py`
- Test: `tests/test_config.py`, `tests/test_types.py`

`tests/conftest.py` provides fixtures used by every later task: `cfg` (loaded `config/default.yaml`), `rng` (`np.random.default_rng(0)`), and the constant `K_TEST = 4.0` for tests that need a fixed threshold before calibration exists.

**Interfaces:**
- Produces:
  - `FilterSettings(lowpass_hz: float | None, highpass_hz: float | None)` frozen dataclass.
  - `ChannelInfo(label: str, location: Literal["thalamic","hippocampal","other_cortical","unknown"], filters: FilterSettings)`.
  - `Clip(patient: str, clip_id: str, timestamp: pd.Timestamp, trigger: Literal["scheduled","long_episode","saturation","magnet","other"], fs: float, data: np.ndarray, channels: list[ChannelInfo])`; `data` shape `(n_channels, n_samples)`, µV.
  - `Burst(channel: str, band: str, onset_s: float, offset_s: float, peak_freq_hz: float, peak_rel_amp: float)`.
  - `load_config(path: str | Path) -> dict` (validated); `config_hash(cfg: dict) -> str` (sha256 of canonical JSON, first 12 hex chars).
  - `write_run_record(out_dir: Path, cfg: dict, stage: str) -> Path` (JSON with `config_hash`, `code_version`, `packages`, `timestamp`, `stage`).

- [ ] **Step 1: Write the failing tests**

```python
def test_default_config_values():
    cfg = load_config("config/default.yaml")
    assert cfg["fs"] == 250
    assert cfg["bands"]["beta"] == [13, 30]
    assert cfg["bursts"]["min_cycles"] == 3
    assert cfg["bursts"]["max_false_rate_per_s"] == 0.05
    assert cfg["morlet"]["n_cycles"] == 7
    assert cfg["periictal"]["before_h"] == 2 and cfg["periictal"]["after_h"] == 6
    assert cfg["qc"]["min_usable_s"] == 30
    assert cfg["timezone"] == "America/New_York"

def test_config_hash_stable_and_sensitive():
    cfg = load_config("config/default.yaml")
    assert config_hash(cfg) == config_hash(dict(cfg))
    changed = {**cfg, "fs": 256}
    assert config_hash(changed) != config_hash(cfg)

def test_invalid_lowpass_rejected(tmp_path):
    # a config that lists 75 Hz among allowed low-pass settings fails validation
    ...  # write YAML with rns.lowpass_settings: [30, 60, 75]; expect ValueError

def test_run_record_fields(tmp_path):
    p = write_run_record(tmp_path, load_config("config/default.yaml"), stage="test")
    rec = json.loads(p.read_text())
    assert set(rec) >= {"config_hash", "code_version", "packages", "timestamp", "stage"}
```

- [ ] **Step 2: Run and confirm failure** — `pytest tests/test_config.py tests/test_types.py -v` → FAIL (module not found).
- [ ] **Step 3: Implement** the files above. `default.yaml` holds every Global Constraint value plus `bursts.k: null` (filled by calibration), `rns.lowpass_settings: [30, 60, 90, 120]`, `rns.highpass_settings: [4, 8, 12]`. `environment.yml` pins python=3.11, mne, specparam, pactools, pyarrow, pyyaml, pytest, r-base, r-glmmtmb, r-dharma. Validation raises `ValueError` naming the bad key.
- [ ] **Step 4: Run tests** — PASS.
- [ ] **Step 5: Commit** — `git init` (first task only), then `git commit -m "feat: scaffold, config, types, run record"`.

---

### Task 2: Synthetic generator (ground truth for every later test)

**Files:**
- Create: `src/rnsbursts/io/base.py`, `src/rnsbursts/io/synthetic.py`
- Test: `tests/io/test_synthetic.py`

**Interfaces:**
- Consumes: Task 1 types.
- Produces:
  - `ClipSource` protocol: `clips() -> Iterator[Clip]`; `events() -> pd.DataFrame | None` (columns `patient, time, kind`); `seizure_labels() -> pd.DataFrame | None` (`patient, time`); `programming() -> pd.DataFrame | None` (`patient, start, end, epoch, stim_freq_hz`).
  - `PlantedBurst(channel: int, onset_s: float, n_cycles: float, freq_hz: float, amp_ratio: float)`; `amp_ratio` = planted oscillation band power ÷ background band power over `freq_hz ± 2 Hz`.
  - `StimSpec(freq_hz: float, onset_s: float, dur_s: float, amp_uv: float)`.
  - `make_clip(rng: np.random.Generator, *, exponent: float, bursts: list[PlantedBurst] = [], lowpass_hz: float | None = 90, highpass_hz: float | None = 4, stim: list[StimSpec] = [], saturate_at_uv: float | None = None, dur_s: float = 90, n_channels: int = 4, fs: float = 250, trigger: str = "scheduled", timestamp: pd.Timestamp | None = None, patient: str = "SYN000") -> tuple[Clip, dict]`; the dict holds `bursts` (list of PlantedBurst), `stim_mask` (bool array, n_samples), `true_filters`.
  - `SyntheticSource(n_patients: int, clips_per_patient: int, seed: int, **options)` implementing `ClipSource` with scheduled clips across the day, some long-episode clips, an event log and seizure labels.

- [ ] **Step 1: Write the failing tests**

```python
def test_background_exponent_recovered():
    clip, _ = make_clip(np.random.default_rng(0), exponent=2.0, lowpass_hz=None, highpass_hz=None)
    f, p = scipy.signal.welch(clip.data[0], fs=250, nperseg=500)
    sel = (f >= 5) & (f <= 60)
    slope = np.polyfit(np.log10(f[sel]), np.log10(p[sel]), 1)[0]
    assert abs(-slope - 2.0) < 0.15

def test_lowpass_emulation_attenuates_3db_at_cutoff():
    # white-ish background (exponent 0) through a 60 Hz low-pass: power at 60 Hz is half the passband power ±20%
    ...

def test_planted_burst_amp_ratio():
    b = PlantedBurst(channel=0, onset_s=40, n_cycles=6, freq_hz=20, amp_ratio=8.0)
    clip, truth = make_clip(np.random.default_rng(1), exponent=1.5, bursts=[b])
    # band power (18–22 Hz) inside the burst window ÷ same band outside ≈ 1 + 8, within 25%

def test_stim_artifact_aliases():
    clip, truth = make_clip(np.random.default_rng(2), exponent=1.5, stim=[StimSpec(200, 10, 2, 500)])
    # spectrum during stimulation peaks at 50 Hz (|200 − 250|)

def test_saturation_clips_at_rail():
    clip, _ = make_clip(np.random.default_rng(3), exponent=1.0, saturate_at_uv=100.0,
                        stim=[StimSpec(125, 5, 3, 1000)])
    assert np.abs(clip.data).max() <= 100.0 + 1e-9

def test_source_is_reproducible():
    a = [c.data.sum() for c in SyntheticSource(2, 3, seed=7).clips()]
    b = [c.data.sum() for c in SyntheticSource(2, 3, seed=7).clips()]
    assert a == b
```

- [ ] **Step 2: Run and confirm failure.**
- [ ] **Step 3: Implement.** Background: shape Gaussian white noise in the frequency domain by `f^(−exponent/2)`. Device filters: 2nd-order Butterworth low-pass and high-pass at the −3 dB setting, applied forward only (`scipy.signal.sosfilt`), since the device filters causally (a modelling assumption; note it in the module docstring). Bursts: Hann-windowed sinusoid, amplitude solved from `amp_ratio` and the background band power. Stimulation: biphasic pulse train at `freq_hz` added *before* sampling at 250 Hz, so 200 Hz aliases to 50 Hz; generate at 2 kHz then decimate without anti-alias filtering. Saturation: clip to ±rail.
- [ ] **Step 4: Run tests** — PASS.
- [ ] **Step 5: Commit** — `feat: synthetic RNS generator and ClipSource protocol`.

---

### Task 3: Bandwidth rules and roll-off estimate

**Files:**
- Create: `src/rnsbursts/bandwidth.py`
- Test: `tests/test_bandwidth.py`

**Interfaces:**
- Consumes: `FilterSettings`, config.
- Produces:
  - `usable_range(f: FilterSettings, cfg: dict) -> tuple[float, float]`.
  - `band_plan(f: FilterSettings, cfg: dict) -> dict[str, tuple[float, float]]` with keys from `{"beta", "low_gamma", "low_gamma_narrow"}`; an empty dict means the channel is dropped from band analyses.
  - `coupling_allowed(f: FilterSettings) -> Literal["chan_80_100", "beta_lowgamma", "off"]`.
  - `estimate_rolloff(freqs: np.ndarray, psd: np.ndarray, ap_psd: np.ndarray) -> float | None`: lowest frequency ≥ 20 Hz from which `psd` stays at least 3 dB below `ap_psd` for 5 Hz; `None` if never.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("lp,hp,expected", [
    (90, 4,     {"beta": (13, 30), "low_gamma": (30, 80)}),
    (120, 4,    {"beta": (13, 30), "low_gamma": (30, 110)}),
    (60, 4,     {"beta": (13, 30), "low_gamma_narrow": (30, 50)}),
    (30, 4,     {}),                                   # beta overlap 13–20 = 7 Hz < 10
    (90, 12,    {"beta": (14, 30), "low_gamma": (30, 80)}),
    (None, None, {"beta": (13, 30)}),                  # unknown: beta only
    (None, 8,   {"beta": (13, 30)}),
])
def test_band_plan(lp, hp, expected, cfg):
    assert band_plan(FilterSettings(lp, hp), cfg) == expected

def test_usable_range_cap(cfg):
    assert usable_range(FilterSettings(120, 4), cfg) == (6, 110)
    assert usable_range(FilterSettings(None, None), cfg) == (6, 80)

def test_coupling_gate():
    assert coupling_allowed(FilterSettings(120, 4)) == "chan_80_100"
    assert coupling_allowed(FilterSettings(90, 4)) == "beta_lowgamma"
    assert coupling_allowed(FilterSettings(60, 4)) == "beta_lowgamma"
    assert coupling_allowed(FilterSettings(30, 4)) == "off"
    assert coupling_allowed(FilterSettings(None, 4)) == "off"

def test_rolloff_flags_hidden_60hz(cfg):
    # synthetic clip filtered at 60 Hz but labelled unknown: estimate_rolloff < 45 is False (≈55–60),
    # filtered at 30 Hz: estimate_rolloff < 45 is True
    ...
```

- [ ] **Step 2: Run and confirm failure.**
- [ ] **Step 3: Implement** with the Global Constraint formulas. For `60 Hz`, `low_gamma_narrow` is exactly `(30, 50)`. Beta range is the overlap of 13–30 with the usable range.
- [ ] **Step 4: Run tests** — PASS.
- [ ] **Step 5: Commit** — `feat: bandwidth rules and roll-off estimate`.

---

### Task 4: Saturation and stimulation masks

**Files:**
- Create: `src/rnsbursts/qc/masks.py`
- Test: `tests/qc/test_masks.py`

**Interfaces:**
- Consumes: `make_clip`, `StimSpec` (tests).
- Produces:
  - `saturation_mask(x: np.ndarray, fs: float, rail_uv: float | None = None, margin_s: float = 0.1) -> np.ndarray` (bool, True = masked). With `rail_uv=None`, the rail is the clip's max |x| when ≥ 3 consecutive samples sit within 0.5% of it; otherwise no saturation.
  - `stim_mask(x: np.ndarray, fs: float, margin_s: float = 0.25) -> np.ndarray` (bool). Algorithm is the implementer's choice; it must pass the tests below.
  - `channel_mask(x: np.ndarray, fs: float, cfg: dict) -> tuple[np.ndarray, str | None]` → union mask and drop reason: `"flat_signal"` if the unmasked std < 1e-6 µV, `"too_short"` if unmasked time < `qc.min_usable_s`, else `None`.
  - `usable_seconds(mask: np.ndarray, fs: float) -> float`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("freq", [125, 200])
@pytest.mark.parametrize("exponent", [1.0, 2.5])
def test_stim_mask_coverage(freq, exponent):
    clip, truth = make_clip(np.random.default_rng(10), exponent=exponent,
                            stim=[StimSpec(freq, 20, 1.0, 400), StimSpec(freq, 60, 5.0, 400)])
    m = stim_mask(clip.data[0], 250)
    assert m[truth["stim_mask"]].mean() >= 0.95

def test_stim_mask_quiet_on_clean_bursty_signal():
    clip, _ = make_clip(np.random.default_rng(11), exponent=1.5,
                        bursts=[PlantedBurst(0, 30, 8, 20, 10.0), PlantedBurst(0, 50, 8, 60, 10.0)])
    assert stim_mask(clip.data[0], 250).mean() <= 0.01

def test_saturation_detected():
    clip, _ = make_clip(np.random.default_rng(12), exponent=1.0, saturate_at_uv=80.0,
                        stim=[StimSpec(125, 5, 2, 1000)])
    assert saturation_mask(clip.data[0], 250).any()

def test_fully_masked_channel_dropped(cfg):                 # Review Focus 1
    clip, _ = make_clip(np.random.default_rng(13), exponent=1.5, stim=[StimSpec(125, 0, 90, 400)])
    _, reason = channel_mask(clip.data[0], 250, cfg)
    assert reason == "too_short"

def test_flat_channel_dropped(cfg):                          # Review Focus 2
    _, reason = channel_mask(np.zeros(250 * 90), 250, cfg)
    assert reason == "flat_signal"
```

- [ ] **Step 2: Run and confirm failure.**
- [ ] **Step 3: Implement.** Masks dilate by `margin_s` on both sides.
- [ ] **Step 4: Run tests** — PASS.
- [ ] **Step 5: Commit** — `feat: saturation and stimulation masks`.

---

### Task 5: Time of day, peri-ictal exclusion, epochs, exclusion audit

**Files:**
- Create: `src/rnsbursts/timeofday.py`, `src/rnsbursts/qc/periictal.py`
- Test: `tests/test_timeofday.py`, `tests/qc/test_periictal.py`

**Interfaces:**
- Consumes: `ClipSource`, config.
- Produces:
  - `to_local(ts: pd.Series, tz: str, assume_utc_if_naive: bool = True) -> pd.Series`.
  - `is_night(local_ts: pd.Series) -> pd.Series[bool]` (hour ≥ 19 or < 7).
  - `time_design(sched: pd.DataFrame) -> dict[str, Literal["day_night", "slot"]]` per patient: `"day_night"` if scheduled clips span ≥ 4 distinct clock hours and have ≥ 5 clips in each of day and night, else `"slot"`.
  - `seizure_times(source: ClipSource, clips: pd.DataFrame) -> tuple[pd.DataFrame, Literal["labels", "event_log", "stored_clips"]]`, priority labels → event log rows with `kind == "long_episode"` → timestamps of stored long-episode clips.
  - `periictal_keep(clips: pd.DataFrame, seizures: pd.DataFrame, before_h: float, after_h: float) -> pd.Series[bool]` (True = keep; per patient).
  - `tag_epochs(clips: pd.DataFrame, programming: pd.DataFrame | None, window_months: int = 6) -> pd.DataFrame` adding `epoch`, `stim_freq_hz`, `settings_unknown`; without programming, epoch = calendar month and only each patient's most recent 6 months are kept.
  - `exclusion_audit(clips: pd.DataFrame, keep: pd.Series) -> pd.DataFrame` per patient: `stored_day, stored_night, kept_day, kept_night, flag_low_n (kept scheduled < 20), flag_ratio (kept day:night vs stored day:night differs > 2-fold)`.

`clips` DataFrame columns everywhere: `patient, clip_id, timestamp (local), trigger`.

- [ ] **Step 1: Write the failing tests**

```python
def test_dst_utc_conversion():                                   # Review Focus 4
    ts = pd.Series(pd.to_datetime(["2026-03-08 11:30:00"]))      # naive, treated as UTC
    local = to_local(ts, "America/New_York")
    assert local.iloc[0].hour == 7 and local.iloc[0].minute == 30   # EDT after the 2 am jump
    assert is_night(to_local(pd.Series(pd.to_datetime(["2026-03-08 10:30:00"])), "America/New_York")).iloc[0]

def test_night_boundaries():
    s = pd.Series(pd.to_datetime(["2026-01-01 06:59", "2026-01-01 07:00", "2026-01-01 18:59", "2026-01-01 19:00"]).tz_localize("America/New_York"))
    assert is_night(s).tolist() == [True, False, False, True]

def test_time_design_rule():
    # patient A: scheduled clips at 6 distinct hours, 6 day + 6 night → "day_night"
    # patient B: scheduled clips only at 00:00 and 12:00 → "slot"
    ...

def test_seizure_source_priority(): ...   # labels present → "labels"; only events → "event_log"; neither → "stored_clips"

def test_periictal_window():
    # seizure at 12:00: clips at 09:59 kept, 10:00 dropped, 17:59 dropped, 18:01 kept
    ...

def test_audit_flags():
    # 15 kept scheduled clips → flag_low_n True; stored 50/50 day/night, kept 40/10 → flag_ratio True
    ...

def test_no_programming_keeps_last_six_months(): ...
```

- [ ] **Step 2: Run and confirm failure.**
- [ ] **Step 3: Implement.** Window is `[t − before_h, t + after_h)` per seizure, per patient.
- [ ] **Step 4: Run tests** — PASS.
- [ ] **Step 5: Commit** — `feat: time of day, peri-ictal exclusion, epochs, audit`.

---

### Task 6: Spectral estimates

**Files:**
- Create: `src/rnsbursts/spectral.py`
- Test: `tests/test_spectral.py`

**Interfaces:**
- Consumes: masks from Task 4; `usable_range`.
- Produces:
  - `welch_psd(x: np.ndarray, mask: np.ndarray, fs: float, win_s: float = 2.0) -> tuple[np.ndarray, np.ndarray]`, averaging only windows with no masked sample.
  - `AperiodicFit(offset: float, exponent: float, knee: float | None)` with `.psd(freqs) -> np.ndarray`.
  - `fit_aperiodic(freqs, psd, frange: tuple[float, float], mode: Literal["fixed", "knee"] = "fixed") -> AperiodicFit` (specparam; peaks allowed so beta peaks do not bias the fit).
  - `morlet_power(x: np.ndarray, fs: float, freqs: np.ndarray, n_cycles: float = 7) -> np.ndarray` shape `(n_freqs, n_samples)` via `mne.time_frequency.tfr_array_morlet(..., output="power")`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("exponent", [1.0, 1.5, 2.0, 2.5])
def test_aperiodic_exponent_recovered(exponent):
    clip, _ = make_clip(np.random.default_rng(20), exponent=exponent, lowpass_hz=90, highpass_hz=4)
    f, p = welch_psd(clip.data[0], np.zeros(clip.data.shape[1], bool), 250)
    fit = fit_aperiodic(f, p, (6, 80))
    assert abs(fit.exponent - exponent) < 0.2

def test_exponent_unbiased_by_beta_peak():
    clip, _ = make_clip(np.random.default_rng(21), exponent=1.5,
                        bursts=[PlantedBurst(0, t, 10, 20, 10.0) for t in range(5, 85, 10)])
    f, p = welch_psd(clip.data[0], np.zeros(clip.data.shape[1], bool), 250)
    assert abs(fit_aperiodic(f, p, (6, 80)).exponent - 1.5) < 0.25

def test_welch_skips_masked_windows():
    # inject a 1e4 µV spike inside a masked span: PSD equals the PSD of the same clip without the spike, within 1%
    ...

def test_morlet_shape():
    p = morlet_power(np.random.default_rng(0).standard_normal(2500), 250, np.arange(13, 31))
    assert p.shape == (18, 2500)
```

- [ ] **Step 2: Run and confirm failure.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run tests** — PASS.
- [ ] **Step 5: Commit** — `feat: Welch, aperiodic fit, Morlet power`.

---

### Task 7: Burst detection and k calibration (validation gate)

**Files:**
- Create: `src/rnsbursts/bursts.py`, `src/rnsbursts/validate.py`
- Test: `tests/test_bursts.py`, `tests/test_validate.py`

**Interfaces:**
- Consumes: Tasks 2, 3, 4, 6.
- Produces:
  - `detect_bursts(power: np.ndarray, freqs: np.ndarray, ap_psd: np.ndarray, mask: np.ndarray, fs: float, band: tuple[float, float], k: float, min_cycles: float = 3, channel: str = "", band_name: str = "") -> list[Burst]`.
  - `calibrate_k(cfg: dict, seed: int = 0, n_clips_per_condition: int = 20) -> float`.
  - `run_acceptance(cfg: dict, k: float, seed: int = 0) -> pd.DataFrame` with one row per test: `test, value, threshold, passed`.

Detection algorithm (the signature does not determine it):
```
above = power > k * ap_psd[:, None]          # ap_psd evaluated at freqs
above[:, mask] = False                       # masked samples break bursts
labels = scipy.ndimage.label(above, structure=4-connectivity)
for each component:
    peak (f*, t*) = argmax of power / ap_psd inside the component
    keep if band[0] <= f* <= band[1]
    duration = time extent of the component at f* ± 1 Hz
    keep if duration >= min_cycles / f*
    record onset/offset (s), f*, peak relative amplitude
```

Calibration: for k on a grid from 2.0 to 20.0 in steps of 0.25, run `detect_bursts` on pure-1/f synthetic clips covering exponents {1.0, 1.5, 2.0, 2.5} × every low-pass in {60, 90, 120} × high-pass 4, for each band in that setting's `band_plan`; return the smallest k whose worst-case false rate across conditions and bands is ≤ `cfg["bursts"]["max_false_rate_per_s"]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_no_bursts_on_pure_noise_at_calibrated_k(cfg):
    k = calibrate_k(cfg, seed=0)
    assert 2.0 < k <= 20.0
    # fresh seed: false rate per band ≤ 0.05 per s
    ...

def test_recovery_at_2k(cfg):
    k = calibrate_k(cfg, seed=0)
    # 40 clips per exponent, each with 5 beta bursts of 4–8 cycles at amp_ratio = 2k:
    # detected rate / planted rate within [0.9, 1.1] for every exponent in {1.0, 1.5, 2.0, 2.5}
    ...

def test_onset_error(cfg):
    # matched bursts (overlap ≥ 50%): median |onset error| ≤ 0.050 s
    ...

def test_masked_span_breaks_burst():
    # a planted burst with its middle 0.5 s masked yields 0 or 2 detections, never one spanning the mask
    ...

def test_acceptance_report_all_pass(cfg):
    k = calibrate_k(cfg, seed=0)
    rep = run_acceptance(cfg, k, seed=1)
    assert set(rep.test) >= {"false_rate", "rate_recovery", "onset_error", "stim_coverage_125",
                             "stim_coverage_200", "coupling_gate", "bandwidth_rules"}
    assert rep.passed.all()
```

- [ ] **Step 2: Run and confirm failure.**
Alternative detectors for sensitivity analyses, selected by `cfg["bursts"]["method"]` in `{"aperiodic" (default), "percentile", "envelope"}`:
- `detect_bursts_percentile(power, freqs, mask, fs, band, pct: float = 95, min_cycles=3, ...) -> list[Burst]`: threshold = per-frequency percentile of the clip's own unmasked power.
- `detect_bursts_envelope(x, mask, fs, band, k: float, min_cycles=3, ...) -> list[Burst]`: band-pass (4th-order zero-phase Butterworth), Hilbert amplitude, threshold = k × median amplitude.
Add a test that each alternative returns `Burst` objects on a clip with planted bursts and returns at least one detection overlapping each planted burst of amp_ratio 10.

- [ ] **Step 3: Implement** `detect_bursts`, the two alternatives, `calibrate_k`, `run_acceptance` (it reuses the Task 3 and Task 4 checks for its gate rows and adds a sensitivity curve, recovery vs `amp_ratio` from k to 4k, saved as CSV but not pass/fail).
- [ ] **Step 4: Run tests** — PASS. If recovery fails at 2k, do not lower thresholds; report the failure with the sensitivity curve and stop for review.
- [ ] **Step 5: Commit** — `feat: burst detection, k calibration, acceptance harness`.

---

### Task 8: Feature table

**Files:**
- Create: `src/rnsbursts/features.py`
- Test: `tests/test_features.py`

**Interfaces:**
- Consumes: everything from Tasks 3–7; `Clip`.
- Produces:
  - `clip_features(clip: Clip, cfg: dict, k: float, segment: tuple[float, float] | None = None) -> tuple[pd.DataFrame, list[dict]]`: feature rows (one per channel × band in that channel's `band_plan`) and drop records (`patient, clip_id, channel, reason`). `segment` restricts analysis to a time window in seconds (used for pre-trigger summaries).
  - Columns: `patient, clip_id, timestamp, night, trigger, channel, location, lowpass_hz, highpass_hz, usable_s, band, burst_count, burst_rate_per_s, dur_mean_s, dur_median_s, amp_rel_mean, peak_freq_mean_hz, frac_time_in_burst, band_power, ap_exponent, ap_offset, rolloff_hz, rolloff_flag, qc_flags`.
  - `build_feature_table(source: ClipSource, cfg: dict, k: float, out_dir: Path) -> pd.DataFrame` writing `features.parquet`, `features.csv`, `exclusions.csv` and a run record.

- [ ] **Step 1: Write the failing tests**

```python
def test_rows_follow_band_plan(cfg):
    clip, _ = make_clip(rng, exponent=1.5, lowpass_hz=60)        # channels get beta + low_gamma_narrow
    df, drops = clip_features(clip, cfg, k=K_TEST)
    assert set(df.band) == {"beta", "low_gamma_narrow"}
    assert len(df) == clip.data.shape[0] * 2

def test_filters_read_per_channel(cfg):                              # Review Focus 5
    # channels 0–1 low-pass 120, channels 2–3 low-pass None: low_gamma rows only for channels 0–1
    ...

def test_unknown_lowpass_gets_rolloff_flag(cfg):
    # true 30 Hz filter labelled None → rolloff_flag True on every channel
    ...

def test_burst_rate_matches_count(cfg):
    df, _ = clip_features(clip, cfg, k=K_TEST)
    assert np.allclose(df.burst_rate_per_s, df.burst_count / df.usable_s)

def test_pre_trigger_segment(cfg):
    df, _ = clip_features(clip, cfg, k=K_TEST, segment=(0, 30))
    assert (df.usable_s <= 30).all()
```

- [ ] **Step 2: Run and confirm failure.**
- [ ] **Step 3: Implement.** `night` comes from `is_night(to_local(...))`; dropped channels appear only in drop records.
- [ ] **Step 4: Run tests** — PASS.
- [ ] **Step 5: Commit** — `feat: feature table`.

---

### Task 9: Statistics (R models, Python wrapper, fallbacks)

**Files:**
- Create: `src/rnsbursts/stats/models.R`, `src/rnsbursts/stats/run_models.py`
- Test: `tests/stats/test_run_models.py`

**Interfaces:**
- Consumes: feature table (Task 8), `time_design`, `tag_epochs`, `periictal_keep`.
- Produces:
  - `prepare_model_data(features: pd.DataFrame, keep: pd.Series, epochs: pd.DataFrame, design: dict[str, str]) -> pd.DataFrame` (scheduled clips, beta band, kept clips; adds `slot` where the patient's design is `"slot"`; drops patients with no rows and logs them).
  - `run_models(model_data: pd.DataFrame, out_dir: Path, cfg: dict) -> dict` returning `{"engine": "glmmTMB" | "statsmodels_fallback" | "permutation", "estimates": pd.DataFrame, "diagnostics": dict}`.
  - `permutation_day_night(model_data: pd.DataFrame, n_perm: int = 10000, seed: int = 0) -> dict` (sign-flip on per-patient mean log-rate differences).
  - `bh_adjust(p: pd.Series) -> pd.Series`.
  - `lopo_splits(df: pd.DataFrame) -> Iterator[tuple[np.ndarray, np.ndarray]]`: leave-one-patient-out train/test row indices; the only splitter any patient-level prediction may use.

`models.R` fits, reading a CSV path and writing JSON:
- Primary: `glmmTMB(burst_count ~ night + offset(log(usable_s)) + (1 | patient/channel), family = nbinom2)`; add `location * night` when more than one known location level exists; add `epoch` when any patient has more than one epoch; replace `night` by `slot` for slot-design patients (fit separately and report as such).
- Poisson comparison: same formula, `family = poisson`; report both AICs and the DHARMa dispersion test p-value.
- Secondary: `dur_mean_s ~ ...` with `Gamma(link = "log")`; `ap_exponent ~ ...` Gaussian LMM.
- Output: estimate, SE, 95% CI and p per term, rate ratio for `night`.

Engine choice in `run_models`: fewer than `cfg["stats"]["min_patients_mixed"]` (6) patients → `permutation`; else `Rscript` available → `glmmTMB`; else `statsmodels` `PoissonBayesMixedGLM` with the same fixed effects and patient random effect, `engine = "statsmodels_fallback"`, recorded in the run record.

- [ ] **Step 1: Write the failing tests**

```python
def test_recovers_known_night_effect(tmp_path, cfg):
    # simulate counts: 10 patients × 4 channels × 80 clips, NB with theta = 3, true night rate ratio 1.5
    res = run_models(sim, tmp_path, cfg)
    rr = res["estimates"].query("term == 'night'").rate_ratio.item()
    assert 1.3 < rr < 1.7 and res["engine"] == "glmmTMB"

def test_permutation_for_few_patients(tmp_path, cfg):
    res = run_models(sim.query("patient in ['P0','P1','P2']"), tmp_path, cfg)
    assert res["engine"] == "permutation"

def test_patient_without_rows_dropped(cfg):                             # Review Focus 3
    md = prepare_model_data(features_with_one_fully_excluded_patient, keep, epochs, design)
    assert "P9" not in set(md.patient)

def test_fallback_when_no_r(tmp_path, cfg, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    assert run_models(sim, tmp_path, cfg)["engine"] == "statsmodels_fallback"

def test_bh():
    assert np.allclose(bh_adjust(pd.Series([0.01, 0.04, 0.03])), [0.03, 0.04, 0.04])

def test_lopo_never_shares_patients():
    for tr, te in lopo_splits(sim):
        assert set(sim.patient.iloc[tr]).isdisjoint(set(sim.patient.iloc[te]))
        assert sim.patient.iloc[te].nunique() == 1
```

- [ ] **Step 2: Run and confirm failure.**
- [ ] **Step 3: Implement.** Mark the R test `@pytest.mark.skipif(shutil.which("Rscript") is None)`.
- [ ] **Step 4: Run tests** — PASS.
- [ ] **Step 5: Commit** — `feat: statistical models with fallbacks`.

---

### Task 10: Gated coupling module

**Files:**
- Create: `src/rnsbursts/coupling.py`
- Test: `tests/test_coupling.py`

**Interfaces:**
- Consumes: `coupling_allowed` (Task 3), masks (Task 4).
- Produces:
  - `local_pac(x: np.ndarray, mask: np.ndarray, fs: float, mode: str, n_surrogates: int = 200, seed: int = 0) -> dict` with `mode, phase_band, amp_band, mi, p_surrogate`. Bands: `chan_80_100` → phase 5–25 Hz, amplitude 80–100 Hz; `beta_lowgamma` → phase 13–30 Hz, amplitude 30 Hz to `f_high`. `off` → returns `{"mode": "off"}` without computing.
  - `cross_pac(x_phase, x_amp, mask, fs, mode, ...) -> dict` (both directions are two calls).
  - `coupling_table(source: ClipSource, cfg: dict, out_dir: Path) -> pd.DataFrame` (scheduled clips only; cross-lead pairs only when both locations are known).
  Uses `pactools.Comodulogram(fs=..., method="duprelatour", ...)` on the longest unmasked segment ≥ 30 s; surrogates by circular time shifts of the amplitude signal.

- [ ] **Step 1: Write the failing tests**

```python
def test_detects_planted_coupling():
    # synthetic: 15 Hz phase modulating 40 Hz amplitude, lowpass 90 → mode beta_lowgamma, p_surrogate < 0.05

def test_no_coupling_on_noise():
    # pure 1/f: p_surrogate > 0.05 in at least 19 of 20 seeds

def test_gate_respected():
    # low-pass None → coupling_table rows all have mode "off" and no MI column values
```

- [ ] **Step 2–5:** run (fail) → implement → run (pass) → commit `feat: gated PAC module`.

---

### Task 11: Descriptive summaries and figures

**Files:**
- Create: `src/rnsbursts/descriptive.py`, `src/rnsbursts/figures.py`
- Test: `tests/test_descriptive.py`, `tests/test_figures.py`

**Interfaces:**
- Consumes: `clip_features(..., segment=(0, 30))`, model outputs, coupling table.
- Produces:
  - `pretrigger_summary(source: ClipSource, cfg: dict, k: float) -> pd.DataFrame`: non-scheduled clips, per patient × trigger × band: n clips, median and IQR of burst rate, duration, amplitude, ap_exponent. No exclusion, no p-values (the frame has no `p` column).
  - Figures, each `-> Path` to a PNG in `out_dir`: `fig_rate_by_hour(features)` (all clips, coloured by trigger, title includes "descriptive"), `fig_night_forest(estimates)`, `fig_example_clip(clip, bursts)`, `fig_ap_exponent(features)`, `fig_comodulograms(coupling)`. Axis labels carry units (Hz, bursts/s, s). No patient keys in figures; patients appear as P01, P02… in a fixed order.

- [ ] **Step 1: Write the failing tests** — summary has no `p` column and one row per patient × trigger × band; each figure function writes a non-empty PNG; no figure's text contains any original patient key (render, read the SVG text, assert absent).
- [ ] **Step 2–5:** fail → implement → pass → commit `feat: descriptive summaries and figures`.

---

### Task 12: CLI, end-to-end run, offline environment

**Files:**
- Create: `src/rnsbursts/cli.py`, `environment.lock.yml`, `scripts/build_offline_bundle.sh`, `README.md`
- Modify: `pyproject.toml` (console script `rnsbursts`)
- Test: `tests/test_cli_e2e.py`

**Interfaces:**
- Consumes: all earlier tasks.
- Produces: commands
  - `rnsbursts calibrate --config C` → writes k into a copy of the config (`config/calibrated.yaml`) with its calibration report.
  - `rnsbursts validate --config C` → acceptance report; exit code 1 if any row fails.
  - `rnsbursts run --config C --source synthetic|<adapter> --out DIR [--sensitivity]` → refuses to run on a non-synthetic source unless `validate` passed with the same `k` and config hash (checks `DIR/validation.json`).

- [ ] **Step 1: Write the failing test** — end to end on `SyntheticSource(8, 60, seed=3)` with a planted night effect (rate ratio 1.5): `calibrate`, `validate`, `run` all exit 0; outputs exist (`features.parquet`, `exclusions.csv`, `audit.csv`, `models.json`, `pretrigger.csv`, figures, run records); the night rate ratio's 95% CI contains 1.5; `--sensitivity` adds `models_sensitivity.json` using the 1 h / 1 h window; `run` on a non-synthetic adapter stub without `validation.json` exits non-zero.
- [ ] **Step 2: Run and confirm failure.**
- [ ] **Step 3: Implement** the CLI. `build_offline_bundle.sh` runs `conda-lock` for linux-64, then `conda pack` (or downloads all packages into a local channel) so the RNI workstation can install with no network. README covers install (online and offline), the three commands, and where outputs go.
- [ ] **Step 4: Run tests** — full suite `pytest -q` passes; `rnsbursts validate` exits 0.
- [ ] **Step 5: Commit** — `feat: CLI, end-to-end run, offline environment`; write `_version.py` as `0.1.0`.

---

## Not in this plan (waits on the owner's open items)

- The RNI loader adapter: written once a de-identified sample export is available; it implements `ClipSource` and must pass `tests/io/test_adapter_contract.py` (add that contract test alongside the adapter).

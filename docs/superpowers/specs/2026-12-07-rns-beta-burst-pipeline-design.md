# RNS beta-burst pipeline: design

Date: 2026-12-07
Owner: Jack Renton (WVU RNI, spring 2027, Chan Lab)

## 1. Intent and why

Build an analysis pipeline that extracts beta (and, where the recording allows, low-gamma) burst features from chronic NeuroPace RNS recordings, for the Chan Lab at the WVU Rockefeller Neuroscience Institute.

Why:
- The Chan Lab's neuromodulation work lists closed-loop RNS optimization using spectral biomarkers. Burst features (rate, duration, amplitude, timing) are candidate biomarkers that RNS records cleanly.
- Dr. Chan's published biomarkers (phase-amplitude coupling with 80–100 Hz amplitude, Young et al. 2024; delta–beta inter-regional coupling, Chan et al. 2025) sit at the edges of RNS bandwidth. Beta is the one band of his work that RNS captures fully, so a beta-first pipeline gives him something new that his data can support.
- The same burst machinery is the core of a later Layer 7 (Precision Neuroscience) project on beta/gamma predictive dynamics. Code written here must not assume 4 channels.
- It is the owner's pilot for that pitch: a working, validated pipeline with a real result is the credibility needed for a Layer 7 data request.

Success: the pipeline runs end to end on the RNI's RNS clips, on an RNI workstation, and produces a feature table and day/night burst statistics that Dr. Chan considers trustworthy, with every number traceable to a config and a code version.

## 2. Goals, non-goals, anti-goals

Goals
1. Load RNS clips and their metadata (trigger type, timestamp, per-patient filter settings, lead/channel map).
2. Quality-control each clip: saturation, stimulation artifact, peri-ictal exclusion.
3. Remove the aperiodic (1/f) background and detect beta bursts against it; detect low-gamma bursts only within the usable bandwidth.
4. Produce one tidy feature row per clip × channel.
5. Fit the statistical models in section 5.7 and produce figures.
6. Optional coupling module using Dr. Chan's PAC method, enabled per patient only where bandwidth allows.
7. A synthetic-data test harness that proves the detector before it touches patient data.

Non-goals
- Seizure detection or forecasting.
- Anything that runs on, or reprograms, the device. This is offline analysis only.
- The Layer 7 spatial module (mm-scale beta/gamma maps). Later project; this one only keeps the core channel-count agnostic.
- Designing or running a cognitive task protocol.

Anti-goals (would make this a failure even if it runs)
- Reporting gamma or coupling differences that are produced by different filter settings across patients rather than by the brain.
- Any train/test or cross-validation split that lets one patient's data appear on both sides.
- Patient data or identifiers leaving RNI systems, or appearing in the code repository.
- Results that cannot be regenerated from a saved config plus code version.

## 3. Constraints

Recording (NeuroPace RNS System; BRAIN Initiative device sheet and published studies):
- 4 differential (bipolar) channels, 2 electrodes per amplifier; up to 2 leads, 4 contacts each.
- 250 samples/s.
- Low-pass filter, −3 dB at 30, 60, 90 or 120 Hz (default 90). High-pass, −3 dB at 4, 8 or 12 Hz (default 4).
- Stored clips are typically 90 s (about 30 s before and 60 s after the trigger). Triggers include scheduled storage, detections (e.g. long episodes), saturation and patient magnet swipes.
- Fixed bipolar montage: no common-average re-reference is possible (Dr. Chan's inpatient pipeline uses common average; this one cannot).
- Stimulation: thalamic RNS in a Chan co-authored series started at 125 Hz, 200–5000 ms bursts. 125 Hz is the Nyquist frequency at 250 Hz, so stimulation shows as large broadband artifact and must be masked.

Unknowns the pipeline must tolerate (owner could not confirm):
- Per-patient low-pass and high-pass settings.
- Lead locations (thalamic, hippocampal, cortical).
- Export file format from the RNI.
- Whether clinician seizure labels exist.

Data governance:
- Development and testing use synthetic data (and optionally public data). Patient clips are processed only on RNI systems under Dr. Chan's IRB protocol. No identifiers in code, configs committed to the repository, logs or figures.
- Must run offline on a standard workstation (no cloud, no GPU).

Conventions to match Dr. Chan's published work (Young et al. 2024), so results compare:
- Morlet wavelet power, width 7, 1 Hz steps.
- Day 07:00–19:00 versus night 19:00–07:00.
- Peri-ictal exclusion: 2 h before to 6 h after a seizure.
- Coupling via pactools, method "duprelatour" comodulogram.

Timing (owner): no fixed deadline. The first meeting with Dr. Chan is some time after December 15, 2026, date not set. Build the pipeline as one piece; there is no early-delivery subset. The natural order still holds: the detector must pass validation (5.9) before any patient clip is processed.

Statistics preference (owner): lead with the method best suited to the data's shape, and state its assumptions and the alternatives with theirs.

## 4. Approaches considered

A. Beta-burst core plus a bandwidth-gated coupling module. **Chosen by the owner.** Robust to unknown filter settings, gives Dr. Chan a new RNS-native biomarker, and builds the burst tools the Layer 7 project needs. Costs more code up front.

B. Port Dr. Chan's inpatient pipeline (power + full PAC comodulogram) unchanged, add bursts later. Immediately comparable to his papers, but at default RNS filters his 80–100 Hz amplitude band is attenuated and delta is removed, so null results could be filter artifacts.

C. Band power only. Fastest and simplest to trust, but least new to Dr. Chan and no bridge to Layer 7.

## 5. The design (decided)

### 5.1 Data flow

```
RNS export ──> loader (adapter) ──> clip QC ──> aperiodic fit ──> burst detection ──> feature table ──> statistics + figures
                                        │                                   │
                                        └── exclusion log                   └── coupling module (only where bandwidth allows)
```

Every stage reads one config file (YAML) and writes its outputs plus a run record (config hash, code version, package versions, timestamp).

### 5.2 Loader

- An adapter interface: given a source, yield clips as arrays `(n_channels, n_samples)` with metadata: patient key (pseudonymous), clip timestamp, trigger type, sampling rate, per-channel low-pass and high-pass settings, channel labels and lead locations where known.
- First adapter: whatever format the RNI provides (to be written once a sample export is seen).
- A synthetic adapter for tests (5.9).
- Missing filter settings are an explicit `unknown`, never a guessed default. Downstream, `unknown` is treated as the default 90 Hz low-pass and 4 Hz high-pass (the conservative case) and flagged in outputs.

### 5.3 Clip quality control

Each rejection or mask is recorded in an exclusion log with its reason.
- Saturation: samples at the amplifier rail; mask with a margin.
- Stimulation artifact: mask stimulation periods plus a margin. Detection method is left to the builder (section 6), but must be validated on synthetic stimulation bursts.
- Peri-ictal exclusion: drop clips from 2 h before to 6 h after a seizure. Seizure times come from clinician labels if they exist; otherwise from the device event log (long-episode timestamps) if the export includes it; otherwise from the timestamps of stored long-episode clips, which undercount events (Claude's call; the source used is flagged in outputs as `labels`, `event_log` or `stored_clips`).
- Exclusion audit (Claude's call): report clips kept per patient, split by day and night. A patient keeping fewer than 20 scheduled clips, or whose day:night kept ratio differs from the day:night stored ratio by more than 2-fold, is flagged. The primary model is then rerun with exclusion shortened to 1 h before and 1 h after as a sensitivity analysis, and both results are reported.
- Trigger type: scheduled clips form the primary (baseline) analysis set. Detection-, saturation- and magnet-triggered clips are kept in the feature table but analyzed separately, because they are biased toward seizure-related activity (Claude's call). That separate analysis is descriptive only: the same features, computed on the pre-trigger segment (first 30 s) of each clip, summarized per patient and trigger type, with no peri-ictal exclusion and no inferential model.
- Programming epochs (Claude's call): if the export includes the device programming history, each clip is tagged with its programming epoch and stimulation settings, and epoch enters the models in 5.7 as a fixed effect. Without that history, clips are tagged by calendar month and the per-patient analysis window is the most recent 6 months, flagged as `settings_unknown`.
- Minimum usable length after masking: 30 s per channel (Claude's call; configurable).

**Amendments (amended 2026-12-08 after build):**
- Seizure source is chosen **per patient**, not globally: a patient absent from the clinician labels (no row) uses the event log; a patient absent from the event log (no row of any kind) uses its stored long-episode clips. `audit.csv` records `seizure_source` per patient and `flag_no_seizures` (a patient with stored long-episode clips but zero seizure times from its source); the run warns (count only) when any patient is so flagged.
- Timestamps: clip and side-table times must be timezone-aware. A non-synthetic source with naive (zone-less) times is refused unless the adapter declares `naive_timestamp_tz`; its naive times are then localised to that zone (never assumed UTC). Ambiguous fall-back times are read as standard time; nonexistent spring-forward times shift forward. The synthetic source is exempt.
- The exclusion log (`exclusions.csv`) holds channel QC drops (`too_short`, `flat_signal`, `no_band`, ...) and, per scheduled clip, `periictal`, `outside_epoch_window` and, per clip x channel, `rolloff_flag` drops; `exclusions_sensitivity.csv` holds the same for the 1 h / 1 h window.
- The 1 h / 1 h sensitivity rerun runs by default (`--no-sensitivity` turns it off).
- The QC flag for unknown filter settings is `filters_unknown`; `settings_unknown` is reserved for unknown programming epochs.

### 5.4 Usable bandwidth

Per channel: `f_low = high-pass cutoff + 2 Hz`; `f_high = low-pass cutoff − 10 Hz`, capped at 115 Hz (Claude's call; configurable). All analyses stay inside `[f_low, f_high]`. With defaults this gives about 6–80 Hz.

Rules for settings that squeeze or hide the bands (Claude's call):
- Beta is analyzed on the overlap of 13–30 Hz with `[f_low, f_high]`. If that overlap is narrower than 10 Hz (for example a 30 Hz low-pass; a 12 Hz high-pass still leaves 14–30 Hz and is kept), the channel is dropped from beta models and listed in the exclusion log.
- Low gamma runs only when the low-pass setting is known and at least 90 Hz. A known 60 Hz setting gives 30–50 Hz, which is reported as a separate band and never pooled with wider gamma.
- Unknown settings: beta runs (with the default 4 Hz high-pass assumed); gamma and coupling do not run. Each channel's empirical spectral roll-off is also estimated (the frequency where the spectrum falls 3 dB below its aperiodic fit's extrapolation). A channel whose roll-off sits below 45 Hz is flagged as a likely low-pass of 60 Hz or lower, and its upper beta is checked against it.

### 5.5 Aperiodic fit and burst detection

- Spectrum per clip × channel: Welch, 2 s Hann windows, 50% overlap, over usable samples only.
- Aperiodic fit: specparam, `fixed` mode (no knee) over `[f_low, f_high]` (Claude's call; `knee` mode configurable). Report the aperiodic exponent and offset as features in their own right.
- Time-frequency power: Morlet wavelets, width 7, 1 Hz steps (Dr. Chan's convention).
- Burst: a contiguous time-frequency region where power exceeds $k$ times the aperiodic fit at that frequency,
$$
P(t,f) > k\,\hat{P}_{\text{ap}}(f),
$$
  lasting at least 3 cycles of its peak frequency. Peak frequency must lie in the band.
- Choosing $k$ (Claude's call): wavelet power of pure 1/f noise is roughly exponentially distributed about the background, so a low $k$ yields many false bursts. $k$ is not hand-set: it is calibrated once on synthetic pure 1/f clips (5.9) as the smallest value giving at most 0.05 false bursts per second per band, with the 3-cycle minimum, and then frozen in the config for all patient analyses. Expect a value well above 2; the calibrated value is reported.
- Bands: beta 13–30 Hz, and low gamma as allowed by 5.4.
- Assumptions: the background is stationary within a clip; the threshold is set without reference to condition labels (day/night, outcome).
- Alternatives (configurable, for sensitivity analyses): a per-channel percentile threshold on raw power (Lundqvist-style; vulnerable to aperiodic shifts masquerading as burst changes); amplitude-envelope thresholding of band-passed signal (simpler, lower frequency resolution).

**Amendments (amended 2026-12-08 after build):**
- $k$ is calibrated **per band** (`bursts.k = {beta, low_gamma, low_gamma_narrow}`) over 4 exponents (1.0, 1.5, 2.0, 2.5) x low-pass {60, 90, 120} x high-pass {4, 8, 12}, 20 clips per condition by default, k grid 2.0-20.0 in 0.25 steps: per band, the smallest k whose worst-case false rate over that band's conditions is at most 0.05/s. Build value: beta 5.5, low_gamma 6.0, low_gamma_narrow 5.25. The calibrated config records `bursts.k_calibration_clips`.
- The pass/fail recovery criterion "within ±10% at amplitude >= 2k" is replaced by the **detection floor A90**: the smallest planted amplitude, in multiples of k_beta on the grid 1.0-4.0 (step 0.5), at which every exponent has sensitivity (matched / planted) >= 0.90 and a false-corrected rate ratio within 10% of 1. Acceptance requires A90 <= 4 x k_beta; A90 is reported with every result as the pipeline's stated sensitivity floor (build: 3.5 x k_beta).
- The false-corrected ratio is **paired**: each recovery clip has a burst-free twin with bit-identical background noise; ratio = (detections on the clip - detections on its twin) / planted.
- A planted burst's reference onset and offset are its Hann **half-amplitude** points (start + T/4, start + 3T/4); a detection matches when it overlaps >= 50% of that span with its peak in beta and within ±3 Hz of the planted frequency (one-to-one).
- Channels whose estimated spectral roll-off flags a hidden low-pass (`rolloff_flag`, unknown low-pass and roll-off below 45 Hz, measured against a reference refit over (f_low, 25 Hz)) are **excluded from the primary model** and logged, because their aperiodic fit and threshold are unreliable.
- The percentile and envelope detectors are sensitivity analyses only: they are not calibrated or validated, and run only on top of a passing aperiodic validation (5.9). Every output records `detector_method`.

### 5.6 Feature table

One row per clip × channel × band. Columns at minimum: patient key, clip id, timestamp, day/night, trigger type, channel label, lead location (or unknown), low-pass and high-pass settings (or unknown), usable seconds, band, burst count, burst rate (per s), mean and median burst duration, mean peak amplitude relative to aperiodic fit, mean peak frequency, fraction of time in burst, band power, aperiodic exponent, aperiodic offset, QC flags. Saved as Parquet plus CSV.

**Amendments (amended 2026-12-08 after build):** the feature table also records `band_lo_hz`, `band_hi_hz` (the band edges after bandwidth rules), `detector_method` and the QC flags `filters_unknown`, `rolloff_below_<f>`. `amp_rel_mean` is a power ratio (mean burst peak power over the aperiodic fit), see `docs/data-dictionary.md`.

### 5.7 Statistics

Primary model: burst counts per clip × channel, beta band, scheduled clips only:
$$
y_{cpk} \sim \text{NegBin}(\mu_{cpk}, \theta), \qquad
\log \mu_{cpk} = \log T_{k} + \beta_0 + \beta_1\,\text{night}_k + u_p + v_{c(p)},
$$
with usable seconds $T_k$ as an offset and random intercepts for patient $p$ and channel within patient $c(p)$. Fit with R `glmmTMB`.
- Time of day (Claude's call): before fitting, check scheduled-clip timestamps per patient. If they cover at least 4 distinct clock hours with at least 5 clips in both day and night, use the day/night indicator. If scheduled storage happens at fixed times, replace it with storage slot as a categorical term and say so. The hour-of-day figure (5.11) is drawn from all clips, coloured by trigger type, and labelled descriptive.
- Lead location (Claude's call): where locations are known, location (thalamic, hippocampal, other cortical, unknown) enters as a fixed effect with a location × night interaction, and per-location estimates are reported. The pooled night effect is the headline only if the interaction is not significant.
- Programming epoch enters as a fixed effect where known (5.3).
- Assumptions: counts conditionally independent across clips given patient and channel; log-linear rate; overdispersion captured by $\theta$.
- Alternatives: Poisson GLMM if overdispersion is negligible (check dispersion and compare by AIC); a patient-level permutation test on per-patient day−night differences if there are too few patients for random-effect variances (fewer than about 6).
- Secondary: the same model for duration (Gamma GLMM, log link) and for the aperiodic exponent (Gaussian LMM).
- Multiple comparisons across bands and features: Benjamini–Hochberg.
- Any patient-level prediction (e.g. responder status, or depression scores if the lab supplies them) uses leave-one-patient-out cross-validation only.

**Amendments (amended 2026-12-08 after build):**
- Family rule: every count model (primary, and the slot model) is fitted as NB and as Poisson GLMM. Poisson is used when the NB fit failed; or the NB Hessian is not positive definite **and** the Poisson DHARMa dispersion test gives p >= 0.05 (otherwise NB is kept with a warning); or NB theta > 1000; or AIC_Poisson <= AIC_NB + 2. Otherwise NB. The choice and reason are recorded (`family_choice`). The DHARMa dispersion test is computed from unconditional simulations (DHARMa 0.5.1 x glmmTMB 1.1.8) and is conservative.
- Headline rule: the night model is fitted with and without the location x night interaction; if there is no interaction term or its likelihood-ratio test gives p >= 0.05 the headline is the pooled night effect (night + location main effect), else per-location estimates.
- Only known programming epochs enter as fixed effects; calendar-month fallbacks only define the 6-month window.
- Without R the fallback is a statsmodels **GEE** (NB2 variance, offset log usable seconds, patient clusters, exchangeable correlation, bias-reduced robust SEs), replacing `PoissonBayesMixedGLM`. It is population-averaged, not conditional; every output records `engine: statsmodels_fallback`, and the interaction test is a robust Wald test.
- Attenuation: night effects are ratios of detected bursts, pulled towards 1 by the constant false-burst floor and sub-A90 sensitivity. They are conservative only if the burst amplitude distribution and the false floor are the same by day and by night; `daynight_summary.csv` (per patient day/night quantiles of `amp_rel_mean` and the aperiodic exponent, descriptive) is the check.

### 5.8 Coupling module (gated)

- Enabled per channel only when the low-pass setting is 120 Hz and known: then Dr. Chan's 5–25 Hz phase / 80–100 Hz amplitude band is in range.
- Otherwise restricted to beta phase (13–30 Hz) with low-gamma amplitude up to $f_{\text{high}}$, and the output says which mode ran.
- Method: pactools `Comodulogram`, method "duprelatour", as in Young et al. 2024. Significance against time-shifted surrogates.
- Between channels on different leads (Chan et al. 2025 style), both directions, only when lead locations are known.
- Never compare coupling between patients with different filter settings in one model without the setting as a covariate.

**Amendments (amended 2026-12-08 after build):**
- The comodulogram grid is clipped to each channel's usable range: phase rows below `f_low` and amplitude rows above `f_high` are dropped (a cross pair uses the larger `f_low` and smaller `f_high` of its channels); fewer than 2 phase rows gates the channel or pair off with `gate_reason`. `coupling.csv` records `highpass_hz`, `f_low`, `f_high` and, for each row, the phase and amplitude channels' own low-pass and high-pass.
- Only clips of the analysis set (after peri-ictal exclusion and the epoch window) are analysed, and of those at most `coupling.max_clips_per_patient` (20) scheduled clips per patient, evenly spaced in time (deterministic); estimates rest on that subsample.
- The summary statistic is the mean of the comodulogram over the grid, with a circular-shift surrogate p-value per row. Cross-lead is approximated by "different known location" (ChannelInfo has no lead id).
- The mean local comodulogram per (mode, low-pass) is saved to `coupling_comod.npz` and drawn faceted by (mode, low-pass) (`figures/comodulograms`); the per-patient MI distribution is `figures/coupling_mi_distribution`.

### 5.9 Validation harness (built and passed before patient data)

Synthetic clips: 1/f background (exponents 1.0–2.5), planted beta and low-gamma bursts of known time, duration, frequency and amplitude, passed through RNS-like filters (each low-pass and high-pass setting) at 250 Hz, plus synthetic stimulation artifact at 125 Hz and at 200 Hz (which aliases to 50 Hz, inside low gamma).
"Burst amplitude" means the planted oscillation's band power relative to the background's band power at the same frequencies.
Acceptance (Claude's call; configurable):
- Calibrate $k$ first (5.5), on pure 1/f clips only.
- With $k$ frozen: burst-rate recovery within ±10% across aperiodic exponents for planted bursts of at least 3 cycles whose amplitude is at least $2k$ times background. Recovery at lower amplitudes is reported as a sensitivity curve, not a pass/fail.
- Planted onset times recovered within 50 ms median error.
- No more than 0.05 false bursts per second on pure 1/f background.
- Stimulation masks cover at least 95% of planted artifact samples.
- The gating logic disables 80–100 Hz coupling for every low-pass setting below 120 Hz.

**Amendments (amended 2026-12-08 after build):** the acceptance actually enforced (`rnsbursts validate`, all rows must pass):
- `false_rate`: fresh pure 1/f clips (own RNG stream, never calibration clips) over the calibration grid at each band's k; fails if any condition x band count is significantly above 0.05/s x valid seconds (one-sided exact Poisson, p < 0.05, no multiplicity correction).
- `detection_floor`: A90 <= 4 x k_beta (5.5 amendments); recovery clips at low-pass 90 / high-pass 4, five beta bursts (15-25 Hz, 4-8 cycles), 40 clips per exponent.
- `onset_error`: at A90, max over exponents of the median |onset error| <= 50 ms.
- `stim_coverage_125`, `stim_coverage_200`: >= 95% of planted 400 µV stimulation samples masked.
- `coupling_gate`, `bandwidth_rules`: 80-100 Hz coupling off below 120 Hz low-pass; usable range and band plan equal to the re-derived rules for every setting.
- Low-gamma recovery and onset are **not** validated (only beta bursts are planted); runs record `gamma_validated: false`.

The gate before patient data (`rnsbursts run` on a non-synthetic source) requires `validation.json` with every row passed, A90 and timestamp recorded, the same k, the same config hash with `bursts.method` normalised to aperiodic, the same **code hash** (sha256 over the package's Python files and `models.R`), and sample sizes at least the effective minimums (config `validation.min_calibration_clips` / `min_recovery_clips`, never below the code floors 20 / 40; the calibration's `k_calibration_clips` likewise). Validation is defined for `bursts.method: aperiodic` only; another method is marked not passed. `--out` must lie outside the code's git work tree. There is no override.

### 5.10 Stack

Python 3.11: numpy, scipy, pandas, pyarrow, MNE-Python (filters and Morlet time-frequency), specparam, pactools, matplotlib. R: glmmTMB, DHARMa (residual checks). Config in YAML; tests with pytest. Code in a git repository with no data in it.

Deployment (Claude's call, pending the RNI workstation details in section 7): ship a locked conda environment (environment file plus an explicit lock) that can be installed offline from a prepared package archive, with R and its packages inside the same environment. The run record takes the code version from a version file written at release, so it does not depend on git being installed on the workstation. If R cannot be installed, the fallback is Python `statsmodels` (Poisson GLMM via `PoissonBayesMixedGLM`), which loses the negative binomial term, and the run record says so.

**Amendments (amended 2026-12-08 after build):** the statsmodels fallback is a GEE (5.7 amendments), not `PoissonBayesMixedGLM`. Every run record also carries the code hash. The offline bundle (`scripts/build_offline_bundle.sh`: conda-lock, conda-pack) has only been syntax-checked; the conda lock must be generated on a connected conda machine. R exchange files are written under the run's output directory, not the system temp dir.

### 5.11 Outputs

- Feature table (5.6) and exclusion log.
- Model summaries with estimates, 95% CIs and diagnostics.
- Figures: per-patient burst rate by hour of day; day/night effect forest plot; example clips with detected bursts overlaid; aperiodic exponent distributions; coupling comodulograms where run.
- Run record per execution.

**Amendments (amended 2026-12-08 after build):** outputs of `rnsbursts run` also include `exclusions_sensitivity.csv`, `audit.csv` (with per-patient `seizure_source`), `daynight_summary.csv` (descriptive day/night `amp_rel_mean` and aperiodic exponent), `coupling_comod.npz` (mean comodulogram per mode and low-pass), `pretrigger.csv`, and the figures `rate_by_hour`, `night_forest` (its title names engine, headline rule and detector), `example_clip_most_beta_bursts`, `ap_exponent`, `comodulograms` and `coupling_mi_distribution`. Pipeline outputs are git-ignored, and a non-synthetic run refuses an output directory inside the code's git work tree.

## 6. Left to the builder

- Loader internals once the RNI export format is known.
- Stimulation-artifact detection algorithm (must pass 5.9).
- Package layout, CLI versus notebook entry points, plotting style.
- Performance tuning.

## 7. Open items (owner)

- Per-patient filter settings and lead locations: the pipeline handles unknowns, but answers would widen what can be tested.
- RNI export format and a de-identified sample clip, to write the first adapter. In particular: does the export include the device event log and the programming history, or only stored clips?
- Whether clinician seizure labels exist (else the fallbacks in 5.3 are used).
- Scheduled-storage times per patient (the pipeline detects them, but knowing in advance sets expectations for the day/night design).
- Approximate numbers of patients and clips.
- The RNI workstation: operating system, whether R is installed, whether packages can be installed or must be installed offline, whether git is available.
- Confirm the work is covered by Dr. Chan's IRB protocol before patient clips are processed.

## 8. Known limitations / owner findings (amended 2026-12-08 after build)

Findings from the build that the owner should weigh before or while analysing patient data:

1. **Stimulation masking and interictal spikes.** The first stimulation detector flagged isolated large sharp transients, so interictal spikes could be masked as artifact, whereas Dr. Chan's PAC work intentionally kept IEDs. The detector was changed to require a repeated pulse train (an isolated transient or a slow high-amplitude wave is not masked), but a rapid run of repeated spikes could still be, and IEDs are not handled separately. Whether IEDs should be excluded or kept needs a decision on real data.
2. **Stimulation detection floor** ≈ 100 µV for 200 Hz at exponent 1.0 (≈ 80 µV at 125 Hz); real artifacts are usually far larger. Short (< 5 sampled events) or low-rate stimulation bursts go undetected.
3. **Filter-skirt exponent bias.** The device filters' skirts lie inside the usable range; the aperiodic exponent is biased by ≈ +0.06 at low-pass 90 / high-pass 4 (fit 6-80 Hz), small and consistent across exponents, but setting-dependent.
4. **A90 at the tolerance edge.** A90 = 3.5 x k_beta, with the paired ratio at exponent 2.0 exactly 0.900; the floor rests on few bursts at that cell.
5. **Low-gamma not validated.** Recovery and onset accuracy are validated for beta only; low-gamma results carry no validated sensitivity floor (`gamma_validated: false`).
6. **Roll-off-flagged channels** (unknown low-pass that looks like 60 Hz or lower) are excluded from the primary model and listed in `exclusions.csv`.
7. **Coupling cost and subsampling.** At defaults coupling takes ≈ 2 h per patient (20 clips, 200 surrogates), so estimates rest on a per-patient subsample of at most 20 clips.
8. **Attenuated night effects.** Detected-rate ratios are pulled towards 1 by the false-burst floor and sub-A90 sensitivity (e2e: planted 1.5, detected ≈ 1.34). They are conservative only if burst amplitudes and the false floor are the same by day and night; check `daynight_summary.csv`.
9. **Weak dispersion test.** The DHARMa dispersion test here uses unconditional simulations and is conservative; mild overdispersion can pass it.
10. **Offline bundle untested.** The conda-lock / conda-pack path was only syntax-checked; dry-run it on a spare linux-64 machine.
11. **Test runtime.** The full suite takes ≈ 25 min; the end-to-end test alone ≈ 10 min.
12. **Code hash strictness.** Any edit to the package (docstrings included) changes the code hash and forces revalidation (≈ 25 min) before patient data.

## Sources

- NeuroPace RNS device sheet (NIH BRAIN Initiative): https://www.braininitiative.nih.gov/sites/default/files/documents/ppp_rns_device_info_508c.pdf
- Young, Chan et al. 2024, Epilepsy & Behavior: https://doi.org/10.1016/j.yebeh.2024.109659
- Chan et al. 2025, Epilepsy & Behavior: https://doi.org/10.1016/j.yebeh.2025.110728
- Subramaniam, Chan et al. 2026, Epilepsia: https://doi.org/10.1002/epi.70052
- Chan Lab research page: https://chanlab26.github.io/website/research.html

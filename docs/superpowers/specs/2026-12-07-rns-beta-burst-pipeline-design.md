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

### 5.6 Feature table

One row per clip × channel × band. Columns at minimum: patient key, clip id, timestamp, day/night, trigger type, channel label, lead location (or unknown), low-pass and high-pass settings (or unknown), usable seconds, band, burst count, burst rate (per s), mean and median burst duration, mean peak amplitude relative to aperiodic fit, mean peak frequency, fraction of time in burst, band power, aperiodic exponent, aperiodic offset, QC flags. Saved as Parquet plus CSV.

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

### 5.8 Coupling module (gated)

- Enabled per channel only when the low-pass setting is 120 Hz and known: then Dr. Chan's 5–25 Hz phase / 80–100 Hz amplitude band is in range.
- Otherwise restricted to beta phase (13–30 Hz) with low-gamma amplitude up to $f_{\text{high}}$, and the output says which mode ran.
- Method: pactools `Comodulogram`, method "duprelatour", as in Young et al. 2024. Significance against time-shifted surrogates.
- Between channels on different leads (Chan et al. 2025 style), both directions, only when lead locations are known.
- Never compare coupling between patients with different filter settings in one model without the setting as a covariate.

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

### 5.10 Stack

Python 3.11: numpy, scipy, pandas, pyarrow, MNE-Python (filters and Morlet time-frequency), specparam, pactools, matplotlib. R: glmmTMB, DHARMa (residual checks). Config in YAML; tests with pytest. Code in a git repository with no data in it.

Deployment (Claude's call, pending the RNI workstation details in section 7): ship a locked conda environment (environment file plus an explicit lock) that can be installed offline from a prepared package archive, with R and its packages inside the same environment. The run record takes the code version from a version file written at release, so it does not depend on git being installed on the workstation. If R cannot be installed, the fallback is Python `statsmodels` (Poisson GLMM via `PoissonBayesMixedGLM`), which loses the negative binomial term, and the run record says so.

### 5.11 Outputs

- Feature table (5.6) and exclusion log.
- Model summaries with estimates, 95% CIs and diagnostics.
- Figures: per-patient burst rate by hour of day; day/night effect forest plot; example clips with detected bursts overlaid; aperiodic exponent distributions; coupling comodulograms where run.
- Run record per execution.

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

## Sources

- NeuroPace RNS device sheet (NIH BRAIN Initiative): https://www.braininitiative.nih.gov/sites/default/files/documents/ppp_rns_device_info_508c.pdf
- Young, Chan et al. 2024, Epilepsy & Behavior: https://doi.org/10.1016/j.yebeh.2024.109659
- Chan et al. 2025, Epilepsy & Behavior: https://doi.org/10.1016/j.yebeh.2025.110728
- Subramaniam, Chan et al. 2026, Epilepsia: https://doi.org/10.1002/epi.70052
- Chan Lab research page: https://chanlab26.github.io/website/research.html

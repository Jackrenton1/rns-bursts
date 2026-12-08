# rnsbursts

Offline pipeline that detects beta (and, where the filters allow, low-gamma) bursts in chronic
NeuroPace RNS recordings and tests whether burst rates differ between night and day (Chan Lab,
Rockefeller Neuroscience Institute, WVU). Design: `docs/superpowers/specs/2026-12-07-rns-beta-burst-pipeline-design.md`.

> **Patient data stay on RNI systems.** Run the pipeline only on an RNI workstation covered by the
> IRB protocol. Do not copy clips, feature tables, model outputs or figures made from patient data
> off RNI systems, and never commit them to this repository: it holds code and synthetic examples
> only. Patient keys must be pseudonymous; figures show only `P01, P02, ...`. The pipeline makes no
> network access at run time.

## Install

### Online (development machine)

```bash
conda env create -f environment.yml        # Python 3.11, scientific stack, R + glmmTMB + DHARMa
conda activate rnsbursts
pip install --no-deps -e .                 # provides the `rnsbursts` command
pytest -q                                  # full suite, ~25 min (slow tests included)
```

Without conda: `pip install -e .` (Python >= 3.11) and install R with `glmmTMB`, `DHARMa` and
`jsonlite` (versions in `r-packages.txt`). If `Rscript` is not on `PATH`, the models fall back to a
statsmodels GEE and every output says so (`engine: statsmodels_fallback`).

### Offline (RNI workstation, no network)

The deployment artefact is a packed conda environment built from a lock file:

1. On a **connected** linux-64 machine with conda, `conda-lock` and `conda-pack`:
   `scripts/build_offline_bundle.sh dist/`. This writes `environment.lock.yml` (the conda-lock
   unified lock for linux-64, conda and pip packages; commit it), `conda-linux-64.lock` (an
   `@EXPLICIT` file rendered from it, for `conda create --file`; conda packages only, the pip
   packages are in the unified lock and the packed environment), `dist/rnsbursts-env-linux-64.tar.gz`
   (the whole environment, Python and R included), the `rnsbursts` wheel, `INSTALL_OFFLINE.txt` and
   `SHA256SUMS`.
2. Copy `dist/` to the workstation, then:

   ```bash
   cd dist && sha256sum -c SHA256SUMS
   mkdir -p ~/envs/rnsbursts && tar -xzf rnsbursts-env-linux-64.tar.gz -C ~/envs/rnsbursts
   source ~/envs/rnsbursts/bin/activate && conda-unpack
   rnsbursts --version
   ```

**The offline path is untested.** conda, conda-lock and conda-pack were not available where this
release was built, so `scripts/build_offline_bundle.sh` has only been syntax-checked, and
conda-forge availability of `specparam` and `pactools` was not verified (`environment.yml` installs
them with pip, inside the same environment). Do a dry run of the bundle on a spare linux-64
machine before relying on it at the RNI.

`environment.lock.yml` (and `conda-linux-64.lock`) is **not** in the repository yet: conda-lock was not available where this
release was built, so it must be generated on a conda machine by the script above (a hand-written
lock would be a fabrication). Until then the pinned versions the test suite passed with are in
`requirements.lock.txt` (Python packages; frozen on Python 3.13 in the build sandbox, so it must be
regenerated on the Python 3.11 target) and `r-packages.txt` (R 4.3.3, glmmTMB 1.1.8, DHARMa 0.5.1,
jsonlite 1.8.8). conda-lock and conda-pack also carry the `pip:` packages.

The run record takes the code version from `src/rnsbursts/_version.py` (0.1.0) and a code hash
(sha256 over the package's Python files and `stats/models.R`) computed from the installed files,
so git is not needed on the workstation.

## Commands

Every command reads one YAML config (start from `config/default.yaml`) and writes a run record
(`run_record_<stage>.json`: config hash, code version, code hash, package versions, timestamp) next
to its outputs. The config is checked at load: missing sections and out-of-range values (e.g.
`coupling.min_segment_s` < 2, negative `coupling.n_surrogates`) fail with the key named. `python -m rnsbursts ...` is equivalent to `rnsbursts ...`.

### 1. `rnsbursts calibrate --config C [--out DIR] [--n-clips 20] [--seed 0]`

Calibrates the burst threshold k per band (beta, low_gamma, low_gamma_narrow) on pure 1/f
synthetic clips over the 4 exponents x low-pass {60, 90, 120} x high-pass {4, 8, 12} grid: the
smallest k with at most `bursts.max_false_rate_per_s` (0.05) false bursts/s in every condition.
Writes to `DIR` (default: the config's own directory):

- `calibrated.yaml`: the input config with `bursts.k` set. **Use this file for every later
  command**; do not edit k by hand.
- `calibration.csv`: false-burst rate per condition and band at the chosen k.
- `run_record_calibration.json`.

At the default 20 clips per condition this takes about 20 minutes. Fewer clips than the gate
minimum (20) give a warning: such a k is fine for synthetic tests but cannot open the gate.

### 2. `rnsbursts validate --config calibrated.yaml --out RESULTS [--n-clips 20] [--seed 1] [--n-recovery-clips 40]`

The acceptance harness (spec 5.9) at the frozen k, on fresh synthetic clips. Writes to `RESULTS`
(default: the config's directory; use the same directory you will pass to `run`):

- `validation_report.csv`: one row per test (`false_rate`, `detection_floor`, `onset_error`,
  `stim_coverage_125`, `stim_coverage_200`, `coupling_gate`, `bandwidth_rules`) with value,
  threshold and pass/fail.
- `sensitivity_curve.csv`: recovery by planted amplitude (multiples of k_beta) and exponent.
- `false_rates.csv`: per condition x band false rates and their Poisson p-values.
- `validation.json`: `{config_hash, k, passed, rows, A90, detector_method, code_version,
  code_hash, timestamp, settings}` (`settings`: `seed`, `n_clips_per_condition`,
  `n_recovery_clips`; `config_hash` is the gate hash, with `bursts.method` normalised to aperiodic).
- `run_record_validation.json`.

Exit code 0 if every row passes, 1 if any fails. About 6 minutes at the defaults.

Validation is defined for the calibrated aperiodic detector only. With `bursts.method: percentile`
or `envelope` (sensitivity detectors, never calibrated) `validate` runs nothing, writes
`validation.json` with `passed: false` and the reason "validation is defined for method aperiodic
only", and exits 1. To run a sensitivity detector on patient data, validate the same config with
`method: aperiodic` into the results directory, then `run` with only `bursts.method` changed.

Only beta bursts are planted in the recovery test: **low-gamma detection is not validated** (runs
record `gamma_validated: false`).

**Sensitivity floor A90.** The pipeline's stated detection floor is A90: the smallest planted
burst amplitude (in multiples of k_beta, grid 1.0-4.0) at which every aperiodic exponent reaches
sensitivity >= 0.90 with a false-corrected rate ratio within 10%. It is reported in
`validation.json` (`"A90"`), in the `detection_floor` row of `validation_report.csv`, and on the
terminal. Bursts weaker than A90 x k_beta times the background are detected only partly
(see `sensitivity_curve.csv`), and burst-rate estimates include the false-burst floor
(<= 0.05/s). Report A90 with every result.

### 3. `rnsbursts run --config calibrated.yaml --source synthetic|<adapter> --out RESULTS [--no-sensitivity] [--no-coupling] [--source-config S.yaml] [--fig-format png|svg|pdf]`

**Validation gate.** For any source other than `synthetic`, `run` refuses to start unless:

- `RESULTS` lies **outside the git work tree** of this code (outputs must never be committable;
  pipeline outputs are also in `.gitignore`). The check is skipped when the package is not inside a
  git tree (an installed wheel).
- `RESULTS/validation.json` exists, says `passed: true`, every acceptance row passed, and `A90`
  and `timestamp` are recorded;
- its `config_hash` and `k` equal those of the config given to `run`, with `bursts.method`
  normalised to aperiodic (a percentile / envelope sensitivity run needs a passing aperiodic
  validation of an otherwise identical config). Any other edit to the config changes its hash, so
  validate again;
- its `code_hash` equals the running code's: any edit to the package (docstrings included) means
  revalidating (~25 min);
- the sample sizes reach the minimums: `validate --n-clips` and the k calibration's `--n-clips`
  (recorded by `calibrate` as `bursts.k_calibration_clips`) at least 20, `validate
  --n-recovery-clips` at least 40. The config's `validation.min_calibration_clips` /
  `min_recovery_clips` can raise these minimums but never lower them below the code floors 20 / 40.

There is no override flag. The error names every problem. `run` also refuses a source whose clip
ids are not unique across patients, a clip whose sampling rate differs from the config's `fs`, and
naive timestamps (below).

**Timestamps (adapter contract).** Clip timestamps and the side tables' times (`events.time`,
`seizure_labels.time`, `programming.start/end`) must be timezone-aware; the pipeline converts them
to the config's `timezone` before day/night assignment. If an export stores naive (zone-less)
times, the adapter must declare their zone as the attribute `naive_timestamp_tz` (e.g.
`"America/New_York"` for local wall-clock times, `"UTC"`); `run` then localises them to that zone
(ambiguous fall-back times as standard time). A non-synthetic source with naive times and no
declared zone is refused: naive times are never assumed to be UTC. The synthetic source is exempt.

Sources are registered in `rnsbursts.cli.ADAPTERS`. Only `synthetic` exists; the RNI adapter is
written once a de-identified sample export is available. `--source-config` is a YAML mapping of
source options; for `synthetic`: `n_patients` (default 8), `clips_per_patient` (60), `seed` (0)
and any `SyntheticSource` option, e.g.

```yaml
n_patients: 8
clips_per_patient: 60
seed: 3
night_rate_ratio: 1.5   # planted night/day beta rate ratio
```

Stages, in order: features -> clip table, seizure times (per patient: clinician labels, else the
event log, else stored long-episode clips), peri-ictal keep, programming epochs, exclusion audit ->
model data -> models -> the models again with the `periictal.sensitivity_before_h/after_h` window
(1 h / 1 h; on by default, spec 5.3 reports both; `--no-sensitivity` skips it) -> coupling on the
analysis set (scheduled clips kept after peri-ictal exclusion and the epoch window, at most
`coupling.max_clips_per_patient` per patient; skip with `--no-coupling`; slow at defaults, about
2 h per patient) -> day/night descriptive summary -> pre-trigger summary of non-scheduled clips ->
figures.

## Outputs of `run` (in `RESULTS`)

| File | Content |
| --- | --- |
| `features.parquet`, `features.csv` | one row per clip x channel x band (spec 5.6; columns in `docs/data-dictionary.md`), including `band_lo_hz`, `band_hi_hz`, `detector_method` and QC flags (`filters_unknown`, `rolloff_below_45`) |
| `exclusions.csv` | `patient, clip_id, channel, reason`: channels dropped by QC (`too_short`, `flat_signal`, `no_band`) and scheduled clips dropped from the analysis set (`periictal`, `outside_epoch_window`, channel `all`; `rolloff_flag` per channel) |
| `audit.csv` | per patient: scheduled clips stored/kept by day and night, `flag_low_n`, `flag_ratio`, `seizure_source` (`labels`, `event_log` or `stored_clips`, chosen per patient), `flag_no_seizures` (stored long-episode clips but no seizure time) |
| `stats_estimates.csv`, `stats_night_effects.csv`, `stats_diagnostics.json` | model terms with 95% CIs, the night effects with BH-adjusted p, diagnostics (engine, headline rule, AIC, DHARMa, exclusions) |
| `models.json` | model summary: engine, `detector_method`, headline choice, the primary night rate ratio (`night_primary`), peri-ictal window, seizure source per patient, time design per patient, paths of the files above |
| `audit_sensitivity.csv`, `exclusions_sensitivity.csv`, `models_sensitivity.json`, `sensitivity/` | the same for the 1 h / 1 h peri-ictal window (default; not with `--no-sensitivity`) |
| `daynight_summary.csv` | descriptive per patient x band x day/night quantiles of `amp_rel_mean` and the aperiodic exponent on the analysis set (no inference; see "Interpreting effect sizes") |
| `coupling.csv` | phase-amplitude coupling per channel (and across leads where locations are known), gated by the filter settings and clipped to each channel's usable range; records `gate_reason`, `highpass_hz`, `f_low`, `f_high` and the phase / amplitude channels' own settings |
| `coupling_comod.npz` | mean local comodulogram per (mode, low-pass) (`rnsbursts.coupling.load_comod`) |
| `pretrigger.csv` | descriptive per patient x trigger x band summary of the first 30 s of non-scheduled clips (no inference) |
| `figures/` | `rate_by_hour`, `night_forest` (title names engine, headline rule and detector), `example_clip_most_beta_bursts`, `ap_exponent`, `comodulograms` (mean comodulogram faceted by mode and low-pass), `coupling_mi_distribution` (per-patient distribution of the local MI summary) |
| `run_record_*.json` | one per stage: `features`, `exclusion`, `stats`, `coupling`, `pretrigger`, `figures`, `run` (the last also records the source, its options, `naive_timestamp_tz`, `detector_method`, `gamma_validated: false` and the validation record used) |

The R model exchange files are written to a temporary directory inside `RESULTS` and removed after
the fit.

## Interpreting effect sizes

Night effects are rate ratios of **detected** bursts. Two things pull a detected-burst rate ratio
towards 1 relative to the ratio of the underlying bursts. First, detected rates include a constant
false-burst floor (at most 0.05/s per band by calibration; its measured value per filter setting
is in `false_rates.csv`) that does not change between night and day. Second, bursts weaker than
the stated floor A90 are detected only partly (`sensitivity_curve.csv`). With true rate r, night
ratio R, sensitivity s and floor f, the detected ratio is (s·r·R + f)/(s·r + f), which lies between
1 and R, **provided s and f are the same by day and by night**. Reported night effects are
conservative (attenuated towards 1) only under that condition: if bursts are weaker or stronger at
night, sensitivity differs between the periods, and if the aperiodic background changes, the
false-burst floor can too; either can move the detected ratio away from the true one in either
direction. Check `daynight_summary.csv`: similar day and night distributions of `amp_rel_mean`
(burst peak power over the aperiodic fit) and of the aperiodic exponent support the conservative
reading; a clear shift means the detected ratio mixes a rate change with a detectability change.
In the synthetic end-to-end test (where amplitudes and background do not depend on time of day), a
planted ratio of 1.5 is detected as 1.34 (predicted 1.33 from the measured floor and
sensitivity). Each count model (primary, and the slot model) is fitted as a
negative binomial and as a Poisson GLMM. Poisson is used when overdispersion is negligible: the NB
fit failed; or its Hessian is not positive definite and the Poisson DHARMa dispersion test gives
p >= 0.05 (if p < 0.05 the NB is kept with a warning); or theta > 1000; or AIC_Poisson <= AIC_NB + 2.
Otherwise the NB is used. The choice and its reason are in `stats_diagnostics.json` →
`family_choice` (slot model: `models.json` → `slot.family_choice`). The DHARMa dispersion test
used here is conservative (unconditional simulations), so a mildly overdispersed data set can pass
it.

## Known limitations

From the build (spec section 8; details there):

1. Stimulation masking and interictal spikes: the stimulation detector requires repeated pulse
   trains, but IEDs are not handled separately and a rapid run of spikes could be masked; whether
   IEDs should be kept or excluded needs a decision on real data.
2. Stimulation detection floor ≈ 100 µV at 200 Hz (≈ 80 µV at 125 Hz), exponent 1.0; short or
   low-rate stimulation bursts go undetected.
3. The device filter skirts bias the aperiodic exponent by ≈ +0.06 (low-pass 90 / high-pass 4).
4. A90 = 3.5 x k_beta sits at the tolerance edge (paired ratio 0.900 at exponent 2.0).
5. **Low-gamma recovery and onset are not validated** (`gamma_validated: false`); only beta has a
   validated detection floor.
6. Channels whose roll-off suggests a hidden low-pass are excluded from the primary model.
7. Coupling takes ≈ 2 h per patient at defaults and rests on at most 20 clips per patient.
8. Night effects are attenuated towards 1, and conservative only if burst amplitudes and the false
   floor do not differ between day and night (check `daynight_summary.csv`).
9. The DHARMa dispersion test used for the NB/Poisson choice is conservative.
10. The offline bundle path is untested (syntax-checked only).
11. The full test suite takes ≈ 25 min (end-to-end ≈ 10 min).
12. Any code edit changes the code hash and forces revalidation before patient data.

## Tests

`pytest -q` runs everything, including the slow calibration, acceptance and end-to-end tests
(`-m "not slow"` skips them). The end-to-end test (`tests/test_cli_e2e.py`) runs `calibrate`,
`validate` and `run --sensitivity` on a synthetic cohort with reduced settings listed at the top of
that file. The full suite takes about 25 minutes.

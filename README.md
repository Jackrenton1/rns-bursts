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
pytest -q                                  # full suite, ~10-20 min (slow tests included)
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

The run record takes the code version from `src/rnsbursts/_version.py` (0.1.0), so git is not
needed on the workstation.

## Commands

Every command reads one YAML config (start from `config/default.yaml`) and writes a run record
(`run_record_<stage>.json`: config hash, code version, package versions, timestamp) next to its
outputs. `python -m rnsbursts ...` is equivalent to `rnsbursts ...`.

### 1. `rnsbursts calibrate --config C [--out DIR] [--n-clips 20] [--seed 0]`

Calibrates the burst threshold k per band (beta, low_gamma, low_gamma_narrow) on pure 1/f
synthetic clips over the 4 exponents x low-pass {60, 90, 120} x high-pass {4, 8, 12} grid: the
smallest k with at most `bursts.max_false_rate_per_s` (0.05) false bursts/s in every condition.
Writes to `DIR` (default: the config's own directory):

- `calibrated.yaml`: the input config with `bursts.k` set. **Use this file for every later
  command**; do not edit k by hand.
- `calibration.csv`: false-burst rate per condition and band at the chosen k.
- `run_record_calibration.json`.

At the default 20 clips per condition this takes about 20 minutes.

### 2. `rnsbursts validate --config calibrated.yaml --out RESULTS [--n-clips 20] [--seed 1] [--n-recovery-clips 40]`

The acceptance harness (spec 5.9) at the frozen k, on fresh synthetic clips. Writes to `RESULTS`
(default: the config's directory; use the same directory you will pass to `run`):

- `validation_report.csv`: one row per test (`false_rate`, `detection_floor`, `onset_error`,
  `stim_coverage_125`, `stim_coverage_200`, `coupling_gate`, `bandwidth_rules`) with value,
  threshold and pass/fail.
- `sensitivity_curve.csv`: recovery by planted amplitude (multiples of k_beta) and exponent.
- `false_rates.csv`: per condition x band false rates and their Poisson p-values.
- `validation.json`: `{config_hash, k, passed, rows, A90, code_version, timestamp}`.
- `run_record_validation.json`.

Exit code 0 if every row passes, 1 if any fails. About 6 minutes at the defaults.

**Sensitivity floor A90.** The pipeline's stated detection floor is A90: the smallest planted
burst amplitude (in multiples of k_beta, grid 1.0-4.0) at which every aperiodic exponent reaches
sensitivity >= 0.90 with a false-corrected rate ratio within 10%. It is reported in
`validation.json` (`"A90"`), in the `detection_floor` row of `validation_report.csv`, and on the
terminal. Bursts weaker than A90 x k_beta times the background are detected only partly
(see `sensitivity_curve.csv`), and burst-rate estimates include the false-burst floor
(<= 0.05/s). Report A90 with every result.

### 3. `rnsbursts run --config calibrated.yaml --source synthetic|<adapter> --out RESULTS [--sensitivity] [--no-coupling] [--source-config S.yaml] [--fig-format png|svg|pdf]`

**Validation gate.** For any source other than `synthetic`, `run` refuses to start unless
`RESULTS/validation.json` exists, says `passed: true`, and its `config_hash` and `k` equal those of
the config given to `run`. Any edit to the config after validation changes its hash, so validate
again. Every acceptance row must have passed, and `A90` and `timestamp` must be recorded. The gate
also enforces sample sizes set in the config (and therefore in its hash): `validate --n-clips` and
the k calibration's `--n-clips` (recorded by `calibrate` as `bursts.k_calibration_clips`) must be at
least `validation.min_calibration_clips` (20), and `validate --n-recovery-clips` at least
`validation.min_recovery_clips` (40). There is no override flag. The error names every problem.
`run` also refuses a source whose clip ids are not unique across patients.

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

Stages, in order: features -> clip table, seizure times, peri-ictal keep, programming epochs,
exclusion audit -> model data -> models -> (with `--sensitivity`) the models again with the
`periictal.sensitivity_before_h/after_h` window (1 h / 1 h) -> coupling (skip with
`--no-coupling`; slow at defaults, about 2 h per patient) -> pre-trigger summary of non-scheduled
clips -> figures.

## Outputs of `run` (in `RESULTS`)

| File | Content |
| --- | --- |
| `features.parquet`, `features.csv` | one row per clip x channel x band (spec 5.6) |
| `exclusions.csv` | channels dropped by QC, with reason (`too_short`, `flat_signal`, ...) |
| `audit.csv` | per patient: scheduled clips stored/kept by day and night, `flag_low_n`, `flag_ratio`, `seizure_source` (`labels`, `event_log` or `stored_clips`) |
| `stats_estimates.csv`, `stats_night_effects.csv`, `stats_diagnostics.json` | model terms with 95% CIs, the night effects with BH-adjusted p, diagnostics (engine, headline rule, AIC, DHARMa, exclusions) |
| `models.json` | model summary: engine, headline choice, the primary night rate ratio (`night_primary`), peri-ictal window, time design per patient, paths of the files above |
| `audit_sensitivity.csv`, `models_sensitivity.json`, `sensitivity/` | the same for the 1 h / 1 h peri-ictal window (`--sensitivity`) |
| `coupling.csv` | phase-amplitude coupling per channel (and across leads where locations are known), gated by the filter settings |
| `pretrigger.csv` | descriptive per patient x trigger x band summary of the first 30 s of non-scheduled clips (no inference) |
| `figures/` | `rate_by_hour`, `night_forest`, `example_clip_most_beta_bursts`, `ap_exponent`, `coupling_summary` (comodulograms) |
| `run_record_*.json` | one per stage: `features`, `exclusion`, `stats`, `coupling`, `pretrigger`, `figures`, `run` (the last also records the source, its options and the validation record used) |

## Interpreting effect sizes

Night effects are rate ratios of **detected** bursts. Two things pull a detected-burst rate ratio
towards 1 relative to the ratio of the underlying bursts. First, detected rates include a constant
false-burst floor (at most 0.05/s per band by calibration; its measured value per filter setting
is in `false_rates.csv`) that does not change between night and day. Second, bursts weaker than
the stated floor A90 are detected only partly (`sensitivity_curve.csv`). With true rate r, night
ratio R, sensitivity s and floor f, the detected ratio is (s·r·R + f)/(s·r + f), which lies between
1 and R. Reported night effects are therefore conservative: a detected ratio of 1.3 is compatible
with a larger true change. In the synthetic end-to-end test, a planted ratio of 1.5 is detected as 1.34 (predicted 1.33 from the
measured floor and sensitivity). Each count model (primary, and the slot model) is fitted as a
negative binomial and as a Poisson GLMM. Poisson is used when overdispersion is negligible: the NB
fit failed; or its Hessian is not positive definite and the Poisson DHARMa dispersion test gives
p >= 0.05 (if p < 0.05 the NB is kept with a warning); or theta > 1000; or AIC_Poisson <= AIC_NB + 2.
Otherwise the NB is used. The choice and its reason are in `stats_diagnostics.json` →
`family_choice` (slot model: `models.json` → `slot.family_choice`). The DHARMa dispersion test
used here is conservative (unconditional simulations), so a mildly overdispersed data set can pass
it.

## Tests

`pytest -q` runs everything, including the slow calibration, acceptance and end-to-end tests
(`-m "not slow"` skips them). The end-to-end test (`tests/test_cli_e2e.py`) runs `calibrate`,
`validate` and `run --sensitivity` on a synthetic cohort with reduced settings listed at the top of
that file.

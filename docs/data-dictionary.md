# Data dictionary: feature table

`features.parquet` / `features.csv` (written by `rnsbursts run`): one row per clip x channel x
band of that channel's band plan. Channels dropped by QC have no rows; they are listed in
`exclusions.csv` with a reason.

| Column | Unit | Meaning |
| --- | --- | --- |
| `patient` | | pseudonymous patient key from the adapter |
| `clip_id` | | clip identifier, unique across patients |
| `timestamp` | | clip start, timezone-aware |
| `night` | bool | local time in 19:00-07:00 (`day_hours`, `timezone` from the config) |
| `trigger` | | `scheduled`, `long_episode`, `saturation`, `magnet`, `other` |
| `channel`, `location` | | channel label; lead location (`thalamic`, `hippocampal`, `other_cortical`, `unknown`) |
| `lowpass_hz`, `highpass_hz` | Hz | device filter settings from the channel's metadata; empty = unknown (never guessed) |
| `usable_s` | s | time valid for this band (unmasked and outside the wavelet edge zones) |
| `unmasked_s` | s | time not masked by stimulation / saturation QC |
| `band` | | `beta`, `low_gamma` or `low_gamma_narrow` |
| `band_lo_hz`, `band_hi_hz` | Hz | band edges actually analysed after the bandwidth rules (e.g. beta 14-30 at a 12 Hz high-pass) |
| `burst_count` | count | bursts detected in the band |
| `burst_rate_per_s` | 1/s | `burst_count / usable_s` (includes the false-burst floor, at most 0.05/s by calibration) |
| `dur_mean_s`, `dur_median_s` | s | burst durations; empty without bursts |
| `amp_rel_mean` | ratio (power) | mean over bursts of the burst's peak **power** divided by the aperiodic-fit power at the same frequency (the same ratio that k thresholds, so values are > k). It is a power ratio, not an amplitude ratio; empty without bursts. With the sensitivity detectors the reference is the clip's percentile power (`percentile`) or the squared median amplitude (`envelope`) |
| `peak_freq_mean_hz` | Hz | mean burst peak frequency |
| `frac_time_in_burst` | fraction | summed burst duration / `usable_s` |
| `band_power` | µV² | Welch power integrated over the band |
| `ap_exponent`, `ap_offset` | | specparam aperiodic fit over the channel's usable range (`fixed` mode by default) |
| `rolloff_hz` | Hz | estimated spectral roll-off (3 dB below the aperiodic reference); empty if none |
| `rolloff_flag` | bool | unknown low-pass and roll-off below `bandwidth.rolloff_flag_hz` (45 Hz): excluded from the primary model |
| `qc_flags` | | `;`-separated: `filters_unknown` (a filter setting unknown), `rolloff_below_<f>` |
| `detector_method` | | `bursts.method` that produced the bursts (`aperiodic` is the validated detector) |

Related tables:

- `daynight_summary.csv`: per patient x band x period (`day` / `night`), scheduled clips of the
  analysis set, `n_clips`, `n_rows` and the median / quartiles of `amp_rel_mean` and
  `ap_exponent`. Descriptive only.
- `coupling.csv`: one row per channel (`kind = local`) or ordered channel pair (`cross`): mode,
  status, `gate_reason`, the phase and amplitude bands analysed, `mi` (mean of the comodulogram
  over the grid), `mi_peak`, `p_surrogate`, `f_low`, `f_high`, the filter settings used and the
  phase / amplitude channels' own settings.
- `exclusions.csv`: `patient, clip_id, channel, reason`; reasons from QC (`too_short`,
  `flat_signal`, `no_band`) and from the analysis set (`periictal`, `outside_epoch_window` with
  channel `all`; `rolloff_flag` per channel).

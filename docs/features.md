# fastEIT - Clinical Indices (layer 3)

Layer 3 turns a preprocessed recording (`EITRecording`) or a PEEP trial (`PeepTrial`) into
the clinical indices: one row per breath, per breath and region, per PEEP step, per step
and region, and a summary. The definitions and the evidence are in [notebook 07](https://github.com/Kernel236/fastEIT/blob/dev/notebooks/07_clinical_indices.ipynb) (11 tidal
recordings, four PEEP trials).

## 1. Where the values are

[Analyse a recording](guide/analyse.md) shows `tidal_features()` and `peep_trial_features()`
in use. Each value is stored once: the tables of layer 3 hold the keys (`breath_id`, `step`,
`peep`, `region`) and what layer 3 computes; what layers 2 and 2b measured is reached from
the same object (`features.trial.steps`, `features.trial.recording.breaths`). The export
joins them into flat tables, one row per breath and per step ([export](export.md)).

## 2. Indices of a breath

All from the frames of the layer 2 breath (one sample, no averaging): start =
end-expiratory valley, peak = end-inspiratory peak.

| Column | Definition | Source |
|--------|------------|--------|
| `eeli` | signal inside the lung mask at the start of the breath (arbitrary units) | TREND, Frerichs 2017, DOI: 10.1136/thoraxjnl-2016-208357 |
| `tiv` | signal at the peak minus at the start | TREND |
| `gi` | global inhomogeneity: sum of \|pixel TIV - median\| / sum of pixel TIV, over the lung pixels | Zhao 2009, DOI: 10.1007/s00134-009-1589-y |
| `cov_vd`, `cov_rl` | centre of ventilation on the image grid: 0 = ventral / patient right, 1 = dorsal / patient left | Frerichs 2006, DOI: 10.1164/rccm.200512-1942OC |
| `respiratory_rate` | 60 / duration of the EIT breath (breaths/min) | - |
| `tidal_volume_used`, `tidal_volume_source` | tidal volume used for the values in mL: typed for the step, typed for the recording, or measured | layer 2 and 2b |
| `driving_pressure_used`, `driving_pressure_source` | driving pressure used for the compliance: typed for the step (it wins, as in the step table), or read on the curve for the breath | layer 2 and 2b |
| `compliance` | TIV / driving pressure (EIT units per cmH2O) | - |
| `compliance_ml` | tidal volume / driving pressure (mL/cmH2O): static compliance of the respiratory system, with the tidal volume and the driving pressure typed or measured | - |

By region (`regions`, one row per breath and region; regions of layer 2: ventral and
dorsal halves, layers, right and left, quadrants):

| Column | Definition |
|--------|------------|
| `eeli`, `tiv` | the same on the signal of the region |
| `share` | TIV of the region / TIV of the lung (0-1): a ratio of sums |
| `tiv_ml` | share × tidal volume (mL) |
| `compliance` | TIV of the region / driving pressure (EIT units per cmH2O): the sum of the compliances of its pixels, which are in parallel under the same driving pressure |
| `compliance_ml` | share × tidal volume / driving pressure (mL/cmH2O) |

Both compliances are kept: the one in mL/cmH2O is the static compliance of the
respiratory system; the one in EIT units also follows what changes in the imaged slice and
can move the best PEEP. Costa uses EIT units. The compliance of a region is its part of the
total: a small region has a low compliance even when it is healthy.

## 3. Tidal recordings

`tidal_features(recording, phase=None)` gives the indices of every breath and a summary
over the **valid breaths** (no quality flag, not excluded) of the phase: one row per region
(`"global"` for the whole lung) and index, with `median`, `q1`, `q3` and `n_breaths`. The
tidal volume is the one typed in `RecordingContext.tidal_volume_ml`, otherwise the one
measured on the ventilator curves.

## 4. PEEP trials

`peep_trial_features(trial)` gives the indices of every breath (the step of each breath and
whether it was analysed are in `trial.breaths`) and, for each step, from its analysed breaths:

| Column | Definition |
|--------|------------|
| `respiratory_rate`, `eeli`, `tiv`, `gi`, `cov_vd`, `cov_rl` | median of the analysed breaths |
| `compliance` | median TIV / driving pressure of the step: it also works when the driving pressure comes from one inspiratory hold or is typed |
| `compliance_ml` | tidal volume / driving pressure of the step (it needs no EIT data, so it exists also for a step without analysed breaths) |
| `compliance_pct_of_best`, `compliance_ml_pct_of_best` | as % of the best step |
| `collapse`, `overdistension` | Costa method (%), from the median tidal image of the step: pixel compliance, loss as % of the best of each pixel, weighted by the best compliance; the loss of a pixel is at most 100 % (Costa 2009, DOI: 10.1007/s00134-009-1447-y; formulas as in Shono and Kotani 2019, DOI: 10.1186/s40560-019-0358-4) |
| `d_eeli_tiv_vs_previous`, `d_eeli_tiv_vs_first` | change of EELI in tidal volumes: change / TIV of the step at the lower PEEP of the two (Wang 2020, DOI: 10.12659/MSM.922609) |
| `d_eeli_ml_vs_previous`, `d_eeli_ml_vs_first` | the same in mL: × tidal volume of that step (exploratory) |
| `d_compliance_pct_of_best_vs_...`, `d_compliance_ml_pct_of_best_vs_...` | changes of compliance vs the previous and the first step, in points of % of the best |

`step_regions` has, for each step and region, the medians of `eeli`, `tiv` and `share` of
the analysed breaths, `tiv_ml`, `compliance` and `compliance_ml` of the step, and Costa
`collapse` and `overdistension` of the region.

**Costa by region.** The same formula on the pixels of the region only, its denominator
included, so the value is a % of the region ("30 % of the dorsal lung collapsed"); the
best of each pixel is its own, over all the steps:

```
collapse_region(step) = sum over the region's pixels below their best PEEP of (loss x best)
                        / sum over the region's pixels of best
costa_weight_region   = sum of best over the region's pixels / sum of best over the lung
collapse_region x costa_weight_region = the region's part of the collapse of the lung
```

The two halves therefore do not add up to the value of the lung: their mean weighted by
`costa_weight` does. Costa has been reported by right and left lung (Mlcek et al., BMC Pulm
Med 2021, DOI: 10.1186/s12890-021-01501-x, as % of the whole lung: region x weight) and by
ventral and dorsal half of the image (Jonkman et al., Am J Respir Crit Care Med 2023, DOI:
10.1164/rccm.202212-2300OC). In a lateral position the gravitational axis is right-left:
the dependent lung is the side the patient lies on.

![Costa collapse and overdistension of a supine PEEP trial, for the whole lung with its crossing PEEP and for the ventral and dorsal halves](assets/costa_curves.png)

*A supine PEEP trial: the dorsal half collapses at low PEEP, the ventral half overdistends at high PEEP.*

The summary is a long table (`region`, `feature`, `value`):

| Feature | Region | Definition |
|---------|--------|------------|
| `crossing_peep` | global | PEEP where collapse and overdistension cross (linear interpolation; the lowest if they cross more than once) |
| `best_peep_compliance`, `best_peep_compliance_ml` | global | PEEP of the best global compliance, in EIT units and in mL/cmH2O |
| `ri_peep_high`, `ri_peep_low` | global | levels of the protocol of the two steps used for R/I |
| `ri` | global and each region | recruitment-to-inflation ratio |
| `recruited_volume_ml` | global and each region | recruited volume (mL, with a tidal volume) |
| `costa_weight` | each region | best compliance of the region / that of the lung (0-1); a small weight marks a region where the % is unstable |

Crossing PEEP and best PEEP are given on the levels of the protocol (`peep_set`) when
every step has one, otherwise on the PEEP of the steps.

**Recruitment-to-inflation ratio** (Chen et al., Am J Respir Crit Care Med 2020, DOI:
10.1164/rccm.201902-0334OC), between the steps at the two PEEP levels of the protocol
given in `AnalysisConfig` (`ri_peep_high`, `ri_peep_low`): 15 and 5 in the original
method, for example 14 and 4 in a trial with steps of 2 from 16. The steps are those at the
two levels, never the nearest ones, so that every patient uses the same pair; without
exactly one step at each level there is no R/I (a warning). The drop of PEEP is computed
on `peep`: measured for the steps found from the pressure, typed for the steps placed by
hand.

```
dEELV = (EELI_high - EELI_low) x Vt_low / TIV_low        (Wang 2020)
recruited volume = dEELV - C_low x dPEEP                 C_low = Vt_low / driving_low
R/I = (recruited volume / dPEEP) / C_low = (EELI_high - EELI_low) / (C_EIT,low x dPEEP) - 1
```

The tidal volume cancels in R/I, which needs only EIT and the driving pressure; a region
uses its own EELI and compliance. Each level is the equilibrium EELI of a step (Wang 2020),
not one expiration after the drop of PEEP as in the original method.

Steps with fewer analysed breaths than the minimum (`enough` false) are kept, with a
warning: filter them in the analysis if needed.

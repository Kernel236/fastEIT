# Export for statistical analysis

The export (layer 4) turns the results of the analyses ([analyse a recording](guide/analyse.md))
into tables: one row per recording, breath and PEEP step, with everything about it, for one
recording or for a collection of recordings.

## 1. Entry point

```python
from fasteit.config import AnalysisConfig, SegmentationConfig
from fasteit.export import combine_tables, recording_tables, write_csv
from fasteit.features import peep_trial_features, tidal_features
from fasteit.models import RecordingContext
from fasteit.parsers.loader import load_data
from fasteit.preprocessing import preprocess
from fasteit.segmentation import segment_peep_trial

# One recording.
tidal = tidal_features(
    preprocess(load_data("P01_T0.bin"), context=RecordingContext(patient_id="P01", label="T0"))
)
write_csv(recording_tables(tidal), "results/P01_T0/")

# A collection of recordings: the analyses of each one, in one set of tables.
trial = peep_trial_features(
    segment_peep_trial(
        preprocess(load_data("P01_trial.bin"),
                   context=RecordingContext(patient_id="P01", label="supine")),
        SegmentationConfig(peep_levels=(16, 14, 12, 10, 8, 6, 4, 2, 0)),
    ),
    AnalysisConfig(ri_peep_high=14, ri_peep_low=4),   # R/I between these two levels
)
tables = combine_tables([recording_tables(tidal), recording_tables(trial)])
write_csv(tables, "results/")   # recordings.csv, breaths.csv, steps.csv, settings.csv, log.csv
```

One recording or a hundred, the tables are the same. The tables of real recordings (11
tidal recordings, four PEEP trials) are in
[notebook 08](https://github.com/Kernel236/fastEIT/blob/dev/notebooks/08_export.ipynb).

## 2. Keys: patient, recording, phase

Every row starts with three keys:

| Key | What | Where it comes from |
|-----|------|---------------------|
| `patient_id` | the patient | `RecordingContext.patient_id` |
| `label` | the recording for that patient, e.g. a time point (`T0`) or a position | `RecordingContext.label`, or `recording_tables(..., label="T1")` |
| `phase` | the part of the recording analysed | by default its protocol, `tidal` or `peep_trial`; or `recording_tables(..., phase="baseline")` |

`combine_tables()` refuses two analyses with the same three keys. The clinical data (side,
position, interface, outcome) are not in the tables: join them at analysis time on
`patient_id` and `label`.

## 3. Tables

| Table | One row per | Content |
|-------|-------------|---------|
| `recordings` | analysis | `protocol`, `file`, `vendor`, `fs`, `start_time` and `end_time` of the breaths of the phase, `n_breaths`, `n_used`, typed `tidal_volume_ml`, `cardiac_filter`, `fasteit_version`; for a PEEP trial its results: crossing PEEP, best PEEP, R/I and recruited volume (global and by half; R/I only with the two levels of `AnalysisConfig`), the weight of each half in Costa (`costa_weight__dorsal`) |
| `breaths` | breath of the phase | times, quality flags, `excluded`, `exclusion_label`, `is_valid`, `used`, PEEP, plateau, driving pressure and where they were read on the curve (to check the method), measured tidal volume (preprocessing); `peep_step`, `peep_set` (PEEP trials); EELI, TIV, GI, centre of ventilation, respiratory rate, tidal volume and driving pressure used with their sources (`driving_pressure_used`, `driving_pressure_source`: typed for the step or read on the breath), compliance (clinical indices); regional values as columns |
| `steps` | PEEP step (PEEP trials) | `step`, `peep` (measured for the steps found from the pressure, typed for the steps placed by hand), `peep_measured`, `peep_set`, times, breaths analysed, driving pressure and tidal volume with their sources (segmentation); medians of the breath indices, compliance and % of the best, collapse, overdistension, changes vs the previous and the first step (clinical indices); regional values as columns |
| `settings` | parameter | `section` (`fasteit`, `preprocessing`, `context`, `segmentation`, `analysis`), `parameter`, `value`: with the file, enough to compute the same values again |
| `log` | message | `layer` (`preprocessing`, `segmentation`, `indices`), `level` (`ok` for a check that passed, `info`, `warning`), `message` |

**Summaries are made at analysis time.** The tables hold the values of each breath and
each step, and the results of a PEEP trial (crossing PEEP, best PEEP, R/I) in
`recordings`. Medians, means or the choice of breaths are made in R or SPSS:

```r
breaths |> filter(used == 1) |>
  group_by(patient_id, label, phase) |>
  summarise(across(c(tiv, gi, share__dorsal, compliance_ml), median))   # one row per recording
steps |> pivot_wider(id_cols = c(patient_id, label), names_from = peep_set,
                     values_from = collapse, names_prefix = "collapse_peep")   # one column per level
```

In SPSS the same are `AGGREGATE` (breaths to one row per recording) and `CASESTOVARS`
(steps to one column per PEEP level).

**Breaths.** Every breath of the phase is exported, also the excluded ones and those
between steps; `used` marks the breaths that entered the indices (the valid breaths of a
tidal recording, the breaths analysed in each step of a PEEP trial).

**Steps.** The step table is the curve of the trial: with `peep_set` on the x axis it
gives the collapse and overdistension curves (Costa) and the crossing PEEP, and the
regional compliance at each PEEP.

```r
library(tidyverse)
steps <- read_csv("results/steps.csv")
ggplot(steps, aes(peep_set)) +
  geom_line(aes(y = collapse)) + geom_line(aes(y = overdistension)) +
  facet_wrap(~ patient_id + label)
```

## 4. Column names

| Pattern | Example | Where |
|---------|---------|-------|
| `{index}__{region}` | `tiv__ventral`, `compliance_ml__left` | regional values in `breaths` and `steps` |
| `{feature}__{region}` | `crossing_peep__global`, `ri__dorsal` | results of a PEEP trial in `recordings` |

The regions exported are the halves of the lung: `ventral`, `dorsal`, `right`, `left`
(patient right and left); the layers and the quadrants stay in the analysis objects
(`features.regions`). Two underscores separate the index from the region, because an index
can contain one (`compliance_ml`). Back to one row per region in R:

```r
steps |> pivot_longer(contains("__"), names_to = c("index", "region"), names_sep = "__")
```

Names are in snake case, start with a letter and are shorter than 64 characters, as
SPSS requires. Units: pressures in cmH2O, volumes in mL, compliance in EIT units per
cmH2O (`compliance`) and mL/cmH2O (`compliance_ml`), times in seconds from the start
of the file.

## 5. CSV files

`write_csv(tables, folder)` writes one file per table: UTF-8, comma separated,
decimal point, an empty cell for a missing value, booleans as 1 / 0. The files are
read without options by R (`readr::read_csv()`), SPSS (File > Import Data > CSV), Excel
and Python. Files with the same name in the folder are replaced. The column `file` is the
name of the source file: rename files whose names hold names or dates before sharing the
tables.


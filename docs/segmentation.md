# fastEIT - Segmentation Layer (PEEP trials)

The segmentation layer (layer 2b) takes a preprocessed recording (`EITRecording`) and, for
a PEEP trial, finds the PEEP steps, chooses the breaths analysed in each step and gives
each step its driving pressure and tidal volume. The clinical indices come in layer 3
([`features.md`](features.md)). The evidence is in
[notebook 06](https://github.com/Kernel236/fastEIT/blob/dev/notebooks/06_peep_trial_segmentation.ipynb)
(four decremental PEEP trials).

## 1. Steps placed by hand

The steps are found from the airway pressure (section 2). Without a pressure signal, or to
choose the breaths yourself, place them by hand: a segment around the breaths to analyse,
with the PEEP level of the step (cmH2O). A step shorter than 3 breaths is never found from
the pressure: place it by hand.

```python
steps = [
    Segment(60, 100, category="peep_step", parameters={"peep": 16}),
    Segment(110, 150, category="peep_step", parameters={"peep": 14}),
]
trial = segment_peep_trial(recording, peep_steps=steps)
```

Steps placed by hand replace the automatic ones. Every valid breath entirely inside a
segment is analysed, with no time left out after the change and no limit of 10: draw the
segment a little wider than the breaths chosen. With a pressure curve, a warning says when
a step analyses breaths that the automatic steps would leave out (less than 15 s after the
change, or a PEEP more than 0.5 cmH2O from that of the step).

When the pressure curve is missing or not reliable, type with the step the plateau or the
driving pressure read on the ventilator, and the tidal volume: `{"peep": 16, "plateau": 28}`,
`{"peep": 16, "driving_pressure": 12}` (e.g. in pressure control, where it is set),
`{"peep": 16, "tidal_volume": 450}`. A typed value is used before the curve. An inspiratory
hold counts only if its breath is inside the segment.

## 2. Steps

| # | Step | Module |
|---|------|--------|
| 1 | Breaths of the PEEP trial phase, with the PEEP and plateau of each breath read in layer 2 | `pipeline` |
| 2 | Steps: a new step when 3 breaths in a row are more than 1 cmH2O (half the step of the protocol) from the current level and within 1 cmH2O of each other; level = median PEEP. Excluded breaths (maneuvers) take the PEEP of the next breath | `peep_steps` |
| 3 | Breaths analysed: the first 15 s after the change of PEEP are left out, then the last valid breaths whose PEEP is within 0.5 cmH2O of the step, up to 10 (fewer than 5 give a warning) | `peep_steps` |
| 4 | Step table: level of the protocol, driving pressure and tidal volume of each step | `pipeline` |

**Level of the protocol** (`peep_set`). Each step gets the nearest level of the protocol,
given as `SegmentationConfig(peep_levels=(16, 14, 12, 10, 8, 6, 4, 2, 0))`, after removing
the offset common to all steps (10 mbar set on a Dräger ventilator reads 10.2 cmH2O). It is
the level to compare steps between patients; `peep` stays the measured one. A step far from
every level gets none; a level of the protocol between the highest and the lowest step
found that has no step gives a warning.

## 3. Driving pressure and tidal volume of each step

| Source | Driving pressure of the step | `driving_pressure_source` |
|--------|------------------------------|---------------------------|
| Typed with a step placed by hand | the plateau typed minus the PEEP, or the driving pressure typed | `"typed"` |
| Volume control with a continuous end-inspiratory pause | median of the analysed breaths | `"breaths"` |
| Volume control with one inspiratory hold per step | when fewer than 5 analysed breaths have a plateau: the breaths of the step with a hold (one is enough) | `"hold"` |
| Pressure control | the flat inspiratory pressure read as plateau, valid if the flow is zero at the end of inspiration | `"breaths"` |

The curve is read also when a value is typed (`driving_pressure_measured`): a typed value
more than 2 cmH2O from it gives a warning.

| Source | Tidal volume of the step | `tidal_volume_source` |
|--------|--------------------------|-----------------------|
| Typed for each step | in the segment of a step placed by hand, or `segment_peep_trial(..., tidal_volumes=[450, 460, None, ...])` in time order | `"typed"` |
| Typed for the recording | `RecordingContext(tidal_volume_ml=450)`, when it is the same in every step (not in pressure control) | `"typed_recording"` |
| Measured | median of the analysed breaths, from the volume or flow curve | `"breaths"` |

Without a tidal volume, compliance stays in EIT units. A typed volume outside 100-1500 mL,
or more than 15 % from the measured one, gives a warning.

## 4. Recordings with more than one protocol

With a tidal baseline and then a PEEP trial in the same recording, the segmentation is
limited to the PEEP trial phase; breaths outside it are never analysed (`peep_step = -1`).
A part with no analysis (e.g. an airway opening pressure maneuver) is an exclusion.

```python
phase = Segment(150, 600, category="phase", label="peep_trial")
trial = segment_peep_trial(recording, phase=phase)
```

## 5. Output

`PeepTrial` fields:

| Field | Content |
|-------|---------|
| `recording`, `config` | the preprocessed recording and the parameters used |
| `source` | `"pressure"` or `"manual"` |
| `phase` | the PEEP trial part of the recording, or None for the whole recording |
| `steps` | `step`, `peep` (level), `peep_set` (level of the protocol), `peep_measured`, `start_time`, `end_time`, `n_breaths`, `n_analysed`, `enough`, `plateau`, `driving_pressure`, `driving_pressure_source`, `n_driving_pressure`, `enough_driving_pressure`, `driving_pressure_measured`, `tidal_volume`, `tidal_volume_source` |
| `breaths` | the breath table of the recording plus `peep_step`, `analysed` |
| `log` | what the segmentation did: checks passed (`OK:`), facts, warnings (`WARNING:`) |

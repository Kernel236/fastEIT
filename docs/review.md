# Review figures

Three figures to look at a recording before trusting its numbers (`fasteit.plotting`).
Colours and markers are the same in every figure.

## Before preprocessing: the segments

```python
from fasteit.models import Segment
from fasteit.parsers.loader import load_data
from fasteit.plotting import plot_segmentation

segments = [
    Segment(5, 125, "phase", "tidal"),             # baseline at the first PEEP
    Segment(135, 555, "phase", "peep_trial"),
    Segment(555, 590, label="unstable breaths"),   # exclusion
]
plot_segmentation(load_data("P01_trial.bin"), segments, title="The segments of a recording")
```

The global impedance of the file (`global_impedance`: the sum of the pixels, with a gap
where a frame has missing pixels) with the segments as bands: phases
coloured by protocol (blue tidal, orange PEEP trial), exclusions grey and hatched, PEEP
steps placed by hand with their level. Below, the airway pressure in cmH2O when the file
has it.

![The global impedance and the airway pressure of a PEEP trial, with the trial marked as a phase](assets/review_segments.png)

## After preprocessing: the breaths

```python
from fasteit.plotting import plot_breaths

plot_breaths(trial)        # also a recording, TidalFeatures or PeepTrialFeatures
```

Here `trial` is the result of `segment_peep_trial` ([analyse a recording](guide/analyse.md#2-a-peep-trial)).

Each breath is a marker at its end-inspiratory peak on the signal the breaths were found
on:

| Marker | Breath |
|--------|--------|
| filled blue circle | used for the indices: the valid breaths of the phase (tidal), the breaths analysed in each step (PEEP trial) |
| empty blue circle | valid but not used: outside the phase, or in the first seconds of a step, or beyond the last 10 |
| orange triangle | flagged by a quality check |
| grey cross | excluded (the excluded parts are grey hatched bands) |

For a PEEP trial the steps are shaded and labelled with their PEEP level of the protocol
(`peep_set`, or the measured level without the protocol), and the PEEP of each breath is
drawn below with the level of each step. On the right, the tidal image inside the lung
mask (patient right on the left, ventral on top) and the count of each kind of breath.

![The breaths of a PEEP trial: used in each step, valid but not used, flagged; PEEP of each breath below](assets/review_breaths.png)

## The pressure readings

```python
from fasteit.plotting import plot_pressure_readings

plot_pressure_readings(recording, start=120, end=150)
```

The airway pressure curve the PEEP and the plateau were read on, with a short blue line
at the PEEP of each breath over its reading (the 0.2 s before the start of inspiration)
and an orange one at its plateau over its reading (before the start of expiration). A
breath without a plateau (no end-inspiratory hold) has only its PEEP. A few breaths at a
time show the readings best; the same readings are in the breath table (`peep_from`,
`peep_to`, `plateau_from`, `plateau_to`; [preprocessing](preprocessing.md)). Without a
pressure curve (no pressure, or only the values computed by the ventilator) there is
nothing to show and the function says so.

In pressure control the PEEP is read in the same way. The plateau is read on the flat
inspiratory pressure, set on the ventilator: it is the alveolar pressure only if the flow
reaches zero before the end of inspiration, otherwise the driving pressure is
overestimated. As the driving pressure is set in this mode, it can also be typed with the
step ([steps placed by hand](segmentation.md#1-steps-placed-by-hand)).

![The airway pressure of five breaths, with the PEEP reading in blue and the plateau reading in orange](assets/pressure_readings.png)

The functions return a matplotlib figure: `fig.savefig("P01_T0_breaths.png")` keeps one
image per recording next to the exported tables ([export](export.md)). The times to
write in the segments are found as in [cut a recording](guide/segments.md). The figures
work on reconstructed images only (Dräger `.bin`, Timpel).

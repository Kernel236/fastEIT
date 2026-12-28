# fastEIT

| | |
|:---|:---|
| **Status** | ![Stable](https://img.shields.io/badge/Status-Stable-brightgreen) |
| **Citation** | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25733369.svg)](https://doi.org/10.5281/zenodo.25733369) |
| **PyPI** | [![PyPI](https://img.shields.io/pypi/v/fasteit-lib)](https://pypi.org/project/fasteit-lib/) |
| **License** | ![Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg) |
| **Python** | ![Python](https://img.shields.io/badge/Python-3.10%20to%203.14-blue) |
| **Docs** | [![Docs](https://github.com/Kernel236/fastEIT/actions/workflows/docs.yml/badge.svg)](https://kernel236.github.io/fastEIT/) |
| **Coverage** | [![codecov](https://codecov.io/gh/Kernel236/fastEIT/branch/dev/graph/badge.svg)](https://codecov.io/gh/Kernel236/fastEIT) |
| **CI** | [![Tests](https://github.com/Kernel236/fastEIT/actions/workflows/test.yml/badge.svg)](https://github.com/Kernel236/fastEIT/actions/workflows/test.yml) [![Lint](https://github.com/Kernel236/fastEIT/actions/workflows/lint.yml/badge.svg)](https://github.com/Kernel236/fastEIT/actions/workflows/lint.yml) [![Build](https://github.com/Kernel236/fastEIT/actions/workflows/build.yml/badge.svg)](https://github.com/Kernel236/fastEIT/actions/workflows/build.yml) |

Python library for Electrical Impedance Tomography (EIT) recordings of the Dräger
PulmoVista 500 and of Timpel: it reads the files, finds and checks each breath, computes
the clinical indices of tidal recordings and PEEP trials, and writes them as tables
ready for statistical analysis (R, SPSS, Excel, Python...). For research in mechanical
ventilation and lung monitoring.

**Documentation: [kernel236.github.io/fastEIT](https://kernel236.github.io/fastEIT/)**

## Install

```bash
pip install fasteit-lib                                    # the latest version
pip install fasteit-lib==1.0.0                             # a fixed version
pip install git+https://github.com/Kernel236/fastEIT.git   # the development version
```

The package is installed as `fasteit-lib` and imported as `fasteit`. Python 3.10 to 3.14.
For development (tests, linting, the site):

```bash
git clone https://github.com/Kernel236/fastEIT.git && cd fastEIT
pip install -e ".[dev,docs]"
```

## From a file to the tables

```python
from fasteit.export import recording_tables, write_csv
from fasteit.features import tidal_features
from fasteit.models import RecordingContext
from fasteit.parsers.loader import load_data
from fasteit.preprocessing import preprocess

raw = load_data("recording.bin")                                   # 1. read the file
recording = preprocess(raw, context=RecordingContext(patient_id="P01", label="T0"))  # 2. breaths
features = tidal_features(recording)                               # 3. clinical indices
write_csv(recording_tables(features), "results/")                  # 4. tables for statistical analysis
```

A PEEP trial adds `segment_peep_trial` between steps 2 and 3. The
[user guide](https://kernel236.github.io/fastEIT/) covers both protocols, cutting a
recording, the review figures and the export.

## What it does

| Step | |
|------|---|
| Files | Dräger `.bin` and Timpel exports (reconstructed images) are analysed; Dräger `.eit` (raw measurements) and `.asc` (signals) are read |
| Breaths | cardiac filter, breath detection with quality flags, exclusions, lung mask, regions; PEEP, plateau, driving pressure and tidal volume of each breath, in cmH2O and mL |
| PEEP trials | steps from the airway pressure or placed by hand, at the PEEP levels of the protocol; breaths analysed, driving pressure and tidal volume of each step |
| Clinical indices | EELI, TIV, share by region, global inhomogeneity, centre of ventilation, compliance; Costa collapse and overdistension, crossing PEEP, best PEEP, recruitment-to-inflation ratio |
| Tables | one row per recording, breath and PEEP step, keyed by patient, recording and phase; CSV ready for statistical analysis |
| Figures | the segments on the file, and the breaths used for the indices |

Every method states its source (paper and DOI, or an evidence notebook in `notebooks/`),
and the steps reimplemented from [eitprocessing](https://github.com/EIT-ALIVE/eitprocessing)
are checked against it.

## Status

Stable since 1.0: the pipeline from a file to the tables is complete and tested. Within 1.x
the names of the functions and the columns of the exported tables do not change; a change
of a method that changes the values is announced in the release notes.

Dräger `.eit` files (raw measurements) are read but not analysed; an experimental
reconstruction through pyEIT is described on the
[parsers page](https://kernel236.github.io/fastEIT/latest/parsers/).

## How to cite

If you use fastEIT in a publication, cite the version you used, with its DOI on Zenodo, and
the papers of the methods you report: they are listed in [CITATION.cff](CITATION.cff) and on
each method page. fastEIT reimplements steps of eitprocessing and checks them against it;
when you report those steps, cite Somhorst et al., J Open Source Softw 2026, DOI:
10.21105/joss.08179.

For version 1.0.0: Del Signore R. fastEIT (version 1.0.0) [software]. Zenodo; 2026.
DOI: 10.5281/zenodo.25733370. All versions: DOI: 10.5281/zenodo.25733369.

## Author and AI assistance

fastEIT is designed and maintained by Riccardo Del Signore: the scientific choices, the
architecture and the review of every change are his. He wrote part of the code; the rest was
written with an AI coding assistant (Claude, Anthropic, through Claude Code) under his
direction.

## Contributing

Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). This project follows the
[Contributor Covenant](CODE_OF_CONDUCT.md) code of conduct.

## Disclaimer

This software is for **research purposes only**. It is not a medical device and has not been
validated for clinical decision-making.

## License

Copyright 2026 Riccardo Del Signore. Licensed under the Apache License 2.0 - see
[LICENSE](LICENSE) and [NOTICE](NOTICE).

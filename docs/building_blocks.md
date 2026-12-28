# Building blocks

The functions the pipeline is made of, generated from the docstrings of the code. They are
not needed to analyse a recording (the [API reference](api/index.md) has what is), but they
hold the exact rule of each method and its source: for those who extend fastEIT or want to
check a method.

## Preprocessing

::: fasteit.preprocessing.cardiac_filter
    options:
      heading_level: 3

::: fasteit.preprocessing.exclusions
    options:
      heading_level: 3

::: fasteit.preprocessing.breaths
    options:
      heading_level: 3

::: fasteit.preprocessing.breath_quality
    options:
      heading_level: 3

::: fasteit.preprocessing.lung_mask
    options:
      heading_level: 3
      filters: ["!^_", "!^breath_tiv_map$"]

::: fasteit.preprocessing.regions
    options:
      heading_level: 3

::: fasteit.preprocessing.auxiliary
    options:
      heading_level: 3
      filters: ["!^_", "!^auxiliary_signals$"]

::: fasteit.preprocessing.breath_pressures
    options:
      heading_level: 3

::: fasteit.preprocessing.tidal_volume
    options:
      heading_level: 3

## Segmentation

::: fasteit.segmentation.peep_steps
    options:
      heading_level: 3

## Clinical indices

::: fasteit.features.breath_indices
    options:
      heading_level: 3

::: fasteit.features.costa
    options:
      heading_level: 3

::: fasteit.features.recruitment
    options:
      heading_level: 3

## Parsers

::: fasteit.parsers.loader.default_parser_registry
    options:
      heading_level: 3

::: fasteit.parsers.loader.build_parser_from_detection
    options:
      heading_level: 3

::: fasteit.parsers.draeger.bin.bin_parser
    options:
      heading_level: 3

::: fasteit.parsers.draeger.eit.eit_parser
    options:
      heading_level: 3

::: fasteit.parsers.draeger.asc.asc_parser
    options:
      heading_level: 3

::: fasteit.parsers.timpel.timpel_parser
    options:
      heading_level: 3

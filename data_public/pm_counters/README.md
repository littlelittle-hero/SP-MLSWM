# Performance Management Counters from Live 5G, 4G and 2G Radio Access Network

This repository contains an anonymised dataset of Radio Access Network (RAN)
Performance Management (PM) counters collected from live commercial 2G, 4G and
5G base stations. Measurements are aggregated at 15-minute intervals and include
utilisation, CQI, RRC users, active users, data volume, MIMO rank, and energy
consumption indicators.

Dataset DOI: https://doi.org/10.5281/zenodo.17815388  
Version: v1

The dataset is described in detail in the accompanying Data Descriptor.

## Files

The dataset is provided as three independent ZIP archives:

- `Dataset_01.zip`: LTE 2100 MHz, NR 1800 MHz
- `Dataset_02.zip`: LTE 1800 MHz, NR 2100 MHz
- `Dataset_03.zip`: GSM 900 MHz, LTE 700/800/1800 MHz, NR 2100/3500 MHz

Each archive is self-contained, organised by baseband, and contains one CSV file
per radio technology/frequency configuration.

Each CSV file contains the mandatory columns:

- `Base station`: anonymised base-station identifier
- `Sector`: sector number within the radio unit
- `Timestamp`: measurement timestamp in UTC

The remaining columns are technology-specific PM counters. See the Data
Descriptor for the full field dictionary.

## Notes for reuse

- RB utilisation should be interpreted together with the configured channel
  bandwidths described in the Data Descriptor.
- CQI values are UE-reported CQI index values; the active CQI table
  configuration is not included.
- Energy consumption is reported at radio-unit and baseband level, not as direct
  per-cell energy consumption.
- Missing and zero values are preserved to reflect the original operational
  PM-counter exports and should be handled according to the intended analysis.

## Licence

The dataset is released under the Creative Commons Attribution 4.0 International
licence (CC BY 4.0).

## Citation

For reuse and reproducibility, users of the dataset should cite both the Data
Descriptor and the version-specific Zenodo DOI corresponding to the dataset
version used.

Dataset record:

Peter Lehoczký, Matúš Turcsány, Laura Krajčovičová, Filip Zatroch, Marcel Kajan,
and Marek Galinski. *Performance Management Counters from Live 5G, 4G and 2G
Radio Access Network* [Dataset]. Zenodo.
https://doi.org/10.5281/zenodo.17815388 (2026).

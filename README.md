# MIST-NORM v1.1

Coupled advection-diffusion-accumulation framework for projecting near-field soil
226Ra dynamics (0-10 cm depth) around phosphate fertilizer facilities under
IPCC AR6 climate scenarios.

## Repository layout
- `mist_norm_v1_1.py` - Vectorized Python implementation of MIST-NORM v1.1.
- `input_tables/model_parameters.csv` - Appendix Table A1 parameter inventory.
- `input_tables/climate_scenarios.csv` - Historical and AR6 scenario rates.
- `input_tables/apff_2024_observations.csv` - APFF 2024 HPGe zone summaries.
- `CITATION.cff` - Software citation metadata.
- `LICENSE` - MIT license.

## Run
```bash
pip install -r requirements.txt
python mist_norm_v1_1.py
```

Outputs are written to `outputs/`.

## Citation
Please cite:
1. The manuscript (once accepted/published), and
2. The exact software release used for results (tag `v1.1.1`).

Use the metadata in `CITATION.cff` (GitHub "Cite this repository").
For DOI-based citation workflows, Zenodo metadata is provided in `.zenodo.json`.

Version-specific DOI for `v1.1.1`:
[10.5281/zenodo.25581653](https://doi.org/10.5281/zenodo.25581653).

Concept DOI for all versions:
[10.5281/zenodo.25581652](https://doi.org/10.5281/zenodo.25581652).
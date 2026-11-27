# OceanEmbed

OceanEmbed is a research codebase for preparing ocean observations and building a deep-learning model to reconstruct subsurface ocean temperature from surface-ocean variables. It is being developed for SIH26066.

The repository currently contains separate preprocessing pipelines for temperature, sea-surface temperature (SST), and sea-surface salinity (SSS), scripts for inspecting and consolidating wind/current data, and a CBAM U-Net model prototype. These components are not yet connected by a single end-to-end training or inference workflow.

> **Research status:** The model code provides an architecture and software-level checks; it does not demonstrate scientific performance. Do not interpret the prototype or its random-input checks as evidence that the model has been trained or validated on real ocean observations. Check each pipeline's README for its data requirements, validation status, and limitations before using its outputs.

## Repository contents

| Path | Purpose |
|---|---|
| [`model_code/`](model_code/) | CBAM U-Net architecture, model configuration, and model-specific documentation. |
| [`preprocessing/temperature_preprocessing/`](preprocessing/temperature_preprocessing/) | GLORYS subsurface-temperature target preprocessing. The most recent retained implementation is `temp_preprocess_trial7/`. |
| [`preprocessing/sst_preprocessing/`](preprocessing/sst_preprocessing/) | OSTIA/CMEMS sea-surface-temperature preprocessing. The most recent retained implementation is `sst_preprocess_trial3/`. |
| [`preprocessing/sss_trial3_generalized/`](preprocessing/sss_trial3_generalized/) | Year-agnostic CNR sea-surface-salinity preprocessing. |
| [`scripts/`](scripts/) | Dataset inspection and verification helpers, metadata export, test-target processing, and the 2025 wind/current merge utility. |
| [`data/`](data/) | Local raw and processed datasets. This directory is intentionally excluded from Git. |

Several trial implementations are retained for comparison and reproducibility. The paths in this table identify the current implementations; older trial folders may have different behavior and requirements. Consult the README in the specific pipeline folder you intend to run.

## Data and outputs

Input NetCDF files and generated datasets are not included in this repository. By default, local datasets belong under `data/raw/` and pipeline outputs under `data/processed/`; many pipelines also let you supply explicit input and output paths. Raw inputs should be retained unchanged. Some operations can produce large NetCDF files and diagnostic plots, so check the pipeline documentation and available disk space before running them.

The preprocessing pipelines target a common 0.25-degree grid over 5–30°N and 45–105°E where applicable. Their policies for missing values, units, temporal coverage, interpolation, and validation differ by variable; use the relevant pipeline documentation rather than assuming the outputs are interchangeable.

## Getting started

There is no repository-wide dependency manifest or unified environment. Use a dedicated Python environment and install the requirements for the pipeline you plan to run. For example, the SST trial 3 requirements are:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r preprocessing\sst_preprocessing\sst_preprocess_trial3\requirements.txt
```

The SSS and temperature pipelines have their own dependencies and documentation. The model requires PyTorch; choose a PyTorch installation appropriate for your operating system and hardware. Do not install every pipeline's dependencies into one environment unless you have checked for compatibility.

## Running preprocessing

Start with `--help` and a dry run against your own data. A dry run validates and reports without writing normal pipeline outputs; read the component README for any additional precautions or exceptions.

```powershell
# GLORYS subsurface temperature target
python preprocessing\temperature_preprocessing\temp_preprocess_trial7\preprocess_temperature.py --input <path-to-temperature-netcdf> --dry-run

# SST
python preprocessing\sst_preprocessing\sst_preprocess_trial3\preprocess_sst.py --input <path-to-sst-netcdf> --year 2025 --dry-run

# SSS
python preprocessing\sss_trial3_generalized\preprocess_sss.py --input <path-to-sss-netcdf> --dry-run
```

Replace each placeholder with a real input path. Remove `--dry-run` only after reviewing the validation output and confirming the configured settings are appropriate. The year shown in the SST example is illustrative; set it to match the supplied data.

The wind/current utility supports inspection before merging:

```powershell
python scripts\merge_2025_winds_currents.py --winds-dir <path-to-winds> --currents-dir <path-to-currents> --output-dir <output-directory> --year 2025 --dry-run
```

The merger is specifically for the documented 2025 inputs. Review [`scripts/merge_2025_winds_currents.py`](scripts/merge_2025_winds_currents.py) and its usage notes before running a write operation.

## Model

The model implementation is in [`model_code/`](model_code/). Its CBAM U-Net accepts surface fields shaped `[batch, channels, height, width]` and predicts configured depth channels at the same spatial dimensions. Input channel order, output-depth mapping, normalization, and preprocessing-to-model integration must be finalized by the downstream workflow. See [`model_code/README.md`](model_code/README.md) for architectural details and current limitations.

## Validation and reproducibility

- Each preprocessing implementation has a README describing its behavior, configuration, commands, and known limitations.
- Some pipelines include focused validation or test scripts; there is no top-level test runner or claim that all pipelines have been validated against real source datasets.
- Verify outputs with the pipeline's documented checks and preserve the generated metadata/reports alongside results.
- Record the source dataset, configuration, code revision, and any unit or date overrides when producing research results.

## Contributing

Keep dataset files, credentials, virtual environments, caches, and generated outputs out of commits. Update the README for the relevant component when its CLI, dependencies, data assumptions, or validation status changes.

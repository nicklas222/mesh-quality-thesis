# Mesh quality prediction: thesis reproducibility package

This package contains the code, prepared inputs, experimental protocols and saved outputs associated with the thesis analysis. The primary analysis uses the corrected run under `LightGBM&XGBoost Pipeline/outputs/scale_invariance_corrected_20261006/`. It contains two quality targets (minimum and average mesh quality), geometry descriptors and meshing settings.

## Contents

- `LightGBM&XGBoost Pipeline/outputs/scale_invariance_corrected_20261006/`: corrected input matrices, nested evaluation and Optuna study database, stored predictions, models, learning curves, protocols, scripts and figures.
- `LightGBM&XGBoost Pipeline/mesh_parameter_ml/`: Python package, configuration, scripts and tests for the separate Gmsh pipeline. Its data directory is not included.
- `LightGBM&XGBoost Pipeline/Datengenerierung_Skripte/`: available geometry feature and data preparation scripts.
- `requirements-lock.txt`: recorded Python environment. The editable package path is relative to the repository root.

The training matrix is `LightGBM&XGBoost Pipeline/outputs/scale_invariance_corrected_20261006/data/source_results/model_metrics/quality_training_dataset_used.csv`. The associated feature lists are in the same folder. Saved study and evaluation outputs are in `analysis/` and the learning curve inputs, subsets and results are in `learning_curves/`.

## Setup

From the repository root, use a compatible Python environment and run:

```bash
python -m venv .venv
# Activate the virtual environment for your platform.
python -m pip install -r requirements-lock.txt
```

The lock records the versions from the original environment. Availability may vary by operating system and Python version. For the separate pipeline, see its own README and `pyproject.toml`.

## Entry points

```bash
python "LightGBM&XGBoost Pipeline/outputs/scale_invariance_corrected_20261006/analysis/run_optuna_nested_evaluation.py" --help
python "LightGBM&XGBoost Pipeline/outputs/scale_invariance_corrected_20261006/learning_curves/code/analyse_learning_curves.py" --help
```

The Optuna script uses the included SQLite study database and can resume and modify the studies and result files. Work on a copy when preserving the archived results. See each script and the saved protocol before running an experiment. Parallel optimisation can produce different trial orders despite fixed seeds.

## Scope and limitations

This is an archive of the available analysis, not a fully portable one-command reproduction. The original 500 STEP files and a complete original export are not included. Regenerating the original mesh-quality values requires access to the relevant CAD inputs and the proprietary Dr.Q/RESS software and its configuration. Some historical helper scripts refer to local paths, external files or desktop tools and need adaptation. The package does not include a licence grant for third-party datasets, software or derived data. Check permission to publish the included data and model outputs before making the repository public. No licence for this repository has been selected.

The original analysis and ancillary scripts are retained for transparency. Some README files describe historical project states and local file paths. The current thesis should be consulted for the final interpretation and evaluation protocol.

## Software and tabular exports

See `software_exports/README.md` for the available Dr.Q/RESS and geometry feature tables, historical outputs, corrected matrices and their provenance. These are CSV files suitable for import into Excel. The SHA256 manifest records the copied files.

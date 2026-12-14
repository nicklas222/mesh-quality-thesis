# Mesh quality prediction: thesis code and data

This repository contains the available code, extracted tables, training data, experimental protocols and results for the thesis on predicting tetrahedral mesh quality and recommending meshing settings. The main analysis contains 500 geometries, nine settings per geometry, and separate models for minimum and average quality.

## Repository structure

- `LightGBM&XGBoost Pipeline/Datengenerierung_Skripte/` contains the Dr.Q/RESS batch script, the FreeCAD STEP feature extraction script, the scripts used to combine the tables, and the original training and audit scripts. Its README describes their original execution sequence.
- `software_exports/raw/drq_batches/` contains the available batch tables, geometry feature exports and associated manifests. `software_exports/corrected_data_for_review/` contains the corrected raw and dimensionless matrices and ordered inputs. `software_exports/README.md` explains the contents.
- `LightGBM&XGBoost Pipeline/outputs/scale_invariance_corrected_20261006/` contains the corrected study data, analysis scripts, grouped folds, Optuna database, saved predictions, models, learning curves and result tables. This is the data source for the script below.
- `correction_scripts/` contains the available scripts and records for the corrections to the raw and dimensionless datasets. These are historical scripts with original paths and are provided alongside the already corrected CSVs.
- `figure_sources/` contains available Python, TikZ and tabular sources for figures used in the thesis.
- `file_manifest.csv` lists the included scripts, data tables and related files with SHA-256 checksums.
- `historical_archive/` contains additional scripts and tabular outputs from earlier evaluations. These are retained for provenance and are distinct from the corrected study.
- `LightGBM&XGBoost Pipeline/mesh_parameter_ml/` is the separately developed Gmsh pipeline with its source code, configuration, scripts, tests and available tabular data. It is not a replacement for the Dr.Q/RESS study.

CSV files can be imported into Excel. Dr.Q/RESS output and FreeCAD features were merged and subsequently corrected and normalised, so batch exports, historical tables and corrected training data represent different stages. Use the corrected matrix for the main study.

## Installation

The recorded environment uses Python 3.12. From the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

The lock records the original environment and includes the editable local Gmsh package. Installation of optional CAD and meshing software is not necessary to train from the supplied CSVs.

## Train and inspect results from the CSVs

Run the fixed 600-tree reference protocol:

```powershell
.venv\Scripts\python.exe reproduce_from_csv.py
```

The script checks the 4,500 rows, 500 geometry groups, nine settings per geometry and ordered list of 80 inputs. It trains two LightGBM models in each of ten geometry-grouped outer folds. Missing feature values are imputed using the training fold only. It prints pooled out-of-fold R², RMSE and MAE for both targets, plus exact Top-1, near-optimal Top-1 (within 0.02 quality units) and mean regret for the minimum-quality recommendation. Ranking uses predicted minimum quality, followed by predicted average quality to break ties, as in the archived evaluation. Predictions, geometry-level recommendations, metrics, a JSON summary and a prediction plot are saved in a new timestamped folder under `reproduction_runs/`. This is the **Fixed 600 reference**, not the tuned Optuna result. It does not by itself regenerate the learning-curve, pruning or SHAP analyses.

To rerun the nested Optuna study with the archived script and the original trial budgets:

```powershell
.venv\Scripts\python.exe reproduce_from_csv.py --mode optuna
```

This runs a separate fresh study in a new output directory. It uses 50 sampled trials per target and outer fold and 100 per full-data study, in addition to the reference trial. It can take substantial time and prints the resulting pooled metrics and recommendations. For a smaller functional check, add `--nested-trials 1 --final-trials 1`; this is not the thesis protocol. Parallel trial ordering and software or hardware differences can change the results. The archived database and tables remain untouched.

To train the learning curves and bidirectional feature pruning from the CSVs, either separately or after the nested Optuna study, use:

```powershell
.venv\Scripts\python.exe reproduce_from_csv.py --mode learning
.venv\Scripts\python.exe reproduce_from_csv.py --mode pruning
.venv\Scripts\python.exe reproduce_from_csv.py --mode all
```

Each command creates a new run directory. `all` runs nested Optuna, then learning curves and pruning. It is computationally intensive because it trains many models. The learning mode also fits and plots the learning-curve models, and pruning prints the per-stage metrics. The SHAP and other interpretation scripts and their saved inputs and outputs are provided separately in the corrected study folder and are not executed by `all`.

## Reproducing data generation

The supplied script in `Datengenerierung_Skripte/01_drq_batch/` was run in Dr.Q/RESS. `02_step_feature_analysis/analyze_step_features.py` extracts geometric descriptors using FreeCAD Python. The scripts in `03_merge_training_csv/` select complete successful geometries and combine Dr.Q results with the geometric features. The corrected input matrices in the study folder are the starting point for the CSV training script.

The original 500 STEP files and a complete original export are not present in the available project archive. Running the original data generation from geometry therefore also requires the original cohort, Dr.Q/RESS and FreeCAD. Some historical scripts refer to machine-specific paths and must be configured for the local environment. Parallel Optuna trial ordering is not fixed by a seed alone.

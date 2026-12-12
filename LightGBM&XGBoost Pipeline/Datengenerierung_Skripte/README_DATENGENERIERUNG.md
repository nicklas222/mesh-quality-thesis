# Datengenerierung Skripte

Dieser Ordner sammelt die Skripte, die fuer die Dr.Q-Datengenerierung und den Aufbau der Trainings-CSV verwendet wurden.

## Ordner

- `01_drq_batch/`
  - `drq_mesh_batch_fixed.py`
  - Laeuft in Dr.Q/RESS und erzeugt `mesh_quality_summary.csv`.

- `02_step_feature_analysis/`
  - `analyze_step_features.py`
  - Laeuft lokal mit FreeCAD Python und erzeugt `step_geometry_features.csv`.
  - Die weiteren Dateien in diesem Ordner sind die vorhandenen Analyse-/Colab-Hilfsskripte aus dem STEP-Feature-Projekt.

- `03_merge_training_csv/`
  - `prepare_step_subset_from_drq_ok.py`
  - Kopiert aus einer Dr.Q-CSV nur die nutzbaren STEP-Dateien in einen kleinen Analyseordner.
  - `build_training_progress_from_drq_ok.py`
  - Merge von Dr.Q-Ergebnissen, STEP-Features und vorheriger Trainings-CSV.
  - `colab_merge_drq_export.py`
  - Aelteres/alternatives Colab-Merge-Skript.

- `04_training_audit_optional/`
  - `train_lgbm_mesher_recommender.py`
  - Training, Ranking-Evaluation und atypical-geometry audit. Das ist nicht direkt Datengenerierung, aber wichtig zur Kontrolle der erzeugten CSV.

- `support_mesh_parameter_ml/`
  - Ausgewaehlte Projektmodule und Configs, falls du spaeter die Paketfunktionen nachvollziehen willst.

## Typischer Ablauf

1. In Dr.Q STEP-Dateien plus `drq_mesh_batch_fixed.py` hochladen.
2. Dr.Q laufen lassen und `mesh_quality_summary.csv` herunterladen.
3. Lokal ein STEP-Subset fuer die OK-Geometrien erstellen:

```powershell
python .\03_merge_training_csv\prepare_step_subset_from_drq_ok.py `
  --drq-csv "C:\Users\Lenovo\Desktop\DrQ_upload_ready\mesh_quality_summary.csv" `
  --step-dir "C:\Users\Lenovo\Desktop\step Dateien für Test\Step_Dateien" `
  --out-dir "C:\Users\Lenovo\Desktop\DrQ_upload_ready\step_feature_subset_NEU" `
  --mode complete-ok
```

4. STEP-Features mit FreeCAD Python extrahieren:

```powershell
& "C:\Program Files\FreeCAD 1.1\bin\python.exe" `
  ".\02_step_feature_analysis\analyze_step_features.py" `
  --input "C:\Users\Lenovo\Desktop\DrQ_upload_ready\step_feature_subset_NEU" `
  --output "C:\Users\Lenovo\Desktop\DrQ_upload_ready\step_feature_analysis_NEU" `
  --verbose
```

5. Batch und kombinierte Trainings-CSV bauen:

```powershell
python .\03_merge_training_csv\build_training_progress_from_drq_ok.py `
  --drq-csv "C:\Users\Lenovo\Desktop\DrQ_upload_ready\mesh_quality_summary.csv" `
  --features-csv "C:\Users\Lenovo\Desktop\DrQ_upload_ready\step_feature_analysis_NEU\step_geometry_features.csv" `
  --previous-training-csv "C:\Users\Lenovo\Desktop\Trainingsdateien\Inkl. max-refinment\B5680-6545drq_step_feature_training_progress_current.csv" `
  --step-dir "C:\Users\Lenovo\Desktop\step Dateien für Test\Step_Dateien" `
  --batch-out "C:\Users\Lenovo\Desktop\DrQ_upload_ready\BATCH_drq_step_feature_training_progress_current.csv" `
  --combined-out "C:\Users\Lenovo\Desktop\Trainingsdateien\Inkl. max-refinment\NEU_drq_step_feature_training_progress_current.csv" `
  --mode complete-ok
```

`complete-ok` ist die konservative Variante: Es werden nur Geometrien uebernommen, die ein vollstaendiges erfolgreiches 9er-Parameter-Set haben.
